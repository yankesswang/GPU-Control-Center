"""OpenAI-compatible runtime adapters for vLLM and llama.cpp (llama-server).

Runtime URLs and API keys come strictly from host/operator configuration, never from job input.
Neither runtime exposes dynamic model load/unload over HTTP; models are configured at server startup.
"""
from __future__ import annotations

import json
import math
import ntpath
import os
import time
from typing import Any, Callable

import httpx

from .runtimes import ExecutionUncertain


def _positive_int(val: Any) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool) and val > 0:
        return val
    return None


def _is_gcc_self_endpoint(models: list[Any]) -> bool:
    return any(
        isinstance(item, dict) and str(item.get('owned_by', '')).lower() == 'gpu-control-center'
        for item in models
    )


def _classify_model_type(model_id: str) -> str:
    return 'embedding' if 'embed' in model_id.lower() else 'llm'


def _build_catalog_spec(
    runtime: str,
    model_id: str,
    max_context_length: int | None,
) -> dict[str, Any]:
    model_type = _classify_model_type(model_id)
    label = 'vLLM' if runtime == 'vllm' else ('llama.cpp' if runtime == 'llamacpp' else runtime.upper())
    full_id = f'{runtime}:{model_id}'
    return {
        'id': full_id,
        'runtime': runtime,
        'name': model_id,
        'display_name': model_id,
        'runtime_model': model_id,
        'capability': full_id,
        'model_type': model_type,
        'description': f'{label} · {model_id} · {model_type}',
        'loaded': True,
        'max_context_length': max_context_length,
    }


def _build_runtime_info(runtime: str, specs: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        'status': 'online',
        'models': len(specs),
        'gpu_placement_supported': False,
        'loaded_models_status': 'online',
        'loaded_models': [
            {'name': s['name'], 'model_id': s['id'], 'runtime': runtime}
            for s in specs
        ],
    }


def mlx_inventory(client: httpx.Client, model: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Only advertise the configured model. MLX also lists incomplete HF cache entries."""
    response = client.get('/v1/models', timeout=3.0)
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict) or not isinstance(data.get('data'), list):
        raise ValueError('Invalid MLX model inventory')
    if not any(isinstance(m, dict) and m.get('id') == model for m in data['data']):
        raise ValueError('Configured MLX model missing')
    specs = [_build_catalog_spec('mlx', model, None)]
    return specs, _build_runtime_info('mlx', specs)


def vllm_inventory(
    client: httpx.Client,
    *,
    verify_signature: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Discover models served by a vLLM OpenAI-compatible server.

    When ``verify_signature=True`` (used for LAN auto-discovery), requires either
    an entry with ``owned_by == 'vllm'`` or ``GET /version`` returning JSON with
    a ``version`` field. When ``verify_signature=False`` (default for explicit
    ``VLLM_URL`` or remote-confirmed URLs), accepts any valid OpenAI ``/v1/models``
    payload so custom vLLM forks and proxies work reliably.
    """
    response = client.get('/v1/models', timeout=3.0)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or not isinstance(payload.get('data'), list):
        raise ValueError('Invalid vLLM model inventory')
    raw_models = payload['data']
    if _is_gcc_self_endpoint(raw_models):
        raise ValueError('Not a vLLM endpoint')

    if verify_signature:
        is_vllm = any(
            isinstance(item, dict) and str(item.get('owned_by', '')).lower() == 'vllm'
            for item in raw_models
        )
        if not is_vllm:
            try:
                ver_resp = client.get('/version', timeout=2.0)
                if ver_resp.status_code == 200:
                    ver_data = ver_resp.json()
                    if isinstance(ver_data, dict) and ver_data.get('version') is not None:
                        is_vllm = True
            except (httpx.HTTPError, ValueError, TypeError):
                pass
        if not is_vllm:
            raise ValueError('Not a vLLM endpoint')

    specs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw_models:
        if not isinstance(item, dict):
            continue
        model_id = item.get('id')
        if not isinstance(model_id, str):
            continue
        model_id = model_id.strip()
        if not model_id or len(model_id) > 90 or model_id in seen:
            continue
        seen.add(model_id)
        max_ctx = (
            _positive_int(item.get('max_model_len'))
            or _positive_int(item.get('max_context_length'))
        )
        specs.append(_build_catalog_spec('vllm', model_id, max_ctx))

    return specs, _build_runtime_info('vllm', specs)


def _fetch_llamacpp_props(client: httpx.Client) -> dict[str, Any] | None:
    try:
        resp = client.get('/props', timeout=2.0)
        if resp.status_code != 200:
            return None
        data = resp.json()
        return data if isinstance(data, dict) else None
    except (httpx.HTTPError, ValueError, TypeError):
        return None


def _props_context_length(props: dict[str, Any] | None) -> int | None:
    if not isinstance(props, dict):
        return None
    gen_settings = props.get('default_generation_settings')
    if isinstance(gen_settings, dict):
        n_ctx = _positive_int(gen_settings.get('n_ctx'))
        if n_ctx is not None:
            return n_ctx
    return _positive_int(props.get('n_ctx'))


def _props_has_llamacpp_signature(props: dict[str, Any] | None) -> bool:
    return isinstance(props, dict) and (
        'default_generation_settings' in props or 'total_slots' in props
    )


def llamacpp_inventory(
    client: httpx.Client,
    *,
    verify_signature: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Discover models served by a llama.cpp ``llama-server`` endpoint.

    Queries ``GET /v1/models`` and best-effort enriches ``max_context_length``
    from ``GET /props`` (``default_generation_settings.n_ctx``). Falls back to
    ``/props`` alone when ``/v1/models`` is unavailable on older llama-server builds.
    """
    raw_models: list[Any] | None = None
    models_err: Exception | None = None
    try:
        response = client.get('/v1/models', timeout=3.0)
        response.raise_for_status()
        payload = response.json()
        if isinstance(payload, dict) and isinstance(payload.get('data'), list):
            raw_models = payload['data']
        else:
            models_err = ValueError('Invalid llama.cpp model inventory')
    except (httpx.HTTPStatusError, ValueError, TypeError) as exc:
        models_err = exc

    props = _fetch_llamacpp_props(client)
    props_n_ctx = _props_context_length(props)
    props_valid = _props_has_llamacpp_signature(props)

    if raw_models is None:
        if props_valid and isinstance(props, dict):
            alias = props.get('model_alias')
            model_path = props.get('model_path')
            candidate = (
                alias.strip()
                if isinstance(alias, str) and alias.strip()
                else (ntpath.basename(model_path.strip()) if isinstance(model_path, str) and model_path.strip() else '')
            )
            specs: list[dict[str, Any]] = []
            if candidate and len(candidate) <= 90:
                specs.append(_build_catalog_spec('llamacpp', candidate, props_n_ctx))
            return specs, _build_runtime_info('llamacpp', specs)
        if models_err is not None:
            raise models_err
        raise ValueError('Invalid llama.cpp model inventory')

    if _is_gcc_self_endpoint(raw_models):
        raise ValueError('Not a llama.cpp endpoint')

    if verify_signature:
        is_llamacpp = any(
            isinstance(item, dict) and str(item.get('owned_by', '')).lower() == 'llamacpp'
            for item in raw_models
        ) or props_valid
        if not is_llamacpp:
            raise ValueError('Not a llama.cpp endpoint')

    specs = []
    seen: set[str] = set()
    for item in raw_models:
        if not isinstance(item, dict):
            continue
        model_id = item.get('id')
        if not isinstance(model_id, str):
            continue
        model_id = model_id.strip()
        if not model_id or len(model_id) > 90 or model_id in seen:
            continue
        seen.add(model_id)
        meta = item.get('meta') if isinstance(item.get('meta'), dict) else {}
        max_ctx = (
            props_n_ctx
            or _positive_int(item.get('max_context_length'))
            or _positive_int(item.get('max_model_len'))
            or _positive_int(meta.get('n_ctx_train'))
        )
        specs.append(_build_catalog_spec('llamacpp', model_id, max_ctx))

    return specs, _build_runtime_info('llamacpp', specs)


def _build_messages(job: dict[str, Any], params: dict[str, Any]) -> list[dict[str, Any]]:
    raw_messages = params.get('messages')
    system_prompt = params.get('system_prompt')
    if isinstance(raw_messages, list) and len(raw_messages) > 0:
        messages = list(raw_messages)
        if isinstance(system_prompt, str) and system_prompt.strip() and not any(
            isinstance(m, dict) and m.get('role') == 'system' for m in messages
        ):
            messages = [{'role': 'system', 'content': system_prompt.strip()}, *messages]
        return messages

    messages = []
    if isinstance(system_prompt, str) and system_prompt.strip():
        messages.append({'role': 'system', 'content': system_prompt.strip()})

    prompt = params.get('prompt')
    if not isinstance(prompt, str):
        top_prompt = job.get('prompt')
        prompt = top_prompt if isinstance(top_prompt, str) else ''

    images = params.get('images')
    if isinstance(images, list) and images:
        content_parts: list[dict[str, Any]] = [{'type': 'text', 'text': prompt}]
        for img in images:
            if not isinstance(img, str) or not img.strip():
                continue
            url = img.strip()
            if not url.lower().startswith(('data:', 'http://', 'https://')):
                url = f'data:image/png;base64,{url}'
            content_parts.append({'type': 'image_url', 'image_url': {'url': url}})
        messages.append({'role': 'user', 'content': content_parts})
    else:
        messages.append({'role': 'user', 'content': prompt})
    return messages


def _extract_usage(usage: Any, prompt_tokens: int | None, completion_tokens: int | None) -> tuple[int | None, int | None]:
    if not isinstance(usage, dict):
        return prompt_tokens, completion_tokens
    raw_pt = usage.get('prompt_tokens')
    if isinstance(raw_pt, int) and not isinstance(raw_pt, bool) and raw_pt >= 0:
        prompt_tokens = raw_pt
    raw_ct = usage.get('completion_tokens')
    if isinstance(raw_ct, int) and not isinstance(raw_ct, bool) and raw_ct >= 0:
        completion_tokens = raw_ct
    return prompt_tokens, completion_tokens


def generate_openai_compat(
    client: httpx.Client,
    job: dict[str, Any],
    report: Callable,
    *,
    runtime_name: str,
) -> None:
    """Execute a chat completion against an OpenAI-compatible runtime (vLLM / llama-server)."""
    model_full = job['model']
    raw_model = model_full.split(':', 1)[1] if ':' in model_full else model_full
    params = job.get('parameters') if isinstance(job.get('parameters'), dict) else {}
    label = 'vLLM' if runtime_name == 'vllm' else ('llama.cpp' if runtime_name == 'llamacpp' else runtime_name.upper())

    messages = _build_messages(job, params)
    payload: dict[str, Any] = {
        'model': raw_model,
        'messages': messages,
        'stream': True,
        'stream_options': {'include_usage': True},
    }
    if 'max_tokens' not in params:
        payload['max_tokens'] = 256
    else:
        max_tok = _positive_int(params.get('max_tokens'))
        if max_tok is not None:
            payload['max_tokens'] = max_tok
    for float_key in ('temperature', 'top_p', 'min_p', 'presence_penalty', 'frequency_penalty'):
        raw_val = params.get(float_key)
        if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool) and math.isfinite(raw_val):
            payload[float_key] = float(raw_val)
    raw_rp = params.get('repeat_penalty') if params.get('repeat_penalty') is not None else params.get('repetition_penalty')
    if isinstance(raw_rp, (int, float)) and not isinstance(raw_rp, bool) and math.isfinite(raw_rp):
        rp_key = 'repetition_penalty' if runtime_name == 'vllm' else 'repeat_penalty'
        payload[rp_key] = float(raw_rp)
    for int_key in ('top_k', 'seed'):
        raw_val = params.get(int_key)
        if isinstance(raw_val, int) and not isinstance(raw_val, bool):
            payload[int_key] = raw_val
    raw_stop = params.get('stop')
    if isinstance(raw_stop, str) and raw_stop:
        payload['stop'] = raw_stop
    elif isinstance(raw_stop, list):
        stops = [s for s in raw_stop if isinstance(s, str) and s]
        if stops:
            payload['stop'] = stops
    response_format = params.get('response_format')
    if isinstance(response_format, dict) and response_format:
        payload['response_format'] = response_format
    reasoning_effort = params.get('reasoning_effort')
    if isinstance(reasoning_effort, str) and reasoning_effort.strip():
        payload['reasoning_effort'] = reasoning_effort.strip()

    raw_timeout = params.get('timeout_seconds', 180)
    if isinstance(raw_timeout, (int, float)) and not isinstance(raw_timeout, bool) and math.isfinite(raw_timeout) and raw_timeout > 0:
        timeout_s = max(10.0, min(600.0, float(raw_timeout)))
    else:
        timeout_s = 180.0

    ack = report(
        status='running',
        progress=0,
        runtime_state={'phase': 'loading', 'text': ''},
        message=f'正在連接 {label}。',
    )
    if ack.get('status') == 'cancelling':
        report(status='cancelled', progress=0, message=f'尚未送出 {label} 推論，已取消。')
        return

    text = ''
    thinking = ''
    chunks = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    started = last = time.monotonic()
    done = False
    cancel = False

    def _consume_response(req_payload: dict[str, Any]) -> bool:
        nonlocal text, thinking, chunks, prompt_tokens, completion_tokens, last, done, cancel
        with client.stream(
            'POST',
            '/v1/chat/completions',
            json=req_payload,
            timeout=httpx.Timeout(timeout_s, connect=5),
        ) as response:
            if response.status_code in (400, 422) and 'stream_options' in req_payload:
                return False
            response.raise_for_status()
            content_type = (response.headers.get('content-type') or '').lower()
            if 'application/json' in content_type and 'text/event-stream' not in content_type:
                raw_body = response.read()
                part = json.loads(raw_body)
                if not isinstance(part, dict):
                    raise ValueError('Invalid JSON response')
                if part.get('error'):
                    raise RuntimeError(str(part['error']))
                for choice in part.get('choices') or []:
                    if not isinstance(choice, dict):
                        continue
                    msg = choice.get('message') or choice.get('delta') or {}
                    if isinstance(msg, dict):
                        text += msg.get('content') or ''
                        thinking += msg.get('reasoning_content') or msg.get('reasoning') or ''
                prompt_tokens, completion_tokens = _extract_usage(
                    part.get('usage'), prompt_tokens, completion_tokens
                )
                done = True
                return True

            for line in response.iter_lines():
                if time.monotonic() - started > timeout_s:
                    raise ExecutionUncertain(f'{label} 超過執行時間，保留工作槽。')
                if not line or not line.startswith('data:'):
                    continue
                raw = line[5:].strip()
                if not raw:
                    continue
                if raw == '[DONE]':
                    done = True
                    break
                part = json.loads(raw)
                if not isinstance(part, dict):
                    raise ValueError('Invalid SSE JSON payload')
                if part.get('error'):
                    raise RuntimeError(str(part['error']))
                for choice in part.get('choices') or []:
                    if not isinstance(choice, dict):
                        continue
                    delta = choice.get('delta') or {}
                    if isinstance(delta, dict):
                        content_piece = delta.get('content') or ''
                        reasoning_piece = delta.get('reasoning_content') or delta.get('reasoning') or ''
                        text += content_piece
                        thinking += reasoning_piece
                        if content_piece or reasoning_piece:
                            chunks += 1
                prompt_tokens, completion_tokens = _extract_usage(
                    part.get('usage'), prompt_tokens, completion_tokens
                )
                if time.monotonic() - last > 0.5:
                    ack_mid = report(
                        status='running',
                        runtime_state={
                            'phase': 'generating',
                            'text': text,
                            'thinking': thinking,
                            'chunks_received': chunks,
                        },
                    )
                    cancel = cancel or ack_mid.get('status') == 'cancelling'
                    last = time.monotonic()
            return True

    try:
        handled = _consume_response(payload)
        if not handled:
            retry_payload = {k: v for k, v in payload.items() if k != 'stream_options'}
            _consume_response(retry_payload)
    except (httpx.RequestError, ValueError, KeyError, TypeError) as exc:
        raise ExecutionUncertain(f'{label} 串流中斷，無法確認推論已停止。') from exc

    if not done:
        raise ExecutionUncertain(f'{label} 未回報串流完成，保留工作槽。')

    elapsed_s = max(0.001, time.monotonic() - started)
    state: dict[str, Any] = {
        'phase': 'cancelled' if cancel else 'completed',
        'text': text,
        'thinking': thinking,
    }
    if completion_tokens is not None:
        state['tokens_generated'] = completion_tokens

    tokens_per_second = (
        round(completion_tokens / elapsed_s, 2)
        if isinstance(completion_tokens, int) and completion_tokens > 0
        else None
    )
    result: dict[str, Any] = {
        'simulated': False,
        'runtime': runtime_name,
        'model': raw_model,
        'text': text,
        'thinking': thinking,
        'prompt_tokens': prompt_tokens,
        'completion_tokens': completion_tokens,
        'tokens_generated': completion_tokens,
        'total_duration_ms': round(elapsed_s * 1000),
        'tokens_per_second': tokens_per_second,
        'residency_policy': f'managed_by_{runtime_name}',
    }
    report(
        status='cancelled' if cancel else 'completed',
        progress=100,
        runtime_state=state,
        message=f'{label} 已確認本次生成結束。',
        result=result,
    )
