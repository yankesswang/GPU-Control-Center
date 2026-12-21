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

from .context_guard import clamp_max_tokens, estimate_prompt_tokens
from .runtimes import EndpointUnreachable, ExecutionUncertain, apply_openai_reasoning_controls, iter_stream_lines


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
    *,
    loaded: bool = True,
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
        'loaded': loaded,
        'max_context_length': max_context_length,
    }


def _build_runtime_info(
    runtime: str,
    specs: list[dict[str, Any]],
    *,
    parallel_slots: int | None = None,
) -> dict[str, Any]:
    loaded_models = []
    for s in specs:
        if not s.get('loaded', True):
            continue  # A llama.cpp router lists models it can load on demand.
        entry: dict[str, Any] = {'name': s['name'], 'model_id': s['id'], 'runtime': runtime}
        if parallel_slots is not None and parallel_slots > 1 and s.get('model_type', 'llm') == 'llm':
            entry['parallel_slots'] = parallel_slots
        loaded_models.append(entry)
    info: dict[str, Any] = {
        'status': 'online',
        'models': len(specs),
        'gpu_placement_supported': False,
        'loaded_models_status': 'online',
        'loaded_models': loaded_models,
    }
    if parallel_slots is not None and parallel_slots > 0:
        info['parallel_slots'] = parallel_slots
    return info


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

    raw_vllm_slots = os.getenv('VLLM_MAX_CONCURRENT_JOBS', '').strip()
    vllm_slots: int | None = None
    if raw_vllm_slots:
        try:
            parsed_slots = int(raw_vllm_slots)
            if parsed_slots > 0:
                vllm_slots = max(1, min(32, parsed_slots))
        except ValueError:
            vllm_slots = None
    return specs, _build_runtime_info('vllm', specs, parallel_slots=vllm_slots)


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
    props_total_slots = _positive_int(props.get('total_slots')) if isinstance(props, dict) else None
    props_valid = _props_has_llamacpp_signature(props)
    # Router mode (`--models-dir`/`--models-preset`) serves many models and loads them on demand.
    router = isinstance(props, dict) and props.get('role') == 'router'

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
            return specs, _build_runtime_info('llamacpp', specs, parallel_slots=props_total_slots)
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
            or _positive_int(item.get('context_length'))
            or _positive_int(meta.get('n_ctx_train'))
        )
        status = item.get('status')
        # A router model that is still loading already holds its file and VRAM.
        loaded = not isinstance(status, dict) or status.get('value') in ('loaded', 'loading')
        specs.append(_build_catalog_spec('llamacpp', model_id, max_ctx, loaded=loaded))

    info = _build_runtime_info('llamacpp', specs, parallel_slots=props_total_slots)
    if router:
        info['router'] = True
        # `--models-max`: loading one more model evicts the least recently used resident one.
        max_instances = _positive_int(props.get('max_instances')) if isinstance(props, dict) else None
        if max_instances is not None:
            info['max_resident_models'] = max_instances
    return specs, info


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


def _extract_usage(
    usage: Any,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    cached_tokens: int | None = None,
    timings: Any = None,
) -> tuple[int | None, int | None, int | None]:
    if isinstance(usage, dict):
        raw_pt = usage.get('prompt_tokens')
        if isinstance(raw_pt, int) and not isinstance(raw_pt, bool) and raw_pt >= 0:
            prompt_tokens = raw_pt
        raw_ct = usage.get('completion_tokens')
        if isinstance(raw_ct, int) and not isinstance(raw_ct, bool) and raw_ct >= 0:
            completion_tokens = raw_ct
        p_details = usage.get('prompt_tokens_details')
        if isinstance(p_details, dict):
            raw_cached = p_details.get('cached_tokens')
            if isinstance(raw_cached, int) and not isinstance(raw_cached, bool) and raw_cached >= 0:
                cached_tokens = max(cached_tokens or 0, raw_cached)
    if isinstance(timings, dict):
        raw_cache_n = timings.get('cache_n')
        if isinstance(raw_cache_n, int) and not isinstance(raw_cache_n, bool) and raw_cache_n >= 0:
            cached_tokens = max(cached_tokens or 0, raw_cache_n)
    return prompt_tokens, completion_tokens, cached_tokens


def _merge_stream_tool_calls(acc: dict[int, dict[str, Any]], raw_calls: Any) -> None:
    if not isinstance(raw_calls, list):
        return
    for pos, tc in enumerate(raw_calls):
        if not isinstance(tc, dict):
            continue
        raw_idx = tc.get('index')
        idx = raw_idx if isinstance(raw_idx, int) and not isinstance(raw_idx, bool) else pos
        entry = acc.setdefault(
            idx,
            {'id': '', 'type': 'function', 'function': {'name': '', 'arguments': ''}},
        )
        if isinstance(tc.get('id'), str) and tc['id']:
            entry['id'] = tc['id']
        if isinstance(tc.get('type'), str) and tc['type']:
            entry['type'] = tc['type']
        fn = tc.get('function')
        if isinstance(fn, dict):
            if isinstance(fn.get('name'), str) and fn['name']:
                entry['function']['name'] += fn['name']
            if isinstance(fn.get('arguments'), str) and fn['arguments']:
                entry['function']['arguments'] += fn['arguments']


def _finalize_tool_calls(acc: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for pos, idx in enumerate(sorted(acc.keys())):
        item = acc[idx]
        fn = item.get('function') or {}
        name = str(fn.get('name') or '').strip()
        if not name:
            continue
        call_id = str(item.get('id') or '').strip() or f'call_{pos}'
        raw_args = fn.get('arguments')
        if isinstance(raw_args, dict):
            args_str = json.dumps(raw_args, ensure_ascii=False)
        elif isinstance(raw_args, str):
            args_str = raw_args
        else:
            args_str = '{}'
        out.append({
            'id': call_id,
            'type': str(item.get('type') or 'function'),
            'function': {'name': name, 'arguments': args_str},
        })
    return out


def generate_openai_compat(
    client: httpx.Client,
    job: dict[str, Any],
    report: Callable,
    *,
    runtime_name: str,
    context_length: int | None = None,
) -> None:
    """Execute a chat completion against an OpenAI-compatible runtime (vLLM / llama-server)."""
    model_full = job['model']
    raw_model = model_full.split(':', 1)[1] if ':' in model_full else model_full
    params = job.get('parameters') if isinstance(job.get('parameters'), dict) else {}
    label = 'vLLM' if runtime_name == 'vllm' else ('llama.cpp' if runtime_name == 'llamacpp' else runtime_name.upper())

    messages = _build_messages(job, params)
    # An explicit null (or invalid) max_tokens leaves the limit to the runtime; an absent one means 256.
    requested_max_tokens = _positive_int(params.get('max_tokens', 256))
    effective_max_tokens: int | None = None
    clamped_from = None
    if requested_max_tokens is not None:
        est_prompt_tokens, _ = estimate_prompt_tokens(params)
        effective_max_tokens, clamped_from = clamp_max_tokens(
            requested_max_tokens,
            est_prompt_tokens,
            context_length,
        )
    payload: dict[str, Any] = {
        'model': raw_model,
        'messages': messages,
        'stream': True,
        'stream_options': {'include_usage': True},
    }
    if effective_max_tokens is not None:
        payload['max_tokens'] = effective_max_tokens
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
    raw_tools = params.get('tools')
    if isinstance(raw_tools, list) and raw_tools:
        payload['tools'] = raw_tools
        if params.get('tool_choice') is not None:
            payload['tool_choice'] = params['tool_choice']
        if isinstance(params.get('parallel_tool_calls'), bool):
            payload['parallel_tool_calls'] = params['parallel_tool_calls']
    apply_openai_reasoning_controls(payload, params)
    if isinstance(params.get('cache_prompt'), bool):
        payload['cache_prompt'] = params['cache_prompt']
    elif runtime_name == 'llamacpp':
        payload['cache_prompt'] = True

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
    tool_calls_acc: dict[int, dict[str, Any]] = {}
    finish_reason: str | None = None
    chunks = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    started = last = time.monotonic()
    first_token_at: float | None = None
    engine_prompt_ms: float | None = None
    done = False
    cancel = False

    def _note_engine_timings(raw: Any) -> None:
        # llama.cpp reports its own prefill time; other OpenAI-compatible engines leave this unset.
        nonlocal engine_prompt_ms
        if isinstance(raw, dict):
            value = raw.get('prompt_ms')
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0:
                engine_prompt_ms = round(float(value), 1)

    def _consume_response(req_payload: dict[str, Any]) -> bool:
        nonlocal text, thinking, finish_reason, chunks, prompt_tokens, completion_tokens, cached_tokens, last, first_token_at, done, cancel
        with client.stream(
            'POST',
            '/v1/chat/completions',
            json=req_payload,
            timeout=httpx.Timeout(timeout_s, connect=5),
        ) as response:
            if response.status_code in (400, 422) and 'stream_options' in req_payload:
                return False
            if response.is_error:
                response.read()  # buffer the error body so the agent can report its detail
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
                    if isinstance(choice.get('finish_reason'), str):
                        finish_reason = choice['finish_reason']
                    msg = choice.get('message') or choice.get('delta') or {}
                    if isinstance(msg, dict):
                        text += msg.get('content') or ''
                        thinking += msg.get('reasoning_content') or msg.get('reasoning') or ''
                        if msg.get('tool_calls'):
                            _merge_stream_tool_calls(tool_calls_acc, msg['tool_calls'])
                prompt_tokens, completion_tokens, cached_tokens = _extract_usage(
                    part.get('usage'), prompt_tokens, completion_tokens, cached_tokens, part.get('timings')
                )
                _note_engine_timings(part.get('timings'))
                done = True
                return True

            for line in iter_stream_lines(response):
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
                    if isinstance(choice.get('finish_reason'), str):
                        finish_reason = choice['finish_reason']
                    delta = choice.get('delta') or {}
                    if isinstance(delta, dict):
                        content_piece = delta.get('content') or ''
                        reasoning_piece = delta.get('reasoning_content') or delta.get('reasoning') or ''
                        tc_piece = delta.get('tool_calls')
                        text += content_piece
                        thinking += reasoning_piece
                        if tc_piece:
                            _merge_stream_tool_calls(tool_calls_acc, tc_piece)
                        if content_piece or reasoning_piece or tc_piece:
                            if first_token_at is None:
                                first_token_at = time.monotonic()
                            chunks += 1
                prompt_tokens, completion_tokens, cached_tokens = _extract_usage(
                    part.get('usage'), prompt_tokens, completion_tokens, cached_tokens, part.get('timings')
                )
                _note_engine_timings(part.get('timings'))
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
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        # No connection, so the request never left: fail now instead of holding the slot as unknown.
        raise EndpointUnreachable(
            f'{label} 無法連線至 {client.base_url}（{type(exc).__name__}），請求未送出。'
        ) from exc
    except (httpx.RequestError, ValueError, KeyError, TypeError) as exc:
        raise ExecutionUncertain(f'{label} 串流中斷，無法確認推論已停止。') from exc

    if not done:
        raise ExecutionUncertain(f'{label} 未回報串流完成，保留工作槽。')

    elapsed_s = max(0.001, time.monotonic() - started)
    final_tool_calls = _finalize_tool_calls(tool_calls_acc)
    effective_finish_reason = finish_reason or ('tool_calls' if final_tool_calls else 'stop')
    state: dict[str, Any] = {
        'phase': 'cancelled' if cancel else 'completed',
        'text': text,
        'thinking': thinking,
    }
    if final_tool_calls:
        state['tool_calls'] = final_tool_calls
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
        'finish_reason': effective_finish_reason,
        'prompt_tokens': prompt_tokens,
        'completion_tokens': completion_tokens,
        'tokens_generated': completion_tokens,
        'total_duration_ms': round(elapsed_s * 1000),
        'ttft_ms': round((first_token_at - started) * 1000, 1) if first_token_at is not None else round(elapsed_s * 1000, 1),
        # False when no output token arrived and `ttft_ms` is only the total elapsed time.
        'ttft_measured': first_token_at is not None,
        'tokens_per_second': tokens_per_second,
        'residency_policy': f'managed_by_{runtime_name}',
    }
    if final_tool_calls:
        result['tool_calls'] = final_tool_calls
    if engine_prompt_ms is not None:
        result['engine_prompt_eval_ms'] = engine_prompt_ms
    if cached_tokens is not None:
        result['cached_tokens'] = cached_tokens
        if isinstance(prompt_tokens, int) and prompt_tokens > 0:
            result['cache_hit_ratio'] = round(min(1.0, cached_tokens / prompt_tokens), 3)
    if clamped_from is not None:
        result['max_tokens_clamped_from'] = clamped_from
        result['max_tokens_effective'] = effective_max_tokens
    if isinstance(params.get('_context_truncated'), dict) and params['_context_truncated'].get('truncated'):
        result['context_truncated'] = True
        result['context_truncation'] = params['_context_truncated']
    report(
        status='cancelled' if cancel else 'completed',
        progress=100,
        runtime_state=state,
        message=f'{label} 已確認本次生成結束。',
        result=result,
    )


def embed_openai_compat(
    client: httpx.Client,
    job: dict[str, Any],
    report: Callable,
    *,
    runtime_name: str,
) -> None:
    """Execute an OpenAI-compatible embedding request against LM Studio, vLLM, or llama.cpp."""
    model_full = job['model']
    raw_model = model_full.split(':', 1)[1] if ':' in model_full else model_full
    params = job.get('parameters') if isinstance(job.get('parameters'), dict) else {}
    label = {
        'lmstudio': 'LM Studio',
        'vllm': 'vLLM',
        'llamacpp': 'llama.cpp',
    }.get(runtime_name, runtime_name)

    raw_input = params.get('input')
    if isinstance(raw_input, str):
        inputs = [raw_input]
    elif isinstance(raw_input, list) and raw_input:
        inputs = [str(item) for item in raw_input]
    else:
        raise ValueError('Embedding input must be a non-empty string or list of strings')

    payload: dict[str, Any] = {
        'model': raw_model,
        'input': inputs if len(inputs) > 1 else inputs[0],
    }
    dimensions = params.get('dimensions')
    if isinstance(dimensions, int) and not isinstance(dimensions, bool) and dimensions > 0:
        payload['dimensions'] = dimensions

    raw_timeout = params.get('timeout_seconds', 120)
    timeout_s = max(10.0, min(600.0, float(raw_timeout))) if isinstance(raw_timeout, (int, float)) and not isinstance(raw_timeout, bool) and raw_timeout > 0 else 120.0

    ack = report(
        status='running',
        progress=10,
        runtime_state={'phase': 'embedding'},
        message=f'正在透過 {label} 計算向量嵌入。',
    )
    if ack.get('status') == 'cancelling':
        report(status='cancelled', progress=0, message=f'尚未送出 {label} 嵌入請求，已取消。')
        return

    started = time.monotonic()
    try:
        response = client.post(
            '/v1/embeddings',
            json=payload,
            timeout=httpx.Timeout(timeout_s, connect=5),
        )
        if response.is_error:
            response.read()
        response.raise_for_status()
        body = response.json()
    except httpx.HTTPStatusError:
        raise
    except (httpx.RequestError, ValueError, TypeError) as exc:
        raise ExecutionUncertain(f'{label} 嵌入請求連線中斷，無法確認執行狀態。') from exc

    if not isinstance(body, dict) or not isinstance(body.get('data'), list):
        raise ValueError(f'{label} 回傳無效的 embeddings 格式')

    embeddings: list[list[float]] = []
    for item in sorted(
        (entry for entry in body['data'] if isinstance(entry, dict)),
        key=lambda e: int(e.get('index', 0)),
    ):
        vec = item.get('embedding')
        if not isinstance(vec, list):
            raise ValueError(f'{label} 回傳無效的向量內容')
        embeddings.append([float(v) for v in vec])

    usage = body.get('usage') if isinstance(body.get('usage'), dict) else {}
    prompt_tokens = usage.get('prompt_tokens')
    if not isinstance(prompt_tokens, int) or isinstance(prompt_tokens, bool):
        prompt_tokens = sum(max(1, len(text) // 4) for text in inputs)
    elapsed_ms = round(max(0.001, time.monotonic() - started) * 1000)

    report(
        status='completed',
        progress=100,
        runtime_state={'phase': 'completed'},
        message=f'{label} 向量嵌入完成（{len(embeddings)} 筆）。',
        result={
            'simulated': False,
            'runtime': runtime_name,
            'model': raw_model,
            'task_type': 'embedding',
            'embeddings': embeddings,
            'dimensions': len(embeddings[0]) if embeddings else 0,
            'prompt_tokens': prompt_tokens,
            'total_tokens': prompt_tokens,
            'total_duration_ms': elapsed_ms,
        },
    )
