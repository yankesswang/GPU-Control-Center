"""Real Ollama execution. URLs are operator configuration, never caller input."""
import json
import math
import os
import re
import time
from collections.abc import Iterator

import httpx
from .context_guard import (
    ContextLengthExceededError,
    clamp_max_tokens,
    estimate_hardware_max_context,
    estimate_prompt_tokens,
    pick_auto_context_size,
    resolve_overflow_policy,
    truncate_params_to_context,
)


class MtpPrerequisiteError(RuntimeError):
    def __init__(self, prerequisite: str, message: str):
        super().__init__(message)
        self.prerequisite = prerequisite


class ExecutionUncertain(Exception):
    """The upstream may still be computing; do not release the central slot."""


_STREAM_LINE_END = re.compile(r'\r\n|\r|\n')


def iter_stream_lines(response: httpx.Response) -> Iterator[str]:
    """Lines of a streamed SSE / NDJSON body, split only at \\n, \\r\\n or \\r.

    httpx's iter_lines() uses str.splitlines(), which also breaks at U+2028, U+2029, U+0085 and \\x1c-\\x1e.
    JSON may carry those unescaped (llama.cpp does for U+2028 in PDF-extracted text), so a data line was cut in
    two, failed to parse, and a finished generation was reported as an interrupted stream.
    """
    buffer = ''
    for chunk in response.iter_text():
        if not chunk:
            continue
        buffer += chunk
        start = 0
        for match in _STREAM_LINE_END.finditer(buffer):
            if match.group() == '\r' and match.end() == len(buffer):
                break  # may be the first half of a \r\n split across chunks
            yield buffer[start:match.start()]
            start = match.end()
        buffer = buffer[start:]
    if buffer.endswith('\r'):
        buffer = buffer[:-1]
    if buffer:
        yield buffer


class EndpointUnreachable(RuntimeError):
    """The connection to the inference endpoint was never established, so no request was sent.

    Unlike ExecutionUncertain this is a definite failure: nothing can be running upstream, the slot is
    released at once, and it says nothing about the host's health (often a firewall or a stopped process).
    """


_UNSET = object()

_EFFORT_LEVELS = ('low', 'medium', 'high')


def resolve_thinking(parameters: dict) -> tuple[bool | None, str | None]:
    """Return (enable_thinking, effort_level) from the job's `think` / `reasoning_effort` parameters.

    `think` (bool) wins over `reasoning_effort`; 'off'/'none'/'on' are toggles, 'low'/'medium'/'high' are levels.
    """
    raw_effort = parameters.get('reasoning_effort')
    effort = raw_effort.strip().lower() if isinstance(raw_effort, str) else ''
    think = parameters.get('think')
    if isinstance(think, bool):
        enable: bool | None = think
    elif effort in ('off', 'none'):
        enable = False
    elif effort in ('on', *_EFFORT_LEVELS):
        enable = True
    else:
        enable = None
    level = effort if effort in _EFFORT_LEVELS and enable is not False else None
    return enable, level


def apply_openai_reasoning_controls(payload: dict, parameters: dict) -> None:
    """Translate think/reasoning_effort into OpenAI-compatible request fields.

    llama-server and vLLM render `chat_template_kwargs` into the Jinja chat template, which is how
    Qwen3/Qwen3.5-style models switch reasoning off (`enable_thinking`). Other templates read `thinking`.
    """
    enable, level = resolve_thinking(parameters)
    if level:
        payload['reasoning_effort'] = level
    if enable is not None:
        kwargs = dict(payload.get('chat_template_kwargs') or {})
        kwargs['enable_thinking'] = enable
        kwargs['thinking'] = enable
        payload['chat_template_kwargs'] = kwargs


def discover_ollama(client):
    response = client.get('/api/tags')
    response.raise_for_status()
    specs = []
    for model in response.json().get('models', []):
        name = model['name']
        if len(name) > 90:
            continue
        raw_size = model.get('size')
        size_bytes = int(raw_size) if isinstance(raw_size, (int, float)) and not isinstance(raw_size, bool) and raw_size > 0 else None
        specs.append(dict(id='ollama:' + name, name=name, runtime='ollama', runtime_model=name,
                          capability='ollama:' + name, description='真實 Ollama 推論；手動載入的模型會保持常駐，直到卸載。',
                          size_bytes=size_bytes))
    return specs


def ollama_model_blob_path(client, model_name, cache=None):
    """Resolve an Ollama model's GGUF blob path from `/api/show` for process matching."""
    if cache is not None and model_name in cache:
        return cache[model_name]
    blob_path = None
    try:
        response = client.post('/api/show', json={'name': model_name}, timeout=3)
        response.raise_for_status()
        modelfile = response.json().get('modelfile') or ''
        for line in modelfile.splitlines():
            stripped = line.strip()
            if stripped.startswith('FROM '):
                candidate = stripped[5:].strip()
                if candidate.startswith('/') or 'sha256-' in candidate:
                    blob_path = candidate
                    break
    except (httpx.HTTPError, ValueError, TypeError, AttributeError):
        blob_path = None
    if cache is not None and blob_path:
        cache[model_name] = blob_path
    return blob_path


def resident_ollama(client, *, gpu_processes=_UNSET, blob_cache=None, matched_pids=None):
    """Report runtime residency separately from the installed model catalog."""
    try:
        response = client.get('/api/ps')
        response.raise_for_status()
        payload = response.json()
        models = payload['models']
        if not isinstance(models, list):
            raise ValueError('Invalid resident model list')
        loaded = []
        for model in models:
            name = model.get('name') or model.get('model')
            if not isinstance(name, str) or not name:
                raise ValueError('Invalid resident model name')
            def byte_count(key):
                value = model.get(key)
                return value if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0 else None
            loaded.append(dict(name=name, size_bytes=byte_count('size'), vram_bytes=byte_count('size_vram')))
        if gpu_processes is not _UNSET:
            from .placement import attach_ollama_observations
            blob_paths = {m['name']: p for m in loaded if (p := ollama_model_blob_path(client, m['name'], blob_cache))}
            loaded = attach_ollama_observations(loaded, gpu_processes, blob_paths, matched_pids=matched_pids)
        return {'loaded_models_status': 'online', 'loaded_models': loaded}
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
        # Unreachable or invalid inventory must not look like an empty runtime.
        return {'loaded_models_status': 'unavailable', 'loaded_models': None}


def control_ollama(client, job, report):
    model = job['model'].removeprefix('ollama:')
    action = job['parameters']['model_action']
    ack = report(status='running', runtime_state={'phase': action}, message=f'正在向 Ollama 提交模型{action}。')
    if ack.get('status') == 'cancelling':
        report(status='cancelled', message='模型操作尚未送出，已取消。')
        return
    try:
        keep_alive = -1 if action == 'load' else 0
        response = client.post('/api/chat', json={'model': model, 'messages': [], 'stream': False, 'keep_alive': keep_alive}, timeout=180)
        if response.status_code == 400 and 'support chat' in response.text:
            # Embedding models (e.g. bge-m3) reject /api/chat; an empty embed request loads or unloads them.
            response = client.post('/api/embed', json={'model': model, 'input': [], 'keep_alive': keep_alive}, timeout=180)
            response.raise_for_status()
            payload = response.json()
            if payload.get('error'):
                raise RuntimeError(payload['error'])
            payload['done'] = True
        else:
            response.raise_for_status()
            payload = response.json()
        if payload.get('error'):
            raise RuntimeError(payload['error'])
        if not payload.get('done'):
            raise ExecutionUncertain('模型操作未取得完成確認；保留主機工作槽。')
        for _ in range(20):
            inventory = resident_ollama(client)
            if inventory['loaded_models_status'] != 'online':
                raise ExecutionUncertain('無法確認模型載入狀態；保留主機工作槽。')
            loaded = any(m['name'] == model for m in inventory['loaded_models'])
            if loaded == (action == 'load'):
                report(status='completed', progress=100, runtime_state={'phase': 'completed'},
                       message=f"模型已{'載入並保持常駐' if loaded else '卸載'}。",
                       result={'runtime': 'ollama', 'model': model, 'model_action': action, 'loaded': loaded})
                return
            time.sleep(.5)
        raise ExecutionUncertain('Ollama 已回應，但模型常駐狀態尚未符合操作；保留主機工作槽。')
    except (httpx.RequestError, ValueError) as exc:
        raise ExecutionUncertain('模型操作連線中斷，無法確認是否完成。') from exc


def _strip_data_url_base64(url: str) -> str:
    raw = url.strip()
    if raw.lower().startswith(('http://', 'https://')):
        raise RuntimeError('Ollama image_url 僅支援 base64 data URL，不支援遠端 URL。')
    if raw.lower().startswith('data:'):
        comma = raw.find(',')
        if comma == -1:
            raise RuntimeError('無效的 data URL 格式。')
        return raw[comma + 1:].strip()
    return raw


def _to_ollama_messages(parameters: dict) -> list[dict]:
    raw_messages = parameters.get('messages')
    if isinstance(raw_messages, list) and raw_messages:
        converted = []
        for msg in raw_messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get('role') or 'user')
            content = msg.get('content')
            images = []
            if isinstance(msg.get('images'), list):
                for img in msg['images']:
                    if isinstance(img, str) and img.strip():
                        images.append(_strip_data_url_base64(img))
            if isinstance(content, str):
                entry = {'role': role, 'content': content}
            elif isinstance(content, list):
                text_parts = []
                for part in content:
                    if isinstance(part, str):
                        text_parts.append(part)
                    elif isinstance(part, dict):
                        ptype = part.get('type')
                        if ptype == 'text' and isinstance(part.get('text'), str):
                            text_parts.append(part['text'])
                        elif ptype == 'image_url':
                            img_val = part.get('image_url')
                            url = img_val.get('url') if isinstance(img_val, dict) else (img_val if isinstance(img_val, str) else None)
                            if isinstance(url, str) and url.strip():
                                images.append(_strip_data_url_base64(url))
                entry = {'role': role, 'content': '\n'.join(text_parts)}
            else:
                entry = {'role': role, 'content': '' if content is None else str(content)}
            if images:
                entry['images'] = images
            if isinstance(msg.get('tool_calls'), list) and msg['tool_calls']:
                ollama_calls = []
                for tc in msg['tool_calls']:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get('function') if isinstance(tc.get('function'), dict) else {}
                    fn_name = str(fn.get('name') or '').strip()
                    if not fn_name:
                        continue
                    raw_args = fn.get('arguments')
                    if isinstance(raw_args, str):
                        try:
                            parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                        except ValueError:
                            parsed_args = {'raw': raw_args}
                    elif isinstance(raw_args, dict):
                        parsed_args = raw_args
                    else:
                        parsed_args = {}
                    ollama_calls.append({'function': {'name': fn_name, 'arguments': parsed_args}})
                if ollama_calls:
                    entry['tool_calls'] = ollama_calls
            if isinstance(msg.get('name'), str) and msg['name'].strip() and role == 'tool':
                entry['tool_name'] = msg['name'].strip()
            converted.append(entry)
        if converted:
            system_prompt = parameters.get('system_prompt')
            if isinstance(system_prompt, str) and system_prompt.strip() and not any(m.get('role') == 'system' for m in converted):
                converted.insert(0, {'role': 'system', 'content': system_prompt.strip()})
            return converted
    result_msgs = []
    system_prompt = parameters.get('system_prompt')
    if isinstance(system_prompt, str) and system_prompt.strip():
        result_msgs.append({'role': 'system', 'content': system_prompt.strip()})
    raw_prompt = parameters.get('prompt')
    prompt_text = raw_prompt if isinstance(raw_prompt, str) else ('' if raw_prompt is None else str(raw_prompt))
    result_msgs.append({'role': 'user', 'content': prompt_text})
    return result_msgs


def generate_ollama(client, job, report, *, host_metrics_snapshot: dict | None = None):
    model = job['model'].removeprefix('ollama:')
    parameters = dict(job.get('parameters') or {}) if isinstance(job.get('parameters'), dict) else {}
    keep_loaded = job.get('keep_model_loaded', False)
    has_messages = isinstance(parameters.get('messages'), list) and len(parameters['messages']) > 0
    raw_max_tokens = parameters.get('max_tokens')
    requested_max_tokens = (
        int(raw_max_tokens)
        if isinstance(raw_max_tokens, (int, float)) and not isinstance(raw_max_tokens, bool) and raw_max_tokens > 0
        else 256
    )
    est_prompt, min_prompt = estimate_prompt_tokens(parameters)

    raw_num_ctx = parameters.get('num_ctx')
    adaptive_ollama_ctx: dict | None = None
    if isinstance(raw_num_ctx, int) and not isinstance(raw_num_ctx, bool) and raw_num_ctx > 0:
        num_ctx = raw_num_ctx
    else:
        default_ctx = 4096 if has_messages else 2048
        raw_env_cap = os.getenv('OLLAMA_AUTO_MAX_CTX', '').strip()
        if raw_env_cap:
            try:
                auto_cap = max(default_ctx, int(raw_env_cap))
            except ValueError:
                auto_cap = 16384
        elif isinstance(host_metrics_snapshot, dict) and host_metrics_snapshot.get('gpus'):
            auto_cap = max(
                default_ctx,
                min(
                    65536,
                    estimate_hardware_max_context(
                        host_metrics_snapshot,
                        model_size_bytes=None,
                        model_max_ctx=65536,
                    ),
                ),
            )
        else:
            auto_cap = 16384
        if est_prompt > default_ctx - 256:
            num_ctx = pick_auto_context_size(
                est_prompt,
                requested_max_tokens,
                default_ctx=default_ctx,
                max_auto_ctx=auto_cap,
            )
            if num_ctx > default_ctx:
                adaptive_ollama_ctx = {
                    'adapted': True,
                    'mode': 'ollama_auto_ctx',
                    'previous_context_length': default_ctx,
                    'context_length': num_ctx,
                    'reason': f'依硬體狀態自動升檔 Ollama num_ctx {default_ctx:,}→{num_ctx:,}',
                }
        else:
            num_ctx = default_ctx

    overflow_policy = resolve_overflow_policy(parameters)
    if overflow_policy == 'truncate' and est_prompt > num_ctx - 32:
        parameters, trim_meta = truncate_params_to_context(
            parameters,
            num_ctx,
            reserve_output_tokens=min(requested_max_tokens, max(64, num_ctx // 4)),
        )
        parameters['_context_truncated'] = trim_meta
        est_prompt, min_prompt = estimate_prompt_tokens(parameters)
    elif min_prompt > num_ctx:
        raise ContextLengthExceededError(
            f'請求提示詞預估約 {est_prompt:,} tokens，超過 Ollama 模型 {model} 的上下文上限（num_ctx={num_ctx:,}）。'
            f'請縮短輸入、調高 num_ctx，或設定 context_overflow="truncate"。',
            estimated_tokens=est_prompt,
            context_length=num_ctx,
        )

    effective_max_tokens, clamped_from = clamp_max_tokens(requested_max_tokens, est_prompt, num_ctx)
    messages = _to_ollama_messages(parameters)

    options = {'num_predict': effective_max_tokens, 'num_ctx': num_ctx}
    draft_tokens = parameters.get('draft_num_predict')
    if type(draft_tokens) is int and 0 <= draft_tokens <= 32:
        options['draft_num_predict'] = draft_tokens
    for float_key in ('temperature', 'top_p', 'min_p', 'repeat_penalty', 'presence_penalty', 'frequency_penalty'):
        raw_val = parameters.get(float_key)
        if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool) and math.isfinite(raw_val):
            options[float_key] = float(raw_val)
    for int_key in ('top_k', 'seed'):
        raw_val = parameters.get(int_key)
        if isinstance(raw_val, int) and not isinstance(raw_val, bool):
            options[int_key] = raw_val
    raw_stop = parameters.get('stop')
    if isinstance(raw_stop, str) and raw_stop:
        options['stop'] = [raw_stop]
    elif isinstance(raw_stop, list):
        stops = [s for s in raw_stop if isinstance(s, str) and s]
        if stops:
            options['stop'] = stops

    payload = {
        'model': model,
        'messages': messages,
        'stream': True,
        'keep_alive': -1 if keep_loaded else 0,
        'options': options,
    }
    raw_tools = parameters.get('tools')
    if isinstance(raw_tools, list) and raw_tools:
        payload['tools'] = raw_tools
    response_format = parameters.get('response_format')
    if isinstance(response_format, dict):
        rf_type = response_format.get('type')
        if rf_type == 'json_object':
            payload['format'] = 'json'
        elif rf_type == 'json_schema':
            js = response_format.get('json_schema')
            if isinstance(js, dict) and isinstance(js.get('schema'), dict):
                payload['format'] = js['schema']
    enable_thinking, effort_level = resolve_thinking(parameters)
    if effort_level and enable_thinking is not False:
        payload['think'] = effort_level
    elif enable_thinking is not None:
        payload['think'] = enable_thinking

    raw_timeout = parameters.get('timeout_seconds', 180)
    if isinstance(raw_timeout, (int, float)) and not isinstance(raw_timeout, bool) and math.isfinite(raw_timeout) and raw_timeout > 0:
        timeout_s = max(10.0, min(600.0, float(raw_timeout)))
    else:
        timeout_s = 180.0

    state = {'phase': 'loading', 'text': '', 'thinking': '', 'tokens_generated': 0}
    response = report(status='running', runtime_state=state, message='正在連線 Ollama 並載入模型。')
    if response.get('status') == 'cancelling':
        report(status='cancelled', message='已取消，尚未向 Ollama 提交推論。', runtime_state={**state, 'phase': 'cancelled'})
        return
    text, thinking, chunks = '', '', 0
    tool_calls: list[dict] = []
    last_report = time.monotonic()
    started = time.monotonic()
    first_token_at: float | None = None
    cancel_requested = False
    final = None
    gpu_memory_bytes = None
    ps_checked = False
    try:
        # Bound every phase explicitly: the client default would otherwise cap a slow first token.
        stream_timeout = httpx.Timeout(connect=10.0, read=timeout_s, write=30.0, pool=10.0)
        with client.stream('POST', '/api/chat', json=payload, timeout=stream_timeout) as stream:
            if stream.is_error:
                stream.read()  # buffer the error body so the agent can report its detail
            stream.raise_for_status()
            for line in iter_stream_lines(stream):
                if time.monotonic() - started > timeout_s:
                    raise ExecutionUncertain(f'Ollama 推論超過 {int(timeout_s)} 秒，無法確認已停止。')
                if not line:
                    continue
                part = json.loads(line)
                if not isinstance(part, dict):
                    continue
                if part.get('error'):
                    raise RuntimeError(part['error'])
                if not ps_checked:
                    ps_checked = True
                    try:
                        resident = client.get('/api/ps')
                        resident.raise_for_status()
                        ps_payload = resident.json()
                        ps_models = ps_payload.get('models') if isinstance(ps_payload, dict) else None
                        if isinstance(ps_models, list):
                            current = next(
                                (
                                    m for m in ps_models
                                    if isinstance(m, dict) and (m.get('name') == model or m.get('model') == model)
                                ),
                                None,
                            )
                            if current:
                                raw_vram = current.get('size_vram')
                                if isinstance(raw_vram, (int, float)) and not isinstance(raw_vram, bool) and raw_vram >= 0:
                                    gpu_memory_bytes = raw_vram
                    except (httpx.HTTPError, ValueError, TypeError):
                        pass
                msg_part = part.get('message', {}) if isinstance(part.get('message'), dict) else {}
                text += msg_part.get('content') or ''
                thinking += msg_part.get('thinking') or ''
                raw_tcs = msg_part.get('tool_calls')
                if isinstance(raw_tcs, list):
                    for tc in raw_tcs:
                        if not isinstance(tc, dict):
                            continue
                        fn = tc.get('function') if isinstance(tc.get('function'), dict) else {}
                        fn_name = str(fn.get('name') or '').strip()
                        if not fn_name:
                            continue
                        raw_args = fn.get('arguments')
                        args_str = json.dumps(raw_args, ensure_ascii=False) if isinstance(raw_args, dict) else (raw_args if isinstance(raw_args, str) else '{}')
                        call_id = str(tc.get('id') or '').strip() or f'call_{len(tool_calls)}'
                        tool_calls.append({
                            'id': call_id,
                            'type': 'function',
                            'function': {'name': fn_name, 'arguments': args_str},
                        })
                if msg_part.get('content') or msg_part.get('thinking') or raw_tcs:
                    if first_token_at is None:
                        first_token_at = time.monotonic()
                    chunks += 1
                if part.get('done'):
                    final = part
                    break
                if time.monotonic() - last_report >= 0.5:
                    state = dict(phase='generating', text=text, thinking=thinking, chunks_received=chunks, gpu_memory_bytes=gpu_memory_bytes)
                    ack = report(status='running', runtime_state=state)
                    cancel_requested = cancel_requested or ack.get('status') == 'cancelling'
                    # Closing a stream alone does not prove the GPU stopped. Drain to
                    # the upstream's explicit done boundary before acknowledging cancel.
                    last_report = time.monotonic()
    except httpx.HTTPStatusError:
        raise  # The server explicitly rejected the request.
    except (httpx.RequestError, json.JSONDecodeError) as exc:
        raise ExecutionUncertain('Ollama 連線中斷，無法確認遠端推論是否停止。') from exc
    if final is None:
        raise ExecutionUncertain('Ollama 串流結束但沒有 done 確認。')
    # Confirm either release or user-requested residency before releasing the slot.
    released = False
    try:
        for _ in range(20):
            resident = client.get('/api/ps')
            resident.raise_for_status()
            ps_payload = resident.json()
            ps_models = ps_payload.get('models') if isinstance(ps_payload, dict) else []
            loaded = any(
                isinstance(m, dict) and (m.get('name') == model or m.get('model') == model)
                for m in (ps_models if isinstance(ps_models, list) else [])
            )
            if loaded == keep_loaded:
                released = True
                break
            time.sleep(0.5)
    except (httpx.HTTPError, ValueError, TypeError) as exc:
        raise ExecutionUncertain('生成已結束，但無法確認 Ollama 模型常駐狀態。') from exc
    if not released:
        raise ExecutionUncertain('生成已結束，但模型常駐狀態不符；保留工作槽等待人工確認。')
    # The central API also resolves a cancellation racing with this final report.
    raw_tokens = final.get('eval_count')
    tokens = (
        int(raw_tokens)
        if isinstance(raw_tokens, (int, float)) and not isinstance(raw_tokens, bool) and raw_tokens >= 0
        else 0
    )
    raw_prompt_tokens = final.get('prompt_eval_count')
    prompt_tokens = (
        int(raw_prompt_tokens)
        if isinstance(raw_prompt_tokens, (int, float)) and not isinstance(raw_prompt_tokens, bool) and raw_prompt_tokens >= 0
        else None
    )
    state = dict(phase='completed', text=text, thinking=thinking, tokens_generated=tokens, gpu_memory_bytes=gpu_memory_bytes)
    if tool_calls:
        state['tool_calls'] = tool_calls
    if cancel_requested:
        report(status='cancelled', message='已等待 Ollama 生成結束，確認停止後取消。', runtime_state={**state, 'phase': 'cancelled'})
    else:
        raw_eval_dur = final.get('eval_duration')
        duration = (
            float(raw_eval_dur) / 1e9
            if isinstance(raw_eval_dur, (int, float)) and not isinstance(raw_eval_dur, bool) and math.isfinite(raw_eval_dur) and raw_eval_dur > 0
            else 0.0
        )
        raw_total_dur = final.get('total_duration')
        total_duration_ms = (
            round(float(raw_total_dur) / 1e6, 2)
            if isinstance(raw_total_dur, (int, float)) and not isinstance(raw_total_dur, bool) and math.isfinite(raw_total_dur) and raw_total_dur >= 0
            else 0.0
        )
        ttft_ms = round((first_token_at - started) * 1000, 1) if first_token_at is not None else None
        result_payload = {
            'simulated': False, 'runtime': 'ollama', 'model': model, 'text': text,
            'thinking': thinking, 'tokens_generated': tokens,
            'prompt_tokens': prompt_tokens,
            'completion_tokens': tokens,
            'finish_reason': 'tool_calls' if tool_calls else 'stop',
            'tokens_per_second': round(tokens / duration, 2) if duration > 0 else None,
            'ttft_ms': ttft_ms,
            'gpu_memory_bytes': gpu_memory_bytes,
            'model_released': not keep_loaded,
            'total_duration_ms': total_duration_ms,
        }
        # Engine-reported phases (nanoseconds); absent fields stay absent rather than zero.
        for src_key, dst_key in (('load_duration', 'engine_load_ms'), ('prompt_eval_duration', 'engine_prompt_eval_ms')):
            raw_ns = final.get(src_key)
            if isinstance(raw_ns, (int, float)) and not isinstance(raw_ns, bool) and raw_ns >= 0:
                result_payload[dst_key] = round(raw_ns / 1e6, 1)
        if tool_calls:
            result_payload['tool_calls'] = tool_calls
        if clamped_from is not None:
            result_payload['max_tokens_clamped_from'] = clamped_from
            result_payload['max_tokens_effective'] = effective_max_tokens
        if isinstance(parameters.get('_context_truncated'), dict) and parameters['_context_truncated'].get('truncated'):
            result_payload['context_truncated'] = True
            result_payload['context_truncation'] = parameters['_context_truncated']
        if adaptive_ollama_ctx is not None:
            result_payload['adaptive_context'] = adaptive_ollama_ctx
        report(status='completed', progress=100, runtime_state=state,
               message='真實 Ollama 推論完成。', result=result_payload)


def embed_ollama(client, job, report):
    model = job['model'].removeprefix('ollama:')
    parameters = job.get('parameters', {})
    keep_loaded = job.get('keep_model_loaded', False)
    raw_input = parameters.get('input')
    if isinstance(raw_input, str):
        inputs = [raw_input]
    elif isinstance(raw_input, list) and raw_input:
        inputs = [str(item) for item in raw_input]
    else:
        raise ValueError('Embedding input must be a non-empty string or list of strings')

    raw_timeout = parameters.get('timeout_seconds', 120)
    timeout_s = max(10.0, min(600.0, float(raw_timeout))) if isinstance(raw_timeout, (int, float)) and not isinstance(raw_timeout, bool) and raw_timeout > 0 else 120.0

    ack = report(status='running', progress=10, runtime_state={'phase': 'embedding'}, message='正在透過 Ollama 計算向量嵌入。')
    if ack.get('status') == 'cancelling':
        report(status='cancelled', progress=0, message='尚未送出 Ollama 嵌入請求，已取消。')
        return

    started = time.monotonic()
    payload = {
        'model': model,
        'input': inputs,
        'keep_alive': -1 if keep_loaded else 0,
    }
    dimensions = parameters.get('dimensions')
    if isinstance(dimensions, int) and not isinstance(dimensions, bool) and dimensions > 0:
        payload['dimensions'] = dimensions

    try:
        resp = client.post('/api/embed', json=payload, timeout=httpx.Timeout(timeout_s, connect=5))
        if resp.status_code == 404:
            # Legacy Ollama fallback (/api/embeddings handles one prompt per call).
            embeddings: list[list[float]] = []
            for text_item in inputs:
                legacy = client.post(
                    '/api/embeddings',
                    json={'model': model, 'prompt': text_item, 'keep_alive': -1 if keep_loaded else 0},
                    timeout=httpx.Timeout(timeout_s, connect=5),
                )
                legacy.raise_for_status()
                vec = legacy.json().get('embedding')
                if not isinstance(vec, list):
                    raise ValueError('Ollama /api/embeddings returned invalid embedding')
                embeddings.append([float(v) for v in vec])
            prompt_tokens = sum(max(1, len(item) // 4) for item in inputs)
        else:
            if resp.is_error:
                resp.read()
            resp.raise_for_status()
            body = resp.json()
            raw_embs = body.get('embeddings')
            if not isinstance(raw_embs, list):
                raise ValueError('Ollama /api/embed returned invalid embeddings')
            embeddings = [[float(v) for v in row] for row in raw_embs if isinstance(row, list)]
            raw_pt = body.get('prompt_eval_count')
            prompt_tokens = raw_pt if isinstance(raw_pt, int) and not isinstance(raw_pt, bool) else sum(max(1, len(item) // 4) for item in inputs)
    except httpx.HTTPStatusError:
        raise
    except (httpx.RequestError, ValueError, TypeError) as exc:
        raise ExecutionUncertain('Ollama 嵌入連線中斷，無法確認是否完成。') from exc

    elapsed_ms = round(max(0.001, time.monotonic() - started) * 1000, 2)
    report(
        status='completed',
        progress=100,
        runtime_state={'phase': 'completed'},
        message=f'Ollama 向量嵌入完成（{len(embeddings)} 筆）。',
        result={
            'simulated': False,
            'runtime': 'ollama',
            'model': model,
            'task_type': 'embedding',
            'embeddings': embeddings,
            'dimensions': len(embeddings[0]) if embeddings else 0,
            'prompt_tokens': prompt_tokens,
            'total_tokens': prompt_tokens,
            'total_duration_ms': elapsed_ms,
        },
    )
