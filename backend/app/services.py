"""Host-configured service adapters. Runtime URLs never come from job input."""
import base64
import binascii
import copy
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote, urlparse

import httpx
from .placement import (
    COMFYUI_FOLDER_ROLES,
    COMFYUI_MODEL_EXTS,
    COMFYUI_NON_MODEL_FOLDERS,
    attach_lmstudio_observations,
    build_lmstudio_gpu_config,
    normalize_lmstudio_gpu_config,
    normalize_lmstudio_load_config,
    sort_comfyui_models,
)
from .runtimes import ExecutionUncertain, apply_openai_reasoning_controls

_UNSET = object()

_COMFYUI_LOADER_KEY_ROLES: dict[str, str] = {
    'ckpt_name': 'checkpoint',
    'unet_name': 'diffusion',
    'diffusion_model': 'diffusion',
    'clip_name': 'text_encoder',
    'clip_name1': 'text_encoder',
    'clip_name2': 'text_encoder',
    'clip_name3': 'text_encoder',
    'clip_name4': 'text_encoder',
    'vae_name': 'vae',
    'lora_name': 'lora',
    'control_net_name': 'controlnet',
    'clip_vision_name': 'clip_vision',
    'model_name': 'other',
}
_SAFE_MODEL_RELPATH_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._/+\- ()]{0,179}$')


def _infer_model_name_role(class_type: str) -> str:
    low = (class_type or '').lower()
    if 'upscale' in low:
        return 'upscale'
    if any(tok in low for tok in ('ckpt', 'checkpoint')):
        return 'checkpoint'
    if any(tok in low for tok in ('unet', 'diffusion', 'video', 'wan', 'flux', 'hunyuan', 'ltx', 'minimax')):
        return 'diffusion'
    if any(tok in low for tok in ('clip_vision', 'clipvision')):
        return 'clip_vision'
    if any(tok in low for tok in ('clip', 'textencoder', 'text_encoder', 't5', 'qwen', 'llama', 'gemma')):
        return 'text_encoder'
    if 'lora' in low:
        return 'lora'
    if 'vae' in low:
        return 'vae'
    if 'controlnet' in low or 'control_net' in low:
        return 'controlnet'
    return 'other'


def extract_comfyui_models_from_prompt(
    prompt_graph,
    known_files_by_name: dict[str, tuple[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Extract only safe model filenames from a ComfyUI prompt graph.

    Never returns prompt text, image paths, secrets, or arbitrary node fields.
    """
    if not isinstance(prompt_graph, dict):
        return []
    known = known_files_by_name or {}
    found: list[dict[str, str]] = []
    for node in prompt_graph.values():
        if not isinstance(node, dict):
            continue
        class_type = node.get('class_type') if isinstance(node.get('class_type'), str) else ''
        inputs = node.get('inputs')
        if not isinstance(inputs, dict):
            continue
        for key, raw_val in inputs.items():
            if not isinstance(key, str) or not isinstance(raw_val, str):
                continue
            val = raw_val.strip().replace('\\', '/')
            if not val or len(val) > 180 or '\n' in val or '\r' in val or '://' in val:
                continue
            parts = [p for p in val.split('/') if p]
            if not parts or any(p == '..' for p in parts):
                continue
            rel = '/'.join(parts)
            base = os.path.basename(rel)
            matched = known.get(rel) or known.get(base)
            if matched:
                folder, role = matched
                found.append({'name': rel if rel in known else base, 'role': role, 'folder': folder})
                continue
            key_low = key.lower()
            if key_low not in _COMFYUI_LOADER_KEY_ROLES:
                continue
            if not rel.lower().endswith(COMFYUI_MODEL_EXTS):
                continue
            if not _SAFE_MODEL_RELPATH_RE.fullmatch(rel):
                continue
            role = _COMFYUI_LOADER_KEY_ROLES[key_low]
            if role == 'other':
                role = _infer_model_name_role(class_type)
            found.append({'name': rel, 'role': role})
    return sort_comfyui_models(found)


def lmstudio_api_host(base_url: str) -> str:
    parsed = urlparse(base_url if '://' in base_url else f'http://{base_url}')
    return parsed.netloc or base_url.rstrip('/')


def _default_sdk_client(base_url: str):
    import lmstudio as lms
    return lms.Client(lmstudio_api_host(base_url))


def _lmstudio_sdk_details(lmstudio_url: str, available_gpu_indices: list[int], sdk_client_factory=None):
    factory = sdk_client_factory or _default_sdk_client
    details = {}
    try:
        with factory(lmstudio_url) as sdk_client:
            for handle in sdk_client.list_loaded_models():
                info_obj = handle.get_info()
                info = info_obj.to_dict() if hasattr(info_obj, 'to_dict') else dict(info_obj)
                cfg_obj = handle.get_load_config()
                cfg = cfg_obj.to_dict() if hasattr(cfg_obj, 'to_dict') else dict(cfg_obj)
                ident = getattr(handle, 'identifier', None) or info.get('identifier')
                if not ident:
                    continue
                details[ident] = {
                    'model_path': info.get('path'),
                    'configured_placement': normalize_lmstudio_gpu_config(cfg, available_gpu_indices),
                    'load_config': normalize_lmstudio_load_config(cfg),
                }
        return details, True
    except Exception:
        return {}, False


def _build_lmstudio_sdk_load_config(
    model_type: str,
    target_gpus: list[int] | None,
    available_gpu_indices: list[int],
    raw_load_config: dict | None = None,
) -> dict:
    cfg = raw_load_config if isinstance(raw_load_config, dict) else {}
    gpu_ratio = cfg.get('gpu_offload_ratio')
    gpu_cfg = build_lmstudio_gpu_config(
        target_gpus,
        available_gpu_indices,
        ratio=gpu_ratio if isinstance(gpu_ratio, (int, float)) and not isinstance(gpu_ratio, bool) else None,
    )
    load_cfg: dict = {'gpu': gpu_cfg}
    ctx_len = cfg.get('context_length')
    if isinstance(ctx_len, int) and not isinstance(ctx_len, bool) and ctx_len > 0:
        load_cfg['contextLength'] = ctx_len
    elif model_type != 'embedding':
        load_cfg['contextLength'] = 2048
    batch = cfg.get('eval_batch_size')
    if isinstance(batch, int) and not isinstance(batch, bool) and batch > 0:
        load_cfg['evalBatchSize'] = batch
    if isinstance(cfg.get('flash_attention'), bool):
        load_cfg['flashAttention'] = cfg['flash_attention']
    if isinstance(cfg.get('offload_kv_cache_to_gpu'), bool):
        load_cfg['offloadKVCacheToGpu'] = cfg['offload_kv_cache_to_gpu']
    kv_quant = cfg.get('kv_cache_quantization')
    if isinstance(kv_quant, str) and kv_quant in ('f16', 'q8_0', 'q4_0'):
        load_cfg['llamaKCacheQuantizationType'] = kv_quant
        load_cfg['llamaVCacheQuantizationType'] = kv_quant
    if isinstance(cfg.get('keep_model_in_memory'), bool):
        load_cfg['keepModelInMemory'] = cfg['keep_model_in_memory']
    if isinstance(cfg.get('try_mmap'), bool):
        load_cfg['tryMmap'] = cfg['try_mmap']
    seed = cfg.get('seed')
    if isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0:
        load_cfg['seed'] = seed
    return load_cfg


def _build_lmstudio_rest_load_payload(model: str, raw_load_config: dict | None = None) -> dict:
    cfg = raw_load_config if isinstance(raw_load_config, dict) else {}
    ctx_len = cfg.get('context_length')
    payload: dict = {
        'model': model,
        'context_length': int(ctx_len) if isinstance(ctx_len, int) and not isinstance(ctx_len, bool) and ctx_len > 0 else 2048,
    }
    batch = cfg.get('eval_batch_size')
    if isinstance(batch, int) and not isinstance(batch, bool) and batch > 0:
        payload['eval_batch_size'] = batch
    if isinstance(cfg.get('flash_attention'), bool):
        payload['flash_attention'] = cfg['flash_attention']
    if isinstance(cfg.get('offload_kv_cache_to_gpu'), bool):
        payload['offload_kv_cache_to_gpu'] = cfg['offload_kv_cache_to_gpu']
    return payload


def lmstudio_inventory(
    client,
    *,
    lmstudio_url: str | None = None,
    available_gpu_indices: list[int] | None = None,
    gpu_processes=_UNSET,
    sdk_client_factory=None,
    matched_pids=None,
):
    response = client.get('/api/v1/models')
    response.raise_for_status()
    models = response.json()['models']
    if not isinstance(models, list):
        raise ValueError('Invalid model inventory')
    sdk_details, sdk_ok = {}, False
    if lmstudio_url or sdk_client_factory:
        sdk_details, sdk_ok = _lmstudio_sdk_details(
            lmstudio_url or '',
            available_gpu_indices or [],
            sdk_client_factory=sdk_client_factory,
        )
    catalog, loaded, model_paths = [], [], {}
    for model in models:
        key = model['key']
        if not isinstance(key, str) or not key or len(key) > 90:
            continue
        model_type = model['type']
        raw_size = model.get('size_bytes')
        size_bytes = int(raw_size) if isinstance(raw_size, (int, float)) and not isinstance(raw_size, bool) and raw_size > 0 else None
        raw_max_ctx = model.get('max_context_length')
        max_ctx = int(raw_max_ctx) if isinstance(raw_max_ctx, int) and not isinstance(raw_max_ctx, bool) and raw_max_ctx > 0 else None
        spec = dict(id='lmstudio:' + key, name=key, runtime='lmstudio', runtime_model=key,
                    model_type=model_type, capability='lmstudio:' + key,
                    description=f"LM Studio · {model.get('display_name') or key} · {model_type}",
                    size_bytes=size_bytes)
        if max_ctx is not None:
            spec['max_context_length'] = max_ctx
        catalog.append(spec)
        for instance in model['loaded_instances']:
            inst_id = instance['id']
            entry = dict(name=key, instance_id=inst_id, size_bytes=None, vram_bytes=None)
            if lmstudio_url or sdk_client_factory:
                detail = sdk_details.get(inst_id)
                entry['configured_placement'] = detail['configured_placement'] if detail else None
                if detail and detail.get('load_config'):
                    entry['load_config'] = detail['load_config']
                if detail and detail.get('model_path'):
                    model_paths[inst_id] = detail['model_path']
            loaded.append(entry)
    if gpu_processes is not _UNSET:
        loaded = attach_lmstudio_observations(loaded, gpu_processes, model_paths, matched_pids=matched_pids)
    state = dict(status='online', models=len(catalog), loaded_models_status='online', loaded_models=loaded)
    if lmstudio_url or sdk_client_factory:
        state['gpu_placement_supported'] = sdk_ok
    return catalog, state


def control_lmstudio(
    client,
    job,
    report,
    *,
    lmstudio_url: str | None = None,
    available_gpu_indices: list[int] | None = None,
    sdk_client_factory=None,
):
    model = job['model'].split(':', 1)[1]
    params = job.get('parameters', {})
    action = params['model_action']
    target_gpus = params.get('gpu_indices')
    replace = bool(params.get('replace', False))
    raw_load_config = params.get('load_config') if isinstance(params.get('load_config'), dict) else None
    ack = report(status='running', runtime_state={'phase': action}, message=f'LM Studio 正在{action}模型。')
    if ack.get('status') == 'cancelling':
        report(status='cancelled', message='模型操作尚未送出，已取消。')
        return
    try:
        catalog, before = lmstudio_inventory(client)
        spec = next((m for m in catalog if m['runtime_model'] == model), None)
        model_type = spec['model_type'] if spec else 'llm'
        existing = [m for m in before['loaded_models'] if m['name'] == model or m.get('instance_id') == model]
        if action == 'load' and existing and (replace or target_gpus is not None or bool(raw_load_config)):
            report(status='running', runtime_state={'phase': 'unloading'}, message='正在卸載既有實例以套用新的載入配置。')
            for instance in existing:
                response = client.post('/api/v1/models/unload', json={'instance_id': instance['instance_id']}, timeout=180)
                response.raise_for_status()
            for _ in range(30):
                _, check = lmstudio_inventory(client)
                if not any(m['name'] == model for m in check['loaded_models']):
                    existing = []
                    break
                time.sleep(.5)
            else:
                raise ExecutionUncertain('LM Studio 既有實例尚未卸載完成，保留工作槽。')
        if action == 'load' and not existing:
            use_sdk = sdk_client_factory is not None or lmstudio_url is not None
            if target_gpus is not None and not use_sdk:
                raise RuntimeError('LM Studio SDK 未啟用，無法指定 GPU 載入。')
            if use_sdk:
                load_cfg = _build_lmstudio_sdk_load_config(
                    model_type,
                    target_gpus,
                    available_gpu_indices or [],
                    raw_load_config,
                )
                factory = sdk_client_factory or _default_sdk_client
                try:
                    with factory(lmstudio_url or '') as sdk_client:
                        namespace = sdk_client.embedding if model_type == 'embedding' else sdk_client.llm
                        namespace.load_new_instance(model, instance_identifier=model, ttl=None, config=load_cfg)
                except Exception as exc:
                    exc_name = type(exc).__name__
                    if 'ServerError' in exc_name or isinstance(exc, ValueError):
                        raise RuntimeError(f'LM Studio 載入模型失敗：{exc}') from exc
                    if target_gpus is None and not replace:
                        # Fallback to REST API when no explicit GPU placement was requested.
                        response = client.post(
                            '/api/v1/models/load',
                            json=_build_lmstudio_rest_load_payload(model, raw_load_config),
                            timeout=180,
                        )
                        response.raise_for_status()
                        if response.json().get('status') != 'loaded':
                            raise ExecutionUncertain('LM Studio 未確認模型已載入。')
                    else:
                        raise ExecutionUncertain(f'透過 LM Studio SDK 指定 GPU 載入時連線異常，保留工作槽：{exc}') from exc
            else:
                response = client.post(
                    '/api/v1/models/load',
                    json=_build_lmstudio_rest_load_payload(model, raw_load_config),
                    timeout=180,
                )
                response.raise_for_status()
                if response.json().get('status') != 'loaded':
                    raise ExecutionUncertain('LM Studio 未確認模型已載入。')
        elif action == 'unload':
            # Unload by the server's instance ID, never by a guessed model key.
            for instance in existing:
                response = client.post('/api/v1/models/unload', json={'instance_id': instance['instance_id']}, timeout=180)
                response.raise_for_status()
        for attempt in range(20):
            _, inventory = lmstudio_inventory(
                client,
                lmstudio_url=lmstudio_url,
                available_gpu_indices=available_gpu_indices,
                sdk_client_factory=sdk_client_factory,
            )
            matched = [m for m in inventory['loaded_models'] if m['name'] == model or m.get('instance_id') == model]
            loaded = bool(matched)
            if loaded == (action == 'load'):
                result = {'runtime': 'lmstudio', 'model': model, 'model_action': action, 'loaded': loaded}
                if action == 'load':
                    if target_gpus is not None:
                        result['requested_gpu_indices'] = target_gpus
                    if matched and 'configured_placement' in matched[0]:
                        result['configured_placement'] = matched[0]['configured_placement']
                    if matched and matched[0].get('load_config'):
                        result['load_config'] = matched[0]['load_config']
                    elif raw_load_config:
                        result['load_config'] = raw_load_config
                report(status='completed', progress=100, runtime_state={'phase': 'completed'},
                       message=f"LM Studio 模型已{'載入' if loaded else '卸載'}。",
                       result=result)
                return
            if action == 'unload' and matched and attempt in (3, 9):
                for instance in matched:
                    response = client.post('/api/v1/models/unload', json={'instance_id': instance['instance_id']}, timeout=180)
                    response.raise_for_status()
            time.sleep(.5)
        raise ExecutionUncertain('LM Studio 常駐狀態尚未符合操作，保留工作槽。')
    except (httpx.RequestError, ValueError, KeyError, TypeError) as exc:
        raise ExecutionUncertain('無法確認 LM Studio 模型操作結果，保留工作槽。') from exc


def generate_lmstudio(client, job, report):
    model = job['model'].split(':', 1)[1]
    params = job.get('parameters', {})
    raw_messages = params.get('messages')
    system_prompt = params.get('system_prompt')
    if isinstance(raw_messages, list) and len(raw_messages) > 0:
        messages = list(raw_messages)
        if isinstance(system_prompt, str) and system_prompt.strip() and not any(
            isinstance(m, dict) and m.get('role') == 'system' for m in messages
        ):
            messages = [{'role': 'system', 'content': system_prompt.strip()}, *messages]
    else:
        messages = []
        if isinstance(system_prompt, str) and system_prompt.strip():
            messages.append({'role': 'system', 'content': system_prompt.strip()})
        messages.append({'role': 'user', 'content': params['prompt']})
    payload = {
        'model': model,
        'messages': messages,
        'stream': True,
        'stream_options': {'include_usage': True},
        'max_tokens': params.get('max_tokens', 256),
    }
    for float_key in ('temperature', 'top_p', 'min_p', 'repeat_penalty', 'presence_penalty', 'frequency_penalty'):
        raw_val = params.get(float_key)
        if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
            payload[float_key] = float(raw_val)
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

    raw_timeout = params.get('timeout_seconds', 180)
    if isinstance(raw_timeout, (int, float)) and not isinstance(raw_timeout, bool) and raw_timeout > 0:
        timeout_s = max(10.0, min(600.0, float(raw_timeout)))
    else:
        timeout_s = 180.0

    ack = report(status='running', runtime_state={'phase': 'loading', 'text': ''}, message='正在連接 LM Studio。')
    if ack.get('status') == 'cancelling':
        report(status='cancelled', message='尚未送出 LM Studio 推論，已取消。')
        return
    from .openai_runtimes import _finalize_tool_calls, _merge_stream_tool_calls
    text, thinking, chunks, tokens = '', '', 0, None
    prompt_tokens = None
    tool_calls_acc: dict[int, dict] = {}
    finish_reason = None
    started = last = time.monotonic()
    first_token_at: float | None = None
    done, cancel = False, False
    try:
        with client.stream('POST', '/v1/chat/completions', json=payload, timeout=httpx.Timeout(timeout_s, connect=5)) as response:
            if response.is_error:
                response.read()  # buffer the error body so the agent can report its detail
            response.raise_for_status()
            for line in response.iter_lines():
                if time.monotonic() - started > timeout_s:
                    raise ExecutionUncertain('LM Studio 超過執行時間，保留工作槽。')
                if not line.startswith('data:'):
                    continue
                raw = line[5:].strip()
                if raw == '[DONE]':
                    done = True
                    break
                part = json.loads(raw)
                if part.get('error'):
                    raise RuntimeError(str(part['error']))
                for choice in part.get('choices', []):
                    if isinstance(choice.get('finish_reason'), str):
                        finish_reason = choice['finish_reason']
                    delta = choice.get('delta', {})
                    text += delta.get('content') or ''
                    thinking += delta.get('reasoning_content') or ''
                    tc_piece = delta.get('tool_calls')
                    if tc_piece:
                        _merge_stream_tool_calls(tool_calls_acc, tc_piece)
                    if delta.get('content') or delta.get('reasoning_content') or tc_piece:
                        if first_token_at is None:
                            first_token_at = time.monotonic()
                        chunks += 1
                if part.get('usage'):
                    tokens = part['usage'].get('completion_tokens')
                    if isinstance(part['usage'].get('prompt_tokens'), int):
                        prompt_tokens = part['usage'].get('prompt_tokens')
                if time.monotonic() - last > .5:
                    ack = report(status='running', runtime_state={'phase': 'generating', 'text': text, 'thinking': thinking, 'chunks_received': chunks})
                    cancel = cancel or ack.get('status') == 'cancelling'
                    last = time.monotonic()
    except (httpx.RequestError, ValueError, KeyError, TypeError) as exc:
        raise ExecutionUncertain('LM Studio 串流中斷，無法確認推論已停止。') from exc
    if not done:
        raise ExecutionUncertain('LM Studio 未回報串流完成，保留工作槽。')
    elapsed_s = max(0.001, time.monotonic() - started)
    final_tool_calls = _finalize_tool_calls(tool_calls_acc)
    effective_finish_reason = finish_reason or ('tool_calls' if final_tool_calls else 'stop')
    state = {'phase': 'cancelled' if cancel else 'completed', 'text': text, 'thinking': thinking}
    if final_tool_calls:
        state['tool_calls'] = final_tool_calls
    if tokens is not None:
        state['tokens_generated'] = tokens
    result = {
        'simulated': False,
        'runtime': 'lmstudio',
        'model': model,
        'text': text,
        'thinking': thinking,
        'finish_reason': effective_finish_reason,
        'prompt_tokens': prompt_tokens,
        'completion_tokens': tokens,
        'tokens_generated': tokens,
        'total_duration_ms': round(elapsed_s * 1000),
        'ttft_ms': round((first_token_at - started) * 1000, 1) if first_token_at is not None else None,
        'residency_policy': 'managed_by_lmstudio',
    }
    if final_tool_calls:
        result['tool_calls'] = final_tool_calls
    if isinstance(tokens, int) and tokens > 0:
        result['tokens_per_second'] = round(tokens / elapsed_s, 2)
    report(status='cancelled' if cancel else 'completed', progress=100, runtime_state=state,
           message='LM Studio 已確認本次生成結束。',
           result=result)


def comfyui_snapshot(client):
    def get(path):
        response = client.get(path)
        response.raise_for_status()
        return response.json()
    try:
        stats = get('/system_stats')
        devices = [{k: d.get(k) for k in ('name', 'type', 'index', 'vram_total', 'vram_free', 'torch_vram_total', 'torch_vram_free')} for d in stats['devices']]
        result = {'status': 'online', 'version': stats['system'].get('comfyui_version'), 'devices': devices}
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return {'status': 'offline', 'queue_status': 'unavailable', 'models_status': 'unavailable'}
    running_prompts = []
    try:
        queue = get('/queue')
        # Never forward workflow bodies, prompts, paths or client metadata.
        running_items = queue['queue_running']
        for q in running_items:
            if isinstance(q, list) and len(q) >= 3 and isinstance(q[2], dict):
                running_prompts.append(q[2])
        result.update(queue_status='online', running=[{'id': str(q[1])} for q in running_items],
                      pending=[{'id': str(q[1])} for q in queue['queue_pending']])
    except (httpx.HTTPError, ValueError, KeyError, TypeError, IndexError):
        result['queue_status'] = 'unavailable'
    known_files: dict[str, tuple[str, str]] = {}
    try:
        folders = get('/models')
        if not isinstance(folders, list) or not all(isinstance(f, str) for f in folders):
            raise ValueError('Invalid model folders')
        def folder_inventory(folder):
            try:
                files = get('/models/' + quote(folder, safe=''))
                if not isinstance(files, list) or not all(isinstance(f, str) for f in files):
                    raise ValueError('Invalid model files')
                return {'folder': folder, 'status': 'online', 'count': len(files), 'files': files[:200], 'truncated': len(files)>200}
            except (httpx.HTTPError, ValueError, TypeError):
                return {'folder': folder, 'status': 'unavailable', 'files': []}
        with ThreadPoolExecutor(max_workers=4) as pool:
            groups = list(pool.map(folder_inventory, folders[:32]))
        for group in groups:
            folder = group.get('folder')
            if not isinstance(folder, str) or folder.lower() in COMFYUI_NON_MODEL_FOLDERS or group.get('status') != 'online':
                continue
            role = COMFYUI_FOLDER_ROLES.get(folder.lower(), 'other')
            for filename in group.get('files') or []:
                if isinstance(filename, str) and filename:
                    norm = filename.replace('\\', '/')
                    known_files.setdefault(norm, (folder, role))
                    known_files.setdefault(os.path.basename(norm), (folder, role))
        result.update(models_status='partial' if any(g['status']!='online' for g in groups) or len(folders)>32 else 'online',
                      model_groups=groups, model_folders_total=len(folders))
    except (httpx.HTTPError, ValueError, TypeError):
        result['models_status'] = 'unavailable'

    active_models: list[dict[str, str]] = []
    active_source = 'none'
    if running_prompts:
        extracted = []
        for prompt_graph in running_prompts:
            extracted.extend(extract_comfyui_models_from_prompt(prompt_graph, known_files))
        active_models = sort_comfyui_models(extracted)
        if active_models:
            active_source = 'queue'
    elif (
        result.get('queue_status') == 'online'
        and not result.get('running')
        and any((d.get('torch_vram_total') or 0) > 0 for d in devices)
    ):
        try:
            history = get('/history?max_items=1')
            if isinstance(history, dict) and history:
                latest_entry = max(
                    (e for e in history.values() if isinstance(e, dict)),
                    key=lambda e: e['prompt'][0] if isinstance(e.get('prompt'), list) and e['prompt'] and isinstance(e['prompt'][0], (int, float)) else -1,
                    default=None,
                )
                prompt_tuple = latest_entry.get('prompt') if isinstance(latest_entry, dict) else None
                if isinstance(prompt_tuple, list) and len(prompt_tuple) >= 3 and isinstance(prompt_tuple[2], dict):
                    active_models = extract_comfyui_models_from_prompt(prompt_tuple[2], known_files)
                    if active_models:
                        active_source = 'history'
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            pass
    result['active_models'] = active_models
    result['active_models_source'] = active_source
    return result


def comfyui_select_device_options(client) -> list[str] | None:
    """Inspect ComfyUI's SelectModelDevice node and return its advertised device options.

    Returns:
        None: SelectModelDevice node is unavailable or unreachable.
        list[str]: Advertised device options (e.g. ['default', 'cpu'] on single-GPU
            hosts, or ['default', 'cpu', 'gpu:0', 'gpu:1'] on multi-GPU hosts).
            An empty list indicates SelectModelDevice is present but its schema did
            not enumerate device options.
    """
    try:
        response = client.get('/object_info/SelectModelDevice', timeout=2)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict) or 'SelectModelDevice' not in payload:
            return None
        node_info = payload.get('SelectModelDevice')
        if not isinstance(node_info, dict):
            return []
        inp = node_info.get('input')
        if not isinstance(inp, dict):
            return []
        dev_spec = None
        for section in ('required', 'optional'):
            sec = inp.get(section)
            if isinstance(sec, dict) and 'device' in sec:
                dev_spec = sec['device']
                break
        if isinstance(dev_spec, list) and dev_spec:
            if isinstance(dev_spec[0], list):
                return [x for x in dev_spec[0] if isinstance(x, str)]
            if dev_spec[0] == 'COMBO' and len(dev_spec) > 1 and isinstance(dev_spec[1], dict):
                opts = dev_spec[1].get('options')
                if isinstance(opts, list):
                    return [x for x in opts if isinstance(x, str)]
        return []
    except (httpx.HTTPError, ValueError, TypeError):
        return None


def comfyui_supports_gpu_select(client) -> bool:
    """Check whether ComfyUI exposes the built-in SelectModelDevice node."""
    return comfyui_select_device_options(client) is not None


def comfyui_supports_gpu_preload(client) -> bool:
    """Check whether ComfyUI exposes the GCCLoadToGPU node for real VRAM preloading."""
    try:
        response = client.get('/object_info/GCCLoadToGPU', timeout=2)
        if response.status_code != 200:
            return False
        payload = response.json()
        return isinstance(payload, dict) and 'GCCLoadToGPU' in payload
    except (httpx.HTTPError, ValueError, TypeError):
        return False


def _infer_comfyui_clip_type(model_name: str, explicit_clip_type: str | None = None) -> str:
    if isinstance(explicit_clip_type, str) and explicit_clip_type.strip():
        return explicit_clip_type.strip()
    low = model_name.lower()
    if 'minimax' in low:
        return 'minimax'
    if 'qwen' in low:
        return 'qwen_image'
    return 'stable_diffusion'


def comfyui_loaded_models_telemetry(client) -> list[dict] | None:
    """Query optional GPU Control Center ComfyUI telemetry endpoint (/gcc/loaded_models).

    Returns normalized per-model VRAM/RAM entries when the plugin is active,
    or None when the endpoint is not installed/reachable.
    """
    try:
        response = client.get('/gcc/loaded_models', timeout=2)
        if response.status_code != 200:
            return None
        payload = response.json()
        if not isinstance(payload, dict) or not isinstance(payload.get('models'), list):
            return None
    except (httpx.HTTPError, ValueError, TypeError):
        return None

    def _non_neg_int(val) -> int:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return 0
        return max(0, int(val))

    normalized = []
    for raw in payload['models'][:32]:
        if not isinstance(raw, dict):
            continue
        name = raw.get('name')
        if not isinstance(name, str) or not name.strip():
            continue
        role = raw.get('role') if isinstance(raw.get('role'), str) else 'other'
        folder = raw.get('folder') if isinstance(raw.get('folder'), str) and raw.get('folder') else None
        raw_gpu = raw.get('gpu_index')
        gpu_index = raw_gpu if isinstance(raw_gpu, int) and not isinstance(raw_gpu, bool) and raw_gpu >= 0 else None
        device = raw.get('device') if isinstance(raw.get('device'), str) and raw.get('device') else None
        files = [f.strip()[:180] for f in (raw.get('files') or []) if isinstance(f, str) and f.strip()][:6]
        entry = {
            'name': name.strip()[:180],
            'role': role,
            'gpu_index': gpu_index,
            'device': device,
            'vram_bytes': _non_neg_int(raw.get('vram_bytes')),
            'total_bytes': _non_neg_int(raw.get('total_bytes')),
            'offloaded_bytes': _non_neg_int(raw.get('offloaded_bytes')),
            'ram_bytes': _non_neg_int(raw.get('ram_bytes')),
            'is_dynamic': bool(raw.get('is_dynamic', False)),
            'currently_used': bool(raw.get('currently_used', False)),
            'memory_source': 'comfyui_internal',
        }
        if folder:
            entry['folder'] = folder
        if files:
            entry['files'] = files
        if isinstance(raw.get('name_source'), str):
            entry['name_source'] = raw['name_source']
        normalized.append(entry)
    return sort_comfyui_models(normalized)


def comfyui_catalog_from_snapshot(snapshot: dict) -> list[dict]:
    """Build loadable ComfyUI model catalog entries from a comfyui_snapshot."""
    if snapshot.get('status') != 'online':
        return []
    folder_types = {
        'diffusion_models': 'diffusion',
        'unet_gguf': 'diffusion_gguf',
        'checkpoints': 'checkpoint',
        'text_encoders': 'text_encoder',
        'clip': 'text_encoder',
    }
    catalog = []
    seen = set()
    for group in snapshot.get('model_groups') or []:
        folder = group.get('folder')
        model_type = folder_types.get(folder)
        if not model_type or group.get('status') != 'online':
            continue
        for filename in group.get('files') or []:
            if not isinstance(filename, str) or not filename or len(filename) > 90 or filename in seen:
                continue
            seen.add(filename)
            catalog.append(dict(
                id='comfyui:' + filename,
                name=filename,
                runtime='comfyui',
                runtime_model=filename,
                model_type=model_type,
                capability='comfyui:' + filename,
                description=f'ComfyUI · {folder} · {filename}',
            ))
    return catalog


def control_comfyui(client, job, report):
    """Load (preload into ComfyUI cache) or unload (POST /free) ComfyUI models."""
    model = job['model'].split(':', 1)[1]
    params = job.get('parameters', {})
    action = params['model_action']
    target_gpus = params.get('gpu_indices')
    replace = bool(params.get('replace', False))
    ack = report(status='running', runtime_state={'phase': action}, message=f'ComfyUI 正在執行模型{action}。')
    if ack.get('status') == 'cancelling':
        report(status='cancelled', message='ComfyUI 模型操作尚未送出，已取消。')
        return
    try:
        if action == 'unload':
            response = client.post('/free', json={'unload_models': True, 'free_memory': True}, timeout=30)
            response.raise_for_status()
            for attempt in range(10):
                telemetry = comfyui_loaded_models_telemetry(client)
                if telemetry is not None:
                    if not telemetry:
                        break
                else:
                    try:
                        stats = client.get('/system_stats', timeout=5)
                        stats.raise_for_status()
                        devs = stats.json().get('devices') or []
                        if not any((d.get('torch_vram_total') or 0) > 0 for d in devs if isinstance(d, dict)):
                            break
                    except (httpx.HTTPError, ValueError, TypeError):
                        break
                if attempt == 3:
                    retry_resp = client.post('/free', json={'unload_models': True, 'free_memory': True}, timeout=30)
                    retry_resp.raise_for_status()
                time.sleep(0.4)
            report(
                status='completed', progress=100, runtime_state={'phase': 'completed'},
                message='ComfyUI 已卸載快取模型並釋放顯存。',
                result={'runtime': 'comfyui', 'model': model, 'model_action': 'unload', 'loaded': False, 'cleared_all_cache': True},
            )
            return

        # Discover which loadable folder owns this file.
        loader_node = None
        is_clip_loader = False
        clip_type = None
        clip_device = None
        applied_weight_dtype = None
        raw_weight_dtype = params.get('weight_dtype')
        weight_dtype = (
            raw_weight_dtype
            if isinstance(raw_weight_dtype, str) and raw_weight_dtype in ('default', 'fp8_e4m3fn', 'fp8_e4m3fn_fast', 'fp8_e5m2')
            else 'default'
        )
        raw_clip_device = params.get('clip_device')
        effective_clip_device = (
            raw_clip_device
            if isinstance(raw_clip_device, str) and raw_clip_device in ('default', 'cpu')
            else 'default'
        )
        for folder, spec in (
            ('diffusion_models', ('UNETLoader', {'unet_name': model, 'weight_dtype': weight_dtype})),
            ('unet_gguf', ('UnetLoaderGGUF', {'unet_name': model})),
            ('checkpoints', ('CheckpointLoaderSimple', {'ckpt_name': model})),
            ('text_encoders', None),
            ('clip', None),
        ):
            try:
                res = client.get('/models/' + quote(folder, safe=''), timeout=5)
                res.raise_for_status()
                files = res.json()
                if isinstance(files, list) and model in files:
                    if folder in ('text_encoders', 'clip'):
                        clip_type = _infer_comfyui_clip_type(model, params.get('clip_type'))
                        clip_device = effective_clip_device
                        loader_node = {
                            'class_type': 'CLIPLoader',
                            'inputs': {'clip_name': model, 'type': clip_type, 'device': effective_clip_device},
                        }
                        is_clip_loader = True
                    else:
                        if folder == 'diffusion_models':
                            applied_weight_dtype = weight_dtype
                        loader_node = {'class_type': spec[0], 'inputs': spec[1]}
                    break
            except (httpx.HTTPError, ValueError, TypeError):
                continue
        if loader_node is None:
            raise RuntimeError(f'在 ComfyUI 的可載入模型目錄中找不到 {model}。')

        if replace:
            report(status='running', runtime_state={'phase': 'unloading'}, message='正在先清除 ComfyUI 既有快取模型。')
            free_res = client.post('/free', json={'unload_models': True, 'free_memory': True}, timeout=30)
            free_res.raise_for_status()

        sink_class = 'GCCLoadToGPU' if comfyui_supports_gpu_preload(client) else 'PreviewAny'
        if is_clip_loader:
            target_device = 'default'
            workflow = {
                '1': loader_node,
                '2': {'class_type': sink_class, 'inputs': {'source': ['1', 0]}},
            }
        elif target_gpus:
            requested_device = f'gpu:{target_gpus[0]}'
            device_options = comfyui_select_device_options(client)
            if device_options is None:
                raise RuntimeError('此 ComfyUI 服務不支援 SelectModelDevice 節點，無法指定目標 GPU。')
            if not device_options or requested_device in device_options:
                target_device = requested_device
                workflow = {
                    '1': loader_node,
                    '2': {'class_type': 'SelectModelDevice', 'inputs': {'model': ['1', 0], 'device': target_device}},
                    '3': {'class_type': sink_class, 'inputs': {'source': ['2', 0]}},
                }
            elif target_gpus == [0] and not any(opt.startswith('gpu:') for opt in device_options):
                target_device = 'gpu:0 (default)'
                workflow = {
                    '1': loader_node,
                    '2': {'class_type': sink_class, 'inputs': {'source': ['1', 0]}},
                }
            else:
                raise RuntimeError(
                    f'此 ComfyUI 服務的 SelectModelDevice 不支援目標裝置 {requested_device}（可用選項：{", ".join(device_options)}）。'
                )
        else:
            target_device = 'default'
            workflow = {
                '1': loader_node,
                '2': {'class_type': sink_class, 'inputs': {'source': ['1', 0]}},
            }

        submit = client.post('/prompt', json={'prompt': workflow}, timeout=30)
        submit.raise_for_status()
        submit_body = submit.json()
        if submit_body.get('node_errors'):
            raise RuntimeError(f"ComfyUI 拒絕載入流程：{json.dumps(submit_body['node_errors'], ensure_ascii=False)[:300]}")
        prompt_id = submit_body.get('prompt_id')
        if not prompt_id:
            raise ExecutionUncertain('ComfyUI 未回傳 prompt_id，無法確認模型是否載入。')

        started = time.monotonic()
        while time.monotonic() - started < 180:
            hist_res = client.get('/history/' + quote(str(prompt_id), safe=''), timeout=10)
            hist_res.raise_for_status()
            history = hist_res.json()
            entry = history.get(prompt_id) if isinstance(history, dict) else None
            if isinstance(entry, dict):
                status_info = entry.get('status') or {}
                status_str = status_info.get('status_str')
                if status_str == 'success' or status_info.get('completed') is True:
                    if status_str == 'error':
                        raise RuntimeError(f'ComfyUI 載入模型失敗：{status_info}')
                    result = {
                        'runtime': 'comfyui',
                        'model': model,
                        'model_action': 'load',
                        'loaded': True,
                        'prompt_id': prompt_id,
                        'target_device': target_device,
                        'cache_mode': 'comfyui_vram' if sink_class == 'GCCLoadToGPU' else 'comfyui_prompt_cache',
                    }
                    if target_gpus is not None:
                        result['requested_gpu_indices'] = target_gpus
                    if is_clip_loader and clip_type:
                        result['clip_type'] = clip_type
                    if is_clip_loader and clip_device:
                        result['clip_device'] = clip_device
                    if applied_weight_dtype:
                        result['weight_dtype'] = applied_weight_dtype
                    report(
                        status='completed', progress=100, runtime_state={'phase': 'completed'},
                        message=f'ComfyUI 模型已預載至快取（目標 {target_device}）。',
                        result=result,
                    )
                    return
                if status_str == 'error':
                    raise RuntimeError(f'ComfyUI 載入模型失敗：{json.dumps(status_info, ensure_ascii=False)[:300]}')
            time.sleep(0.5)
        raise ExecutionUncertain('ComfyUI 模型載入逾時，尚未取得完成確認，保留工作槽。')
    except (httpx.RequestError, ValueError, KeyError, TypeError) as exc:
        raise ExecutionUncertain('無法確認 ComfyUI 模型操作結果，保留工作槽。') from exc


_COMFYUI_MAX_UPLOAD_BYTES = 20 * 1024 * 1024
_SAFE_IMAGE_NAME_RE = re.compile(r'[^A-Za-z0-9._-]+')


def _guess_image_mime(filename: str) -> str:
    low = (filename or '').lower()
    if low.endswith('.png'):
        return 'image/png'
    if low.endswith('.jpg') or low.endswith('.jpeg'):
        return 'image/jpeg'
    if low.endswith('.webp'):
        return 'image/webp'
    if low.endswith('.gif'):
        return 'image/gif'
    return 'image/png'


def _num_param(params: dict, key: str, default: float) -> float:
    val = params.get(key)
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return float(default)


def _int_param(params: dict, key: str, default: int, *, minimum: int | None = None, maximum: int | None = None) -> int:
    val = params.get(key)
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        out = int(val)
    else:
        out = int(default)
    if minimum is not None:
        out = max(minimum, out)
    if maximum is not None:
        out = min(maximum, out)
    return out


def build_comfyui_txt2img_workflow(
    params: dict,
    checkpoint_name: str,
    *,
    uploaded_input_image: str | None = None,
    target_device: str | None = None,
    loader_kind: str = 'checkpoint',
    clip_name: str | None = None,
    clip_type: str | None = None,
    vae_name: str | None = None,
) -> dict:
    """Build a standard ComfyUI API prompt graph for txt2img / img2img generation.

    Supports both monolithic checkpoints (`CheckpointLoaderSimple`) and split
    diffusion/GGUF pipelines (`UNETLoader` / `UnetLoaderGGUF` + `CLIPLoader` + `VAELoader`).
    """
    if loader_kind in ('diffusion', 'diffusion_gguf'):
        if not clip_name:
            raise RuntimeError('使用 Diffusion / GGUF 模型生圖需要選擇對應的 Text Encoder (CLIP)。')
        if not vae_name:
            raise RuntimeError('使用 Diffusion / GGUF 模型生圖需要選擇對應的 VAE。')
        raw_weight_dtype = params.get('weight_dtype')
        weight_dtype = (
            raw_weight_dtype
            if isinstance(raw_weight_dtype, str) and raw_weight_dtype in ('default', 'fp8_e4m3fn', 'fp8_e4m3fn_fast', 'fp8_e5m2')
            else 'default'
        )
        effective_clip_type = _infer_comfyui_clip_type(clip_name, clip_type or params.get('clip_type'))
        workflow: dict[str, dict] = {
            '1': (
                {'class_type': 'UnetLoaderGGUF', 'inputs': {'unet_name': checkpoint_name}}
                if loader_kind == 'diffusion_gguf'
                else {'class_type': 'UNETLoader', 'inputs': {'unet_name': checkpoint_name, 'weight_dtype': weight_dtype}}
            ),
            '12': {
                'class_type': 'CLIPLoader',
                'inputs': {'clip_name': clip_name, 'type': effective_clip_type, 'device': 'default'},
            },
            '13': {
                'class_type': 'VAELoader',
                'inputs': {'vae_name': vae_name},
            },
        }
        model_ref: list = ['1', 0]
        clip_ref: list = ['12', 0]
        vae_ref: list = ['13', 0]
    else:
        workflow = {
            '1': {
                'class_type': 'CheckpointLoaderSimple',
                'inputs': {'ckpt_name': checkpoint_name},
            },
        }
        model_ref = ['1', 0]
        clip_ref = ['1', 1]
        vae_ref = ['1', 2]

    lora_name = params.get('lora_name')
    if isinstance(lora_name, str) and lora_name.strip():
        strength_model = _num_param(
            params,
            'strength_model' if 'strength_model' in params else 'lora_strength_model',
            0.8,
        )
        strength_clip = _num_param(
            params,
            'strength_clip' if 'strength_clip' in params else 'lora_strength_clip',
            0.8,
        )
        workflow['10'] = {
            'class_type': 'LoraLoader',
            'inputs': {
                'model': model_ref,
                'clip': clip_ref,
                'lora_name': lora_name.strip(),
                'strength_model': strength_model,
                'strength_clip': strength_clip,
            },
        }
        model_ref = ['10', 0]
        clip_ref = ['10', 1]

    if isinstance(target_device, str) and target_device.strip():
        workflow['11'] = {
            'class_type': 'SelectModelDevice',
            'inputs': {
                'model': model_ref,
                'device': target_device.strip(),
            },
        }
        model_ref = ['11', 0]

    workflow['2'] = {
        'class_type': 'CLIPTextEncode',
        'inputs': {
            'text': str(params.get('prompt') or ''),
            'clip': clip_ref,
        },
    }
    workflow['3'] = {
        'class_type': 'CLIPTextEncode',
        'inputs': {
            'text': str(params.get('negative_prompt') or ''),
            'clip': clip_ref,
        },
    }

    if uploaded_input_image:
        workflow['4'] = {
            'class_type': 'LoadImage',
            'inputs': {'image': uploaded_input_image},
        }
        workflow['5'] = {
            'class_type': 'VAEEncode',
            'inputs': {'pixels': ['4', 0], 'vae': vae_ref},
        }
        latent_ref = ['5', 0]
        default_denoise = 0.75
    else:
        workflow['4'] = {
            'class_type': 'EmptyLatentImage',
            'inputs': {
                'width': _int_param(params, 'width', 1024, minimum=64, maximum=4096),
                'height': _int_param(params, 'height', 1024, minimum=64, maximum=4096),
                'batch_size': _int_param(params, 'batch_size', 1, minimum=1, maximum=8),
            },
        }
        latent_ref = ['4', 0]
        default_denoise = 1.0

    workflow['6'] = {
        'class_type': 'KSampler',
        'inputs': {
            'model': model_ref,
            'positive': ['2', 0],
            'negative': ['3', 0],
            'latent_image': latent_ref,
            'seed': _int_param(params, 'seed', 0, minimum=0),
            'steps': _int_param(params, 'steps', 20, minimum=1, maximum=150),
            'cfg': _num_param(params, 'cfg', 7.0),
            'sampler_name': str(params.get('sampler_name') or 'euler'),
            'scheduler': str(params.get('scheduler') or 'normal'),
            'denoise': _num_param(params, 'denoise', default_denoise),
        },
    }
    workflow['7'] = {
        'class_type': 'VAEDecode',
        'inputs': {
            'samples': ['6', 0],
            'vae': vae_ref,
        },
    }
    workflow['8'] = {
        'class_type': 'SaveImage',
        'inputs': {
            'images': ['7', 0],
            'filename_prefix': 'gcc_api',
        },
    }
    return workflow


def apply_workflow_overrides(workflow: dict, overrides: dict | None) -> dict:
    """Return a deep copy of `workflow` with safe per-node `inputs` overrides applied."""
    if not isinstance(workflow, dict):
        raise RuntimeError('ComfyUI workflow 必須為物件結構。')
    patched = copy.deepcopy(workflow)
    if not overrides:
        return patched
    if not isinstance(overrides, dict):
        raise RuntimeError('ComfyUI workflow overrides 必須為物件結構。')
    for node_id, patch in overrides.items():
        if not isinstance(patch, dict):
            raise RuntimeError(f'Workflow override（節點 {node_id}）必須為鍵值物件。')
        key = str(node_id)
        if key not in patched:
            continue
        node = patched[key]
        if not isinstance(node, dict):
            raise RuntimeError(f'Workflow 節點 {key} 結構無效，無法套用 override。')
        inputs = node.get('inputs')
        if inputs is None:
            inputs = {}
            node['inputs'] = inputs
        elif not isinstance(inputs, dict):
            raise RuntimeError(f'Workflow 節點 {key} 的 inputs 結構無效。')
        inputs.update(copy.deepcopy(patch))
    return patched


def _upload_comfyui_image(client, filename: str, raw_b64_or_data_url: str) -> str:
    """Decode base64/data-URL image and upload via ComfyUI `POST /upload/image`."""
    if not isinstance(raw_b64_or_data_url, str) or not raw_b64_or_data_url.strip():
        raise RuntimeError('上傳至 ComfyUI 的影像資料為空。')
    raw_str = raw_b64_or_data_url.strip()
    mime = _guess_image_mime(filename)
    if raw_str.lower().startswith('data:'):
        comma = raw_str.find(',')
        if comma == -1:
            raise RuntimeError('影像 data URL 格式錯誤。')
        header = raw_str[5:comma]
        if ';' in header:
            header_mime = header.split(';', 1)[0].strip().lower()
            if header_mime.startswith('image/'):
                mime = header_mime
        b64_payload = raw_str[comma + 1:].strip()
    else:
        b64_payload = raw_str

    try:
        raw_bytes = base64.b64decode(b64_payload, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise RuntimeError('影像 base64 解碼失敗。') from exc
    if not raw_bytes:
        raise RuntimeError('解碼後的影像資料為空。')
    if len(raw_bytes) > _COMFYUI_MAX_UPLOAD_BYTES:
        raise RuntimeError(f'影像大小超過上限（{_COMFYUI_MAX_UPLOAD_BYTES // (1024 * 1024)} MB）。')

    base = os.path.basename((filename or 'input.png').replace('\\', '/'))
    safe_name = _SAFE_IMAGE_NAME_RE.sub('_', base).strip('._') or 'input.png'
    if '.' not in safe_name:
        ext = {
            'image/jpeg': '.jpg',
            'image/webp': '.webp',
            'image/gif': '.gif',
        }.get(mime, '.png')
        safe_name += ext

    try:
        response = client.post(
            '/upload/image',
            files={'image': (safe_name, raw_bytes, mime)},
            data={'overwrite': 'true'},
            timeout=30,
        )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise RuntimeError(f'上傳輸入影像至 ComfyUI 失敗：{exc}') from exc
    body = response.json() if response.content else {}
    uploaded_name = body.get('name') if isinstance(body, dict) and isinstance(body.get('name'), str) and body['name'] else safe_name
    subfolder = body.get('subfolder').strip('/') if isinstance(body, dict) and isinstance(body.get('subfolder'), str) else ''
    return f'{subfolder}/{uploaded_name}' if subfolder else uploaded_name


def generate_comfyui(client, job, report, *, upload_artifact=None):
    """Execute real ComfyUI txt2img/img2img or arbitrary workflow jobs through central scheduling."""
    params = job.get('parameters') or {}
    raw_task_type = params.get('task_type')
    if raw_task_type in ('image_generate', 'comfy_workflow'):
        task_type = raw_task_type
    else:
        task_type = 'comfy_workflow' if params.get('workflow') else 'image_generate'

    ack = report(
        status='running',
        runtime_state={'phase': 'preparing', 'task_type': task_type},
        message='正在準備 ComfyUI 生成流程。',
    )
    if ack.get('status') == 'cancelling':
        report(
            status='cancelled',
            message='尚未向 ComfyUI 提交流程，已取消。',
            runtime_state={'phase': 'cancelled', 'task_type': task_type},
        )
        return

    model_name = job['model'].split(':', 1)[1] if ':' in job['model'] else job['model']
    resolved_model = model_name
    seed: int | None = None

    if task_type == 'comfy_workflow':
        raw_workflow = params.get('workflow')
        if not isinstance(raw_workflow, dict) or not raw_workflow:
            raise RuntimeError('ComfyUI workflow 必須為非空物件。')
        input_images = params.get('input_images')
        if isinstance(input_images, dict) and input_images:
            for fname, b64_val in input_images.items():
                if isinstance(fname, str) and isinstance(b64_val, str):
                    _upload_comfyui_image(client, fname, b64_val)
        workflow = apply_workflow_overrides(raw_workflow, params.get('overrides'))
    else:
        loader_kind = 'checkpoint'
        raw_model_type = params.get('model_type')
        if model_name in ('workflow', 'auto', ''):
            checkpoint_name = None
            for folder, kind in (
                ('checkpoints', 'checkpoint'),
                ('diffusion_models', 'diffusion'),
                ('unet_gguf', 'diffusion_gguf'),
            ):
                try:
                    m_res = client.get('/models/' + folder, timeout=10)
                    m_res.raise_for_status()
                    items = m_res.json()
                    first_item = next((c for c in items if isinstance(c, str) and c.strip()), None) if isinstance(items, list) else None
                    if first_item:
                        checkpoint_name = first_item
                        loader_kind = kind
                        break
                except (httpx.HTTPError, ValueError):
                    if folder == 'checkpoints':
                        raise RuntimeError('無法查詢 ComfyUI checkpoints 清單。')
                    continue
            if not checkpoint_name:
                raise RuntimeError('ComfyUI 沒有可用的 checkpoints 或 diffusion 模型。')
        else:
            checkpoint_name = model_name
            if raw_model_type in ('diffusion', 'diffusion_gguf'):
                loader_kind = raw_model_type
            elif model_name.lower().endswith('.gguf'):
                loader_kind = 'diffusion_gguf'
            elif params.get('clip_name') or params.get('vae_name') or params.get('weight_dtype'):
                loader_kind = 'diffusion'
        resolved_model = checkpoint_name

        resolved_clip_name = params.get('clip_name') if isinstance(params.get('clip_name'), str) and params.get('clip_name').strip() else None
        resolved_vae_name = params.get('vae_name') if isinstance(params.get('vae_name'), str) and params.get('vae_name').strip() else None
        if loader_kind in ('diffusion', 'diffusion_gguf'):
            if not resolved_clip_name:
                for clip_folder in ('text_encoders', 'clip'):
                    try:
                        c_res = client.get('/models/' + clip_folder, timeout=5)
                        c_res.raise_for_status()
                        c_items = c_res.json()
                        found_clip = next((c for c in c_items if isinstance(c, str) and c.strip()), None) if isinstance(c_items, list) else None
                        if found_clip:
                            resolved_clip_name = found_clip
                            break
                    except (httpx.HTTPError, ValueError):
                        continue
            if not resolved_vae_name:
                try:
                    v_res = client.get('/models/vae', timeout=5)
                    v_res.raise_for_status()
                    v_items = [v for v in (v_res.json() if isinstance(v_res.json(), list) else []) if isinstance(v, str) and v.strip()]
                    if v_items:
                        img_vae = next((v for v in v_items if 'image' in v.lower()), None)
                        resolved_vae_name = img_vae or v_items[0]
                except (httpx.HTTPError, ValueError):
                    pass

        raw_seed = params.get('seed')
        if raw_seed is None or (isinstance(raw_seed, (int, float)) and not isinstance(raw_seed, bool) and int(raw_seed) < 0):
            seed = random.randint(0, 2**32 - 1)
        elif isinstance(raw_seed, (int, float)) and not isinstance(raw_seed, bool):
            seed = int(raw_seed)
        else:
            seed = random.randint(0, 2**32 - 1)

        uploaded_input_image = None
        raw_input_image = params.get('input_image')
        if isinstance(raw_input_image, str) and raw_input_image.strip():
            in_name = params.get('input_image_name')
            if not isinstance(in_name, str) or not in_name.strip():
                in_name = f"gcc_in_{job.get('id', 'img')}.png"
            uploaded_input_image = _upload_comfyui_image(client, in_name, raw_input_image)

        target_device = None
        gpu_index = params.get('gpu_index')
        if gpu_index is not None:
            if isinstance(gpu_index, bool) or not isinstance(gpu_index, int) or gpu_index < 0:
                raise RuntimeError('gpu_index 必須為非負整數。')
            requested_device = f'gpu:{gpu_index}'
            device_options = comfyui_select_device_options(client)
            if device_options is None:
                raise RuntimeError('此 ComfyUI 服務不支援 SelectModelDevice 節點，無法指定目標 GPU。')
            if not device_options or requested_device in device_options:
                target_device = requested_device
            elif gpu_index == 0 and not any(opt.startswith('gpu:') for opt in device_options):
                target_device = None
            else:
                raise RuntimeError(
                    f'此 ComfyUI 服務的 SelectModelDevice 不支援目標裝置 {requested_device}（可用選項：{", ".join(device_options)}）。'
                )

        wf_params = dict(params)
        wf_params['seed'] = seed
        workflow = build_comfyui_txt2img_workflow(
            wf_params,
            checkpoint_name,
            uploaded_input_image=uploaded_input_image,
            target_device=target_device,
            loader_kind=loader_kind,
            clip_name=resolved_clip_name,
            clip_type=params.get('clip_type') if isinstance(params.get('clip_type'), str) else None,
            vae_name=resolved_vae_name,
        )

    raw_timeout = params.get('timeout_seconds', 300)
    if isinstance(raw_timeout, (int, float)) and not isinstance(raw_timeout, bool) and raw_timeout > 0:
        timeout_s = max(30.0, min(600.0, float(raw_timeout)))
    else:
        timeout_s = 300.0

    started = time.monotonic()
    client_id = f"gcc-{job.get('id', 'job')}"
    try:
        submit = client.post('/prompt', json={'prompt': workflow, 'client_id': client_id}, timeout=30)
        if submit.status_code >= 400:
            detail = ''
            try:
                err_body = submit.json()
                if isinstance(err_body, dict):
                    detail = json.dumps(err_body.get('node_errors') or err_body.get('error') or err_body, ensure_ascii=False)[:300]
            except ValueError:
                detail = (submit.text or '')[:300]
            raise RuntimeError(f'ComfyUI 拒絕執行流程（HTTP {submit.status_code}）：{detail}')
        submit_body = submit.json()
    except (httpx.RequestError, ValueError) as exc:
        raise ExecutionUncertain('ComfyUI 提交流程連線異常，無法確認是否已開始執行，保留工作槽。') from exc

    if isinstance(submit_body, dict) and submit_body.get('node_errors'):
        raise RuntimeError(f"ComfyUI 拒絕執行流程：{json.dumps(submit_body['node_errors'], ensure_ascii=False)[:300]}")
    prompt_id = submit_body.get('prompt_id') if isinstance(submit_body, dict) else None
    if not prompt_id:
        raise ExecutionUncertain('ComfyUI 未回傳 prompt_id，無法確認流程是否已開始執行。')

    ack = report(
        status='running',
        progress=5,
        runtime_state={'phase': 'generating', 'prompt_id': prompt_id, 'task_type': task_type},
        message='ComfyUI 已排程流程，正在生成影像。',
    )
    cancel_requested = ack.get('status') == 'cancelling'
    interrupt_sent = False
    if cancel_requested:
        try:
            client.post('/interrupt', timeout=10)
            interrupt_sent = True
        except httpx.HTTPError:
            pass

    completed_entry = None
    last_report = time.monotonic()
    while time.monotonic() - started < timeout_s:
        try:
            hist_res = client.get('/history/' + quote(str(prompt_id), safe=''), timeout=15)
            hist_res.raise_for_status()
            history = hist_res.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise ExecutionUncertain('ComfyUI 執行期間連線中斷，無法確認生成是否停止，保留工作槽。') from exc

        entry = history.get(prompt_id) if isinstance(history, dict) else None
        if isinstance(entry, dict):
            status_info = entry.get('status') or {}
            status_str = status_info.get('status_str')
            if cancel_requested:
                report(
                    status='cancelled',
                    message='ComfyUI 已確認流程停止，已取消。',
                    runtime_state={'phase': 'cancelled', 'prompt_id': prompt_id, 'task_type': task_type},
                )
                return
            if status_str == 'error':
                err_detail = json.dumps(status_info.get('messages') or status_info, ensure_ascii=False)[:300]
                raise RuntimeError(f'ComfyUI 生成失敗：{err_detail}')
            if status_str == 'success' or status_info.get('completed') is True:
                completed_entry = entry
                break

        if cancel_requested:
            if not interrupt_sent:
                try:
                    client.post('/interrupt', timeout=10)
                    interrupt_sent = True
                except httpx.HTTPError:
                    pass
            try:
                q_res = client.get('/queue', timeout=10)
                if q_res.status_code == 200:
                    q_data = q_res.json()
                    if isinstance(q_data, dict):
                        running_ids = {
                            str(item[1]) for item in (q_data.get('queue_running') or [])
                            if isinstance(item, list) and len(item) >= 2
                        }
                        pending_ids = {
                            str(item[1]) for item in (q_data.get('queue_pending') or [])
                            if isinstance(item, list) and len(item) >= 2
                        }
                        if str(prompt_id) in pending_ids:
                            try:
                                client.post('/queue', json={'delete': [str(prompt_id)]}, timeout=10)
                            except httpx.HTTPError:
                                pass
                        elif str(prompt_id) not in running_ids:
                            report(
                                status='cancelled',
                                message='ComfyUI 已確認中斷並停止執行。',
                                runtime_state={'phase': 'cancelled', 'prompt_id': prompt_id, 'task_type': task_type},
                            )
                            return
            except (httpx.HTTPError, ValueError, TypeError):
                pass

        if time.monotonic() - last_report >= 1.0:
            elapsed = time.monotonic() - started
            est_progress = min(90, 10 + int(elapsed / max(10.0, timeout_s) * 80))
            ack = report(
                status='running',
                progress=est_progress,
                runtime_state={'phase': 'generating', 'prompt_id': prompt_id, 'task_type': task_type},
            )
            if ack.get('status') == 'cancelling':
                cancel_requested = True
                if not interrupt_sent:
                    try:
                        client.post('/interrupt', timeout=10)
                        interrupt_sent = True
                    except httpx.HTTPError:
                        pass
            last_report = time.monotonic()
        time.sleep(0.5)

    if completed_entry is None:
        raise ExecutionUncertain(f'ComfyUI 生成超過 {int(timeout_s)} 秒，尚未取得完成確認，保留工作槽。')

    if cancel_requested:
        report(
            status='cancelled',
            message='ComfyUI 已確認流程停止，已取消。',
            runtime_state={'phase': 'cancelled', 'prompt_id': prompt_id, 'task_type': task_type},
        )
        return

    output_items = []
    outputs = completed_entry.get('outputs') or {}
    if isinstance(outputs, dict):
        for node_out in outputs.values():
            if not isinstance(node_out, dict):
                continue
            for media_key in ('images', 'gifs'):
                media_list = node_out.get(media_key)
                if not isinstance(media_list, list):
                    continue
                for item in media_list:
                    if len(output_items) >= 8:
                        break
                    if isinstance(item, dict) and isinstance(item.get('filename'), str) and item['filename']:
                        output_items.append(item)
                if len(output_items) >= 8:
                    break
            if len(output_items) >= 8:
                break

    images = []
    for item in output_items:
        filename = item['filename']
        subfolder = item.get('subfolder') if isinstance(item.get('subfolder'), str) else ''
        img_type = item.get('type') if isinstance(item.get('type'), str) and item['type'] else 'output'
        try:
            view_res = client.get(
                '/view',
                params={'filename': filename, 'subfolder': subfolder, 'type': img_type},
                timeout=30,
            )
            view_res.raise_for_status()
        except httpx.HTTPError as exc:
            raise RuntimeError(f'無法從 ComfyUI 下載輸出影像 {filename}：{exc}') from exc
        raw_bytes = view_res.content
        mime_type = _guess_image_mime(filename)
        if upload_artifact is not None:
            try:
                meta = upload_artifact(raw_bytes, filename, mime_type)
            except httpx.HTTPError as exc:
                raise RuntimeError(f'上傳輸出影像 {filename} 至中央 API 失敗：{exc}') from exc
            images.append(meta)
        else:
            images.append({
                'filename': filename,
                'mime_type': mime_type,
                'size_bytes': len(raw_bytes),
                'b64_json': base64.b64encode(raw_bytes).decode('ascii'),
            })

    total_duration_ms = round((time.monotonic() - started) * 1000)
    report(
        status='completed',
        progress=100,
        runtime_state={
            'phase': 'completed',
            'prompt_id': prompt_id,
            'image_count': len(images),
            'task_type': task_type,
        },
        message=f'ComfyUI 生成完成（輸出 {len(images)} 張影像）。',
        result={
            'simulated': False,
            'runtime': 'comfyui',
            'task_type': task_type,
            'model': resolved_model,
            'prompt_id': prompt_id,
            'seed': seed,
            'images': images,
            'total_duration_ms': total_duration_ms,
        },
    )
