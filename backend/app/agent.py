"""Native host telemetry and real Ollama execution; demo is opt-in."""
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import argparse
import atexit
import base64
import logging
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit

import httpx
from .comfyui_guard import is_comfyui_client_error
from .context_guard import ContextLengthExceededError, is_context_overflow_error
from .mlx_manager import MlxManager, resolve_mlx_port
from .local_runtime import (
    LocalLlamaManager,
    control_direct_llama,
    discover_disk_comfyui_snapshot,
    discover_disk_lmstudio_models,
    embed_direct_llama,
    generate_direct_llama,
    generate_direct_llama_replica,
)
from .openai_runtimes import (
    embed_openai_compat,
    generate_openai_compat,
    llamacpp_inventory,
    mlx_inventory,
    vllm_inventory,
)
from .placement import _device_holds_torch_vram, attach_gpu_other_processes, collect_gpu_processes, merge_comfyui_active_models
from .platform_telemetry import collect_host_metrics
from .runtimes import discover_ollama, resident_ollama, control_ollama, generate_ollama, embed_ollama, EndpointUnreachable, ExecutionUncertain, MtpPrerequisiteError
from .services import (
    lmstudio_inventory,
    control_lmstudio,
    generate_lmstudio,
    comfyui_snapshot,
    comfyui_supports_gpu_select,
    comfyui_loaded_models_telemetry,
    comfyui_catalog_from_snapshot,
    control_comfyui,
    generate_comfyui,
)
from .vram_handoff import handoff_enabled, maybe_handoff_vram, remote_comfyui_handoff_enabled
from .model_storage import inventory as storage_inventory, delete_file, require_idle
from .resource_recovery import execute_resource_recovery, is_local_runtime_url
from . import dkol_runtime, tts_remote
from .runtime_autostart import LocalAutostart

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
# httpx logs every request at INFO; with ~1 s claim polling this floods journald/syslog.
logging.getLogger('httpx').setLevel(logging.WARNING)
logging.getLogger('httpcore').setLevel(logging.WARNING)
log = logging.getLogger('agent')

host_metrics = collect_host_metrics


def _is_context_overflow_exception(exc: Exception) -> bool:
    if isinstance(exc, ContextLengthExceededError):
        return True
    if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None and exc.response.status_code in (400, 413, 422):
        try:
            body_text = exc.response.text or ''
        except Exception:
            body_text = ''
        if is_context_overflow_error(body_text):
            return True
    return is_context_overflow_error(str(exc))


def remote_manual_load_fields(load_config: dict | None) -> dict:
    """Map an operator's load_config to fields for a remote 'instance_load'.

    A manual load used to forward only context_length, so parallel_slots and
    kv_cache_quantization were silently dropped on SSH-connected hosts (an
    8-slot request came up with one slot). context_length is per slot here, as
    it is for a local load: the remote llama-server shares one unified KV cache
    across its slots, so its --ctx-size is the total, context_length × slots.
    """
    cfg = load_config if isinstance(load_config, dict) else {}
    ctx = cfg.get('context_length')
    ctx = ctx if isinstance(ctx, int) and not isinstance(ctx, bool) and ctx > 0 else None
    raw_slots = cfg.get('parallel_slots')
    slots = max(1, min(16, raw_slots)) if isinstance(raw_slots, int) and not isinstance(raw_slots, bool) else None
    kv = cfg.get('kv_cache_quantization')
    kv = kv if kv in ('f16', 'q8_0', 'q4_0') else None
    fields: dict = {}
    if ctx is not None:
        fields['context_length'] = min(1_048_576, ctx * (slots or 1))
    if slots is not None:
        fields['parallel_slots'] = slots
    if kv is not None:
        fields['kv_cache_quantization'] = kv
    if isinstance(cfg.get('flash_attention'), bool):
        fields['flash_attention'] = cfg['flash_attention']
    return fields


def replica_total_ctx(ctx_per_slot: int, slots: int) -> int:
    """llama-server --ctx-size for a replica: its slots share one unified KV pool, so the total is per-slot × slots.

    The scheduler sizes a replica's VRAM per slot × slots and reuses it only for requests that fit one slot; a remote
    replica started with the per-slot value as its total gave each of 4 slots a quarter and overflowed long prompts.
    """
    return min(1_048_576, int(ctx_per_slot) * max(1, int(slots)))


def instance_ctx_per_slot(inst: dict) -> int | None:
    """Context one request can use on a running remote llama-server instance."""
    ctx = inst.get('context_length')
    if not isinstance(ctx, int) or isinstance(ctx, bool):
        return None
    slots = inst.get('parallel_slots') if isinstance(inst.get('parallel_slots'), int) else 1
    return ctx // max(1, slots)


def port_reachable(host: str, port: int, timeout: float = 1.5) -> bool:
    """Whether a TCP connection to host:port can be opened from this process."""
    try:
        with socket.create_connection((host.strip('[]'), port), timeout=timeout):
            return True
    except OSError:
        return False


def _format_agent_error(exc: Exception) -> str:
    if isinstance(exc, ContextLengthExceededError):
        return str(exc)[:500]
    if isinstance(exc, httpx.HTTPStatusError):
        status_code = exc.response.status_code if exc.response is not None else None
        detail = ''
        if exc.response is not None:
            try:
                body = exc.response.json()
                if isinstance(body, dict):
                    err = body.get('error')
                    if isinstance(err, dict):
                        detail = str(err.get('message') or err.get('detail') or '').strip()
                    elif isinstance(err, str):
                        detail = err.strip()
                    else:
                        detail = str(body.get('detail') or body.get('message') or '').strip()
            except ValueError:
                detail = (exc.response.text or '').strip().splitlines()[0] if (exc.response.text or '').strip() else ''
            except httpx.StreamError:
                # Streaming responses closed before their body was read: report the status code only.
                # Never let error formatting crash the agent loop and strand the job as `unknown`.
                detail = ''
        if detail:
            low = detail.lower()
            if is_context_overflow_error(detail):
                return f'請求超過模型上下文上限（Context Length）：{detail[:200]}。請縮短提示詞、減少對話歷史，或在模型載入設定調高 Context Length。'
            if any(k in low for k in ('out of memory', 'unable to allocate', 'insufficient memory', 'not enough memory')):
                return '顯存不足，無法載入模型。請先卸載其他模型後再試。'
            return f'推論服務回應錯誤（HTTP {status_code}）：{detail[:240]}' if status_code else detail[:240]
        return f'推論服務回應錯誤（HTTP {status_code}）。' if status_code else '推論服務回應錯誤。'
    if isinstance(exc, RuntimeError):
        text = str(exc).strip()
        if is_context_overflow_error(text):
            return f'請求超過模型上下文上限（Context Length）：{text[:240]}。請縮短提示詞或調高 Context Length。'
        return text[:500] if text else '模型操作失敗。'
    return f'推論服務回應異常：{str(exc)[:300]}'


def _truncate_heartbeat_lists(
    capabilities: list[str],
    catalog: list[dict],
    limit: int = 200,
) -> tuple[list[str], list[dict]]:
    """Cap heartbeat capabilities and model catalog to `limit` items.

    Preserves non-model control capabilities (e.g. `*.model_control`,
    `comfyui.workflow`) ahead of model IDs so large model libraries never drop
    control flags or trigger HTTP 422 validation failures.
    """
    seen: set[str] = set()
    control_caps: list[str] = []
    model_caps: list[str] = []
    for cap in capabilities:
        if not isinstance(cap, str) or not cap or cap in seen:
            continue
        seen.add(cap)
        if ':' not in cap:
            control_caps.append(cap)
        else:
            model_caps.append(cap)
    capped_caps = (control_caps + model_caps)[:limit]
    capped_catalog = list(catalog)[:limit]
    return capped_caps, capped_catalog


def _send_job_report(
    client: httpx.Client,
    node_id: str,
    job_id: str,
    attempt_id: str,
    stop: threading.Event,
    cancel_event: threading.Event | None = None,
    **updates,
) -> dict:
    payload = {'node_id': node_id, 'attempt_id': attempt_id, 'progress': 0, **updates}
    if isinstance(payload.get('message'), str) and len(payload['message']) > 1900:
        payload['message'] = payload['message'][:1900]
    wait_event = cancel_event or stop
    while not stop.is_set() and not (cancel_event and cancel_event.is_set()):
        try:
            result = client.post(f'/api/agent/jobs/{job_id}/report', json=payload)
            if result.status_code == 409:
                raise ExecutionUncertain('Execution attempt no longer accepted by central API')
            result.raise_for_status()
            return result.json()
        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code
            if 400 <= status_code < 500 and status_code not in (408, 429):
                raise
            wait_event.wait(2)
        except httpx.HTTPError:
            wait_event.wait(2)
    raise ExecutionUncertain('Agent stopping')


def _stop_pulse(pulse_stop: threading.Event, pulse_thread: threading.Thread) -> None:
    pulse_stop.set()
    pulse_thread.join(timeout=15)


def _safe_report(report_fn, **kwargs) -> None:
    if isinstance(kwargs.get('message'), str) and len(kwargs['message']) > 1900:
        kwargs['message'] = kwargs['message'][:1900]
    try:
        report_fn(**kwargs)
    except (ExecutionUncertain, httpx.HTTPError) as exc:
        log.warning('Failed to report terminal job status (%s): %s', kwargs.get('status'), type(exc).__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['demo', 'host'], default='host')
    args = parser.parse_args()
    api = os.getenv('API_URL', 'http://localhost:8088').rstrip('/')
    token = os.environ.get('AGENT_TOKEN')
    if not token:
        parser.error('AGENT_TOKEN is required')
    node_id = os.getenv('NODE_ID', socket.gethostname())
    headers = {'X-Agent-Token': token}
    remote_config = json.loads(os.getenv('GCC_REMOTE_CONFIG', 'null'))
    remote = remote_config is not None
    if remote and remote_config.get('host'):
        headers['X-Remote-Host'] = remote_config['host']
    node_name = remote_config['name'] if remote else node_id
    stop = threading.Event()
    heartbeat_now = threading.Event()
    heartbeat_epoch = [0]
    heartbeat_epoch_lock = threading.Lock()
    storage_dirty = threading.Event()
    storage_dirty.set()

    def request_immediate_heartbeat():
        with heartbeat_epoch_lock:
            heartbeat_epoch[0] += 1
        heartbeat_now.set()
    ollama_url = os.getenv('OLLAMA_URL', 'http://127.0.0.1:11434').rstrip('/')

    lmstudio_url = os.getenv('LMSTUDIO_URL', 'http://127.0.0.1:1234').rstrip('/')
    comfyui_url = os.getenv('COMFYUI_URL', 'http://127.0.0.1:8188').rstrip('/')
    mlx_model = '' if remote else os.getenv('GCC_MLX_MODEL', '').strip()
    mlx_port = resolve_mlx_port()
    mlx_url = os.getenv('GCC_MLX_URL', f'http://127.0.0.1:{mlx_port}').rstrip('/')
    vllm_url = os.getenv('VLLM_URL', 'http://127.0.0.1:8000').rstrip('/')
    llamacpp_url = os.getenv('LLAMACPP_URL', 'http://127.0.0.1:8080').rstrip('/')
    lm_headers = {'Authorization': 'Bearer ' + os.environ['LMSTUDIO_API_TOKEN']} if os.getenv('LMSTUDIO_API_TOKEN') else {}
    vllm_headers = {'Authorization': 'Bearer ' + os.environ['VLLM_API_KEY']} if os.getenv('VLLM_API_KEY') else {}
    llamacpp_headers = {'Authorization': 'Bearer ' + os.environ['LLAMACPP_API_KEY']} if os.getenv('LLAMACPP_API_KEY') else {}
    instance_key = os.getenv('GCC_INSTANCE_API_KEY') or os.getenv('LLAMACPP_API_KEY')
    instance_headers = {'Authorization': 'Bearer ' + instance_key} if instance_key else {}
    llama_manager = LocalLlamaManager()
    atexit.register(llama_manager.shutdown_all)
    # Remote workers never start runtimes; the central API does that over SSH.
    autostart = None if remote else LocalAutostart({'lmstudio': lmstudio_url, 'ollama': ollama_url})
    node_settings = [None]

    def _handle_signal(_signum, _frame):
        # Never acquire locks or perform blocking child waits inside a signal handler.
        stop.set()
        heartbeat_now.set()
        llama_manager.shutdown_all()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _handle_signal)
        except (ValueError, OSError, AttributeError):
            pass

    # Remote hosts without a running LM Studio: GCC reads the GGUF files on the host's SSD over SSH and runs
    # each loaded model in its own llama-server pinned to the chosen GPU(s). The central API runs the SSH side.
    remote_host = (remote_config or {}).get('host') or urlsplit(lmstudio_url).hostname or ''
    remote_direct = {'state': None, 'sampled': 0.0}
    remote_direct_lock = threading.Lock()
    # One load per (model, cards): requests the scheduler assigns to an instance still loading wait here for it.
    instance_load_locks: dict[tuple[str, tuple[int, ...]], threading.Lock] = {}

    def remote_instances(action: str, **fields) -> dict:
        payload = {'action': action, **{k: v for k, v in fields.items() if v is not None}}
        with httpx.Client(base_url=api, headers=headers, timeout=90) as client:
            response = client.post(f'/api/agent/nodes/{node_id}/llama-instances', json=payload)
            response.raise_for_status()
            data = response.json()
        if not isinstance(data, dict):
            raise ValueError('Invalid llama-server instance response')
        return data

    def remote_direct_state(max_age: float = 15.0) -> dict | None:
        """SSD models and running per-GPU instances on this remote host, or None when unavailable."""
        with remote_direct_lock:
            if time.monotonic() - remote_direct['sampled'] < max_age:
                return remote_direct['state']
        try:
            data = remote_instances('instances')
            state = data if data.get('ok') and data.get('binary') and isinstance(data.get('models'), list) else None
        except (httpx.HTTPError, ValueError):
            state = None
        if state is not None:
            mark_replica_reachability(state)
        with remote_direct_lock:
            remote_direct.update(state=state, sampled=time.monotonic())
        return state

    def mark_replica_reachability(state: dict) -> None:
        """Probe each live replica's port from this side, where requests come from.

        The host's own readiness check runs locally over SSH and cannot see a firewall in between;
        the scheduler skips replicas marked unreachable instead of sending work that cannot connect.
        """
        targets = [i for i in state.get('instances') or []
                   if isinstance(i, dict) and i.get('alive') and i.get('replica_gpu_uuid')
                   and isinstance(i.get('port'), int)]
        if not targets or not remote_host:
            return
        with ThreadPoolExecutor(max_workers=min(8, len(targets))) as pool:
            results = list(pool.map(lambda i: port_reachable(remote_host, i['port']), targets))
        for inst, ok in zip(targets, results, strict=True):
            inst['reachable'] = ok

    def remote_direct_inventory(state: dict) -> tuple[list[dict], dict]:
        catalog = []
        for m in state.get('models') or []:
            key = m.get('key') if isinstance(m, dict) else None
            if not isinstance(key, str) or not key or len(key) > 86:
                continue
            catalog.append(dict(
                id='lmstudio:' + key, name=key, runtime='lmstudio', runtime_model=key,
                model_type='embedding' if key.startswith('text-embedding-') else 'llm',
                capability='lmstudio:' + key, description=f'遠端 GGUF（SSD 掃描）· {key}',
                size_bytes=m.get('size_bytes') or None, mmproj_size_bytes=m.get('mmproj_size_bytes') or None,
            ))
        loaded = []
        for inst in state.get('instances') or []:
            if not isinstance(inst, dict) or not inst.get('alive'):
                continue
            gpus = [i for i in inst.get('gpu_indices') or [] if isinstance(i, int)]
            ctx = instance_ctx_per_slot(inst)
            slots = inst.get('parallel_slots') if isinstance(inst.get('parallel_slots'), int) else 1
            load_config = {'context_length': ctx} if isinstance(ctx, int) else {}
            entry = {
                'name': inst.get('model'), 'instance_id': f"direct:{inst.get('model')}", 'pid': inst.get('pid'),
                'size_bytes': inst.get('size_bytes'), 'vram_bytes': None,
                'configured_placement': {
                    'mode': 'pinned', 'gpu_indices': gpus, 'main_gpu': gpus[0] if gpus else None, 'disabled_gpus': [],
                    'split_strategy': 'favorMainGpu' if len(gpus) == 1 else 'evenly', 'ratio': 1.0,
                },
                'load_config': load_config,
                'parallel_slots': slots,
            }
            if inst.get('replica_gpu_uuid'):
                entry['instance_id'] += ':' + inst['replica_gpu_uuid']
                entry['replica_gpu_uuid'] = inst['replica_gpu_uuid']
                if inst.get('reachable') is False:
                    entry['reachable'] = False
                load_config.update(parallel_slots=slots, kv_cache_quantization=inst.get('kv_cache_quantization') or 'f16')
            loaded.append(entry)
        return catalog, {
            'status': 'online', 'backend': 'direct_llama', 'catalog_source': 'disk', 'models': len(catalog),
            'gpu_placement_supported': True, 'loaded_models_status': 'online', 'loaded_models': loaded,
            # The scheduler places every request in an instance (see scheduler/instances.py).
            'cuda_replicas': True,
        }

    def remote_instance_for(model_name: str) -> dict | None:
        state = remote_direct_state(max_age=5.0)
        # Replicas serve only the requests the scheduler assigned to their GPU.
        return next((i for i in (state or {}).get('instances') or []
                     if isinstance(i, dict) and i.get('alive') and i.get('model') == model_name
                     and not i.get('replica_gpu_uuid')), None)

    def remote_instance_client(inst: dict, timeout) -> httpx.Client:
        shown = f'[{remote_host}]' if ':' in remote_host else remote_host
        return httpx.Client(base_url=f"http://{shown}:{int(inst['port'])}", headers=instance_headers,
                            timeout=timeout, trust_env=False)

    def control_remote_direct(job: dict, report) -> None:
        model = job['model'].split(':', 1)[1]
        params = job.get('parameters') or {}
        action = params['model_action']
        ack = report(status='running', runtime_state={'phase': action}, message=f'正在透過遠端 llama-server 執行模型 {action}。')
        if ack.get('status') == 'cancelling':
            report(status='cancelled', message='模型操作尚未執行，已取消。')
            return
        bound = {'job_id': job['id'], 'attempt_id': job['attempt_id'], 'model': model}
        if action == 'unload':
            result = remote_instances('instance_unload', **bound)
            remote_direct_state(max_age=0)
            if not result.get('ok'):
                raise RuntimeError(f"遠端 llama-server 卸載失敗：{result.get('error')}")
            report(status='completed', progress=100, runtime_state={'phase': 'completed'},
                   message='已卸載遠端 llama-server 模型並釋放顯存。',
                   result={'runtime': 'lmstudio', 'backend': 'direct_llama', 'model': model, 'model_action': 'unload', 'loaded': False})
            return
        load_fields = remote_manual_load_fields(params.get('load_config'))
        result = remote_instances('instance_load', **bound, gpu_indices=params.get('gpu_indices') or None, **load_fields)
        if not result.get('ok') or not isinstance(result.get('instance'), dict):
            reasons = {'model_not_found': 'SSD 上找不到這個模型檔', 'gpu_not_found': '找不到指定的 GPU',
                       'not_installed': '遠端沒有 llama-server', 'no_port': '沒有可用的連接埠'}
            raise RuntimeError(f"遠端 llama-server 載入失敗：{reasons.get(result.get('error'), result.get('error'))}")
        inst = result['instance']
        gpus = inst.get('gpu_indices') or []
        report(status='running', progress=10, runtime_state={'phase': 'loading'},
               message=f"正在從 SSD 載入 {model} 至 {'、'.join(f'GPU {i:02d}' for i in gpus)}。")
        wait_remote_instance(
            # A failed start stops only this shared instance; replicas on other cards keep serving.
            inst, model, lambda: remote_instances('instance_unload', **bound, gpu_indices=gpus or None),
            progress=lambda: report(status='running', progress=40, runtime_state={'phase': 'loading'},
                                    message=f'仍在載入 {model}…'),
        )
        remote_direct_state(max_age=0)
        report(status='completed', progress=100, runtime_state={'phase': 'completed'},
               message=f"遠端 llama-server 已在 {'、'.join(f'GPU {i:02d}' for i in gpus)} 載入模型並就緒。",
               result={'runtime': 'lmstudio', 'backend': 'direct_llama', 'model': model, 'model_action': 'load', 'loaded': True,
                       'configured_placement': {'mode': 'pinned', 'gpu_indices': gpus},
                       'load_config': {'context_length': inst.get('context_length'), 'parallel_slots': inst.get('parallel_slots'), 'kv_cache_quantization': inst.get('kv_cache_quantization')}})

    def wait_remote_instance(inst: dict, model: str, on_timeout, *, replica_gpu_uuid: str | None = None,
                             progress=None) -> None:
        """Block until a freshly started remote llama-server answers /health, or raise when its process died."""
        deadline = time.monotonic() + 600
        checked = time.monotonic()
        with remote_instance_client(inst, httpx.Timeout(5)) as client:
            while True:
                try:
                    if client.get('/health').status_code == 200:
                        return
                except httpx.HTTPError:
                    pass
                if stop.is_set():
                    raise ExecutionUncertain('Agent stopping')
                if time.monotonic() > deadline:
                    on_timeout()
                    raise RuntimeError('遠端 llama-server 載入逾時，已停止。')
                if time.monotonic() - checked > 10:
                    checked = time.monotonic()
                    state = remote_direct_state(max_age=0) or {}
                    current = next((i for i in state.get('instances') or [] if i.get('model') == model
                                    and i.get('replica_gpu_uuid') == replica_gpu_uuid), None)
                    if current is None or not current.get('alive'):
                        tail = ((current or {}).get('log_tail') or '').strip().splitlines()[-3:]
                        raise RuntimeError('遠端 llama-server 啟動失敗' + (f"：{' / '.join(tail)[:300]}" if tail else '。'))
                    if progress is not None:
                        progress()
                time.sleep(1)

    def generate_remote_replica(job: dict, report) -> None:
        """Serve a scheduler-placed request from its llama-server instance on the GPU(s) it was assigned.

        The scheduler chose the card(s), the context per slot, the slot count and any idle instances of other
        models to unload first (scheduler/instances.py); this only carries that decision out.
        """
        model = job['model'].split(':', 1)[1]
        gpu_index = job['assigned_gpu_index']
        gpu_uuid = job.get('assigned_gpu_uuid')
        config = job['scheduler_decision']['replica_load_config']
        ctx = int(config['context_length'])
        gpus = [int(i) for i in config.get('gpu_indices') or [gpu_index]]
        with remote_direct_lock:
            load_lock = instance_load_locks.setdefault((model, tuple(gpus)), threading.Lock())
        if not config.get('evict') and not job['scheduler_decision'].get('warm_hit'):
            report(status='running', runtime_state={'phase': 'loading', 'text': ''},
                   message=f"等待遠端 {'、'.join(f'GPU {i}' for i in gpus)} 上的模型載入完成。")
        with load_lock:
            inst = ensure_remote_instance(job, report, model, gpu_index, gpu_uuid, config, ctx, gpus)
            if inst is None:
                return
        if not port_reachable(remote_host, int(inst['port'])):
            # Ready on the host (checked over SSH) but closed from here: a firewall or a bind address.
            request_immediate_heartbeat()
            raise EndpointUnreachable(
                f'遠端 GPU {gpu_index} 副本 {remote_host}:{inst["port"]} 無法從中央連線（請確認防火牆放行此埠號），請求未送出。'
            )
        with remote_instance_client(inst, httpx.Timeout(180, connect=5)) as client:
            served = {**job, 'model': 'llamacpp:' + model}
            if (job.get('parameters') or {}).get('task_type') == 'embedding':
                embed_openai_compat(client, served, report, runtime_name='llamacpp')
            else:
                generate_openai_compat(client, served, report, runtime_name='llamacpp')

    def ensure_remote_instance(job, report, model, gpu_index, gpu_uuid, config, ctx, gpus) -> dict | None:
        """The ready instance for a request (loaded here if missing), or None when cancelled before loading.

        Called under the (model, cards) load lock: a request batched onto an instance another request is
        loading finds it here once that load has finished, instead of starting a second load that would
        replace it.
        """
        state = remote_direct_state(max_age=0) or {}
        inst = next((i for i in state.get('instances') or []
                     if isinstance(i, dict) and i.get('alive') and i.get('model') == model
                     and i.get('replica_gpu_uuid') and i.get('gpu_indices') == gpus
                     and (gpu_uuid is None or i.get('replica_gpu_uuid') == gpu_uuid)
                     and (instance_ctx_per_slot(i) or 0) >= ctx
                     # A resize wants exactly the new size, not the oversized instance that satisfies it.
                     and (not config.get('resize') or (instance_ctx_per_slot(i) == ctx and i.get('parallel_slots')
                                                       == int(config.get('parallel_slots') or 1)))), None)
        if inst is not None:
            # Running, but possibly still loading weights (e.g. started before this agent restarted).
            wait_remote_instance(inst, model, lambda: None, replica_gpu_uuid=inst.get('replica_gpu_uuid'))
            return inst
        if inst is None:
            ack = report(status='running', runtime_state={'phase': 'loading', 'text': ''},
                         message=f"正在遠端 {'、'.join(f'GPU {i}' for i in gpus)} 載入模型。")
            if ack.get('status') == 'cancelling':
                report(status='cancelled', message='模型載入前已取消。')
                return
            bound = {'job_id': job['id'], 'attempt_id': job['attempt_id'], 'replica': True}
            for victim in config.get('evict') or []:
                # Idle instances of other models the scheduler chose to unload to make room on this card.
                remote_instances('instance_unload', **bound, model=victim['model'], gpu_indices=[victim['gpu_index']])
                log.info('Unloaded idle %s on GPU %s to make room for %s', victim['model'], victim['gpu_index'], model)
            slots = max(1, min(16, int(config.get('parallel_slots') or 1)))
            result = remote_instances(
                'instance_load', **bound, model=model, gpu_indices=gpus, context_length=replica_total_ctx(ctx, slots),
                parallel_slots=slots,
                kv_cache_quantization=config.get('kv_cache_quantization'), flash_attention=True,
            )
            if not result.get('ok') or not isinstance(result.get('instance'), dict):
                raise RuntimeError(f"遠端 GPU {gpu_index} 模型載入失敗：{result.get('error')}")
            inst = result['instance']
            wait_remote_instance(inst, model, lambda: remote_instances('instance_unload', **bound, model=model, gpu_indices=gpus),
                                 replica_gpu_uuid=inst.get('replica_gpu_uuid'))
            remote_direct_state(max_age=0)
            request_immediate_heartbeat()
        return inst

    def remote_direct_runtime(job: dict, timeout):
        """(client, job, runtime_name) for an operator-loaded instance of the job's model on this remote host."""
        model_name = job['model'].split(':', 1)[1]
        inst = remote_instance_for(model_name)
        if inst is None:
            raise RuntimeError(f'遠端主機沒有載入 {model_name} 的實例；排程器會為下一次嘗試配置 GPU。')
        return remote_instance_client(inst, timeout), job, 'llamacpp'

    executable = os.getenv('GCC_MLX_EXECUTABLE')
    manager = None
    if mlx_model and executable and mlx_url == f'http://127.0.0.1:{mlx_port}' and args.mode == 'host':
        manager = MlxManager(executable, mlx_model, port=mlx_port)
        atexit.register(manager.unload)
        try:
            manager.load(stop)
        except (RuntimeError, OSError, ValueError, httpx.HTTPError):
            log.exception('MLX startup failed; manual load remains available')

    def _lmstudio_app_online(studio_client: httpx.Client) -> bool:
        try:
            res = studio_client.get('/api/v1/models', timeout=2.0)
            res.raise_for_status()
            return isinstance(res.json().get('models'), list)
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return False

    last_probe = 0.0
    reachable = False

    def ssh_online():
        nonlocal last_probe, reachable
        if time.monotonic() - last_probe > 12:
            last_probe = time.monotonic()
            try:
                with socket.create_connection((remote_config.get('host') or node_id, 22), timeout=1.5) as sock:
                    reachable = sock.recv(4) == b'SSH-'
            except OSError:
                reachable = False
        return reachable

    def heartbeat_loop():
        with ExitStack() as stack:
            central = stack.enter_context(httpx.Client(base_url=api, headers=headers, timeout=10))
            runtime = stack.enter_context(httpx.Client(base_url=ollama_url, timeout=3, trust_env=not remote))
            studio = stack.enter_context(httpx.Client(base_url=lmstudio_url, headers=lm_headers, timeout=3, trust_env=not remote))
            comfy = stack.enter_context(httpx.Client(base_url=comfyui_url, timeout=2, trust_env=not remote))
            mlx_client = stack.enter_context(httpx.Client(base_url=mlx_url, timeout=3, trust_env=False)) if mlx_model else None
            vllm_client = stack.enter_context(httpx.Client(base_url=vllm_url, headers=vllm_headers, timeout=3, trust_env=not remote))
            llamacpp_client = stack.enter_context(httpx.Client(base_url=llamacpp_url, headers=llamacpp_headers, timeout=3, trust_env=not remote))
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=5))
            ollama_blob_cache = {}
            comfy_gpu_select_cache = {'checked': False, 'supported': False}
            def ollama_info(gpu_processes, matched_pids):
                try:
                    specs = discover_ollama(runtime)
                    info = {
                        'status': 'online',
                        'models': len(specs),
                        'gpu_placement_supported': False,
                        **resident_ollama(runtime, gpu_processes=gpu_processes, blob_cache=ollama_blob_cache, matched_pids=matched_pids),
                    }
                    return specs, info
                except (httpx.HTTPError, ValueError, KeyError):
                    return [], {'status': 'offline', 'models': 0, 'gpu_placement_supported': False, 'loaded_models_status': 'unavailable', 'loaded_models': None}
            def studio_info(gpu_indices, gpu_processes, matched_pids):
                if remote:
                    try:
                        specs, info = lmstudio_inventory(studio)
                        info.update(gpu_placement_supported=False, backend='lmstudio_app', catalog_source='api')
                        return specs, info
                    except (httpx.HTTPError, ValueError, KeyError, TypeError):
                        direct = remote_direct_state()
                        if direct is not None:
                            return remote_direct_inventory(direct)
                        return [], {'status': 'offline', 'models': 0, 'gpu_placement_supported': False, 'loaded_models_status': 'unavailable', 'loaded_models': None}
                try:
                    specs, info = lmstudio_inventory(
                        studio,
                        lmstudio_url=lmstudio_url,
                        available_gpu_indices=gpu_indices,
                        gpu_processes=gpu_processes,
                        matched_pids=matched_pids,
                    )
                    info['backend'] = 'lmstudio_app'
                    info['catalog_source'] = 'api'
                    direct_loaded = llama_manager.loaded_models(gpu_processes, matched_pids=matched_pids)
                    if direct_loaded:
                        existing_names = {m['name'] for m in (info.get('loaded_models') or [])}
                        info['loaded_models'] = list(info.get('loaded_models') or []) + [
                            m for m in direct_loaded if m['name'] not in existing_names
                        ]
                    return specs, info
                except (httpx.HTTPError, ValueError, KeyError, TypeError):
                    disk_catalog, _disk_index, models_dir = discover_disk_lmstudio_models()
                    if llama_manager.is_available():
                        direct_loaded = llama_manager.loaded_models(gpu_processes, matched_pids=matched_pids)
                        return disk_catalog, {
                            'status': 'online',
                            'backend': 'direct_llama',
                            'mtp_supported': llama_manager.supports_mtp(),
                            'catalog_source': 'disk',
                            'models_dir': models_dir,
                            'models': len(disk_catalog),
                            'gpu_placement_supported': True,
                            'cuda_replicas': sys.platform == 'linux' and llama_manager.supports_cuda_replicas(),
                            'loaded_models_status': 'online',
                            'loaded_models': direct_loaded,
                        }
                    return disk_catalog, {
                        'status': 'offline',
                        'backend': 'disk_only',
                        'catalog_source': 'disk',
                        'models_dir': models_dir,
                        'models': len(disk_catalog),
                        'gpu_placement_supported': False,
                        'loaded_models_status': 'unavailable',
                        'loaded_models': None,
                    }
            def comfy_info():
                snap = comfyui_snapshot(comfy)
                if snap.get('status') == 'online':
                    snap['catalog_source'] = 'api'
                    if not comfy_gpu_select_cache['checked']:
                        comfy_gpu_select_cache['supported'] = comfyui_supports_gpu_select(comfy)
                        comfy_gpu_select_cache['checked'] = True
                    snap['gpu_placement_supported'] = comfy_gpu_select_cache['supported']
                    telemetry = comfyui_loaded_models_telemetry(comfy)
                    if telemetry is not None:
                        snap['loaded_models_telemetry'] = 'online'
                        snap['loaded_models'] = telemetry
                    else:
                        snap['loaded_models_telemetry'] = 'unavailable'
                else:
                    comfy_gpu_select_cache['checked'] = False
                    if not remote:
                        snap = discover_disk_comfyui_snapshot()
                    snap['loaded_models_telemetry'] = 'unavailable'
                return comfyui_catalog_from_snapshot(snap), snap
            def mlx_info():
                try:
                    return manager.inventory(mlx_client) if manager else mlx_inventory(mlx_client, mlx_model)
                except (httpx.HTTPError, ValueError, TypeError):
                    return [], {'status': 'offline', 'models': 0, 'loaded_models': None,
                                'loaded_models_status': 'unavailable', 'gpu_placement_supported': False}

            def vllm_info():
                try:
                    return vllm_inventory(vllm_client)
                except (httpx.HTTPError, ValueError, KeyError, TypeError):
                    return [], {
                        'status': 'offline',
                        'models': 0,
                        'gpu_placement_supported': False,
                        'loaded_models_status': 'unavailable',
                        'loaded_models': None,
                    }
            def llamacpp_info():
                try:
                    return llamacpp_inventory(llamacpp_client)
                except (httpx.HTTPError, ValueError, KeyError, TypeError):
                    return [], {
                        'status': 'offline',
                        'models': 0,
                        'gpu_placement_supported': False,
                        'loaded_models_status': 'unavailable',
                        'loaded_models': None,
                    }
            storage_cache, storage_sampled = {}, 0.0
            comfy_idle_since = None
            dkol_cache, dkol_sampled = {'models': [], 'capabilities': []}, 0.0
            while not stop.is_set():
                heartbeat_now.clear()
                with heartbeat_epoch_lock:
                    sample_epoch = heartbeat_epoch[0]
                try:
                    catalog = []
                    if args.mode == 'demo':
                        metrics = {'simulated': True, 'cpu_percent': 12, 'ram_percent': 24, 'gpus': [{'name': 'Demo GPU (simulated)', 'utilization': 35, 'memory_used_mb': 4096, 'memory_total_mb': 24576, 'temperature_c': 48, 'power_w': 90}]}
                        capabilities = ['demo.progress']
                    else:
                        sampled_at = datetime.now(timezone.utc).isoformat()
                        metrics = {'remote': True, 'simulated': False, 'gpus': []} if remote else host_metrics()
                        metrics['resource_metrics_sampled_at'] = sampled_at
                        if remote:
                            metrics['ssh_online'] = ssh_online()
                        gpu_indices = [g['index'] for g in metrics['gpus'] if isinstance(g.get('index'), int)]
                        nvidia_gpus = [g for g in metrics['gpus'] if g.get('vendor', 'nvidia') == 'nvidia']
                        gpu_processes = collect_gpu_processes(nvidia_gpus) if (sys.platform == 'linux' and nvidia_gpus) else {}
                        ollama_matched = set()
                        studio_matched = set()
                        ollama_future = pool.submit(ollama_info, gpu_processes, ollama_matched)
                        studio_future = pool.submit(studio_info, gpu_indices, gpu_processes, studio_matched)
                        comfy_future = pool.submit(comfy_info)
                        mlx_future = pool.submit(mlx_info) if mlx_client else None
                        vllm_future = pool.submit(vllm_info)
                        llamacpp_future = pool.submit(llamacpp_info)
                        ollama_catalog, metrics['ollama'] = ollama_future.result()
                        studio_catalog, metrics['lmstudio'] = studio_future.result()
                        comfy_catalog, metrics['comfyui'] = comfy_future.result()
                        mlx_catalog = []
                        if mlx_future:
                            mlx_catalog, metrics['mlx'] = mlx_future.result()
                        vllm_catalog, metrics['vllm'] = vllm_future.result()
                        llamacpp_catalog, metrics['llamacpp'] = llamacpp_future.result()
                        if not remote:
                            merge_comfyui_active_models(metrics['comfyui'], gpu_processes, comfyui_url=comfyui_url)
                        attach_gpu_other_processes(
                            metrics['gpus'],
                            gpu_processes,
                            exclude_pids=ollama_matched | studio_matched,
                            comfyui=metrics['comfyui'],
                            comfyui_url=comfyui_url,
                        )
                        if remote:
                            metrics['comfyui']['gpu_placement_supported'] = False
                            # Lets the scheduler route LLM work onto a card held only by an idle ComfyUI cache.
                            metrics['vram_handoff'] = {'enabled': remote_comfyui_handoff_enabled(), 'scope': 'comfyui_to_llm'}
                        catalog = ollama_catalog + studio_catalog + comfy_catalog + mlx_catalog + vllm_catalog + llamacpp_catalog
                        if not remote:
                            if storage_dirty.is_set() or time.monotonic() - storage_sampled > 60:
                                storage_dirty.clear()
                                storage_cache = storage_inventory()
                                storage_sampled = time.monotonic()
                            metrics['model_storage'] = storage_cache
                        capabilities = [
                            m['id'] for m in catalog
                            # Embedding models too: the scheduler places a job only on hosts listing its model.
                            if m.get('model_type', 'llm') in ('llm', 'embedding')
                            and (m['runtime'] != 'lmstudio' or metrics['lmstudio'].get('status') == 'online')
                            and (m['runtime'] != 'mlx' or m.get('loaded'))
                            and (m['runtime'] != 'vllm' or metrics['vllm'].get('status') == 'online')
                            and (m['runtime'] != 'llamacpp' or metrics['llamacpp'].get('status') == 'online')
                        ] + ['ollama.model_control', 'storage.delete']
                        if manager:
                            capabilities.append('mlx.model_control')
                        if remote and metrics['ollama'].get('status') != 'online':
                            capabilities.remove('ollama.model_control')
                        if metrics['lmstudio'].get('status') == 'online':
                            capabilities.append('lmstudio.model_control')
                        if metrics['comfyui'].get('status') == 'online':
                            capabilities.extend(['comfyui.model_control', 'comfyui.workflow', 'comfyui.txt2img'])
                            for m in comfy_catalog:
                                if (
                                    m.get('model_type') in ('checkpoint', 'diffusion', 'diffusion_gguf')
                                    and m['id'] not in capabilities
                                ):
                                    capabilities.append(m['id'])
                    if args.mode == 'host' and not remote:
                        if time.monotonic() - dkol_sampled > 60:
                            try:
                                dkol_cache = dkol_runtime.inventory()
                            except (OSError, ValueError, subprocess.SubprocessError):
                                dkol_cache = {'models': [], 'capabilities': []}
                            dkol_sampled = time.monotonic()
                        catalog.extend(dkol_cache['models'])
                        capabilities.extend(dkol_cache['capabilities'])
                    elif args.mode == 'host' and tts_remote.available(node_id):
                        catalog.append(tts_remote.CATALOG_ENTRY)
                        capabilities.append(tts_remote.MODEL)
                        metrics['dkol'] = {'status': 'online' if dkol_cache['models'] else 'offline', 'models': len(dkol_cache['models'])}
                        comfy_metrics = metrics.get('comfyui') or {}
                        cached = is_local_runtime_url(comfyui_url) and bool(
                            comfy_metrics.get('loaded_models') or comfy_metrics.get('active_models')
                            or any(_device_holds_torch_vram(d) for d in comfy_metrics.get('devices') or []))
                        idle = (cached and comfy_metrics.get('queue_status') == 'online'
                                and comfy_metrics.get('running') == [] and comfy_metrics.get('pending') == [])
                        comfy_idle_since = (comfy_idle_since or time.monotonic()) if idle else None
                        metrics['resource_recovery'] = {
                            'supported': True,
                            'managed_models': ['lmstudio:' + m['name'] for m in llama_manager.loaded_models()],
                            'comfyui_cache': cached,
                            'comfyui_idle_s': int(time.monotonic() - comfy_idle_since) if idle else 0,
                        }
                        metrics['vram_handoff'] = {'enabled': handoff_enabled()}
                        capabilities.append('resource.recovery')
                        if autostart is not None:
                            autostart.maybe_start(node_settings[0], metrics)
                            metrics['runtime_autostart'] = autostart.status()
                    with heartbeat_epoch_lock:
                        stale_snapshot = heartbeat_epoch[0] != sample_epoch
                    if stale_snapshot:
                        continue
                    # Control flags first so a large model library never drops them or fails validation.
                    capabilities, _ = _truncate_heartbeat_lists(capabilities, [], limit=1024)
                    catalog = catalog[:200]
                    reply = central.put(f'/api/agent/nodes/{node_id}', json={'name': node_name, 'mode': args.mode, 'capabilities': capabilities, 'model_catalog': catalog, 'metrics': metrics})
                    reply.raise_for_status()
                    try:
                        settings = reply.json().get('settings')
                        if isinstance(settings, dict):
                            node_settings[0] = settings
                    except ValueError:
                        pass
                except Exception as exc:
                    log.warning('Heartbeat failed: %s', type(exc).__name__)
                if not stop.is_set():
                    heartbeat_now.wait(4)

    threading.Thread(target=heartbeat_loop, daemon=True).start()
    max_workers = max(1, len(host_metrics().get('gpus') or [])) if (args.mode == 'host' and not remote) else 1
    active_lock = threading.Lock()
    active_workers: dict[str, tuple[threading.Thread, bool, int]] = {}
    slot_freed = threading.Event()
    last_control_poll = 0.0  # When a full agent last asked for a manual unload.

    def remote_lmstudio_file_residency() -> dict:
        """Who holds LM Studio's files on this remote host."""
        state: dict = {'remote': True}
        try:
            with httpx.Client(base_url=lmstudio_url, headers=lm_headers, timeout=5, trust_env=False) as client:
                _, state['lmstudio'] = lmstudio_inventory(client)
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            direct = remote_direct_state(max_age=0)
            # GCC's per-GPU llama-server instances hold their SSD files too.
            state['lmstudio'] = remote_direct_inventory(direct)[1] if direct is not None else {'status': 'offline'}
        try:
            with httpx.Client(base_url=llamacpp_url, headers=llamacpp_headers, timeout=30, trust_env=False) as client:
                _, router = llamacpp_inventory(client)
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            router = {'status': 'offline'}
        state['llamacpp'] = router
        return state

    def execute_claimed_job(job: dict):
        gpu_label = f" on GPU {job['assigned_gpu_index']}" if job.get('assigned_gpu_index') is not None else ''
        log.info('Executing %s job %s%s', job['model'], job['id'], gpu_label)
        with httpx.Client(base_url=api, headers=headers, timeout=10) as worker_central:
            # Closures bind this worker's job/event via defaults so lease renewals stay isolated per job.
            def send(client, cancel_event=None, *, _job=job, **updates):
                payload = {'node_id': node_id, 'attempt_id': _job['attempt_id'], 'progress': 0, **updates}
                while not stop.is_set() and not (cancel_event and cancel_event.is_set()):
                    try:
                        result = client.post(f"/api/agent/jobs/{_job['id']}/report", json=payload)
                        if result.status_code == 409:
                            raise ExecutionUncertain('Execution attempt no longer accepted by central API')
                        result.raise_for_status()
                        return result.json()
                    except httpx.HTTPError:
                        stop.wait(2)
                raise ExecutionUncertain('Agent stopping')

            def report(**updates):
                return send(worker_central, **updates)

            pulse_stop = threading.Event()
            def pulse(stop_event=pulse_stop, send=send):
                # Independent lease renewals cover model loading and prefill.
                with httpx.Client(base_url=api, headers=headers, timeout=10) as pulse_client:
                    while not stop_event.wait(5):
                        try:
                            send(pulse_client, cancel_event=stop_event, status='running')
                        except ExecutionUncertain:
                            return

            pulse_thread = threading.Thread(target=pulse, daemon=True)
            pulse_thread.start()
            try:
                if args.mode == 'demo' and job['model'] == 'demo.progress':
                    for step in range(1, job['steps'] + 1):
                        time.sleep(0.5)
                        ack = report(status='running', progress=step / job['steps'] * 100)
                        if ack.get('status') == 'cancelling':
                            report(status='cancelled', message='Agent 已停止模擬工作。')
                            break
                    else:
                        report(status='completed', progress=100, message='模擬任務完成。', result={'simulated':True, 'steps':job['steps']})
                elif args.mode == 'host' and job.get('parameters', {}).get('storage_delete'):
                    entry = job['parameters']['storage_delete']
                    ack = report(status='running', runtime_state={'phase': 'delete'}, message='正在刪除磁碟模型檔案。')
                    if ack.get('status') == 'cancelling':
                        report(status='cancelled', message='刪除尚未執行，已取消。')
                        return
                    if entry['kind'] == 'ollama':
                        with httpx.Client(base_url=ollama_url, timeout=30, trust_env=not remote) as runtime:
                            require_idle('ollama', {'ollama': resident_ollama(runtime)})
                            try:
                                response = runtime.request('DELETE', '/api/delete', json={'model': entry['name']})
                                response.raise_for_status()
                            except httpx.RequestError as exc:
                                raise ExecutionUncertain('Ollama deletion response lost; verify installed models.') from exc
                        result = {'deleted': entry['name'], 'shared_blobs': True}
                    elif remote:
                        if entry['provider'] == 'lmstudio':
                            idle_metrics = remote_lmstudio_file_residency()
                        else:
                            with httpx.Client(base_url=comfyui_url, timeout=5, trust_env=False) as client:
                                runtime_state = comfyui_snapshot(client)
                                loaded = comfyui_loaded_models_telemetry(client)
                                runtime_state['loaded_models_telemetry'] = 'online' if loaded is not None else 'unavailable'
                                runtime_state['loaded_models'] = loaded
                            idle_metrics = {entry['provider']: runtime_state}
                        require_idle(entry['provider'], idle_metrics)
                        try:
                            response = worker_central.post(f"/api/agent/jobs/{job['id']}/storage-delete",
                                json={'node_id': node_id, 'attempt_id': job['attempt_id'], 'progress': 0}, timeout=35)
                            response.raise_for_status()
                            result = response.json()
                        except httpx.HTTPStatusError as exc:
                            if exc.response.status_code >= 500:
                                raise ExecutionUncertain('Remote deletion could not be confirmed; refresh storage inventory.') from exc
                            raise
                        except httpx.RequestError as exc:
                            raise ExecutionUncertain('Remote deletion response lost; refresh storage inventory.') from exc
                    else:
                        if entry['provider'] == 'lmstudio':
                            try:
                                with httpx.Client(base_url=lmstudio_url, headers=lm_headers, timeout=5) as client:
                                    _, runtime_state = lmstudio_inventory(client)
                            except (httpx.HTTPError, ValueError, KeyError, TypeError):
                                if not llama_manager.is_available():
                                    raise RuntimeError('Cannot confirm local model residency; nothing deleted.') from None
                                runtime_state = {'loaded_models_status': 'online', 'loaded_models': llama_manager.loaded_models()}
                            if llama_manager.loaded_models():
                                raise RuntimeError('Unload agent-managed models before deleting files.')
                        else:
                            with httpx.Client(base_url=comfyui_url, timeout=5) as client:
                                runtime_state = comfyui_snapshot(client)
                                loaded = comfyui_loaded_models_telemetry(client)
                                runtime_state['loaded_models_telemetry'] = 'online' if loaded is not None else 'unavailable'
                                runtime_state['loaded_models'] = loaded
                        require_idle(entry['provider'], {entry['provider']: runtime_state})
                        result = delete_file(entry['id'])
                    storage_dirty.set()
                    report(status='completed', progress=100, result=result, message='磁碟模型已刪除；等待重新整理容量。')
                elif args.mode == 'host' and job.get('parameters', {}).get('resource_recovery'):
                    execute_resource_recovery(job, report, manager=llama_manager,
                        comfyui_url=comfyui_url, collect_metrics=host_metrics, remote=remote)
                elif args.mode == 'host' and not remote and job['model'].startswith(('dkol:', 'dkol.asr:')):
                    def upload_dkol_artifact(raw_bytes, filename, mime_type, _job=job):
                        response = worker_central.post(f"/api/agent/jobs/{_job['id']}/artifacts", json={
                            'node_id': node_id, 'attempt_id': _job['attempt_id'], 'filename': filename,
                            'mime_type': mime_type, 'data_base64': base64.b64encode(raw_bytes).decode('ascii')}, timeout=60)
                        response.raise_for_status()
                        return response.json()
                    dkol_runtime.execute(job, report, upload_dkol_artifact, stop=stop)
                elif args.mode == 'host' and remote and job['model'] == tts_remote.MODEL:
                    def upload_tts_artifact(raw_bytes, filename, mime_type, _job=job):
                        response = worker_central.post(f"/api/agent/jobs/{_job['id']}/artifacts", json={
                            'node_id': node_id, 'attempt_id': _job['attempt_id'], 'filename': filename,
                            'mime_type': mime_type, 'data_base64': base64.b64encode(raw_bytes).decode('ascii')}, timeout=60)
                        response.raise_for_status()
                        return response.json()
                    tts_remote.execute(node_id, job, report, upload_tts_artifact, stop=stop)
                elif args.mode == 'host' and job['model'].startswith('ollama:'):
                    with httpx.Client(base_url=ollama_url, timeout=httpx.Timeout(30, connect=5), trust_env=not remote) as runtime:
                        if job.get('parameters', {}).get('model_action'):
                            control_ollama(runtime, job, report)
                        elif job.get('parameters', {}).get('task_type') == 'embedding':
                            maybe_handoff_vram('ollama', ollama_url=ollama_url, comfyui_url=comfyui_url, remote=remote, report=report)
                            embed_ollama(runtime, job, report)
                        else:
                            maybe_handoff_vram('ollama', ollama_url=ollama_url, comfyui_url=comfyui_url, remote=remote, report=report)
                            live_metrics = None if remote else host_metrics()
                            generate_ollama(runtime, job, report, host_metrics_snapshot=live_metrics)
                elif (args.mode == 'host' and remote and job['model'].startswith(('lmstudio:', 'llamacpp:'))
                      and job.get('assigned_gpu_index') is not None
                      and isinstance((job.get('scheduler_decision') or {}).get('replica_load_config'), dict)):
                    generate_remote_replica(job, report)
                elif args.mode == 'host' and not remote and job['model'].startswith('lmstudio:') and job.get('assigned_gpu_index') is not None:
                    generate_direct_llama_replica(
                        llama_manager, job, report,
                        host_metrics_snapshot=host_metrics(), on_model_loaded=request_immediate_heartbeat,
                    )
                elif args.mode == 'host' and job['model'].startswith('lmstudio:'):
                    model_name = job['model'].split(':', 1)[1]
                    params = job.get('parameters') or {}
                    # Free idle replicas only before a cold shared load (it plans across all GPUs); next to a
                    # warm shared process they keep serving the other GPUs.
                    if (
                        not remote and not params.get('model_action')
                        and llama_manager.get_instance(model_name) is None
                        and llama_manager.unload_replicas()
                    ):
                        request_immediate_heartbeat()
                    live_metrics = None if remote else host_metrics()
                    gpu_indices = [] if remote else [g['index'] for g in (live_metrics or {}).get('gpus', []) if isinstance(g.get('index'), int)]
                    with httpx.Client(base_url=lmstudio_url, headers=lm_headers, timeout=httpx.Timeout(180, connect=5), trust_env=not remote) as studio:
                        if job.get('parameters', {}).get('model_action'):
                            action_name = job['parameters']['model_action']
                            if remote and _lmstudio_app_online(studio):
                                control_lmstudio(studio, job, report)
                            elif remote:
                                control_remote_direct(job, report)
                            elif action_name == 'unload':
                                if llama_manager.has_instance(model_name):
                                    control_direct_llama(llama_manager, {}, job, report, available_gpu_indices=gpu_indices)
                                else:
                                    control_lmstudio(studio, job, report, lmstudio_url=lmstudio_url, available_gpu_indices=gpu_indices)
                            elif _lmstudio_app_online(studio):
                                if action_name == 'load':
                                    llama_manager.unload_replicas()
                                if action_name == 'load' and llama_manager.has_instance(model_name):
                                    llama_manager.unload(model_name, force=True)
                                control_lmstudio(studio, job, report, lmstudio_url=lmstudio_url, available_gpu_indices=gpu_indices)
                            else:
                                _, disk_index, _ = discover_disk_lmstudio_models()
                                control_direct_llama(llama_manager, disk_index, job, report, available_gpu_indices=gpu_indices)
                        elif job.get('parameters', {}).get('task_type') == 'embedding':
                            maybe_handoff_vram('lmstudio', ollama_url=ollama_url, comfyui_url=comfyui_url, remote=remote, report=report)
                            if remote and not _lmstudio_app_online(studio):
                                direct_client, direct_job, direct_runtime = remote_direct_runtime(job, httpx.Timeout(180, connect=5))
                                with direct_client:
                                    embed_openai_compat(direct_client, direct_job, report, runtime_name=direct_runtime)
                            elif not remote and (llama_manager.has_instance(model_name) or not _lmstudio_app_online(studio)):
                                # Same fallback as chat: without it, a host whose LM Studio app is down
                                # failed every embedding to connect and left it `unknown`, holding the slot.
                                embed_direct_llama(llama_manager, {}, job, report, available_gpu_indices=gpu_indices)
                            else:
                                embed_openai_compat(studio, job, report, runtime_name='lmstudio')
                        else:
                            maybe_handoff_vram('lmstudio', ollama_url=ollama_url, comfyui_url=comfyui_url, remote=remote, report=report)
                            def _free_idle_comfy_on_oom() -> bool:
                                res = maybe_handoff_vram(
                                    'lmstudio',
                                    ollama_url=ollama_url,
                                    comfyui_url=comfyui_url,
                                    remote=remote,
                                    report=report,
                                    force_on_pressure=True,
                                )
                                return bool(res.get('comfyui_freed'))

                            if remote and _lmstudio_app_online(studio):
                                generate_lmstudio(studio, job, report)
                            elif remote:
                                direct_client, direct_job, direct_runtime = remote_direct_runtime(job, httpx.Timeout(180, connect=5))
                                with direct_client:
                                    generate_openai_compat(direct_client, direct_job, report, runtime_name=direct_runtime)
                            elif llama_manager.has_instance(model_name):
                                generate_direct_llama(
                                    llama_manager,
                                    {},
                                    job,
                                    report,
                                    available_gpu_indices=gpu_indices,
                                    host_metrics_snapshot=live_metrics,
                                    on_model_reloaded=request_immediate_heartbeat,
                                    on_vram_oom_free=_free_idle_comfy_on_oom,
                                )
                            elif _lmstudio_app_online(studio):
                                generate_lmstudio(studio, job, report)
                            else:
                                _, disk_index, _ = discover_disk_lmstudio_models()
                                generate_direct_llama(
                                    llama_manager,
                                    disk_index,
                                    job,
                                    report,
                                    available_gpu_indices=gpu_indices,
                                    host_metrics_snapshot=live_metrics,
                                    on_model_reloaded=request_immediate_heartbeat,
                                    on_vram_oom_free=_free_idle_comfy_on_oom,
                                )
                elif args.mode == 'host' and job['model'].startswith('mlx:'):
                    if not mlx_model or job['model'] != f'mlx:{mlx_model}':
                        raise ValueError('MLX model not configured on this host')
                    action = (job.get('parameters') or {}).get('model_action')
                    if action:
                        if not manager or action not in ('load', 'unload'):
                            raise RuntimeError('MLX control unavailable')
                        try:
                            if action == 'load':
                                manager.load(stop)
                            else:
                                manager.unload()
                        except (OSError, ValueError, httpx.HTTPError) as exc:
                            raise RuntimeError(str(exc)) from exc
                        report(status='completed', progress=100, message=f'MLX {action} completed',
                               result={'runtime': 'mlx', 'model': mlx_model, 'model_action': action,
                                       'loaded': manager.ready})
                    else:
                        with httpx.Client(base_url=mlx_url, timeout=httpx.Timeout(180, connect=5), trust_env=False) as runtime:
                            generate_openai_compat(runtime, job, report, runtime_name='mlx')
                elif args.mode == 'host' and job['model'].startswith('vllm:'):
                    maybe_handoff_vram('vllm', ollama_url=ollama_url, comfyui_url=comfyui_url, remote=remote, report=report)
                    with httpx.Client(base_url=vllm_url, headers=vllm_headers, timeout=httpx.Timeout(180, connect=5), trust_env=not remote) as vllm_runtime:
                        if job.get('parameters', {}).get('task_type') == 'embedding':
                            embed_openai_compat(vllm_runtime, job, report, runtime_name='vllm')
                        else:
                            generate_openai_compat(vllm_runtime, job, report, runtime_name='vllm')
                elif args.mode == 'host' and job['model'].startswith('llamacpp:'):
                    maybe_handoff_vram('llamacpp', ollama_url=ollama_url, comfyui_url=comfyui_url, remote=remote, report=report)
                    with httpx.Client(base_url=llamacpp_url, headers=llamacpp_headers, timeout=httpx.Timeout(180, connect=5), trust_env=not remote) as llamacpp_runtime:
                        if job.get('parameters', {}).get('task_type') == 'embedding':
                            embed_openai_compat(llamacpp_runtime, job, report, runtime_name='llamacpp')
                        else:
                            generate_openai_compat(llamacpp_runtime, job, report, runtime_name='llamacpp')
                elif args.mode == 'host' and job['model'].startswith('comfyui:'):
                    live_metrics = None if remote else host_metrics()
                    with httpx.Client(base_url=comfyui_url, timeout=httpx.Timeout(180, connect=5), trust_env=not remote) as comfy:
                        if job.get('parameters', {}).get('model_action'):
                            control_comfyui(
                                comfy,
                                job,
                                report,
                                host_metrics_snapshot=live_metrics,
                                llama_manager=None if remote else llama_manager,
                                ollama_url=ollama_url,
                                remote=remote,
                                on_model_evicted=request_immediate_heartbeat,
                            )
                        else:
                            handoff = maybe_handoff_vram(
                                'comfyui',
                                ollama_url=ollama_url,
                                comfyui_url=comfyui_url,
                                remote=remote,
                                report=report,
                                llama_manager=None if remote else llama_manager,
                            )
                            if handoff.get('performed'):
                                request_immediate_heartbeat()
                                live_metrics = None if remote else host_metrics()

                            def upload_artifact(raw_bytes: bytes, filename: str, mime_type: str, _job=job) -> dict:
                                res = worker_central.post(
                                    f"/api/agent/jobs/{_job['id']}/artifacts",
                                    json={
                                        'node_id': node_id,
                                        'attempt_id': _job['attempt_id'],
                                        'filename': filename,
                                        'mime_type': mime_type,
                                        'data_base64': base64.b64encode(raw_bytes).decode('ascii'),
                                    },
                                    timeout=60,
                                )
                                res.raise_for_status()
                                return res.json()

                            generate_comfyui(
                                comfy,
                                job,
                                report,
                                upload_artifact=upload_artifact,
                                host_metrics_snapshot=live_metrics,
                                llama_manager=None if remote else llama_manager,
                                ollama_url=ollama_url,
                                remote=remote,
                                on_model_evicted=request_immediate_heartbeat,
                            )
                else:
                    report(status='failed', message='Agent 不支援此執行器。')
            except ExecutionUncertain as exc:
                # Stop the lease pulse before recording unknown. A late pulse
                # must never turn an uncertain execution back into running.
                _stop_pulse(pulse_stop, pulse_thread)
                try:
                    report(status='unknown', message=str(exc)[:1900])
                except ExecutionUncertain:
                    pass
            except (httpx.HTTPStatusError, RuntimeError, KeyError, ValueError, OSError, subprocess.SubprocessError) as exc:
                _stop_pulse(pulse_stop, pulse_thread)
                try:
                    if isinstance(exc, MtpPrerequisiteError):
                        report(
                            status='failed',
                            message=_format_agent_error(exc),
                            runtime_state={'phase': 'failed', 'mtp_prerequisite': exc.prerequisite, 'client_error': True},
                        )
                    elif _is_context_overflow_exception(exc):
                        report(
                            status='failed',
                            message=_format_agent_error(exc),
                            runtime_state={
                                'phase': 'failed',
                                'error_code': 'context_length_exceeded',
                                'client_error': True,
                            },
                        )
                    elif isinstance(exc, EndpointUnreachable):
                        report(
                            status='failed',
                            message=_format_agent_error(exc),
                            runtime_state={'phase': 'failed', 'error_code': 'endpoint_unreachable'},
                        )
                    elif is_comfyui_client_error(exc):
                        report(
                            status='failed',
                            message=_format_agent_error(exc),
                            runtime_state={
                                'phase': 'failed',
                                'error_code': 'invalid_workflow',
                                'client_error': True,
                            },
                        )
                    else:
                        report(status='failed', message=_format_agent_error(exc))
                except ExecutionUncertain:
                    pass
            except Exception as exc:
                # Never strand the attempt as running because of an unexpected executor bug.
                _stop_pulse(pulse_stop, pulse_thread)
                log.exception('Unexpected error executing job %s', job.get('id'))
                _safe_report(report, status='failed', message=f'執行器發生未預期錯誤：{type(exc).__name__}: {str(exc)[:400]}')
            finally:
                pulse_stop.set()
                pulse_thread.join(timeout=15)
                if job['model'].startswith(('dkol:', 'dkol.asr:')) or (job.get('parameters') or {}).get('model_action') or (job.get('parameters') or {}).get('resource_recovery'):
                    request_immediate_heartbeat()

    def run_worker_entry(job: dict):
        try:
            execute_claimed_job(job)
        finally:
            with active_lock:
                active_workers.pop(job['id'], None)
            slot_freed.set()

    log.info('Agent %s started in %s mode (max_workers=%d)', node_id, args.mode, max_workers)
    try:
        with httpx.Client(base_url=api, headers=headers, timeout=10) as central:
            while not stop.is_set():
                try:
                    with active_lock:
                        for jid in [k for k, (th, _, _) in active_workers.items() if not th.is_alive()]:
                            active_workers.pop(jid, None)
                        has_exclusive = any(excl for _, excl, _ in active_workers.values())
                        batch_cap = max((cap for _, _, cap in active_workers.values()), default=1)
                        # Replica requests (cap 0) run on their own GPUs; the scheduler bounds them per GPU.
                        busy_count = sum(1 for _, _, cap in active_workers.values() if cap != 0)
                    effective_limit = max(max_workers, batch_cap)
                    controls_only = has_exclusive or busy_count >= effective_limit
                    if controls_only:
                        # No slot for inference, but a manual unload needs none: keep asking for those.
                        if time.monotonic() - last_control_poll < 2.0:
                            slot_freed.wait(0.5)
                            slot_freed.clear()
                            continue
                        last_control_poll = time.monotonic()

                    response = central.post(f'/api/agent/nodes/{node_id}/claim',
                                            headers={'X-GCC-Claim': 'manual-unload'} if controls_only else None)
                    response.raise_for_status()
                    job = response.json()['job']
                    if not job and controls_only:
                        slot_freed.wait(0.5)
                        slot_freed.clear()
                        continue
                    if not job:
                        if busy_count == 0 and args.mode == 'host' and not remote:
                            if llama_manager.unload_replicas(idle_after_s=120):
                                request_immediate_heartbeat()
                            try:
                                revert_idle_s = float(os.getenv('GCC_ADAPTIVE_REVERT_IDLE_S', '180'))
                            except ValueError:
                                revert_idle_s = 180.0
                            if revert_idle_s > 0 and llama_manager.revert_idle_adapted(idle_after_s=revert_idle_s):
                                request_immediate_heartbeat()
                        slot_freed.wait(1)
                        slot_freed.clear()
                        continue

                    sched_dec = job.get('scheduler_decision') if isinstance(job.get('scheduler_decision'), dict) else {}
                    raw_llm_slots = sched_dec.get('concurrent_llm_slots')
                    llm_slots = raw_llm_slots if isinstance(raw_llm_slots, int) and not isinstance(raw_llm_slots, bool) and raw_llm_slots > 1 else 1
                    is_exclusive = (job.get('assigned_gpu_index') is None) and (llm_slots <= 1)
                    if job.get('assigned_gpu_index') is not None and str(job.get('model') or '').startswith(('lmstudio:', 'llamacpp:')):
                        llm_slots = 0
                    if sched_dec.get('manual_unload') is True:
                        # Runs beside inference on other models; it takes no worker slot.
                        is_exclusive, llm_slots = False, 0
                    elif sched_dec.get('shares_host') is True:
                        # Router or GPU-pinned shared instance on a remote multi-GPU host: the scheduler already
                        # bounded what may run beside it, so it neither locks the host nor takes the one worker slot.
                        is_exclusive, llm_slots = False, 0
                    if remote and job.get('model') == tts_remote.MODEL:
                        is_exclusive, llm_slots = False, 0  # Runs in its own service; the scheduler bounds it per GPU.
                    worker_thread = threading.Thread(
                        target=run_worker_entry,
                        args=(job,),
                        name=f"gcc-job-{job['id'][:8]}",
                        daemon=True,
                    )
                    with active_lock:
                        active_workers[job['id']] = (worker_thread, is_exclusive, llm_slots)
                    worker_thread.start()
                except httpx.HTTPError as exc:
                    log.warning('Polling failed: %s', type(exc).__name__)
                    stop.wait(3)
    except KeyboardInterrupt:
        stop.set()
    finally:
        stop.set()
        with active_lock:
            remaining = [th for th, _, _ in active_workers.values()]
        for th in remaining:
            th.join(timeout=60)
        if manager:
            try:
                manager.unload()
            except Exception:
                log.exception('Failed to unload MLX manager during shutdown')
        try:
            llama_manager.shutdown_all()
        except Exception:
            log.exception('Failed to shutdown llama manager during shutdown')


if __name__ == '__main__':
    main()
