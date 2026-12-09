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

import httpx
from .local_runtime import (
    LocalLlamaManager,
    control_direct_llama,
    discover_disk_comfyui_snapshot,
    discover_disk_lmstudio_models,
    generate_direct_llama,
)
from .openai_runtimes import (
    embed_openai_compat,
    generate_openai_compat,
    llamacpp_inventory,
    vllm_inventory,
)
from .placement import attach_gpu_other_processes, collect_gpu_processes, merge_comfyui_active_models
from .platform_telemetry import collect_host_metrics
from .runtimes import discover_ollama, resident_ollama, control_ollama, generate_ollama, embed_ollama, ExecutionUncertain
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
from .vram_handoff import handoff_enabled, maybe_handoff_vram
from .model_storage import inventory as storage_inventory, delete_file, require_idle
from .resource_recovery import execute_resource_recovery, is_local_runtime_url
from . import dkol_runtime
from .runtime_autostart import LocalAutostart

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
log = logging.getLogger('agent')

host_metrics = collect_host_metrics

# httpx logs every request at INFO; with ~1 s claim polling this floods journald/syslog.
logging.getLogger('httpx').setLevel(logging.WARNING)
logging.getLogger('httpcore').setLevel(logging.WARNING)

def _format_agent_error(exc: Exception) -> str:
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
            if any(k in low for k in ('out of memory', 'unable to allocate', 'insufficient memory', 'not enough memory')):
                return '顯存不足，無法載入模型。請先卸載其他模型後再試。'
            return f'推論服務回應錯誤（HTTP {status_code}）：{detail[:240]}' if status_code else detail[:240]
        return f'推論服務回應錯誤（HTTP {status_code}）。' if status_code else '推論服務回應錯誤。'
    if isinstance(exc, RuntimeError):
        text = str(exc).strip()
        return text[:500] if text else '模型操作失敗。'
    return f'推論服務回應異常：{str(exc)[:300]}'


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
    vllm_url = os.getenv('VLLM_URL', 'http://127.0.0.1:8000').rstrip('/')
    llamacpp_url = os.getenv('LLAMACPP_URL', 'http://127.0.0.1:8080').rstrip('/')
    lm_headers = {'Authorization': 'Bearer ' + os.environ['LMSTUDIO_API_TOKEN']} if os.getenv('LMSTUDIO_API_TOKEN') else {}
    vllm_headers = {'Authorization': 'Bearer ' + os.environ['VLLM_API_KEY']} if os.getenv('VLLM_API_KEY') else {}
    llamacpp_headers = {'Authorization': 'Bearer ' + os.environ['LLAMACPP_API_KEY']} if os.getenv('LLAMACPP_API_KEY') else {}
    llama_manager = LocalLlamaManager()
    atexit.register(llama_manager.shutdown_all)
    # Remote workers never start runtimes; the central API does that over SSH.
    autostart = None if remote else LocalAutostart({'lmstudio': lmstudio_url, 'ollama': ollama_url})
    node_settings = [None]

    def _handle_signal(_signum, _frame):
        stop.set()
        heartbeat_now.set()
        llama_manager.shutdown_all()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _handle_signal)
        except (ValueError, OSError, AttributeError):
            pass

    def _lmstudio_app_online(studio_client: httpx.Client) -> bool:
        try:
            res = studio_client.get('/api/v1/models', timeout=2.0)
            res.raise_for_status()
            return isinstance(res.json().get('models'), list)
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return False

    def heartbeat_loop():
        with ExitStack() as stack:
            central = stack.enter_context(httpx.Client(base_url=api, headers=headers, timeout=10))
            runtime = stack.enter_context(httpx.Client(base_url=ollama_url, timeout=3, trust_env=not remote))
            studio = stack.enter_context(httpx.Client(base_url=lmstudio_url, headers=lm_headers, timeout=3, trust_env=not remote))
            comfy = stack.enter_context(httpx.Client(base_url=comfyui_url, timeout=2, trust_env=not remote))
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
                            'catalog_source': 'disk',
                            'models_dir': models_dir,
                            'models': len(disk_catalog),
                            'gpu_placement_supported': True,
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
                        gpu_indices = [g['index'] for g in metrics['gpus'] if isinstance(g.get('index'), int)]
                        nvidia_gpus = [g for g in metrics['gpus'] if g.get('vendor', 'nvidia') == 'nvidia']
                        gpu_processes = collect_gpu_processes(nvidia_gpus) if (sys.platform == 'linux' and nvidia_gpus) else {}
                        ollama_matched = set()
                        studio_matched = set()
                        ollama_future = pool.submit(ollama_info, gpu_processes, ollama_matched)
                        studio_future = pool.submit(studio_info, gpu_indices, gpu_processes, studio_matched)
                        comfy_future = pool.submit(comfy_info)
                        vllm_future = pool.submit(vllm_info)
                        llamacpp_future = pool.submit(llamacpp_info)
                        ollama_catalog, metrics['ollama'] = ollama_future.result()
                        studio_catalog, metrics['lmstudio'] = studio_future.result()
                        comfy_catalog, metrics['comfyui'] = comfy_future.result()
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
                        catalog = ollama_catalog + studio_catalog + comfy_catalog + vllm_catalog + llamacpp_catalog
                        if not remote:
                            if storage_dirty.is_set() or time.monotonic() - storage_sampled > 60:
                                storage_dirty.clear()
                                storage_cache = storage_inventory()
                                storage_sampled = time.monotonic()
                            metrics['model_storage'] = storage_cache
                        capabilities = [
                            m['id'] for m in catalog
                            if m.get('model_type', 'llm') == 'llm'
                            and (m['runtime'] != 'lmstudio' or metrics['lmstudio'].get('status') == 'online')
                            and (m['runtime'] != 'vllm' or metrics['vllm'].get('status') == 'online')
                            and (m['runtime'] != 'llamacpp' or metrics['llamacpp'].get('status') == 'online')
                        ] + ['ollama.model_control', 'storage.delete']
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
                        metrics['dkol'] = {'status': 'online' if dkol_cache['models'] else 'offline', 'models': len(dkol_cache['models'])}
                        comfy_metrics = metrics.get('comfyui') or {}
                        metrics['resource_recovery'] = {
                            'supported': True,
                            'managed_models': ['lmstudio:' + m['name'] for m in llama_manager.loaded_models()],
                            'comfyui_cache': is_local_runtime_url(comfyui_url) and bool(comfy_metrics.get('loaded_models') or comfy_metrics.get('active_models') or any(
                                (d.get('torch_vram_total') or 0) > 0 for d in comfy_metrics.get('devices') or [])),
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
    active_workers: dict[str, tuple[threading.Thread, bool]] = {}
    slot_freed = threading.Event()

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
                            with httpx.Client(base_url=lmstudio_url, headers=lm_headers, timeout=5, trust_env=False) as client:
                                _, runtime_state = lmstudio_inventory(client)
                        else:
                            with httpx.Client(base_url=comfyui_url, timeout=5, trust_env=False) as client:
                                runtime_state = comfyui_snapshot(client)
                                loaded = comfyui_loaded_models_telemetry(client)
                                runtime_state['loaded_models_telemetry'] = 'online' if loaded is not None else 'unavailable'
                                runtime_state['loaded_models'] = loaded
                        require_idle(entry['provider'], {entry['provider']: runtime_state})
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
                elif args.mode == 'host' and not remote and job['model'].startswith('dkol:'):
                    def upload_dkol_artifact(raw_bytes, filename, mime_type, _job=job):
                        response = worker_central.post(f"/api/agent/jobs/{_job['id']}/artifacts", json={
                            'node_id': node_id, 'attempt_id': _job['attempt_id'], 'filename': filename,
                            'mime_type': mime_type, 'data_base64': base64.b64encode(raw_bytes).decode('ascii')}, timeout=60)
                        response.raise_for_status()
                        return response.json()
                    dkol_runtime.execute(job, report, upload_dkol_artifact, stop=stop)
                elif args.mode == 'host' and job['model'].startswith('ollama:'):
                    with httpx.Client(base_url=ollama_url, timeout=httpx.Timeout(30, connect=5), trust_env=not remote) as runtime:
                        if job.get('parameters', {}).get('model_action'):
                            control_ollama(runtime, job, report)
                        elif job.get('parameters', {}).get('task_type') == 'embedding':
                            maybe_handoff_vram('ollama', ollama_url=ollama_url, comfyui_url=comfyui_url, remote=remote, report=report)
                            embed_ollama(runtime, job, report)
                        else:
                            maybe_handoff_vram('ollama', ollama_url=ollama_url, comfyui_url=comfyui_url, remote=remote, report=report)
                            generate_ollama(runtime, job, report)
                elif args.mode == 'host' and job['model'].startswith('lmstudio:'):
                    model_name = job['model'].split(':', 1)[1]
                    gpu_indices = [] if remote else [g['index'] for g in host_metrics()['gpus'] if isinstance(g.get('index'), int)]
                    with httpx.Client(base_url=lmstudio_url, headers=lm_headers, timeout=httpx.Timeout(180, connect=5), trust_env=not remote) as studio:
                        if job.get('parameters', {}).get('model_action'):
                            action_name = job['parameters']['model_action']
                            if remote:
                                control_lmstudio(studio, job, report)
                            elif action_name == 'unload':
                                if llama_manager.has_instance(model_name):
                                    control_direct_llama(llama_manager, {}, job, report, available_gpu_indices=gpu_indices)
                                else:
                                    control_lmstudio(studio, job, report, lmstudio_url=lmstudio_url, available_gpu_indices=gpu_indices)
                            elif _lmstudio_app_online(studio):
                                if action_name == 'load' and llama_manager.has_instance(model_name):
                                    llama_manager.unload(model_name)
                                control_lmstudio(studio, job, report, lmstudio_url=lmstudio_url, available_gpu_indices=gpu_indices)
                            else:
                                _, disk_index, _ = discover_disk_lmstudio_models()
                                control_direct_llama(llama_manager, disk_index, job, report, available_gpu_indices=gpu_indices)
                        elif job.get('parameters', {}).get('task_type') == 'embedding':
                            maybe_handoff_vram('lmstudio', ollama_url=ollama_url, comfyui_url=comfyui_url, remote=remote, report=report)
                            embed_openai_compat(studio, job, report, runtime_name='lmstudio')
                        else:
                            maybe_handoff_vram('lmstudio', ollama_url=ollama_url, comfyui_url=comfyui_url, remote=remote, report=report)
                            if remote:
                                generate_lmstudio(studio, job, report)
                            elif llama_manager.has_instance(model_name):
                                generate_direct_llama(llama_manager, {}, job, report, available_gpu_indices=gpu_indices)
                            elif _lmstudio_app_online(studio):
                                generate_lmstudio(studio, job, report)
                            else:
                                _, disk_index, _ = discover_disk_lmstudio_models()
                                generate_direct_llama(llama_manager, disk_index, job, report, available_gpu_indices=gpu_indices)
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
                    with httpx.Client(base_url=comfyui_url, timeout=httpx.Timeout(180, connect=5), trust_env=not remote) as comfy:
                        if job.get('parameters', {}).get('model_action'):
                            control_comfyui(comfy, job, report)
                        else:
                            maybe_handoff_vram('comfyui', ollama_url=ollama_url, comfyui_url=comfyui_url, remote=remote, report=report)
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

                            generate_comfyui(comfy, job, report, upload_artifact=upload_artifact)
                else:
                    report(status='failed', message='Agent 不支援此執行器。')
            except ExecutionUncertain as exc:
                # Stop the lease pulse before recording unknown. A late pulse
                # must never turn an uncertain execution back into running.
                pulse_stop.set()
                pulse_thread.join(timeout=15)
                try:
                    report(status='unknown', message=str(exc))
                except ExecutionUncertain:
                    pass
            except (httpx.HTTPStatusError, RuntimeError, KeyError, ValueError, OSError, subprocess.SubprocessError) as exc:
                try:
                    report(status='failed', message=_format_agent_error(exc))
                except ExecutionUncertain:
                    pass
            finally:
                pulse_stop.set()
                pulse_thread.join(timeout=15)
                if (job.get('parameters') or {}).get('model_action') or (job.get('parameters') or {}).get('resource_recovery'):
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
                        for jid in [k for k, (th, _) in active_workers.items() if not th.is_alive()]:
                            active_workers.pop(jid, None)
                        has_exclusive = any(excl for _, excl in active_workers.values())
                        busy_count = len(active_workers)
                    if has_exclusive or busy_count >= max_workers:
                        slot_freed.wait(0.5)
                        slot_freed.clear()
                        continue

                    response = central.post(f'/api/agent/nodes/{node_id}/claim')
                    response.raise_for_status()
                    job = response.json()['job']
                    if not job:
                        slot_freed.wait(1)
                        slot_freed.clear()
                        continue

                    is_exclusive = job.get('assigned_gpu_index') is None
                    worker_thread = threading.Thread(
                        target=run_worker_entry,
                        args=(job,),
                        name=f"gcc-job-{job['id'][:8]}",
                        daemon=True,
                    )
                    with active_lock:
                        active_workers[job['id']] = (worker_thread, is_exclusive)
                    worker_thread.start()
                except httpx.HTTPError as exc:
                    log.warning('Polling failed: %s', type(exc).__name__)
                    stop.wait(3)
    except KeyboardInterrupt:
        stop.set()
    finally:
        stop.set()
        with active_lock:
            remaining = [th for th, _ in active_workers.values()]
        for th in remaining:
            th.join(timeout=60)
        llama_manager.shutdown_all()


if __name__ == '__main__':
    main()
