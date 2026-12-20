"""Native host telemetry and real Ollama execution; demo is opt-in."""
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
import argparse
import atexit
import base64
import logging
import json
import os
import signal
import socket
import sys
import threading
import time

import httpx
from .mlx_manager import MlxManager, resolve_mlx_port
from .local_runtime import (
    LocalLlamaManager,
    control_direct_llama,
    discover_disk_comfyui_snapshot,
    discover_disk_lmstudio_models,
    generate_direct_llama,
)
from .openai_runtimes import (
    generate_openai_compat,
    llamacpp_inventory,
    mlx_inventory,
    vllm_inventory,
)
from .placement import attach_gpu_other_processes, collect_gpu_processes, merge_comfyui_active_models
from .platform_telemetry import collect_host_metrics
from .runtimes import discover_ollama, resident_ollama, control_ollama, generate_ollama, ExecutionUncertain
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
from .vram_handoff import maybe_handoff_vram

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
log = logging.getLogger('agent')

host_metrics = collect_host_metrics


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
    node_name = remote_config['name'] if remote else node_id
    stop = threading.Event()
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
    llama_manager = LocalLlamaManager()
    atexit.register(llama_manager.shutdown_all)

    def _handle_signal(_signum, _frame):
        # Never acquire locks or perform blocking child waits inside a signal handler.
        stop.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _handle_signal)
        except (ValueError, OSError, AttributeError):
            pass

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
            while not stop.is_set():
                try:
                    catalog = []
                    if args.mode == 'demo':
                        metrics = {'simulated': True, 'cpu_percent': 12, 'ram_percent': 24, 'gpus': [{'name': 'Demo GPU (simulated)', 'utilization': 35, 'memory_used_mb': 4096, 'memory_total_mb': 24576, 'temperature_c': 48, 'power_w': 90}]}
                        capabilities = ['demo.progress']
                    else:
                        metrics = {'remote': True, 'simulated': False, 'gpus': []} if remote else host_metrics()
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
                        catalog = ollama_catalog + studio_catalog + comfy_catalog + mlx_catalog + vllm_catalog + llamacpp_catalog
                        capabilities = [
                            m['id'] for m in catalog
                            if m.get('model_type', 'llm') == 'llm'
                            and (m['runtime'] != 'lmstudio' or metrics['lmstudio'].get('status') == 'online')
                            and (m['runtime'] != 'mlx' or m.get('loaded'))
                            and (m['runtime'] != 'vllm' or metrics['vllm'].get('status') == 'online')
                            and (m['runtime'] != 'llamacpp' or metrics['llamacpp'].get('status') == 'online')
                        ] + ['ollama.model_control']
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
                    capabilities, catalog = _truncate_heartbeat_lists(capabilities, catalog, limit=200)
                    central.put(f'/api/agent/nodes/{node_id}', json={'name': node_name, 'mode': args.mode, 'capabilities': capabilities, 'model_catalog': catalog, 'metrics': metrics}).raise_for_status()
                except Exception as exc:
                    log.warning('Heartbeat failed: %s', type(exc).__name__)
                stop.wait(4)

    threading.Thread(target=heartbeat_loop, daemon=True).start()
    log.info('Agent %s started in %s mode', node_id, args.mode)
    try:
        with httpx.Client(base_url=api, headers=headers, timeout=10) as central:
            while not stop.is_set():
                try:
                    response = central.post(f'/api/agent/nodes/{node_id}/claim')
                    response.raise_for_status()
                    job = response.json()['job']
                    if not job:
                        stop.wait(1)
                        continue
                    log.info('Executing %s job %s', job['model'], job['id'])

                    def send(client, cancel_event=None, **updates):
                        return _send_job_report(
                            client,
                            node_id,
                            job['id'],
                            job['attempt_id'],
                            stop,
                            cancel_event=cancel_event,
                            **updates,
                        )

                    def report(**updates):
                        return send(central, **updates)

                    pulse_stop = threading.Event()
                    def pulse():
                        # Independent lease renewals cover model loading and prefill.
                        with httpx.Client(base_url=api, headers=headers, timeout=10) as pulse_client:
                            while not pulse_stop.wait(5):
                                try:
                                    send(pulse_client, cancel_event=pulse_stop, status='running')
                                except (ExecutionUncertain, httpx.HTTPStatusError):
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
                        elif args.mode == 'host' and job['model'].startswith('ollama:'):
                            with httpx.Client(base_url=ollama_url, timeout=httpx.Timeout(30, connect=5), trust_env=not remote) as runtime:
                                if job.get('parameters', {}).get('model_action'):
                                    control_ollama(runtime, job, report)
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
                                    elif action_name == 'unload' and llama_manager.has_instance(model_name):
                                        control_direct_llama(llama_manager, {}, job, report, available_gpu_indices=gpu_indices)
                                    elif _lmstudio_app_online(studio):
                                        if action_name == 'load' and llama_manager.has_instance(model_name):
                                            llama_manager.unload(model_name)
                                        control_lmstudio(studio, job, report, lmstudio_url=lmstudio_url, available_gpu_indices=gpu_indices)
                                    else:
                                        _, disk_index, _ = discover_disk_lmstudio_models()
                                        control_direct_llama(llama_manager, disk_index, job, report, available_gpu_indices=gpu_indices)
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
                        elif args.mode == 'host' and job['model'].startswith('mlx:'):
                            if not mlx_model or job['model'] != f'mlx:{mlx_model}':
                                raise ValueError('MLX model not configured on this host')
                            action = job.get('parameters', {}).get('model_action')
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
                                generate_openai_compat(vllm_runtime, job, report, runtime_name='vllm')
                        elif args.mode == 'host' and job['model'].startswith('llamacpp:'):
                            maybe_handoff_vram('llamacpp', ollama_url=ollama_url, comfyui_url=comfyui_url, remote=remote, report=report)
                            with httpx.Client(base_url=llamacpp_url, headers=llamacpp_headers, timeout=httpx.Timeout(180, connect=5), trust_env=not remote) as llamacpp_runtime:
                                generate_openai_compat(llamacpp_runtime, job, report, runtime_name='llamacpp')
                        elif args.mode == 'host' and job['model'].startswith('comfyui:'):
                            with httpx.Client(base_url=comfyui_url, timeout=httpx.Timeout(180, connect=5), trust_env=not remote) as comfy:
                                if job.get('parameters', {}).get('model_action'):
                                    control_comfyui(comfy, job, report)
                                else:
                                    maybe_handoff_vram('comfyui', ollama_url=ollama_url, comfyui_url=comfyui_url, remote=remote, report=report)
                                    def upload_artifact(raw_bytes: bytes, filename: str, mime_type: str) -> dict:
                                        res = central.post(
                                            f"/api/agent/jobs/{job['id']}/artifacts",
                                            json={
                                                'node_id': node_id,
                                                'attempt_id': job['attempt_id'],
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
                        _stop_pulse(pulse_stop, pulse_thread)
                        _safe_report(report, status='unknown', message=str(exc)[:1900])
                    except (httpx.HTTPStatusError, RuntimeError, KeyError, ValueError) as exc:
                        _stop_pulse(pulse_stop, pulse_thread)
                        _safe_report(report, status='failed', message=f'推論服務拒絕或明確回報失敗：{str(exc)[:500]}')
                    except Exception as exc:
                        _stop_pulse(pulse_stop, pulse_thread)
                        log.exception('Unexpected error executing job %s', job.get('id'))
                        _safe_report(report, status='failed', message=f'執行器發生未預期錯誤：{type(exc).__name__}: {str(exc)[:400]}')
                    finally:
                        _stop_pulse(pulse_stop, pulse_thread)
                except httpx.HTTPError as exc:
                    log.warning('Polling failed: %s', type(exc).__name__)
                    stop.wait(3)
    except KeyboardInterrupt:
        stop.set()
    finally:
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
