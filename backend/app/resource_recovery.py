"""Execute centrally leased recovery actions with a fresh, fail-closed idle check.

No queue state lives here. Only agent-owned llama-server instances and an idle
ComfyUI cache are supported. External runtime processes are never terminated.
"""
from __future__ import annotations

import math
from urllib.parse import urlsplit
import httpx

from .runtimes import ExecutionUncertain


def is_local_runtime_url(url):
    try:
        parsed = urlsplit(url)
        return parsed.scheme in ('http', 'https') and parsed.hostname in ('127.0.0.1', 'localhost', '::1')
    except (TypeError, ValueError):
        return False


def _quiet_gpu(metrics, *, gpu_index=None):
    gpus = metrics.get('gpus') or []
    values = []
    for pos, gpu in enumerate(gpus):
        if not isinstance(gpu, dict):
            continue
        if gpu_index is not None:
            raw_idx = gpu.get('index')
            idx = raw_idx if isinstance(raw_idx, int) and not isinstance(raw_idx, bool) else pos
            if idx != gpu_index:
                continue
        value = gpu.get('utilization')
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return False
        values.append(value)
    return bool(values) and all(0 <= value <= 20 for value in values)


def _read_idle_state(client, endpoint):
    try:
        response = client.get(endpoint)
        response.raise_for_status()
        return response.json()
    except (httpx.HTTPError, ValueError) as exc:
        # Nothing was changed: release this attempt as failed, not uncertain.
        raise RuntimeError('Runtime idle state unavailable; nothing unloaded.') from exc


def _memory_snapshot(collect_metrics):
    metrics = collect_metrics()
    return {'ram_available_gb': metrics.get('ram_available_gb'),
            'vram_used_mb': [g.get('memory_used_mb') for g in metrics.get('gpus') or [] if isinstance(g, dict)]}


def execute_resource_recovery(job, report, *, manager, comfyui_url, collect_metrics, remote=False):
    params = job.get('parameters') or {}
    if remote or params.get('model_action') != 'unload':
        raise RuntimeError('Automatic recovery requires a local unload action.')
    model_id = job['model']
    raw_gpu_index = params.get('gpu_index')
    gpu_index = raw_gpu_index if isinstance(raw_gpu_index, int) and not isinstance(raw_gpu_index, bool) else None
    # Managed llama-server instances can take direct traffic, so a busy GPU defers their unload. ComfyUI's empty
    # queue is checked below and is the exact proof; GPU load may come from another process sharing the card,
    # which is when releasing the cache matters most.
    if model_id != 'comfyui:*' and not _quiet_gpu(collect_metrics(), gpu_index=gpu_index):
        raise RuntimeError('Recovery deferred: GPU activity changed or is unknown; nothing unloaded.')
    ack = report(status='running', runtime_state={'phase': 'resource_recovery'},
                 message='正在確認閒置狀態並自動釋放模型；不會執行新推論。')
    if ack.get('status') == 'cancelling':
        report(status='cancelled', message='自動調整已取消，沒有卸載模型。')
        return
    if model_id == 'comfyui:*':
        if not is_local_runtime_url(comfyui_url):
            raise RuntimeError('Automatic cache recovery is restricted to loopback services.')
        with httpx.Client(base_url=comfyui_url, timeout=15, trust_env=False) as client:
            before = _memory_snapshot(collect_metrics)
            queue = _read_idle_state(client, '/queue')
            if (not isinstance(queue, dict) or not isinstance(queue.get('queue_running'), list)
                    or not isinstance(queue.get('queue_pending'), list)
                    or queue['queue_running'] or queue['queue_pending']):
                raise RuntimeError('ComfyUI is busy or its queue is unknown; cache was not cleared.')
            try:
                response = client.post('/free', json={'unload_models': True, 'free_memory': True})
                response.raise_for_status()
            except httpx.RequestError as exc:
                raise ExecutionUncertain('ComfyUI cache release response was lost; waiting for confirmation.') from exc
            from .services import confirm_comfyui_release
            evidence = confirm_comfyui_release(client)
    elif model_id.startswith('lmstudio:'):
        model = model_id.split(':', 1)[1]
        instance = manager.get_instance(model)
        if instance is None:
            raise RuntimeError('Model is no longer owned by this agent; nothing unloaded.')
        # Agent-owned ports can also receive direct traffic. Do not infer idleness
        # from GPU utilization alone (CPU/prefill requests may be active).
        with httpx.Client(base_url=f'http://127.0.0.1:{instance.port}', timeout=5, trust_env=False) as client:
            slots = _read_idle_state(client, '/slots')
            if (not isinstance(slots, list) or not slots or any(
                    not isinstance(slot, dict) or slot.get('is_processing') is not False for slot in slots)):
                raise RuntimeError('Managed model slots are busy or unknown; nothing unloaded.')
        if manager.get_instance(model) is not instance:
            raise RuntimeError('Managed instance changed; nothing unloaded.')
        if manager.unload(model) is False:
            # The manager refuses to stop a process that picked up a request after the /slots probe.
            raise RuntimeError('Managed model became busy; nothing unloaded.')
    else:
        raise RuntimeError('Runtime does not support safe automatic recovery.')
    result = {'resource_recovery': True, 'model_action': 'unload', 'model': model_id,
              'awaiting_fresh_telemetry': True, 'simulated': False}
    if model_id == 'comfyui:*':
        result.update(release_evidence=evidence, before=before, after=_memory_snapshot(collect_metrics))
    if gpu_index is not None:
        result['gpu_index'] = gpu_index
    report(status='completed', progress=100, runtime_state={'phase': 'awaiting_resource_telemetry'},
           message='已提交閒置模型釋放；等待主機重新回報 RAM／VRAM 後再派工。',
           result=result)
