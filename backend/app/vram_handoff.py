"""Best-effort cooperative VRAM handoff between local LLM runtimes and ComfyUI.

Controlled by `AUTO_VRAM_HANDOFF` (disabled by default). Strictly evicts *idle*
cached weights before switching between ComfyUI and LLM inference on the same host.
Never interrupts an active ComfyUI queue and never claims hard VRAM reservation.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Callable

import httpx

log = logging.getLogger('agent.vram_handoff')

_LLM_RUNTIMES = frozenset({'ollama', 'lmstudio', 'vllm', 'llamacpp', 'mlx'})


def handoff_enabled() -> bool:
    """Return True when cooperative VRAM handoff is explicitly enabled via env var."""
    return os.getenv('AUTO_VRAM_HANDOFF', 'false').strip().lower() in ('true', '1', 'yes')


def remote_comfyui_handoff_enabled() -> bool:
    """Free an idle remote ComfyUI's model cache before an LLM request on that host (HTTP /free, queue-checked).

    On by default: a remote host has no agent of its own to reclaim that VRAM, so a finished video workflow
    would otherwise pin ~20 GB indefinitely and keep every LLM request off the card.
    """
    return os.getenv('GCC_REMOTE_COMFYUI_HANDOFF', 'true').strip().lower() not in ('0', 'false', 'off', 'no')


def _resident_ollama_names(ollama_client: httpx.Client) -> list[str]:
    response = ollama_client.get('/api/ps')
    response.raise_for_status()
    payload = response.json()
    models = payload.get('models') if isinstance(payload, dict) else None
    if not isinstance(models, list):
        return []
    names: list[str] = []
    seen: set[str] = set()
    for item in models:
        if not isinstance(item, dict):
            continue
        name = item.get('name') or item.get('model')
        if isinstance(name, str) and name and name not in seen:
            seen.add(name)
            names.append(name)
    return names


def evict_ollama_for_comfyui(
    ollama_client: httpx.Client,
    report: Callable[..., Any] | None = None,
    *,
    poll_timeout_s: float = 10.0,
    poll_interval_s: float = 0.5,
) -> list[str]:
    """Unload any resident Ollama models (`keep_alive=0`) before a ComfyUI job."""
    try:
        resident = _resident_ollama_names(ollama_client)
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return []
    if not resident:
        return []

    if report is not None:
        ack = report(
            status='running',
            runtime_state={'phase': 'vram_handoff'},
            message='Cooperative VRAM handoff: unloading idle Ollama models before ComfyUI...',
        )
        if isinstance(ack, dict) and ack.get('status') == 'cancelling':
            return []

    unloaded: list[str] = []
    for name in resident:
        try:
            res = ollama_client.post(
                '/api/generate',
                json={'model': name, 'prompt': '', 'keep_alive': 0},
            )
            res.raise_for_status()
            unloaded.append(name)
        except httpx.HTTPError as exc:
            log.warning('Failed to unload Ollama model %s during VRAM handoff: %s', name, type(exc).__name__)

    if not unloaded:
        return []

    deadline = time.monotonic() + max(0.0, poll_timeout_s)
    last_cancel_poll = time.monotonic()
    target_set = set(unloaded)
    while True:
        try:
            remaining = _resident_ollama_names(ollama_client)
            if not any(name in target_set for name in remaining):
                break
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            break
        if time.monotonic() >= deadline:
            break
        time.sleep(max(0.05, poll_interval_s))
        if report is not None and time.monotonic() - last_cancel_poll >= 0.5:
            last_cancel_poll = time.monotonic()
            ack = report(status='running', runtime_state={'phase': 'vram_handoff'})
            if isinstance(ack, dict) and ack.get('status') == 'cancelling':
                break
    return unloaded


def _comfyui_queue_idle(comfy_client: httpx.Client) -> tuple[bool, int, int]:
    """Query ComfyUI `/queue` and return `(is_idle, running_count, pending_count)`."""
    try:
        queue_res = comfy_client.get('/queue')
        queue_res.raise_for_status()
        payload = queue_res.json()
        if not isinstance(payload, dict):
            return False, 0, 0
        running = payload.get('queue_running')
        pending = payload.get('queue_pending')
        if not isinstance(running, list) or not isinstance(pending, list):
            return False, 0, 0
        return (not running and not pending), len(running), len(pending)
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return False, 0, 0


def evict_comfyui_for_llm(
    comfy_client: httpx.Client,
    report: Callable[..., Any] | None = None,
) -> bool:
    """Free ComfyUI's VRAM cache (`POST /free`) only if its queue is completely idle."""
    is_idle, running_n, pending_n = _comfyui_queue_idle(comfy_client)
    if not is_idle:
        if running_n or pending_n:
            log.info(
                'Skipping cooperative ComfyUI VRAM handoff: ComfyUI has active work (running=%d, pending=%d)',
                running_n,
                pending_n,
            )
        return False

    if report is not None:
        ack = report(
            status='running',
            runtime_state={'phase': 'vram_handoff'},
            message='Cooperative VRAM handoff: freeing idle ComfyUI VRAM cache before LLM inference...',
        )
        if isinstance(ack, dict) and ack.get('status') == 'cancelling':
            return False
        # Re-verify ComfyUI queue immediately before `/free` so an external job
        # queued during the synchronous `report()` call cannot be evicted.
        is_idle_after, running_after, pending_after = _comfyui_queue_idle(comfy_client)
        if not is_idle_after:
            log.info(
                'Aborting cooperative ComfyUI VRAM handoff: queue became busy during report (running=%d, pending=%d)',
                running_after,
                pending_after,
            )
            return False

    try:
        free_res = comfy_client.post('/free', json={'unload_models': True, 'free_memory': True})
        return 200 <= free_res.status_code < 300
    except httpx.HTTPError as exc:
        log.warning('Failed to free idle ComfyUI VRAM during handoff: %s', type(exc).__name__)
        return False


def evict_direct_llama_for_comfyui(
    llama_manager: Any,
    report: Callable[..., Any] | None = None,
    *,
    target_gpu_indices: list[int] | None = None,
) -> list[str]:
    """Unload idle agent-managed `direct_llama` instances occupying the target GPU(s) before ComfyUI."""
    if llama_manager is None or not hasattr(llama_manager, 'loaded_models') or not hasattr(llama_manager, 'unload'):
        return []
    try:
        loaded = llama_manager.loaded_models()
    except Exception:
        return []
    if not isinstance(loaded, list) or not loaded:
        return []

    target_set = (
        {int(i) for i in target_gpu_indices if isinstance(i, int) and not isinstance(i, bool) and i >= 0}
        if target_gpu_indices
        else None
    )
    to_evict: list[str] = []
    for item in loaded:
        if not isinstance(item, dict):
            continue
        name = item.get('name')
        if not isinstance(name, str) or not name.strip():
            continue
        placement = item.get('configured_placement') if isinstance(item.get('configured_placement'), dict) else {}
        if placement.get('mode') == 'cpu':
            continue
        if target_set is not None:
            gpus = placement.get('gpu_indices')
            if isinstance(gpus, list) and gpus:
                gpu_set = {int(g) for g in gpus if isinstance(g, int) and not isinstance(g, bool)}
                if gpu_set and not (gpu_set & target_set):
                    continue
        to_evict.append(name.strip())

    if not to_evict:
        return []

    if report is not None:
        report(
            status='running',
            runtime_state={'phase': 'vram_handoff'},
            message=f"跨引擎顯存移交：ComfyUI 執行前先釋放閒置本地 LLM（{', '.join(to_evict[:3])}）...",
        )

    unloaded: list[str] = []
    for name in to_evict:
        try:
            if llama_manager.unload(name):
                unloaded.append(name)
        except Exception as exc:
            log.warning('Failed to unload direct_llama model %s during VRAM handoff: %s', name, type(exc).__name__)
    return unloaded


def estimate_idle_llama_vram_by_gpu(
    llama_manager: Any,
    host_metrics: dict[str, Any] | None = None,
) -> dict[int, float]:
    """Estimate MiB of VRAM reclaimable per GPU from currently idle `direct_llama` instances."""
    if llama_manager is None or not hasattr(llama_manager, 'loaded_models'):
        return {}
    try:
        loaded = llama_manager.loaded_models()
    except Exception:
        return {}
    if not isinstance(loaded, list) or not loaded:
        return {}

    all_gpu_indices: list[int] = []
    if isinstance(host_metrics, dict) and isinstance(host_metrics.get('gpus'), list):
        all_gpu_indices = sorted(
            {
                int(g['index'])
                for g in host_metrics['gpus']
                if isinstance(g, dict) and isinstance(g.get('index'), int) and not isinstance(g.get('index'), bool)
            }
        )

    per_gpu: dict[int, float] = {}
    for item in loaded:
        if not isinstance(item, dict):
            continue
        placement = item.get('configured_placement') if isinstance(item.get('configured_placement'), dict) else {}
        if placement.get('mode') == 'cpu':
            continue
        size_b = item.get('size_bytes')
        est_mb = (float(size_b) / (1024.0 * 1024.0) * 1.15) if isinstance(size_b, (int, float)) and size_b > 0 else 4096.0
        gpus = placement.get('gpu_indices')
        if isinstance(gpus, list) and gpus:
            idxs = [int(g) for g in gpus if isinstance(g, int) and not isinstance(g, bool) and g >= 0]
        else:
            idxs = all_gpu_indices[:1] or [0]
        if not idxs:
            continue
        share = est_mb / len(idxs)
        for idx in idxs:
            per_gpu[idx] = round(per_gpu.get(idx, 0.0) + share, 1)
    return per_gpu


def maybe_handoff_vram(
    target_runtime: str,
    *,
    ollama_url: str,
    comfyui_url: str,
    remote: bool,
    report: Callable[..., Any] | None = None,
    llama_manager: Any = None,
    target_gpu_indices: list[int] | None = None,
    force_on_pressure: bool = False,
) -> dict[str, Any]:
    """Run best-effort idle eviction for local cross-runtime transitions when enabled or under VRAM pressure."""
    if remote:
        # Only the ComfyUI→LLM direction is possible remotely: ComfyUI exposes /free over HTTP, while remote
        # LLM runtimes have no agent-owned processes to evict.
        if target_runtime in _LLM_RUNTIMES and comfyui_url and remote_comfyui_handoff_enabled():
            with httpx.Client(base_url=comfyui_url, timeout=httpx.Timeout(15, connect=2), trust_env=False) as comfy_client:
                freed = evict_comfyui_for_llm(comfy_client, report=report)
            return {
                'performed': freed,
                'target_runtime': target_runtime,
                'evicted_runtime': 'comfyui',
                'comfyui_freed': freed,
            }
        return {'performed': False}
    if not handoff_enabled() and not force_on_pressure:
        return {'performed': False}

    if target_runtime == 'comfyui':
        unloaded_ollama: list[str] = []
        if ollama_url:
            with httpx.Client(base_url=ollama_url, timeout=httpx.Timeout(30, connect=2), trust_env=True) as ollama_client:
                unloaded_ollama = evict_ollama_for_comfyui(ollama_client, report=report)
        unloaded_llama = evict_direct_llama_for_comfyui(
            llama_manager,
            report=report,
            target_gpu_indices=target_gpu_indices,
        )
        result: dict[str, Any] = {
            'performed': bool(unloaded_ollama or unloaded_llama),
            'target_runtime': 'comfyui',
            'evicted_runtime': 'ollama+direct_llama' if (unloaded_ollama and unloaded_llama) else ('direct_llama' if unloaded_llama else 'ollama'),
            'unloaded_models': unloaded_ollama,
        }
        if unloaded_llama:
            result['unloaded_direct_llama'] = unloaded_llama
        return result

    if target_runtime in _LLM_RUNTIMES:
        with httpx.Client(base_url=comfyui_url, timeout=httpx.Timeout(15, connect=2), trust_env=True) as comfy_client:
            freed = evict_comfyui_for_llm(comfy_client, report=report)
        return {
            'performed': freed,
            'target_runtime': target_runtime,
            'evicted_runtime': 'comfyui',
            'comfyui_freed': freed,
        }

    return {'performed': False}
