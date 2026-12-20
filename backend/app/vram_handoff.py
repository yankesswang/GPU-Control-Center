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
        report(
            status='running',
            runtime_state={'phase': 'vram_handoff'},
            message='Cooperative VRAM handoff: unloading idle Ollama models before ComfyUI...',
        )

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
    return unloaded


def evict_comfyui_for_llm(
    comfy_client: httpx.Client,
    report: Callable[..., Any] | None = None,
) -> bool:
    """Free ComfyUI's VRAM cache (`POST /free`) only if its queue is completely idle."""
    try:
        queue_res = comfy_client.get('/queue')
        queue_res.raise_for_status()
        payload = queue_res.json()
        if not isinstance(payload, dict):
            return False
        running = payload.get('queue_running')
        pending = payload.get('queue_pending')
        if not isinstance(running, list) or not isinstance(pending, list):
            return False
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return False

    if running or pending:
        log.info(
            'Skipping cooperative ComfyUI VRAM handoff: ComfyUI has active work (running=%d, pending=%d)',
            len(running),
            len(pending),
        )
        return False

    if report is not None:
        report(
            status='running',
            runtime_state={'phase': 'vram_handoff'},
            message='Cooperative VRAM handoff: freeing idle ComfyUI VRAM cache before LLM inference...',
        )

    try:
        free_res = comfy_client.post('/free', json={'unload_models': True, 'free_memory': True})
        return 200 <= free_res.status_code < 300
    except httpx.HTTPError as exc:
        log.warning('Failed to free idle ComfyUI VRAM during handoff: %s', type(exc).__name__)
        return False


def maybe_handoff_vram(
    target_runtime: str,
    *,
    ollama_url: str,
    comfyui_url: str,
    remote: bool,
    report: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run best-effort idle eviction for local cross-runtime transitions when enabled."""
    if not handoff_enabled() or remote:
        return {'performed': False}

    if target_runtime == 'comfyui':
        with httpx.Client(base_url=ollama_url, timeout=httpx.Timeout(30, connect=2), trust_env=True) as ollama_client:
            unloaded = evict_ollama_for_comfyui(ollama_client, report=report)
        return {
            'performed': bool(unloaded),
            'target_runtime': 'comfyui',
            'evicted_runtime': 'ollama',
            'unloaded_models': unloaded,
        }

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
