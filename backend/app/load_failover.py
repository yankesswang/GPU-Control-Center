"""Model-load failover: a job whose model cannot be loaded on its host is retried elsewhere.

A load failure ("Failed to load model", "unknown model architecture", ...) says the host/runtime cannot run
that model at all, not that this one request went wrong, so failing the job wastes it while other hosts or
runtimes could serve the same model. Instead the API requeues the job and excludes the failed (host, model)
pair, adding the same model on other runtimes as candidates (e.g. llamacpp:qwen3.8-27b for
lmstudio:qwen3.8-27b). Only when no untried host/runtime is left does the job fail, listing every attempt.

The failed pair is also blocked for other queued jobs for BLOCK_TTL_S, or until the pair completes a job,
so one broken runtime does not burn every job in the queue.
"""
from __future__ import annotations

import re
import threading
import time
from datetime import timedelta
from typing import Any

from sqlalchemy import select

from .models import Node, now
from .scheduler.throughput import model_family_key

TRIED_KEY = 'load_failed_targets'
MAX_FAILOVERS = 4
BLOCK_TTL_S = 300.0
TEXT_RUNTIMES = ('lmstudio', 'ollama', 'vllm', 'llamacpp')

_LOAD_FAILURE_RE = re.compile(
    r'failed to load model|unable to load model|error loading model|unknown model architecture'
    r'|llama runner process has terminated|requires more system memory|載入模型失敗',
    re.IGNORECASE,
)

_lock = threading.Lock()
_blocked: dict[tuple[str, str], float] = {}


def is_model_load_failure(message: str | None) -> bool:
    return bool(message) and bool(_LOAD_FAILURE_RE.search(message))


def block(node_id: str, model: str, ttl_s: float = BLOCK_TTL_S) -> None:
    with _lock:
        _blocked[(node_id, model)] = time.monotonic() + ttl_s


def unblock(node_id: str, model: str) -> None:
    with _lock:
        _blocked.pop((node_id, model), None)


def is_blocked(node_id: str, model: str) -> bool:
    with _lock:
        expiry = _blocked.get((node_id, model))
        if expiry is None:
            return False
        if expiry <= time.monotonic():
            del _blocked[(node_id, model)]
            return False
        return True


def clear_blocks() -> None:
    with _lock:
        _blocked.clear()


def tried_targets(params: dict[str, Any] | None) -> set[tuple[str, str]]:
    out: set[tuple[str, str]] = set()
    for entry in (params or {}).get(TRIED_KEY) or []:
        if isinstance(entry, dict) and isinstance(entry.get('node_id'), str) and isinstance(entry.get('model'), str):
            out.add((entry['node_id'], entry['model']))
    return out


def target_excluded(params: dict[str, Any] | None, node_id: str, model: str) -> bool:
    """True when the job already failed to load `model` on `node_id`, or the pair is blocked for everyone."""
    return (node_id, model) in tried_targets(params) or is_blocked(node_id, model)


def eligible(job: Any) -> bool:
    params = job.parameters if isinstance(job.parameters, dict) else {}
    if job.cancel_requested or any(params.get(k) for k in ('model_action', 'storage_delete', 'resource_recovery')):
        return False
    return ':' in job.model and job.model.split(':', 1)[0] in TEXT_RUNTIMES


def _online_text_catalog(db) -> dict[str, list[str]]:
    """model id -> online node ids that advertise it, for text runtimes."""
    cutoff = now() - timedelta(seconds=20)
    out: dict[str, list[str]] = {}
    for node in db.scalars(select(Node)):
        if node.maintenance or node.last_seen < cutoff:
            continue
        caps = set(node.capabilities or [])
        for spec in node.model_catalog or []:
            mid = spec.get('id') if isinstance(spec, dict) else None
            if (
                isinstance(mid, str) and mid in caps and ':' in mid
                and mid.split(':', 1)[0] in TEXT_RUNTIMES
                and spec.get('model_type', 'llm') == 'llm'
            ):
                out.setdefault(mid, []).append(node.id)
    return out


def plan_failover(db, job: Any) -> tuple[list[str], list[tuple[str, str]]] | None:
    """Return (candidate_models, remaining_targets) for a requeue, or None when nothing is left to try.

    Call after the failed pair has been added to the job's tried targets.
    """
    params = job.parameters if isinstance(job.parameters, dict) else {}
    tried = tried_targets(params)
    if len(tried) > MAX_FAILOVERS:
        return None
    catalog = _online_text_catalog(db)
    family = model_family_key(job.model)
    candidates: list[str] = []
    for mid in [job.model, *(params.get('candidate_models') or [])]:
        if isinstance(mid, str) and mid not in candidates:
            candidates.append(mid)
    # The same model on any other text runtime is an acceptable substitute once the requested one cannot load.
    for mid in sorted(catalog):
        if mid not in candidates and family and model_family_key(mid) == family:
            candidates.append(mid)
    pinned = params.get('target_node_id')
    remaining = [
        (node_id, mid)
        for mid in candidates
        for node_id in catalog.get(mid, [])
        if (not pinned or node_id == pinned) and not target_excluded(params, node_id, mid)
    ]
    if not remaining:
        return None
    return candidates, remaining


def describe_attempts(params: dict[str, Any] | None) -> str:
    parts = []
    for entry in (params or {}).get(TRIED_KEY) or []:
        if isinstance(entry, dict):
            parts.append(f"{entry.get('node_name') or entry.get('node_id')} {entry.get('model')}")
    return '、'.join(parts)
