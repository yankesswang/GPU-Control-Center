"""Shared node online/offline/maintenance status calculation (single source of truth)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

RUNTIME_PROVIDERS: tuple[str, ...] = (
    'lmstudio',
    'ollama',
    'comfyui',
    'vllm',
    'llamacpp',
    'mlx',
)

NodeStatus = Literal['online', 'offline', 'maintenance']


def _normalize_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def compute_node_status(node: Any, cutoff: datetime) -> NodeStatus:
    """Compute canonical node status ('online' | 'offline' | 'maintenance')."""
    last_seen = _normalize_utc(getattr(node, 'last_seen', None))
    cutoff_utc = _normalize_utc(cutoff)
    if last_seen is None or (cutoff_utc is not None and last_seen < cutoff_utc):
        return 'offline'

    if getattr(node, 'connection_host', None):
        raw_metrics = getattr(node, 'metrics', None)
        metrics = raw_metrics if isinstance(raw_metrics, dict) else {}
        if not metrics.get('ssh_online') and not any(
            isinstance(metrics.get(provider), dict) and metrics[provider].get('status') == 'online'
            for provider in RUNTIME_PROVIDERS
        ):
            return 'offline'

    if getattr(node, 'maintenance', False):
        return 'maintenance'
    return 'online'


def is_node_online(node: Any, cutoff: datetime) -> bool:
    """Return True iff node is online and accepting work."""
    return compute_node_status(node, cutoff) == 'online'
