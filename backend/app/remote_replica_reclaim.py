"""Unload per-GPU llama-server replicas on remote hosts once no request has used them for a while.

The local agent stops its own idle replicas after 120 s, but a remote host's replicas are started over SSH by
the central API and nothing stopped them, so a burst of requests left copies on several cards for hours.

An instance (model X on its first GPU) is unloaded only when, with the host's row locked against claims:
- no active job (running, cancelling, unknown) for X is assigned to that GPU, and
- no request for X (`lmstudio:X` or `llamacpp:X`, the same file) on that GPU started or finished within the
  idle window (no window on a ComfyUI card that queued images are waiting for).
Instances of other models on the same card do not keep it loaded. Holding the lock through the SSH unload
keeps a new request from being sent to the instance as it stops.
Operator-loaded shared instances (no replica GPU) are never touched.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta

from sqlalchemy import func, select

from . import db as database
from .job_records import ACTIVE
from .models import Job, Node, now as utcnow

log = logging.getLogger(__name__)

ONLINE_WITHIN = timedelta(seconds=30)


def idle_seconds() -> float:
    """Idle window before an unused remote replica is unloaded; 0 disables reclaim."""
    try:
        return max(0.0, float(os.getenv('GCC_REMOTE_REPLICA_IDLE_S', '300')))
    except ValueError:
        return 300.0


def remote_replicas(metrics: dict | None) -> list[tuple[str, int]]:
    """(model name, first GPU index) of every scheduler-placed instance the host reports."""
    runtime = (metrics or {}).get('lmstudio') if isinstance(metrics, dict) else None
    if not isinstance(runtime, dict) or runtime.get('backend') != 'direct_llama':
        return []
    found = []
    for item in runtime.get('loaded_models') or []:
        if not isinstance(item, dict) or not item.get('replica_gpu_uuid') or not isinstance(item.get('name'), str):
            continue
        gpus = (item.get('configured_placement') or {}).get('gpu_indices') or []
        if gpus and isinstance(gpus[0], int) and not isinstance(gpus[0], bool):
            found.append((item['name'], gpus[0]))
    return found


def replica_idle(db, node_id: str, model: str, gpu: int, now: datetime, idle: timedelta) -> bool:
    names = (f'lmstudio:{model}', f'llamacpp:{model}')
    busy = db.scalar(
        select(func.count()).select_from(Job)
        .where(Job.node_id == node_id, Job.assigned_gpu_index == gpu, Job.status.in_(ACTIVE), Job.model.in_(names))
    )
    if busy:
        return False
    last = db.scalar(
        select(func.max(func.coalesce(Job.finished_at, Job.started_at)))
        .where(Job.node_id == node_id, Job.assigned_gpu_index == gpu, Job.model.in_(names))
    )
    # A replica is only ever started by a request, so no record at all means it was pruned long ago.
    return last is None or last < now - idle


def candidate_nodes(now: datetime) -> list[str]:
    with database.Session() as db:
        nodes = db.scalars(select(Node).where(Node.connection_host.is_not(None), Node.maintenance.is_(False))).all()
        return [n.id for n in nodes
                if n.last_seen is not None and n.last_seen >= now - ONLINE_WITHIN and remote_replicas(n.metrics)]


def comfy_cards_wanted(db, node: Node) -> frozenset[int]:
    """The host's ComfyUI cards when a queued image could run there and the host has other cards for LLMs."""
    from .scheduler.node_state import comfyui_gpu_placement
    metrics = node.metrics if isinstance(node.metrics, dict) else {}
    comfy = comfyui_gpu_placement(metrics)
    indices = {g.get('index') for g in metrics.get('gpus') or [] if isinstance(g, dict)}
    if not comfy or not (indices - comfy):
        return frozenset()
    models = [c for c in node.capabilities or [] if isinstance(c, str) and c.startswith('comfyui:')]
    if not models:
        return frozenset()
    queued = db.scalar(select(Job.id).where(Job.status == 'queued', Job.model.in_(models)).limit(1))
    return comfy if queued else frozenset()


def reclaim_node(node_id: str, now: datetime, idle: timedelta, unload) -> list[tuple[str, int]]:
    """Unload this host's idle replicas; `unload(node_id, host, model, gpu)` stops one over SSH."""
    done: list[tuple[str, int]] = []
    with database.Session.begin() as db:
        # The claim path locks the same row, so no request is placed on a replica while it is being stopped.
        node = db.get(Node, node_id, with_for_update=True)
        if node is None or not node.connection_host or node.maintenance:
            return done
        wanted_cards = comfy_cards_wanted(db, node)
        for model, gpu in remote_replicas(node.metrics):
            # A card queued images are waiting for is freed as soon as nothing runs on it.
            window = timedelta(0) if gpu in wanted_cards else idle
            if not replica_idle(db, node_id, model, gpu, now, window):
                continue
            result = unload(node_id, node.connection_host, model, gpu)
            if isinstance(result, dict) and result.get('ok') and result.get('unloaded'):
                done.append((model, gpu))
                log.info('Unloaded idle replica %s on %s GPU %d (unused for %ds)',
                         model, node_id, gpu, int(idle.total_seconds()))
    return done


def _ssh_unload(node_id: str, host: str, model: str, gpu: int) -> dict:
    from .runtime_autostart import remote_instance_action
    return remote_instance_action(node_id, host, 'instance_unload', model=model, gpu_indices=[gpu], replica=True)


def reclaim_idle_remote_replicas(now: datetime | None = None, unload=_ssh_unload) -> list[tuple[str, str, int]]:
    seconds = idle_seconds()
    if seconds <= 0:
        return []
    ts = now or utcnow()
    idle = timedelta(seconds=seconds)
    reclaimed = []
    for node_id in candidate_nodes(ts):
        try:
            done = reclaim_node(node_id, ts, idle, unload)
        except Exception:
            log.exception('Remote replica reclaim failed on %s', node_id)
            continue
        if done:
            from .ssh_telemetry import ssh_telemetry
            ssh_telemetry.trigger_poll(node_id)
            reclaimed += [(node_id, model, gpu) for model, gpu in done]
    return reclaimed
