"""Measured per-model VRAM, kept by the central API so every client sees the same number.

Two sources, best first:
- runtime: the runtime reports the model's own memory (Ollama vram, ComfyUI, observed GPU processes).
- delta: a load job's effect on the host's total GPU memory, read before the claim and after the load completes.
  Used for runtimes that do not report per-model memory, such as LM Studio.

The completed load job is the proof the model is resident (a runtime's loaded list can lag the GPU reading).
A delta is skipped when it cannot be attributed to one load: the model was already resident at claim, no
reading arrived between the load finishing and the next model control on the host, or the change is
implausible. Hardware readings include other processes, so a delta is a measurement of the load, not a
reservation.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import select

from .models import Job, ModelVramBaseline, ModelVramRecord, Node, now

RUNTIMES = ('lmstudio', 'ollama', 'vllm', 'llamacpp', 'mlx')
SETTLE = timedelta(seconds=0.5)
EXPIRE = timedelta(minutes=10)
MIN_MB = 64.0
RUNTIME_MIN_MB = 16.0
REWRITE_DELTA_MB = 24.0


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and number not in (float('inf'), float('-inf')) else None


def _parse_ts(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError:
        return None


def host_vram(node: Node) -> tuple[float | None, float | None, datetime | None]:
    """Total GPU memory used and installed on a host, with the time of that reading."""
    metrics = node.metrics if isinstance(node.metrics, dict) else {}
    gpus = metrics.get('gpus') if isinstance(metrics.get('gpus'), list) else []
    at = node.last_seen
    if not gpus:
        inventory = metrics.get('ssh_inventory') if isinstance(metrics.get('ssh_inventory'), dict) else {}
        hardware = inventory.get('hardware') if isinstance(inventory.get('hardware'), dict) else {}
        gpus = hardware.get('gpus') if isinstance(hardware.get('gpus'), list) else []
        at = _parse_ts(inventory.get('hardware_at') or inventory.get('at'))
    used = [_number(g.get('memory_used_mb')) for g in gpus if isinstance(g, dict)]
    total = [_number(g.get('memory_total_mb')) for g in gpus if isinstance(g, dict)]
    if not used or any(u is None for u in used):
        return None, None, at
    total_sum = sum(t for t in total if t is not None) or None
    return float(sum(used)), total_sum, at


def resident_models(node: Node) -> dict[str, float | None]:
    """Models resident on the host now, with the memory the runtime reports for each (None if unreported)."""
    metrics = node.metrics if isinstance(node.metrics, dict) else {}
    out: dict[str, float | None] = {}
    for provider in RUNTIMES:
        runtime = metrics.get(provider) if isinstance(metrics.get(provider), dict) else {}
        for model in runtime.get('loaded_models') or []:
            if not isinstance(model, dict) or not isinstance(model.get('name'), str):
                continue
            observed = sum(_number(g.get('memory_used_mb')) or 0.0 for g in model.get('observed_gpus') or [] if isinstance(g, dict))
            vram_bytes = _number(model.get('vram_bytes'))
            mb = observed if observed > 0 else (vram_bytes / 1024**2 if vram_bytes and vram_bytes > 0 else None)
            out[f'{provider}:{model["name"]}'] = mb
    comfy = metrics.get('comfyui') if isinstance(metrics.get('comfyui'), dict) else {}
    for model in comfy.get('active_models') or []:
        if isinstance(model, dict) and isinstance(model.get('name'), str):
            vram_bytes = _number(model.get('vram_bytes'))
            out[f'comfyui:{model["name"]}'] = vram_bytes / 1024**2 if vram_bytes and vram_bytes > 0 else None
    return out


def _save(db, node_id: str, model_id: str, mb: float, method: str, job_id: str | None) -> None:
    record = db.get(ModelVramRecord, (node_id, model_id))
    rounded = round(mb, 1)
    if record is None:
        db.add(ModelVramRecord(node_id=node_id, model_id=model_id, measured_mb=rounded, method=method, job_id=job_id, measured_at=now()))
        return
    # A runtime's own number outranks a delta; a delta never overwrites it.
    if method == 'delta' and record.method == 'runtime':
        return
    if record.method == method and abs(record.measured_mb - rounded) < REWRITE_DELTA_MB and method == 'runtime':
        return
    record.measured_mb = rounded
    record.method = method
    record.job_id = job_id
    record.measured_at = now()


def capture_baseline(db, node: Node, job: Job) -> None:
    """At claim time, remember the host's GPU memory so the finished load can be measured."""
    params = job.parameters if isinstance(job.parameters, dict) else {}
    if params.get('model_action') != 'load' or not isinstance(job.model, str) or job.model == 'comfyui:*':
        return
    used, _, at = host_vram(node)
    if used is None or at is None or job.model in resident_models(node):
        return
    db.merge(ModelVramBaseline(job_id=job.id, node_id=node.id, model_id=job.model, baseline_mb=used, baseline_at=at, captured_at=now()))


def observe(db, node: Node) -> None:
    """After a host's telemetry changes: save runtime-reported sizes and finish any pending load deltas."""
    if node is None or node.mode == 'demo':
        return
    resident = resident_models(node)
    for model_id, mb in resident.items():
        if mb is not None and mb > RUNTIME_MIN_MB:
            _save(db, node.id, model_id, mb, 'runtime', None)

    used, total, at = host_vram(node)
    stamp = now()
    for baseline in db.scalars(select(ModelVramBaseline).where(ModelVramBaseline.node_id == node.id)).all():
        job = db.get(Job, baseline.job_id)
        if job is None or job.status in ('failed', 'cancelled') or stamp - baseline.captured_at > EXPIRE:
            db.delete(baseline)
            continue
        if job.status != 'completed' or job.finished_at is None:
            continue
        # The next model control on this host ends the window in which a reading belongs to this load.
        next_start = db.scalar(
            select(Job.started_at).where(
                Job.node_id == node.id,
                Job.id != job.id,
                Job.started_at > job.started_at,
                Job.parameters['model_action'].as_string().in_(('load', 'unload')),
            ).order_by(Job.started_at).limit(1)
        )
        usable = used is not None and at is not None and at >= job.finished_at + SETTLE and (next_start is None or at < next_start)
        if not usable:
            if next_start is not None:
                db.delete(baseline)  # the window closed without a clean reading
            continue
        delta = used - baseline.baseline_mb
        if delta >= MIN_MB and (total is None or delta <= total):
            _save(db, node.id, baseline.model_id, delta, 'delta', job.id)
        db.delete(baseline)


def records_for(db, node_id: str) -> dict[str, dict[str, Any]]:
    rows = db.scalars(select(ModelVramRecord).where(ModelVramRecord.node_id == node_id)).all()
    return {
        r.model_id: {'mb': r.measured_mb, 'method': r.method, 'measured_at': r.measured_at.isoformat() if r.measured_at else None}
        for r in rows
    }

