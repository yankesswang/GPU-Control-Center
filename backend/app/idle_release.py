"""Release an `unknown` LLM inference early once host GPU telemetry shows generation has stopped.

An agent that aborts a stream (timeout, broken connection) cannot prove the runtime stopped, so
the job stays `unknown` and keeps its host slot until the stale-lease reaper runs. LM Studio and
llama.cpp stop generating when the client disconnects; host telemetry can show that directly.

Evidence required, all of it, or the job is left for the reaper:
- an LLM text inference that had reached the `generating` phase (not a model load, image or
  ComfyUI job: loading weights keeps the GPU near idle while work is still in progress);
- it is the only holder of the GPUs it may be using;
- telemetry samples taken while it ran show the GPUs drawing clearly more power than idle;
- the latest consecutive samples, all taken after it became unknown and still fresh, show those
  GPUs at ~0% utilization and power near the host's idle baseline and well below that working
  level. Utilization alone is not enough: a 27B model decoding on an RTX 4090 reads ~10%.
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta
from statistics import median

from sqlalchemy import func, select, text

from .job_records import ACTIVE, record
from .models import Event, HardwareSample, Job

IDLE_SAMPLES = 3
IDLE_MIN_SPAN_S = 8.0
SAMPLE_FRESH_S = 20.0
IDLE_UTIL_MAX = 2.0
IDLE_POWER_MARGIN_W = 15.0
WORKING_POWER_RATIO = 0.6
MIN_WORKING_SAMPLES = 3
BASELINE_WINDOW = timedelta(hours=24)
MIN_BASELINE_SAMPLES = 60

NON_LLM_TASKS = ('image_generate', 'comfy_workflow', 'dkol_image', 'dkol_asr', 'embedding')
NON_LLM_MODEL_PREFIXES = ('comfyui:', 'dkol:', 'dkol.asr:', 'demo.')


def enabled() -> bool:
    return os.getenv('GCC_UNKNOWN_IDLE_RELEASE', 'true').lower() != 'false'


def eligible(job: Job) -> bool:
    params = job.parameters or {}
    state = job.runtime_state or {}
    return (
        job.status == 'unknown'
        and bool(job.node_id)
        and job.started_at is not None
        and not params.get('model_action')
        and not params.get('resource_recovery')
        and params.get('task_type') not in NON_LLM_TASKS
        and not str(job.model or '').startswith(NON_LLM_MODEL_PREFIXES)
        and state.get('phase') == 'generating'
    )


def _gpu_values(sample: HardwareSample, gpus: set[int] | None) -> tuple[float, float] | None:
    """(max utilization, summed power) over the relevant GPUs, or None if any value is missing."""
    rows = [g for g in (sample.per_gpu or []) if isinstance(g, dict) and (gpus is None or g.get('index') in gpus)]
    if not rows or (gpus is not None and {g.get('index') for g in rows} != gpus):
        return None
    utils = [g.get('utilization') for g in rows]
    powers = [g.get('power_w') for g in rows]
    if any(not isinstance(v, (int, float)) for v in utils + powers):
        return None
    return max(utils), sum(powers)


def _idle_baseline(db, node_id: str, gpus: set[int] | None, ts: datetime) -> float | None:
    """Sum of each relevant GPU's 5th-percentile power over the last day."""
    rows = db.execute(text(
        """
        SELECT (g->>'index')::int AS idx,
               percentile_cont(0.05) WITHIN GROUP (ORDER BY (g->>'power_w')::float) AS p5,
               count(*) AS n
        FROM hardware_samples, json_array_elements(per_gpu) AS g
        WHERE node_id = :node_id AND recorded_at >= :since AND g->>'power_w' IS NOT NULL
        GROUP BY 1
        """
    ), {'node_id': node_id, 'since': ts - BASELINE_WINDOW}).all()
    per_gpu = {int(r.idx): float(r.p5) for r in rows if r.n >= MIN_BASELINE_SAMPLES and r.p5 is not None}
    wanted = gpus if gpus is not None else set(per_gpu)
    if not wanted or not wanted <= set(per_gpu):
        return None
    return sum(per_gpu[i] for i in wanted)


def _sole_holder(db, job: Job) -> bool:
    others = db.scalars(
        select(Job).where(Job.node_id == job.node_id, Job.status.in_(ACTIVE), Job.id != job.id)
    ).all()
    if job.assigned_gpu_index is None:
        return not others
    return all(o.assigned_gpu_index is not None and o.assigned_gpu_index != job.assigned_gpu_index for o in others)


def idle_evidence(db, job: Job, ts: datetime) -> str | None:
    """Describe the telemetry proving the job's GPUs are idle, or None when it is not proven."""
    if not eligible(job) or not _sole_holder(db, job):
        return None
    unknown_at = db.scalar(select(func.max(Event.created_at)).where(Event.job_id == job.id))
    if unknown_at is None:
        return None
    gpus = {job.assigned_gpu_index} if job.assigned_gpu_index is not None else None

    recent = db.scalars(
        select(HardwareSample)
        .where(HardwareSample.node_id == job.node_id, HardwareSample.recorded_at > unknown_at)
        .order_by(HardwareSample.recorded_at.desc(), HardwareSample.id.desc())
        .limit(IDLE_SAMPLES)
    ).all()
    if len(recent) < IDLE_SAMPLES:
        return None
    if (ts - recent[0].recorded_at).total_seconds() > SAMPLE_FRESH_S:
        return None
    if (recent[0].recorded_at - recent[-1].recorded_at).total_seconds() < IDLE_MIN_SPAN_S:
        return None
    idle_values = [_gpu_values(s, gpus) for s in recent]
    if any(v is None for v in idle_values):
        return None

    working = db.scalars(
        select(HardwareSample)
        .where(HardwareSample.node_id == job.node_id,
               HardwareSample.recorded_at >= job.started_at,
               HardwareSample.recorded_at <= unknown_at)
    ).all()
    working_powers = [v[1] for v in (_gpu_values(s, gpus) for s in working) if v is not None]
    if len(working_powers) < MIN_WORKING_SAMPLES:
        return None
    working_w = median(working_powers)
    baseline = _idle_baseline(db, job.node_id, gpus, ts)
    if baseline is None:
        return None
    limit_w = min(baseline + IDLE_POWER_MARGIN_W, working_w * WORKING_POWER_RATIO)
    if not all(util <= IDLE_UTIL_MAX and power <= limit_w for util, power in idle_values):
        return None
    scope = f'GPU {job.assigned_gpu_index}' if gpus else 'GPU'
    last_util, last_power = idle_values[0]
    return (f'{scope} 執行時約 {working_w:.0f}W，已連續 {len(recent)} 次取樣回到待機'
            f'（使用率 {last_util:.0f}%、{last_power:.0f}W，待機基準約 {baseline:.0f}W）')


def release_idle_unknowns(db, ts: datetime) -> list[str]:
    """Resolve unknown LLM inferences whose GPUs telemetry proves idle; returns released job ids."""
    if not enabled():
        return []
    released = []
    candidates = db.scalars(
        select(Job).where(Job.status == 'unknown').with_for_update(skip_locked=True)
    ).all()
    for job in candidates:
        evidence = idle_evidence(db, job, ts)
        if evidence is None:
            continue
        job.status = 'cancelled' if job.cancel_requested else 'failed'
        job.finished_at = ts
        job.lease_until = None
        reason = job.error or '執行結果未確認'
        job.error = f'{reason}已由主機遙測確認推論停止：{evidence}。釋放節點插槽。'
        record(db, job, job.error)
        released.append(job.id)
    return released
