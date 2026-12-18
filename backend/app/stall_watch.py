"""Mark a running LLM inference `unknown` when its lease is renewed but nothing else arrives.

The agent renews a job's lease from an independent pulse thread every few seconds, whatever the
execution is doing. A hung execution therefore keeps its host slot for as long as the agent process
lives (observed: about 10 hours). Here the central API tracks when an attempt last made progress and,
after GCC_STALL_SECONDS without any, moves it to `unknown`. Nothing is failed or re-dispatched here:
`unknown` keeps the slot until telemetry proves the GPU idle (idle_release) or the stale-unknown
reaper resolves it, and a real progress report brings the attempt back to `running`.

Progress means a report that carries runtime_state, a message, a higher progress value or a new status.
A bare pulse (`status=running`, progress 0, nothing else) is only a lease renewal.
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta

from sqlalchemy import select

from .idle_release import NON_LLM_MODEL_PREFIXES, NON_LLM_TASKS
from .job_records import INTERNAL_RUNTIME_KEYS, record
from .models import Job

PROGRESS_KEY = INTERNAL_RUNTIME_KEYS[0]
STALLED_KEY = 'stalled_at'


def stall_seconds() -> int:
    """0 disables the watchdog."""
    try:
        value = int(os.getenv('GCC_STALL_SECONDS', '900'))
    except ValueError:
        return 900
    return 0 if value <= 0 else max(120, value)


def is_progress(body_status: str, progress: float, previous_progress: float, message: str | None,
                runtime_state: dict | None) -> bool:
    return (
        body_status != 'running'
        or runtime_state is not None
        or bool(message)
        or progress > (previous_progress or 0)
    )


def watched(job: Job) -> bool:
    params = job.parameters or {}
    return (
        job.status == 'running'
        and job.started_at is not None
        and not params.get('model_action')
        and not params.get('resource_recovery')
        and not params.get('storage_delete')
        and params.get('task_type') not in NON_LLM_TASKS
        and not str(job.model or '').startswith(NON_LLM_MODEL_PREFIXES)
    )


def last_progress(job: Job) -> datetime | None:
    raw = (job.runtime_state or {}).get(PROGRESS_KEY)
    if isinstance(raw, str):
        try:
            return datetime.fromisoformat(raw)
        except ValueError:
            pass
    return job.started_at


def mark_stalled(db, ts: datetime) -> list[str]:
    limit = stall_seconds()
    if not limit:
        return []
    cutoff = ts - timedelta(seconds=limit)
    candidates = db.scalars(
        select(Job).where(Job.status == 'running', Job.started_at < cutoff).with_for_update(skip_locked=True)
    ).all()
    marked: list[str] = []
    for job in candidates:
        if not watched(job):
            continue
        since = last_progress(job)
        if since is None or since >= cutoff:
            continue
        job.status = 'unknown'
        job.runtime_state = {**(job.runtime_state or {}), STALLED_KEY: ts.isoformat()}
        job.error = (
            f'超過 {limit} 秒沒有任何進度回報（只有租約續期），改為未確認；'
            '待 GPU 遙測確認閒置或逾時後結案，不會自動重新派送。'
        )
        record(db, job, job.error)
        marked.append(job.id)
    return marked
