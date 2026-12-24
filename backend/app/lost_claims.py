"""Requeue a claimed job whose host never received the answer to its claim.

/claim commits a job as `running` before the agent has the response. If the response is lost (API too slow for
the agent's 10 s timeout, dropped connection, agent killed) nobody runs the job, yet it kept its slot until the
stale-unknown reaper failed it about 5.5 minutes later (2026-12-23: 14 jobs on one host in a morning).

An agent that did receive a job reports within seconds: a pulse renews the lease every 5 s and retries until it is
accepted. So an attempt without a single accepted report, whose host still delivered a heartbeat well after the
lease ran out, is not being executed. Heartbeats and reports come from the same agent process and reach the same
API, so a network split stops both and proves nothing: the attempt then becomes `unknown` as before, and is
requeued only when a heartbeat arrives. Attempts that did report are never requeued here.

Should an agent hold the job after all, its next report gets 409 (the attempt id is gone) and it stops.
"""
from __future__ import annotations

from datetime import datetime, timedelta

from sqlalchemy import select

from .job_records import ACTIVE, INTERNAL_RUNTIME_KEYS, record
from .models import Job, Node

UNANSWERED_KEY = INTERNAL_RUNTIME_KEYS[1]
COUNT_KEY = INTERNAL_RUNTIME_KEYS[2]
CONFIRM_AFTER = timedelta(seconds=10)  # Heartbeat this long after the lease ran out: two more pulses were due.
WAIT_FOR_HEARTBEAT = timedelta(seconds=30)  # Then the host counts as unreachable and the attempt as unknown.
MAX_REQUEUES = 3


def mark(state: dict | None) -> dict:
    """runtime_state of a job being handed out; the first accepted report clears the mark."""
    return {**(state or {}), UNANSWERED_KEY: True}


def unanswered(job: Job) -> bool:
    return bool((job.runtime_state or {}).get(UNANSWERED_KEY))


def answered(state: dict | None) -> dict:
    return {k: v for k, v in (state or {}).items() if k not in (UNANSWERED_KEY, COUNT_KEY)}


def awaiting_heartbeat(job: Job, ts: datetime) -> bool:
    """An unanswered attempt just past its lease: the next heartbeat decides, so it is not `unknown` yet."""
    return unanswered(job) and job.lease_until is not None and ts - job.lease_until < WAIT_FOR_HEARTBEAT


def requeue(db, ts: datetime) -> list[Job]:
    """Requeue lost claims. Returns the jobs that ended instead (cancelled, or lost too often)."""
    ended: list[Job] = []
    expired = db.scalars(
        select(Job)
        .where(Job.status.in_(ACTIVE), Job.lease_until < ts - CONFIRM_AFTER)
        .with_for_update(skip_locked=True)
    ).all()
    for job in expired:
        if not unanswered(job):
            continue
        node = db.get(Node, job.node_id) if job.node_id else None
        if node is None or node.last_seen is None or node.last_seen < job.lease_until + CONFIRM_AFTER:
            continue
        state = job.runtime_state or {}
        lost = int(state.get(COUNT_KEY) or 0) + 1
        job.lease_until = None
        if job.cancel_requested:
            job.status, job.finished_at, job.error = 'cancelled', ts, None
            job.runtime_state = answered(state)
            record(db, job, f'{node.name} 沒有收到這次派工，任務未曾執行，已依要求取消。')
            ended.append(job)
            continue
        if lost > MAX_REQUEUES:
            job.status, job.finished_at = 'failed', ts
            job.runtime_state = answered(state)
            job.error = f'連續 {lost} 次派工都沒有送達主機（最後一次：{node.name}），任務未曾執行，停止重派。請檢查主機與中央 API 的連線。'
            record(db, job, job.error)
            ended.append(job)
            continue
        message = f'{node.name} 沒有收到這次派工（心跳正常但沒有任何執行回報），任務未曾執行，退回佇列重新派送（第 {lost} 次）。'
        job.status = 'queued'
        job.runtime_state = {'phase': 'claim_lost', 'message': message, COUNT_KEY: lost}
        if state.get('resource_wait_slots'):
            job.runtime_state = {**job.runtime_state, 'resource_wait_slots': state['resource_wait_slots']}
        job.node_id = job.assigned_gpu_index = job.attempt_id = None
        job.started_at = job.finished_at = job.error = job.result = None
        job.progress = 0
        record(db, job, message)
    return ended
