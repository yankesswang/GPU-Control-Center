"""Scheduler policy, state, decision log and dispatch simulation."""
from datetime import timedelta
from typing import Literal

from fastapi import APIRouter, Query
from sqlalchemy import select

from .. import cluster_service
from .. import db as database
from ..job_records import encode
from ..models import (
    Job,
    Node,
    SchedulerDecision,
    now,
)
from ..scheduler import (
    POLICY_PRESETS,
    get_or_create_policy,
    serialize_policy,
    simulate_dispatch,
)
from ..scheduler.timeline import TIMELINE_DECISION_ACTIONS, build_job_timeline, summarize_timelines
from ..schemas import SchedulerPolicyUpdate, SchedulerSimulateInput

router = APIRouter()


@router.get('/api/scheduler/policy')
def get_scheduler_policy():
    with database.Session.begin() as db:
        return serialize_policy(get_or_create_policy(db))


@router.put('/api/scheduler/policy')
def update_scheduler_policy(body: SchedulerPolicyUpdate):
    with database.Session.begin() as db:
        policy = get_or_create_policy(db)
        data = body.model_dump(exclude={'apply_preset'})
        if body.apply_preset and body.mode in POLICY_PRESETS:
            data.update(POLICY_PRESETS[body.mode]['weights'])
        for field, value in data.items():
            setattr(policy, field, value)
        policy.updated_at = now()
        db.flush()
        return serialize_policy(policy)


@router.get('/api/scheduler/state')
def get_scheduler_state(decision_limit: int = 30):
    return cluster_service.scheduler_state(decision_limit)


@router.get('/api/scheduler/decisions')
def list_scheduler_decisions(
    limit: int = 50,
    action: Literal['dispatch', 'yield', 'defer', 'reject', 'fallback', 'blocked', 'drain'] | None = None,
    source: str | None = None,
    node_id: str | None = None,
):
    with database.Session() as db:
        stmt = select(SchedulerDecision).order_by(SchedulerDecision.recorded_at.desc(), SchedulerDecision.id.desc())
        if action:
            stmt = stmt.where(SchedulerDecision.action == action)
        else:
            # Per-host "took nothing" summaries are diagnostics; request them with action=blocked.
            stmt = stmt.where(SchedulerDecision.action != 'blocked')
        if source:
            stmt = stmt.where(SchedulerDecision.source == source)
        if node_id:
            stmt = stmt.where(SchedulerDecision.selected_node_id == node_id)
        stmt = stmt.limit(max(1, min(limit, 300)))
        return [encode(d) for d in db.scalars(stmt).all()]


@router.post('/api/scheduler/simulate')
def simulate_scheduler(body: SchedulerSimulateInput):
    with database.Session.begin() as db:
        return simulate_dispatch(
            db,
            model=body.model,
            source=body.source,
            priority=body.priority,
            max_tokens=body.max_tokens,
            sla_class=body.sla_class,
            deadline_seconds=body.deadline_seconds,
            preferred_node_id=body.preferred_node_id.strip() if body.preferred_node_id else None,
            fallback_models=body.fallback_models,
            allow_defer=body.allow_defer,
            session_id=body.session_id.strip() if body.session_id else None,
            prompt_prefix=body.prompt_prefix,
        )


@router.get('/api/scheduler/timeline')
def scheduler_timeline(
    experiment_id: str | None = Query(default=None, max_length=64),
    source: str | None = Query(default=None, max_length=80),
    model: str | None = Query(default=None, max_length=100),
    since_minutes: int = Query(default=60, ge=1, le=60 * 24 * 30),
    limit: int = Query(default=500, ge=1, le=5000),
    slo_ttft_ms: float | None = Query(default=None, gt=0),
    include_items: bool = True,
):
    """Scheduling timelines (submit → claim → first token → finish) plus a baseline summary.

    Control jobs (model load/unload, storage, resource recovery) are excluded. Each item is
    labeled `live` or `simulated` (demo node or simulated result).
    """
    with database.Session() as db:
        stmt = select(Job).where(Job.created_at >= now() - timedelta(minutes=since_minutes))
        if experiment_id:
            stmt = stmt.where(Job.parameters['experiment']['id'].as_string() == experiment_id)
        if source:
            stmt = stmt.where(Job.source == source)
        if model:
            stmt = stmt.where(Job.model == model)
        rows = db.scalars(stmt.order_by(Job.created_at.desc()).limit(limit + 1)).all()
        truncated = len(rows) > limit
        jobs = [
            j for j in rows[:limit]
            if not any((j.parameters or {}).get(k) for k in ('model_action', 'storage_delete', 'resource_recovery'))
        ]
        decisions: dict[str, list[SchedulerDecision]] = {}
        ids = [j.id for j in jobs]
        for start in range(0, len(ids), 500):
            chunk = ids[start:start + 500]
            for dec in db.scalars(select(SchedulerDecision).where(
                SchedulerDecision.job_id.in_(chunk), SchedulerDecision.action.in_(TIMELINE_DECISION_ACTIONS),
            )).all():
                if dec.job_id is not None:
                    decisions.setdefault(dec.job_id, []).append(dec)
        demo_nodes = {n.id for n in db.scalars(select(Node).where(Node.mode == 'demo')).all()}
        items = []
        for j in jobs:
            simulated = j.node_id in demo_nodes or bool((j.result or {}).get('simulated'))
            items.append(build_job_timeline(j, decisions.get(j.id, []), label='simulated' if simulated else 'live'))
    return {
        'window_minutes': since_minutes,
        # True when the window held more jobs than `limit`: the summary covers only the newest ones.
        'truncated': truncated,
        'summary': summarize_timelines(items, slo_ttft_ms=slo_ttft_ms),
        'items': items if include_items else [],
    }
