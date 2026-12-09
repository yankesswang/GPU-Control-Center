"""Scheduler policy, state, decision log and dispatch simulation."""
from typing import Literal

from fastapi import APIRouter
from sqlalchemy import select

from .. import cluster_service
from .. import db as database
from ..job_records import encode
from ..models import (
    SchedulerDecision,
    now,
)
from ..scheduler import (
    POLICY_PRESETS,
    get_or_create_policy,
    serialize_policy,
    simulate_dispatch,
)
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
    action: Literal['dispatch', 'yield', 'defer', 'reject', 'fallback'] | None = None,
    source: str | None = None,
    node_id: str | None = None,
):
    with database.Session() as db:
        stmt = select(SchedulerDecision).order_by(SchedulerDecision.recorded_at.desc(), SchedulerDecision.id.desc())
        if action:
            stmt = stmt.where(SchedulerDecision.action == action)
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
