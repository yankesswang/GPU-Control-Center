"""Manual model unloads requested from the console or API.

An operator must be able to clear a model from any host at any time, including a host whose
inference slots are all busy or that is in maintenance. A manual unload therefore runs in its own
lane instead of competing for an inference slot:

* it is dispatched to its target host on the next claim, without needing a free slot;
* if the model it unloads is still serving jobs on that host, it waits until they finish, and in
  the meantime no new job for that model is dispatched there (the model drains).

Resource-recovery unloads created by the scheduler are not manual and keep their own path.
"""
from __future__ import annotations

from typing import Any

from sqlalchemy import select

from .job_records import ACTIVE
from .models import Job


def is_manual_unload(job: Job) -> bool:
    params = job.parameters or {}
    return params.get('model_action') == 'unload' and not params.get('resource_recovery')


def unload_covers(unload_model: str, model: str | None) -> bool:
    """Whether unloading `unload_model` affects a job running `model`."""
    if not model:
        return False
    if unload_model == 'comfyui:*':
        return model.startswith('comfyui:')
    return model == unload_model


def draining_models(queued_jobs: list[Job], node_id: str) -> set[str]:
    """Models with a manual unload waiting for this host: no new work for them is dispatched there."""
    return {
        j.model for j in queued_jobs
        if is_manual_unload(j) and (j.parameters or {}).get('target_node_id') == node_id
    }


def is_draining(draining: set[str], model: str | None) -> bool:
    return any(unload_covers(target, model) for target in draining)


def pending_manual_unload(db, node_id: str, model: str) -> Job | None:
    """A manual unload of `model` already queued or running for this host, if any."""
    rows = db.scalars(select(Job).where(
        Job.status.in_(('queued', *ACTIVE)),
        Job.model == model,
        Job.parameters['target_node_id'].as_string() == node_id,
        Job.parameters['model_action'].as_string() == 'unload',
    )).all()
    return next((j for j in rows if is_manual_unload(j)), None)


def pick_manual_unload(db, node_id: str) -> Job | None:
    """Row-lock the oldest queued manual unload for this host whose model no job is using now."""
    queued = db.scalars(select(Job).where(
        Job.status == 'queued',
        Job.parameters['target_node_id'].as_string() == node_id,
        Job.parameters['model_action'].as_string() == 'unload',
    ).order_by(Job.created_at, Job.id).with_for_update(skip_locked=True)).all()
    queued = [j for j in queued if is_manual_unload(j)]
    if not queued:
        return None
    active: list[Any] = db.scalars(select(Job).where(Job.node_id == node_id, Job.status.in_(ACTIVE))).all()
    for job in queued:
        in_use = any(
            unload_covers(job.model, holder.model)
            for holder in active
            if holder.id != job.id
        )
        if not in_use:
            return job
    return None
