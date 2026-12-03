"""Job lifecycle operations shared by the console API and the External API."""

from fastapi import HTTPException, Response
from sqlalchemy import select

from . import db as database
from . import webhooks as webhooks_mod
from .artifacts import load_artifact_bytes
from .errors import ApiError
from .job_records import encode, public_job_dict, record
from .models import (
    Event,
    Job,
    JobArtifact,
    now,
)
from .scheduler import (
    explain_job_scheduling,
)


def get_job_detail(job_id: str):
    with database.Session() as db:
        job = db.get(Job, job_id)
        if not job:
            raise HTTPException(404, 'Job not found')
        return {**public_job_dict(job), 'events': [encode(e) for e in db.scalars(select(Event).where(Event.job_id == job_id).order_by(Event.id))]}


def cancel_job(job_id: str):
    webhook_url: str | None = None
    webhook_secret: str | None = None
    result_snapshot: dict
    with database.Session.begin() as db:
        job = db.get(Job, job_id, with_for_update=True)
        if not job:
            raise HTTPException(404, 'Job not found')
        became_cancelled = False
        if job.status == 'queued':
            job.cancel_requested = True
            job.status = 'cancelled'
            job.finished_at = now()
            record(db, job, '已取消排隊任務。')
            became_cancelled = True
        elif job.status == 'unknown':
            job.cancel_requested = True
            job.status = 'cancelled'
            job.finished_at = now()
            job.error = '已手動取消未確認任務並釋放節點插槽。'
            record(db, job, job.error)
            became_cancelled = True
        elif job.status == 'running':
            if job.parameters.get('model_action'):
                raise ApiError(409, 'model_action_in_flight', 'The model operation was already sent; wait for the runtime to confirm it.')
            job.cancel_requested = True
            job.status = 'cancelling'
            record(db, job, '已請求取消，等待 Agent 確認停止。')
        result_snapshot = public_job_dict(job)
        if became_cancelled and isinstance(job.parameters, dict):
            webhook_url = job.parameters.get('webhook_url')
            webhook_secret = job.parameters.get('webhook_secret')
    if webhook_url:
        webhooks_mod.schedule_webhook_delivery(result_snapshot, webhook_url, webhook_secret)
    return result_snapshot


def explain_job(job_id: str):
    """A snapshot of dynamic scheduling scores and constraints, not an execution time guarantee."""
    with database.Session.begin() as db:
        result = explain_job_scheduling(db, job_id)
        if result is None:
            raise HTTPException(404, 'Job not found')
        return result


def retry_job(job_id: str):
    with database.Session.begin() as db:
        old = db.get(Job, job_id, with_for_update=True)
        if not old:
            raise HTTPException(404, 'Job not found')
        if old.status not in ('failed', 'cancelled'):
            raise HTTPException(409, 'Only confirmed failed or cancelled jobs may be retried')
        if old.parameters.get('model_action'):
            raise ApiError(409, 'model_action_retry_unsupported', 'Resubmit model operations from model management so host state is re-checked.')
        job = Job(name=old.name, source=old.source, model=old.model, priority=old.priority, steps=old.steps, parameters=dict(old.parameters))
        db.add(job)
        db.flush()
        record(db, job, f'重新建立自任務 {old.id}。')
        return public_job_dict(job)


def artifact_response(artifact_id: str):
    with database.Session() as db:
        art = db.get(JobArtifact, artifact_id)
        if not art:
            raise HTTPException(404, 'Artifact not found')
        storage_path = art.storage_path
        mime_type = art.mime_type
        filename = art.filename
    try:
        raw = load_artifact_bytes(storage_path)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(404, 'Artifact file not found') from exc
    return Response(
        content=raw,
        media_type=mime_type,
        headers={
            'Cache-Control': 'private, max-age=3600',
            'Content-Disposition': f'inline; filename="{filename}"',
        },
    )
