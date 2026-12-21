"""Job lifecycle operations shared by the console API and the External API."""

from fastapi import HTTPException, Request, Response
from sqlalchemy import select

from . import db as database
from . import webhooks as webhooks_mod
from .artifacts import ALLOWED_MIME_TYPES, load_artifact_bytes, safe_content_disposition
from .errors import ApiError
from .host_auth import get_node_unlock_expiry
from .job_records import encode, public_job_dict, record
from .models import (
    Event,
    HardwareEvent,
    Job,
    JobArtifact,
    Node,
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



def resolve_job(job_id: str, resolution: str, reason: str | None, request: Request | None,
                verified_auth_version: int | None = None):
    """Operator close-out of an unknown job: settle it as failed or cancelled and free the host's slot."""
    webhook_url: str | None = None
    webhook_secret: str | None = None
    with database.Session.begin() as db:
        job = db.get(Job, job_id, with_for_update=True)
        if not job:
            raise HTTPException(404, 'Job not found')
        node = db.get(Node, job.node_id) if job.node_id else None
        unlocked = (verified_auth_version is not None and node is not None and node.auth_version == verified_auth_version)
        if node is not None and node.auth_password_hash and not unlocked and get_node_unlock_expiry(request, node) is None:
            raise ApiError(403, 'host_locked', 'Unlock this host before force-closing its job.',
                           headers={'X-Host-Auth-Required': 'true'})
        if job.status != 'unknown':
            raise ApiError(409, 'job_not_unknown', 'Only unknown jobs may be resolved.')
        ts = now()
        job.status = resolution
        if resolution == 'cancelled':
            job.cancel_requested = True
        job.finished_at = ts
        job.lease_until = None
        job.result = None
        cleaned_reason = (reason or '').strip()
        job.error = cleaned_reason or f'操作員強制結案（{resolution}）並釋放主機工作槽。'
        record(db, job, f'操作員強制結案（{resolution}）：{job.error}')
        if job.node_id:
            db.add(HardwareEvent(
                recorded_at=ts,
                node_id=job.node_id,
                node_name=node.name if node else job.node_id,
                gpu_index=None,
                severity='warning',
                event_type='job_resolved',
                message=f'任務 {job.id} 已由操作員強制結案（{resolution}）並釋放工作槽：{job.error}'[:1000],
                acknowledged=True,
                simulated=bool(node and node.mode == 'demo'),
            ))
        result_snapshot = public_job_dict(job)
        if isinstance(job.parameters, dict):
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
            'Content-Disposition': safe_content_disposition(
                filename,
                ALLOWED_MIME_TYPES.get(mime_type, ''),
                disposition='inline',
            ),
            'X-Content-Type-Options': 'nosniff',
            'Content-Security-Policy': "sandbox; default-src 'none'",
        },
    )
