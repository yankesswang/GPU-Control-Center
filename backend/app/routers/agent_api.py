"""Host agent protocol: heartbeat, claim, report, artifact upload, remote storage deletion."""
import base64
import binascii
import time
from datetime import timedelta
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from .. import artifacts as artifacts_mod
from .. import db as database
from .. import ssh_telemetry as ssh_mod
from .. import webhooks as webhooks_mod
from ..artifacts import delete_artifact_file, store_artifact_file
from ..deps import agent_auth
from ..energy import (
    record_power_sample,
)
from ..errors import ApiError
from ..hardware_history import record_hardware_sample
from ..job_records import ACTIVE, public_job_dict, record
from ..models import (
    Job,
    JobArtifact,
    Node,
    now,
)
from ..node_views import node_dict
from ..scheduler import (
    select_job_for_claim,
)
from ..schemas import AgentArtifactUpload, Heartbeat, Report
from ..ssh_telemetry import TelemetryError

router = APIRouter()


STORAGE_DELETE_CLAIM_S = 90  # > SSH command timeout; a stale claim may be retried


@router.post('/api/agent/jobs/{job_id}/storage-delete', dependencies=[Depends(agent_auth)])
def execute_remote_storage_delete(job_id: str, body: Report):
    from ..model_storage import require_idle

    def load_active_job(db):
        job = db.get(Job, job_id, with_for_update=True)
        if (not job or job.node_id != body.node_id or job.attempt_id != body.attempt_id
                or job.status != 'running' or not job.lease_until or job.lease_until < now()
                or not job.parameters.get('storage_delete')):
            raise ApiError(409, 'attempt_not_active', 'Storage deletion attempt is no longer active.')
        return job

    # Phase 1 (short transaction): validate, return an earlier result, and claim the deletion.
    with database.Session.begin() as db:
        job = load_active_job(db)
        node = db.get(Node, job.node_id)
        if not node or not node.connection_host:
            raise ApiError(409, 'remote_host_required', 'Remote host required.')
        entry = job.parameters['storage_delete']
        if entry.get('kind') != 'file':
            raise ApiError(422, 'file_deletion_required', 'File deletion required.')
        state = dict(job.runtime_state or {})
        if state.get('storage_deleted'):
            return state['storage_deleted']
        started = state.get('storage_delete_started_at')
        if isinstance(started, (int, float)) and time.time() - started < STORAGE_DELETE_CLAIM_S:
            raise ApiError(409, 'storage_delete_in_progress', 'This deletion is already in progress.')
        try:
            require_idle(entry['provider'], node_dict(node)['metrics'])
        except RuntimeError as exc:
            raise ApiError(409, 'runtime_busy', str(exc)) from exc
        job.runtime_state = {**state, 'storage_delete_started_at': time.time()}
        node_id, entry_id = node.id, entry['id']

    # Phase 2: remote deletion over SSH without holding any row lock.
    try:
        result = ssh_mod.ssh_telemetry.model_storage(node_id, entry_id)
        error = None
    except (TelemetryError, OSError, ValueError) as exc:
        result, error = None, exc

    # Phase 3 (short transaction): record the outcome on the same attempt.
    with database.Session.begin() as db:
        job = db.get(Job, job_id, with_for_update=True)
        state = dict((job.runtime_state if job else None) or {})
        state.pop('storage_delete_started_at', None)
        if result is not None:
            state['storage_deleted'] = result
        if job and job.attempt_id == body.attempt_id:
            job.runtime_state = state
    if error is not None:
        raise ApiError(502, 'storage_delete_unconfirmed',
                       'Remote deletion could not be confirmed. Refresh storage inventory.') from error
    return result


@router.put('/api/agent/nodes/{node_id}', dependencies=[Depends(agent_auth)])
def heartbeat(node_id: str, body: Heartbeat):
    if len(node_id) > 100 or not node_id:
        raise HTTPException(422, 'Invalid node ID')
    with database.Session.begin() as db:
        existing = db.get(Node, node_id, with_for_update=True)
        if existing and bool(existing.connection_host) != bool(body.metrics.get('remote')):
            raise ApiError(409, 'node_id_conflict', 'This host ID is already used by a different connection type.')
        ts = now()
        values = dict(id=node_id, **body.model_dump(), last_seen=ts, maintenance=False)
        if existing and existing.name_customized:
            values['name'] = existing.name
        if existing and existing.connection_host:
            values['metrics'] = ssh_mod.ssh_telemetry.overlay(node_id, values['metrics'])
        update = {k: v for k, v in values.items() if k not in ('id', 'maintenance')}
        db.execute(insert(Node).values(**values).on_conflict_do_update(index_elements=['id'], set_=update))
        record_power_sample(db, node_id=node_id, node_name=values['name'], mode=body.mode, metrics=values['metrics'], recorded_at=ts)
        record_hardware_sample(db, node_id=node_id, node_name=values['name'], mode=body.mode, metrics=values['metrics'], recorded_at=ts)
        saved = db.get(Node, node_id)
        settings = {
            'default_runtime': saved.default_runtime if saved is not None else None,
            'runtime_autostart': bool(saved.runtime_autostart) if saved is not None else False,
        }
    return {'ok': True, 'settings': settings}


@router.post('/api/agent/nodes/{node_id}/claim', dependencies=[Depends(agent_auth)])
def claim(node_id: str):
    with database.Session.begin() as db:
        node = db.get(Node, node_id, with_for_update=True)
        if not node or node.maintenance or node.last_seen < now() - timedelta(seconds=20):
            return {'job': None}
        if node.connection_host:
            node.metrics = ssh_mod.ssh_telemetry.overlay(node_id, node.metrics)
        active_holders = db.scalars(
            select(Job).where(Job.node_id == node_id, Job.status.in_(ACTIVE))
        ).all()
        if active_holders:
            if any(h.assigned_gpu_index is None for h in active_holders):
                return {'job': None}
            node_gpus = (node.metrics or {}).get('gpus') if isinstance(node.metrics, dict) else []
            if node.connection_host or not isinstance(node_gpus, list) or len(active_holders) >= len(node_gpus):
                return {'job': None}
        picked = select_job_for_claim(db, node)
        if not picked:
            return {'job': None}
        job, dispatch_reason, decision_meta = picked
        job.status = 'running'
        job.node_id = node_id
        job.assigned_gpu_index = decision_meta.get('assigned_gpu_index')
        job.attempt_id = str(uuid4())
        job.started_at = now()
        job.lease_until = now() + timedelta(seconds=30)
        record(db, job, dispatch_reason)
        data = public_job_dict(job)
        data['assigned_gpu_uuid'] = decision_meta.get('assigned_gpu_uuid')
        data['scheduler_decision'] = decision_meta
        if not job.parameters.get('model_action'):
            last_control = db.scalar(select(Job).where(Job.node_id == node_id, Job.model == job.model, Job.status == 'completed', Job.parameters['model_action'].as_string().in_(('load', 'unload'))).order_by(Job.finished_at.desc(), Job.id).limit(1))
            data['keep_model_loaded'] = bool(last_control and last_control.parameters['model_action'] == 'load')
        return {'job': data}


@router.post('/api/agent/jobs/{job_id}/artifacts', status_code=201, dependencies=[Depends(agent_auth)])
def upload_agent_artifact(job_id: str, body: AgentArtifactUpload):
    # Reject oversized payloads before decoding a second in-memory copy (base64 is ~4/3 of the bytes).
    if len(body.data_base64) > (artifacts_mod.MAX_ARTIFACT_BYTES + 2) // 3 * 4 + 1024:
        raise ApiError(413, 'artifact_too_large', f'Artifact exceeds maximum allowed size of {artifacts_mod.MAX_ARTIFACT_BYTES} bytes')
    try:
        raw_bytes = base64.b64decode(body.data_base64.strip(), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(422, 'Invalid base64 artifact payload') from exc
    if not raw_bytes:
        raise HTTPException(422, 'Artifact payload is empty')

    artifact_id = str(uuid4())
    stored_path: str | None = None
    try:
        with database.Session.begin() as db:
            job = db.get(Job, job_id, with_for_update=True)
            if not job:
                raise HTTPException(404, 'Job not found')
            if job.node_id != body.node_id or job.attempt_id != body.attempt_id:
                raise HTTPException(409, 'Stale or mismatched execution attempt')
            if job.status not in ACTIVE:
                raise ApiError(409, 'attempt_not_active', 'Artifacts can only be attached while the execution attempt is active.')
            try:
                meta = store_artifact_file(artifact_id, raw_bytes, body.filename, body.mime_type)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            stored_path = meta['storage_path']
            art = JobArtifact(
                id=artifact_id,
                job_id=job.id,
                filename=meta['filename'],
                mime_type=meta['mime_type'],
                size_bytes=meta['size_bytes'],
                width=meta['width'],
                height=meta['height'],
                sha256=meta['sha256'],
                storage_path=meta['storage_path'],
            )
            db.add(art)
            db.flush()
            return {
                'artifact_id': art.id,
                'job_id': art.job_id,
                'url': f'/api/artifacts/{art.id}',
                'api_url': f'/api/v1/artifacts/{art.id}',
                'filename': art.filename,
                'mime_type': art.mime_type,
                'size_bytes': art.size_bytes,
                'width': art.width,
                'height': art.height,
                'sha256': art.sha256,
            }
    except Exception:
        if stored_path is not None:
            delete_artifact_file(stored_path)
        raise


@router.post('/api/agent/jobs/{job_id}/report', dependencies=[Depends(agent_auth)])
def report(job_id: str, body: Report):
    webhook_url: str | None = None
    webhook_secret: str | None = None
    webhook_snapshot: dict | None = None
    should_refresh_ssh = False
    response_payload: dict
    with database.Session.begin() as db:
        job = db.get(Job, job_id, with_for_update=True)
        if not job:
            raise HTTPException(404, 'Job not found')
        if job.node_id != body.node_id or job.attempt_id != body.attempt_id:
            raise HTTPException(409, 'Stale or mismatched execution attempt')
        if job.status not in ACTIVE:
            return {'status': job.status, 'terminal': True}
        prev_status = job.status
        if body.runtime_state is not None:
            job.runtime_state = body.runtime_state
        if job.cancel_requested and body.status == 'running':
            job.status = 'cancelling'
            job.lease_until = now() + timedelta(seconds=30)
            return {'status': 'cancelling', 'terminal': False}
        # Cancellation wins over a completion arriving after the cancellation request.
        job.status = 'cancelled' if job.cancel_requested and body.status == 'completed' else body.status
        job.progress = max(job.progress, body.progress)
        job.lease_until = now() + timedelta(seconds=30)
        job.error = body.message if job.status in ('failed', 'unknown') else None
        if job.status in ('completed', 'cancelled', 'failed'):
            job.finished_at = now()
            job.lease_until = None
            job.result = body.result if job.status == 'completed' else None
            if job.status == 'completed':
                job.progress = 100
            record(db, job, body.message or f'任務狀態：{job.status}')
        elif body.message:
            record(db, job, body.message)
        should_notify = (
            job.status in ('completed', 'cancelled', 'failed')
            or (job.status == 'unknown' and prev_status != 'unknown')
        )
        if should_notify and isinstance(job.parameters, dict) and job.parameters.get('webhook_url'):
            webhook_url = job.parameters.get('webhook_url')
            webhook_secret = job.parameters.get('webhook_secret')
            webhook_snapshot = public_job_dict(job)
        if job.status in ('completed', 'cancelled', 'failed') and isinstance(job.parameters, dict) and (
            job.parameters.get('model_action') or job.parameters.get('resource_recovery')
        ):
            should_refresh_ssh = True
        response_payload = {'status': job.status, 'terminal': job.status not in ACTIVE}
    if should_refresh_ssh:
        ssh_mod.ssh_telemetry.trigger_poll(body.node_id)
    if webhook_url and webhook_snapshot is not None:
        webhooks_mod.schedule_webhook_delivery(webhook_snapshot, webhook_url, webhook_secret)
    return response_payload
