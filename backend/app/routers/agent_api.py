"""Host agent protocol: heartbeat, claim, report, artifact upload, remote storage deletion."""
import base64
import binascii
import time
from datetime import timedelta
from uuid import uuid4

from fastapi import APIRouter, Depends, Header, HTTPException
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
from ..schemas import AgentArtifactUpload, Heartbeat, LlamaInstanceRequest, Report
from ..ssh_telemetry import TelemetryError

router = APIRouter()


STORAGE_DELETE_CLAIM_S = 90  # > SSH command timeout; a stale claim may be retried
DKOL_RESOURCE_RETRY_S = 60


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
            require_idle(entry['provider'], node_dict(node)['metrics'], router_unloads=True)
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


@router.post('/api/agent/nodes/{node_id}/llama-instances', dependencies=[Depends(agent_auth)])
def remote_llama_instances(node_id: str, body: LlamaInstanceRequest):
    """Run GCC's per-GPU llama-server actions on a remote host over SSH (the remote agent cannot reach its shell)."""
    from ..runtime_autostart import remote_instance_action
    with database.Session.begin() as db:
        node = db.get(Node, node_id)
        if not node or not node.connection_host:
            raise ApiError(409, 'remote_host_required', 'Remote host required.')
        host = node.connection_host
        if body.action != 'instances':
            # Starting or stopping processes is bound to the running model-action job that asked for it.
            job = db.get(Job, body.job_id) if body.job_id else None
            # A load attempt may also stop the instance it started (timeout or failed start).
            allowed = ('load',) if body.action == 'instance_load' else ('load', 'unload')
            active = (job is not None and job.node_id == node_id and job.attempt_id == body.attempt_id
                      and job.status == 'running' and job.model == f'lmstudio:{body.model}')
            if body.replica:
                # An inference request may start (or stop its failed start of) a replica only on the GPU it was assigned.
                active = (active and not (job.parameters or {}).get('model_action')
                          and job.assigned_gpu_index is not None and body.gpu_indices == [job.assigned_gpu_index])
            else:
                active = active and job.parameters.get('model_action') in allowed
            if not active:
                raise ApiError(409, 'attempt_not_active', 'Model action attempt is no longer active.')
    try:
        result = remote_instance_action(node_id, host, body.action, model=body.model,
                                        gpu_indices=body.gpu_indices, context_length=body.context_length,
                                        replica=body.replica, parallel_slots=body.parallel_slots,
                                        kv_cache_quantization=body.kv_cache_quantization,
                                        flash_attention=body.flash_attention)
    except TelemetryError as exc:
        raise ApiError(409, exc.code, str(exc)) from exc
    except Exception as exc:  # SSH errors may echo remote text; never relay it.
        raise ApiError(502, 'ssh_command_failed', 'The SSH command did not complete.') from exc
    if body.action != 'instances':
        ssh_mod.ssh_telemetry.trigger_poll(node_id)
    return result


def remote_address_matches(node: Node, worker_host: str | None) -> bool:
    # Legacy workers are accepted until an address change requires a fresh worker.
    return (worker_host == node.connection_host if worker_host is not None
            else not (node.metrics or {}).get('remote_address_pending'))


@router.put('/api/agent/nodes/{node_id}', dependencies=[Depends(agent_auth)])
def heartbeat(node_id: str, body: Heartbeat, x_remote_host: str | None = Header(default=None)):
    if len(node_id) > 100 or not node_id:
        raise HTTPException(422, 'Invalid node ID')
    with database.Session.begin() as db:
        existing = db.get(Node, node_id, with_for_update=True)
        if existing and bool(existing.connection_host) != bool(body.metrics.get('remote')):
            raise ApiError(409, 'node_id_conflict', 'This host ID is already used by a different connection type.')
        if existing and existing.connection_host and not remote_address_matches(existing, x_remote_host):
            raise ApiError(409, 'host_address_changed', 'The worker is using a previous host address.')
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
def claim(node_id: str, x_remote_host: str | None = Header(default=None)):
    with database.Session.begin() as db:
        node = db.get(Node, node_id, with_for_update=True)
        if not node or node.maintenance or node.last_seen < now() - timedelta(seconds=20):
            return {'job': None}
        if node.connection_host:
            if (node.metrics or {}).get('remote_address_pending') or not remote_address_matches(node, x_remote_host):
                return {'job': None}
            node.metrics = ssh_mod.ssh_telemetry.overlay(node_id, node.metrics)
        active_holders = db.scalars(
            select(Job).where(Job.node_id == node_id, Job.status.in_(ACTIVE))
        ).all()
        if active_holders:
            # Fast path only; select_job_for_claim re-evaluates every blocker. A host can still take work when
            # its shared batch has a free slot, a replica has a free slot, or a GPU is not in use at all.
            from ..scheduler.node_state import (
                is_confined_shared_holder,
                is_direct_replica_holder,
                is_router_holder,
                node_has_free_llm_batch_slot,
                remote_router_replica_host,
                shared_direct_llama_placement,
            )
            shared = [h for h in active_holders if h.assigned_gpu_index is None]
            shared_gpus, shared_models = shared_direct_llama_placement(node.metrics)
            router_host = bool(node.connection_host) and remote_router_replica_host(node.metrics)
            if router_host:
                # Router requests share cards with replicas by VRAM only, and the router itself may be free.
                router_busy = any(is_router_holder(h, shared_models) for h in shared)
                shared = [h for h in shared if not is_router_holder(h, shared_models)]
            confined = all(is_confined_shared_holder(h, shared_gpus, shared_models) for h in shared)
            node_gpus = (node.metrics or {}).get('gpus') if isinstance(node.metrics, dict) else []
            busy_gpus = {h.assigned_gpu_index for h in active_holders if h.assigned_gpu_index is not None}
            if shared and confined:
                busy_gpus |= set(shared_gpus or ())
            gpu_free = (
                (not node.connection_host or router_host) and isinstance(node_gpus, list) and (not shared or confined)
                and len(busy_gpus) < len(node_gpus)
            ) or (router_host and not router_busy and not shared)
            replica_busy = any(is_direct_replica_holder(h) for h in active_holders)
            can_batch = (bool(shared) and node_has_free_llm_batch_slot(node.metrics, active_holders)) or replica_busy
            if not (gpu_free or can_batch):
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
        slots = (job.runtime_state or {}).get('resource_wait_slots', [])
        if body.status == 'resource_wait':
            if (job.parameters or {}).get('task_type') != 'dkol_image' or job.status == 'unknown':
                raise HTTPException(409, 'Only a confirmed Digital KOL execution can wait for resources')
            if not job.cancel_requested and job.status != 'cancelling':
                timestamp = now().timestamp()
                slots = [entry for entry in slots if entry['retry_at'] > timestamp and
                         (entry['node_id'], entry['gpu_index']) != (job.node_id, job.assigned_gpu_index)]
                slots.append({'node_id': job.node_id, 'gpu_index': job.assigned_gpu_index,
                              'retry_at': timestamp + DKOL_RESOURCE_RETRY_S})
                message = body.message or '生圖資源不足，等待重新派送。'
                job.status = 'queued'
                job.runtime_state = {'phase': 'waiting_resources', 'message': message, 'resource_wait_slots': slots}
                job.node_id = job.assigned_gpu_index = job.attempt_id = job.lease_until = None
                job.started_at = job.finished_at = job.error = job.result = None
                job.progress = 0
                record(db, job, message)
                return {'status': 'queued', 'terminal': False}
            body.status = 'cancelled'
        if body.runtime_state is not None:
            job.runtime_state = {key: value for key, value in body.runtime_state.items() if key != 'resource_wait_slots'}
            if slots:
                job.runtime_state = {**job.runtime_state, 'resource_wait_slots': slots}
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
