"""Host agent protocol: heartbeat, claim, report, artifact upload, remote storage deletion."""
import base64
import binascii
import logging
import threading
import time
from contextlib import suppress
from datetime import timedelta
from uuid import uuid4

from fastapi import APIRouter, Depends, Header, HTTPException
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert

from .. import artifacts as artifacts_mod
from .. import db as database
from .. import load_failover
from .. import lost_claims
from .. import ssh_setup
from .. import vram_records
from .. import ssh_telemetry as ssh_mod
from .. import stall_watch
from .. import webhooks as webhooks_mod
from ..artifacts import delete_artifact_file, store_artifact_file
from ..deps import agent_auth
from ..energy import (
    record_power_sample,
)
from ..errors import ApiError
from ..hardware_history import record_hardware_sample
from ..job_records import ACTIVE, public_job_dict, record
from ..manual_unload import pick_manual_unload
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
from ..scheduler.dispatch import pick_idle_comfy_release
from ..schemas import AgentArtifactUpload, Heartbeat, LlamaInstanceRequest, Report
from ..ssh_telemetry import TelemetryError

MAX_ARTIFACTS_PER_JOB = 64
# Agents wait 10 s for the answer to a claim. A job picked later than this would go to a closed connection.
CLAIM_ANSWER_S = 9.0

router = APIRouter()

INSTANCE_CONFIG_KEY = 'instance_config'
INSTANCE_CONFIG_FIELDS = ('context_length', 'parallel_slots', 'kv_cache_quantization', 'gpu_indices', 'evict', 'resize')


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
            if job is None or job.node_id != node_id or job.attempt_id != body.attempt_id or job.status != 'running':
                raise ApiError(409, 'attempt_not_active', 'Model action attempt is no longer active.')
            gpu_indices = body.gpu_indices or []
            if body.replica:
                # An inference request may start (or stop its failed start of) an instance only on the GPU it was
                # assigned, and unload there an idle instance of another model the scheduler chose to evict.
                from ..scheduler.node_state import replica_model_id
                target = f'lmstudio:{body.model}'
                active = (not (job.parameters or {}).get('model_action')
                          and job.assigned_gpu_index is not None and bool(gpu_indices)
                          and gpu_indices[0] == job.assigned_gpu_index)
                if active and replica_model_id(job.model) != target:
                    others = db.scalars(select(Job).where(
                        Job.node_id == node_id, Job.status.in_(ACTIVE), Job.assigned_gpu_index == job.assigned_gpu_index,
                    )).all()
                    active = (body.action == 'instance_unload' and len(gpu_indices) == 1
                              and not any(replica_model_id(o.model) == target for o in others))
            else:
                active = (job.model == f'lmstudio:{body.model}'
                          and (job.parameters or {}).get('model_action') in allowed)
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
        if not existing and x_remote_host is not None:
            # Remote hosts exist only through registration; a late worker must not recreate a removed host.
            raise ApiError(410, 'node_removed', 'This remote host is not registered.')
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
            # Keep the saved-login SSH inventory (ssh_setup) apart from inference capabilities and live placement.
            old_metrics = existing.metrics or {}
            values['metrics']['ssh_remembered'] = bool(old_metrics.get('ssh_remembered'))
            if 'ssh_inventory' in old_metrics:
                values['metrics']['ssh_inventory'] = old_metrics['ssh_inventory']
            snapshot = old_metrics.get('lmstudio_snapshot')
            if body.metrics.get('lmstudio', {}).get('status') == 'online':
                snapshot = {'source': 'API', 'at': ts.isoformat(),
                            'names': [m.name for m in body.model_catalog if m.runtime == 'lmstudio']}
            if snapshot:
                values['metrics']['lmstudio_snapshot'] = snapshot
        update = {k: v for k, v in values.items() if k not in ('id', 'maintenance')}
        db.execute(insert(Node).values(**values).on_conflict_do_update(index_elements=['id'], set_=update))
        # A remote worker heartbeat carries GPU readings only through the SSH telemetry overlay; without
        # it, the saved-login SSH scan records that host's samples instead.
        if not body.metrics.get('remote') or values['metrics'].get('gpus'):
            record_power_sample(db, node_id=node_id, node_name=values['name'], mode=body.mode, metrics=values['metrics'], recorded_at=ts)
            record_hardware_sample(db, node_id=node_id, node_name=values['name'], mode=body.mode, metrics=values['metrics'], recorded_at=ts)
        saved = db.get(Node, node_id, populate_existing=True)
        if saved is not None:
            vram_records.observe(db, saved)
        settings = {
            'default_runtime': saved.default_runtime if saved is not None else None,
            'runtime_autostart': bool(saved.runtime_autostart) if saved is not None else False,
        }
    return {'ok': True, 'settings': settings}


def last_model_control_query(node_id: str, model: str):
    """Action ('load' / 'unload') of the latest completed model control for a model on a host.

    Model controls are a few hundred rows; inference jobs are hundreds of thousands with whole prompts in
    `parameters`. MATERIALIZED makes PostgreSQL collect the controls through ix_jobs_param_model_action first.
    With a plain ORDER BY finished_at LIMIT 1 it may walk every newer job of the host instead, inside the claim's
    node lock: over 80 s on 2026-12-23, so the agent gave up and the claimed job was never run.
    """
    action = Job.parameters['model_action'].as_string()
    controls = (
        select(Job.id, Job.node_id, Job.model, Job.status, Job.finished_at, action.label('action'))
        .where(action.in_(('load', 'unload')))
        .cte('controls')
        .prefix_with('MATERIALIZED', dialect='postgresql')
    )
    return (
        select(controls.c.action)
        .where(controls.c.node_id == node_id, controls.c.model == model, controls.c.status == 'completed')
        .order_by(controls.c.finished_at.desc(), controls.c.id)
        .limit(1)
    )


class ClaimTooLate(Exception):
    """The agent has stopped waiting for this claim; raised inside the transaction to roll it back."""


def ensure_agent_waits(node_id: str, asked_at: float) -> None:
    waited = time.monotonic() - asked_at
    if waited > CLAIM_ANSWER_S:
        logging.getLogger(__name__).warning('Claim by %s took %.1fs; the agent has given up, so no job was handed out', node_id, waited)
        raise ClaimTooLate


@router.post('/api/agent/nodes/{node_id}/claim', dependencies=[Depends(agent_auth)])
def claim(node_id: str, x_remote_host: str | None = Header(default=None),
          x_gcc_claim: str | None = Header(default=None)):
    controls_only = (x_gcc_claim or '').strip().lower() == 'manual-unload'
    asked_at = time.monotonic()
    with suppress(ClaimTooLate), database.Session.begin() as db:
        node = db.get(Node, node_id, with_for_update=True)
        ensure_agent_waits(node_id, asked_at)  # It may have queued for the node lock behind a slow claim.
        if not node or node.last_seen < now() - timedelta(seconds=20):
            return {'job': None}
        if node.connection_host:
            if (node.metrics or {}).get('remote_address_pending') or not remote_address_matches(node, x_remote_host):
                return {'job': None}
            node.metrics = ssh_mod.ssh_telemetry.overlay(node_id, node.metrics)
        # Manual unloads go first and need no free slot: an operator can clear a model from a busy
        # host or one in maintenance. One still in use waits for its jobs (see manual_unload).
        manual = pick_manual_unload(db, node_id)
        control = manual or pick_idle_comfy_release(db, node, now())
        if control is not None:
            # Settle a finished load's VRAM measurement before this unload changes the host's memory.
            vram_records.observe(db, node)
            control.status = 'running'
            control.node_id = node_id
            control.assigned_gpu_index = None
            control.attempt_id = str(uuid4())
            control.started_at = now()
            control.lease_until = now() + timedelta(seconds=30)
            control.runtime_state = lost_claims.mark(control.runtime_state)
            kind = '手動卸載' if manual else '自動釋放閒置 ComfyUI 快取'
            record(db, control, f'{kind}派送至 {node.name}（不佔推論執行槽）。')
            data = public_job_dict(control)
            data['scheduler_decision'] = {'manual_unload': bool(manual), 'idle_cache_release': not manual, 'shares_host': True}
            ensure_agent_waits(node_id, asked_at)
            return {'job': data}
        if controls_only or node.maintenance:
            return {'job': None}
        active_holders = db.scalars(
            select(Job).where(Job.node_id == node_id, Job.status.in_(ACTIVE))
        ).all()
        if active_holders:
            # Fast path only; select_job_for_claim re-evaluates every blocker. A host can still take work when
            # its shared batch has a free slot, a replica has a free slot, or a GPU is not in use at all.
            from ..scheduler.node_state import (
                comfyui_gpu_placement,
                is_confined_comfyui_holder,
                is_confined_shared_holder,
                is_direct_replica_holder,
                node_has_free_llm_batch_slot,
                remote_instance_host,
                shared_direct_llama_placement,
            )
            shared = [h for h in active_holders if h.assigned_gpu_index is None]
            shared_gpus, shared_models = shared_direct_llama_placement(node.metrics)
            comfy_gpus = comfyui_gpu_placement(node.metrics)
            confined = all(
                is_confined_shared_holder(h, shared_gpus, shared_models) or is_confined_comfyui_holder(h, comfy_gpus)
                for h in shared
            )
            metrics = node.metrics if isinstance(node.metrics, dict) else {}
            raw_lms = metrics.get('lmstudio')
            lms = raw_lms if isinstance(raw_lms, dict) else {}
            # Instances of several models may share a card, so a card in use can still take work: VRAM decides.
            instance_capable = lms.get('backend') == 'direct_llama' and lms.get('cuda_replicas') is True
            instance_host = bool(node.connection_host) and remote_instance_host(metrics)
            raw_gpus = metrics.get('gpus')
            node_gpus = raw_gpus if isinstance(raw_gpus, list) else []
            busy_gpus = {h.assigned_gpu_index for h in active_holders if h.assigned_gpu_index is not None}
            if shared and confined:
                busy_gpus |= set(shared_gpus or ()) | set(comfy_gpus or ())
            gpu_free = (
                (not node.connection_host or instance_host or 'dkol:breezyvoice' in (node.capabilities or []))
                and (not shared or confined)
                and (instance_capable or len(busy_gpus) < len(node_gpus))
            )
            replica_busy = any(is_direct_replica_holder(h) for h in active_holders)
            can_batch = (bool(shared) and node_has_free_llm_batch_slot(node.metrics, list(active_holders))) or replica_busy
            if not (gpu_free or can_batch):
                return {'job': None}
        picked = select_job_for_claim(db, node)
        if not picked:
            return {'job': None}
        job, dispatch_reason, decision_meta = picked
        # Settle any finished load on this host with the last reading before this job changes its memory.
        vram_records.observe(db, node)
        job.status = 'running'
        job.node_id = node_id
        job.assigned_gpu_index = decision_meta.get('assigned_gpu_index')
        job.attempt_id = str(uuid4())
        job.started_at = now()
        job.lease_until = now() + timedelta(seconds=30)
        instance_config = decision_meta.get('replica_load_config')
        state = {k: v for k, v in (job.runtime_state or {}).items() if k != INSTANCE_CONFIG_KEY}
        if isinstance(instance_config, dict):
            # The scheduler counts this instance's VRAM on its cards until the host reports the process.
            state[INSTANCE_CONFIG_KEY] = {k: instance_config[k] for k in INSTANCE_CONFIG_FIELDS if k in instance_config}
        job.runtime_state = lost_claims.mark(state)
        record(db, job, dispatch_reason)
        vram_records.capture_baseline(db, node, job)
        data = public_job_dict(job)
        data['assigned_gpu_uuid'] = decision_meta.get('assigned_gpu_uuid')
        data['scheduler_decision'] = decision_meta
        # LM Studio's OpenAI-compatible endpoint calls disabled reasoning "none".
        # Translate only the worker payload so the original request survives retries.
        if job.model.startswith('lmstudio:') and (job.parameters or {}).get('reasoning_effort') == 'off':
            data['parameters'] = {**data['parameters'], 'reasoning_effort': 'none'}
        if not job.parameters.get('model_action'):
            data['keep_model_loaded'] = db.scalar(last_model_control_query(node_id, job.model)) == 'load'
        ensure_agent_waits(node_id, asked_at)
        return {'job': data}
    return {'job': None}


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
            existing_count = db.scalar(
                select(func.count()).select_from(JobArtifact).where(JobArtifact.job_id == job.id)
            ) or 0
            if existing_count >= MAX_ARTIFACTS_PER_JOB:
                raise HTTPException(422, f'Maximum artifacts per job ({MAX_ARTIFACTS_PER_JOB}) exceeded')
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
    refresh_host: str | None = None
    response_payload: dict
    with database.Session.begin() as db:
        job = db.get(Job, job_id, with_for_update=True)
        if not job:
            raise HTTPException(404, 'Job not found')
        if job.node_id != body.node_id or job.attempt_id != body.attempt_id:
            raise HTTPException(409, 'Stale or mismatched execution attempt')
        if job.status not in ACTIVE:
            return {'status': job.status, 'terminal': True}
        if lost_claims.unanswered(job):
            job.runtime_state = lost_claims.answered(job.runtime_state)
        prev_status = job.status
        progressed = stall_watch.is_progress(body.status, body.progress, job.progress, body.message, body.runtime_state)
        if job.status == 'unknown' and (job.runtime_state or {}).get(stall_watch.STALLED_KEY) and not progressed:
            # A lease pulse alone does not revive an attempt marked stalled; real progress does.
            return {'status': 'unknown', 'terminal': False}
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
        if body.status == 'completed' and job.model:
            load_failover.unblock(job.node_id, job.model)
        if (
            body.status == 'failed' and job.status == 'running' and load_failover.eligible(job)
            and (load_failover.is_model_load_failure(body.message)
                 or (body.runtime_state or {}).get('error_code') == 'model_load_failed')
        ):
            node = db.get(Node, job.node_id)
            load_failover.block(job.node_id, job.model)
            params = dict(job.parameters or {})
            params[load_failover.TRIED_KEY] = [*(params.get(load_failover.TRIED_KEY) or []), {
                'node_id': job.node_id, 'node_name': node.name if node else job.node_id,
                'model': job.model, 'error': (body.message or '')[:300],
            }]
            job.parameters = params
            plan = load_failover.plan_failover(db, job)
            if plan is not None:
                candidates, remaining = plan
                if len(candidates) > 1:
                    job.parameters = {**params, 'candidate_models': candidates}
                failed_on = node.name if node else job.node_id
                message = (f'{failed_on} 無法載入 {job.model}，自動改派其他主機／執行環境重試'
                           f'（剩餘候選：{"、".join(f"{n} {m}" for n, m in remaining[:4])}）。')
                job.status = 'queued'
                job.runtime_state = {'phase': 'load_failover', 'message': message}
                job.node_id = job.assigned_gpu_index = job.attempt_id = job.lease_until = None
                job.started_at = job.finished_at = job.error = job.result = None
                job.progress = 0
                record(db, job, message)
                return {'status': 'queued', 'terminal': False}
            body.message = (f'所有可用主機／執行環境都無法載入模型（已嘗試：{load_failover.describe_attempts(params)}）。'
                            f'最後錯誤：{body.message}')
            body.runtime_state = {**(body.runtime_state or {}), 'phase': 'failed', 'error_code': 'model_load_failed'}
        if body.runtime_state is not None:
            kept = {k: v for k, v in (job.runtime_state or {}).items() if k == INSTANCE_CONFIG_KEY}
            job.runtime_state = {key: value for key, value in body.runtime_state.items()
                                 if key not in ('resource_wait_slots', INSTANCE_CONFIG_KEY)} | kept
            if slots:
                job.runtime_state = {**job.runtime_state, 'resource_wait_slots': slots}
        if progressed:
            state = {k: v for k, v in (job.runtime_state or {}).items() if k != stall_watch.STALLED_KEY}
            job.runtime_state = {**state, stall_watch.PROGRESS_KEY: now().isoformat()}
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
                if isinstance(job.parameters, dict) and job.parameters.get('model_action') == 'load':
                    loaded_on = db.get(Node, job.node_id) if job.node_id else None
                    refresh_host = loaded_on.connection_host if loaded_on else None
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
    if refresh_host:
        schedule_vram_reading(refresh_host)
    return response_payload


def schedule_vram_reading(host: str, delay_s: float = 1.5) -> None:
    """Read a remote host's GPU memory soon after a load, so the load is measured before the next model control."""
    def read():
        try:
            ssh_setup.refresh_hardware(host)
        except Exception:
            logging.getLogger(__name__).info('Post-load VRAM reading skipped for %s', host)
    timer = threading.Timer(delay_s, read)
    timer.daemon = True
    timer.start()
