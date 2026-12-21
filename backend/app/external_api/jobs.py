"""Enqueueing External API jobs, waiting for results, streaming, and image artifacts."""
from __future__ import annotations

import asyncio
import base64
import json
import time
from collections.abc import Callable
from typing import Any

from fastapi import HTTPException
from fastapi.encoders import jsonable_encoder
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .. import db as database
from ..artifacts import load_artifact_bytes
from ..context_guard import is_context_overflow_job_snapshot
from ..job_records import public_job_dict, record, strip_nul
from ..models import Job, JobArtifact
from ..scheduler import check_admission
from ..webhooks import validate_webhook_url
from .resolution import TERMINAL_STATUSES, _as_dict, _round_dim8


def _enqueue_external_job(
    *,
    name: str,
    source: str,
    model: str,
    priority: int,
    parameters: dict[str, Any],
    sla_class: str | None = None,
    idempotency_key: str | None = None,
    webhook_url: str | None = None,
    webhook_secret: str | None = None,
    validate_new_job: Callable[[Session], None] | None = None,
) -> tuple[dict[str, Any], bool]:
    key: str | None = None
    if idempotency_key is not None:
        stripped = idempotency_key.strip()
        if len(stripped) > 128:
            raise HTTPException(422, 'Idempotency-Key must be at most 128 characters')
        key = stripped or None

    params = dict(parameters)
    if webhook_url is not None and webhook_url.strip():
        try:
            cleaned_url = validate_webhook_url(webhook_url)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        params['webhook_url'] = cleaned_url
        if webhook_secret is not None and webhook_secret.strip():
            params['webhook_secret'] = webhook_secret.strip()

    rejection_reason: str | None = None
    try:
        with database.Session.begin() as db:
            if key:
                existing = db.scalar(
                    select(Job).where(Job.source == source, Job.idempotency_key == key)
                )
                if existing is not None:
                    return public_job_dict(existing), True

            if validate_new_job is not None:
                validate_new_job(db)

            allowed, reason = check_admission(
                db,
                source=source,
                model=model,
                sla_class=sla_class or 'standard',
                job_name=name,
            )
            if not allowed:
                # Commit the recorded rejection decision; raise once the transaction has closed.
                rejection_reason = reason or 'Queue admission quota exceeded for this service'
            else:
                job = Job(
                    name=name[:120],
                    source=source,
                    idempotency_key=key,
                    model=model,
                    priority=priority,
                    steps=20,
                    parameters=strip_nul(params),
                )
                db.add(job)
                db.flush()
                sla_note = f'（SLA={sla_class}）' if sla_class else ''
                record(db, job, f'外部 API 任務已建立{sla_note}，交由動態排程引擎分配主機。')
                return public_job_dict(job), False
    except IntegrityError:
        if key:
            with database.Session() as db:
                existing = db.scalar(
                    select(Job).where(Job.source == source, Job.idempotency_key == key)
                )
                if existing is not None:
                    return public_job_dict(existing), True
        raise
    raise HTTPException(429, rejection_reason)


def _read_job_snapshot(job_id: str) -> dict[str, Any] | None:
    with database.Session() as db:
        job = db.get(Job, job_id)
        if not job:
            return None
        return public_job_dict(job)


async def _wait_for_job_terminal(
    job_id: str,
    timeout_seconds: float,
    poll_interval: float = 0.25,
) -> tuple[dict[str, Any], bool]:
    deadline = time.monotonic() + max(1.0, float(timeout_seconds))
    last: dict[str, Any] = {'id': job_id, 'status': 'unknown'}
    while True:
        snap = await asyncio.to_thread(_read_job_snapshot, job_id)
        if snap is None:
            raise HTTPException(404, 'Job not found')
        last = snap
        if snap.get('status') in TERMINAL_STATUSES:
            return snap, False
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return last, True
        await asyncio.sleep(min(poll_interval, max(0.05, remaining)))


def _extract_text_and_thinking(job: dict[str, Any]) -> tuple[str, str]:
    result = _as_dict(job.get('result'))
    rt = _as_dict(job.get('runtime_state'))

    def pick(key: str) -> str:
        # Prefer the final result; fall back to the streaming runtime_state snapshot.
        final = result.get(key)
        if isinstance(final, str) and final:
            return final
        partial = rt.get(key)
        return partial if isinstance(partial, str) else ''

    return pick('text'), pick('thinking')


def _load_artifact_b64(artifact_id: str) -> str | None:
    with database.Session() as db:
        art = db.get(JobArtifact, artifact_id)
        if not art:
            return None
        storage_path = art.storage_path
    try:
        raw = load_artifact_bytes(storage_path)
    except (FileNotFoundError, ValueError):
        return None
    return base64.b64encode(raw).decode('ascii')


def _enrich_images(images: list[dict[str, Any]], *, include_b64: bool) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for raw_img in images:
        if not isinstance(raw_img, dict):
            continue
        item = dict(raw_img)
        if include_b64 and not item.get('b64_json') and item.get('artifact_id'):
            encoded = _load_artifact_b64(str(item['artifact_id']))
            if encoded is not None:
                item['b64_json'] = encoded
        out.append(item)
    return out


async def _stream_openai_chat(job_id: str, model_label: str, timeout_seconds: float):
    created = int(time.time())
    cmpl_id = f'chatcmpl-{job_id}'
    deadline = time.monotonic() + max(1.0, float(timeout_seconds))
    sent_text = 0
    sent_thinking = 0

    def _chunk(delta: dict[str, Any], finish_reason: str | None = None, usage: dict[str, Any] | None = None) -> str:
        payload: dict[str, Any] = {
            'id': cmpl_id,
            'object': 'chat.completion.chunk',
            'created': created,
            'model': model_label,
            'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish_reason}],
        }
        if usage is not None:
            payload['usage'] = usage
        return f'data: {json.dumps(payload, ensure_ascii=False)}\n\n'

    yield _chunk({'role': 'assistant', 'content': ''})

    while True:
        snap = await asyncio.to_thread(_read_job_snapshot, job_id)
        if snap is None:
            err = {'error': {'message': 'Job not found', 'type': 'server_error', 'code': 'not_found', 'job_id': job_id}}
            yield f'data: {json.dumps(err, ensure_ascii=False)}\n\n'
            yield 'data: [DONE]\n\n'
            return

        text, thinking = _extract_text_and_thinking(snap)
        if len(thinking) > sent_thinking:
            yield _chunk({'reasoning_content': thinking[sent_thinking:]})
            sent_thinking = len(thinking)
        if len(text) > sent_text:
            yield _chunk({'content': text[sent_text:]})
            sent_text = len(text)

        status = snap.get('status')
        if status == 'completed':
            result = _as_dict(snap.get('result'))
            raw_tool_calls = result.get('tool_calls')
            tool_calls = raw_tool_calls if isinstance(raw_tool_calls, list) and raw_tool_calls else []
            if tool_calls:
                streamed_calls = [
                    {
                        'index': idx,
                        'id': str(tc.get('id') or f'call_{idx}'),
                        'type': str(tc.get('type') or 'function'),
                        'function': {
                            'name': str((tc.get('function') or {}).get('name') or ''),
                            'arguments': str((tc.get('function') or {}).get('arguments') or '{}'),
                        },
                    }
                    for idx, tc in enumerate(tool_calls)
                    if isinstance(tc, dict)
                ]
                if streamed_calls:
                    yield _chunk({'tool_calls': streamed_calls})
            prompt_tokens = int(result.get('prompt_tokens') or 0)
            completion_tokens = int(result.get('completion_tokens') or result.get('tokens_generated') or 0)
            usage = {
                'prompt_tokens': prompt_tokens,
                'completion_tokens': completion_tokens,
                'total_tokens': prompt_tokens + completion_tokens,
            }
            finish_reason = str(result.get('finish_reason') or ('tool_calls' if tool_calls else 'stop'))
            yield _chunk({}, finish_reason=finish_reason, usage=usage)
            yield 'data: [DONE]\n\n'
            return
        if status in ('failed', 'cancelled', 'unknown'):
            is_ctx = status == 'failed' and is_context_overflow_job_snapshot(snap)
            err = {
                'error': {
                    'message': snap.get('error') or f'Job {status}',
                    'type': 'invalid_request_error' if is_ctx else 'server_error',
                    'code': 'context_length_exceeded' if is_ctx else status,
                    'job_id': job_id,
                }
            }
            yield f'data: {json.dumps(err, ensure_ascii=False)}\n\n'
            yield 'data: [DONE]\n\n'
            return

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            err = {
                'error': {
                    'message': f'Generation timed out after {int(timeout_seconds)}s; poll /api/v1/jobs/{job_id}',
                    'type': 'timeout',
                    'code': 'timeout',
                    'job_id': job_id,
                }
            }
            yield f'data: {json.dumps(err, ensure_ascii=False)}\n\n'
            yield 'data: [DONE]\n\n'
            return

        await asyncio.sleep(min(0.2, max(0.05, remaining)))


async def _stream_job_events(job_id: str, timeout_seconds: float):
    deadline = time.monotonic() + max(1.0, float(timeout_seconds))
    last_state_key: tuple[Any, ...] | None = None
    sent_text = 0
    sent_thinking = 0

    def _sse(event_name: str, data: Any) -> str:
        body = json.dumps(jsonable_encoder(data), ensure_ascii=False)
        return f'event: {event_name}\ndata: {body}\n\n'

    while True:
        snap = await asyncio.to_thread(_read_job_snapshot, job_id)
        if snap is None:
            yield _sse('error', {'job_id': job_id, 'error': 'Job not found'})
            return

        rt = _as_dict(snap.get('runtime_state'))
        status = str(snap.get('status') or 'unknown')
        state_key = (status, snap.get('progress'), rt.get('phase'), snap.get('node_id'))
        if state_key != last_state_key:
            last_state_key = state_key
            yield _sse(
                'status',
                {
                    'job_id': job_id,
                    'status': status,
                    'progress': snap.get('progress'),
                    'phase': rt.get('phase'),
                    'node_id': snap.get('node_id'),
                },
            )

        text, thinking = _extract_text_and_thinking(snap)
        delta_text = text[sent_text:] if len(text) > sent_text else ''
        delta_thinking = thinking[sent_thinking:] if len(thinking) > sent_thinking else ''
        if delta_text or delta_thinking:
            sent_text = len(text)
            sent_thinking = len(thinking)
            yield _sse(
                'delta',
                {
                    'job_id': job_id,
                    'text': delta_text,
                    'thinking': delta_thinking,
                },
            )

        if status in TERMINAL_STATUSES:
            yield _sse(status, snap)
            return

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            yield _sse(
                'timeout',
                {
                    'job_id': job_id,
                    'status': status,
                    'timed_out': True,
                },
            )
            return

        await asyncio.sleep(min(0.2, max(0.05, remaining)))


def _build_image_parameters(
    *,
    is_workflow: bool,
    prompt: str | None,
    negative_prompt: str | None,
    width: int,
    height: int,
    steps: int,
    cfg: float,
    seed: int | None,
    sampler_name: str | None,
    scheduler: str | None,
    batch_size: int,
    input_image: str | None,
    denoise: float | None,
    lora_name: str | None,
    lora_strength: float | None,
    lora_strength_model: float | None,
    lora_strength_clip: float | None,
    gpu_index: int | None,
    workflow: dict[str, Any] | None,
    overrides: dict[str, Any] | None,
    input_images: dict[str, str] | None,
    sla_class: str | None,
    deadline_seconds: int | None,
    preferred_node_id: str | None,
    allow_defer: bool | None,
    timeout_seconds: float,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        'task_type': 'comfy_workflow' if is_workflow else 'image_generate',
        'timeout_seconds': timeout_seconds,
    }
    if is_workflow:
        params['workflow'] = workflow
        from ..services import comfyui_workflow_required_models
        required = comfyui_workflow_required_models(workflow)
        if required:
            # The scheduler places the workflow only on hosts that advertise these weights.
            params['required_capabilities'] = required
        if prompt:
            params['prompt'] = prompt
        if overrides:
            params['overrides'] = overrides
        if input_images:
            params['input_images'] = input_images
    else:
        params['prompt'] = (prompt or '').strip()
        if negative_prompt is not None:
            params['negative_prompt'] = negative_prompt
        params['width'] = _round_dim8(width)
        params['height'] = _round_dim8(height)
        params['steps'] = steps
        params['cfg'] = cfg
        params['batch_size'] = batch_size
        if seed is not None:
            params['seed'] = seed
        if sampler_name and sampler_name.strip():
            params['sampler_name'] = sampler_name.strip()
        if scheduler and scheduler.strip():
            params['scheduler'] = scheduler.strip()
        if denoise is not None:
            params['denoise'] = denoise
        if input_image and input_image.strip():
            params['input_image'] = input_image.strip()
        if lora_name and lora_name.strip():
            params['lora_name'] = lora_name.strip()
            sm = lora_strength_model if lora_strength_model is not None else lora_strength
            sc = lora_strength_clip if lora_strength_clip is not None else lora_strength
            if sm is not None:
                params['lora_strength_model'] = sm
                params['strength_model'] = sm
            if sc is not None:
                params['lora_strength_clip'] = sc
                params['strength_clip'] = sc
        if gpu_index is not None:
            params['gpu_index'] = gpu_index

    if sla_class is not None:
        params['sla_class'] = sla_class
    if deadline_seconds is not None:
        params['deadline_seconds'] = deadline_seconds
    if preferred_node_id and preferred_node_id.strip():
        params['preferred_node_id'] = preferred_node_id.strip()
    if allow_defer is not None:
        params['allow_defer'] = allow_defer
    return params
