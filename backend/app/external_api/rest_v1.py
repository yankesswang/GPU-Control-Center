"""Native REST endpoints under /api/v1."""
from __future__ import annotations

import asyncio
import base64
import re
from typing import Any, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .. import cluster_service, job_service
from .. import db as database
from ..context_guard import ContextLengthExceededError, preflight_validate_context
from ..errors import ApiError
from ..host_auth import (
    check_rate_limit,
    clear_auth_failures,
    get_node_unlock_expiry,
    record_auth_failure,
    verify_password,
)
from ..job_records import encode, job_queue_order, public_job_dict
from ..mcp_auth import (
    API_ENDPOINT_CATALOG,
)
from ..models import Event, Job, JobArtifact, McpToken, Node
from ..node_control import ModelAction, create_model_action_job
from ..scheduler import compute_cache_routing_keys
from .auth import ApiCaller, _auth_enforced_by_env, _require_job_access, _resolve_source, require_api_role
from .jobs import (
    _build_image_parameters,
    _enqueue_external_job,
    _enrich_images,
    _extract_text_and_thinking,
    _read_job_snapshot,
    _stream_job_events,
    _wait_for_job_terminal,
)
from .resolution import (
    _as_dict,
    _as_list,
    _default_job_name,
    _extract_prompt_preview,
    _normalize_fallback_models,
    _resolve_image_model,
    _resolve_llm_candidates,
)
from .schemas import DkolSpeechRequest, DkolAsrRequest, DkolImageRequest, ExternalModelAction, ExternalResolveJob, NativeImageGenerateRequest, NativeTextGenerateRequest, UnifiedJobSubmitRequest

router = APIRouter()


@router.post('/api/v1/dkol/images/generate', status_code=202, tags=['External API v1'])
def enqueue_dkol_image(
    body: DkolImageRequest,
    caller: ApiCaller = Depends(require_api_role('infer')),
    idempotency_key: str | None = Header(default=None, alias='Idempotency-Key'),
):
    if body.params.get('image_model', 'minimax') != body.model.split(':', 1)[1]:
        raise HTTPException(422, 'Digital KOL model and image_model must match')
    required = []
    extras = body.params.get('extra_loras', [])
    if not isinstance(extras, list) or len(extras) > 6 or not all(isinstance(x, dict) for x in extras):
        raise HTTPException(422, 'Invalid Digital KOL extra_loras')
    loras = [body.params.get('lora_id')] + [x.get('lora_id') for x in extras]
    for lora in loras:
        if lora:
            if not isinstance(lora, str) or not re.fullmatch(r'[a-zA-Z0-9_-]{1,20}', lora):
                raise HTTPException(422, 'Invalid Digital KOL LoRA identifier')
            required.append(f'dkol.lora:{lora}')
    pose = body.params.get('pose_id')
    if pose:
        if not isinstance(pose, str) or not re.fullmatch(r'[a-zA-Z0-9_-]{1,80}', pose):
            raise HTTPException(422, 'Invalid Digital KOL pose identifier')
        required.append(f'dkol.pose:{pose}')
    params = {'task_type': 'dkol_image', 'dkol_params': body.params,
              'required_capabilities': sorted(set(required)), 'sla_class': 'interactive',
              'prompt': str(body.params.get('prompt') or '')[:4000]}
    if body.reference_image:
        try:
            base64.b64decode(body.reference_image, validate=True)
        except (ValueError, TypeError) as exc:
            raise HTTPException(422, 'Invalid base64 reference image') from exc
        params['reference_image'] = body.reference_image

    def validate_host_capabilities(db: Session) -> None:
        required_capabilities = {body.model, *required}
        if not any(required_capabilities.issubset(capabilities or []) for capabilities in db.scalars(select(Node.capabilities))):
            raise ApiError(503, 'dkol_capability_unavailable', 'No host reports the Digital KOL runner, model, LoRA or pose capability this request needs.')

    job, reused = _enqueue_external_job(
        name=body.name, source=_resolve_source(caller, body.source), model=body.model,
        priority=body.priority, parameters=params, sla_class='interactive', idempotency_key=idempotency_key,
        validate_new_job=validate_host_capabilities,
    )
    return {'job_id': job['id'], 'job': job, 'reused': reused}


@router.post('/api/v1/dkol/tts/speech', status_code=202, tags=['External API v1'])
def enqueue_dkol_speech(
    body: DkolSpeechRequest,
    caller: ApiCaller = Depends(require_api_role('infer')),
    idempotency_key: str | None = Header(default=None, alias='Idempotency-Key'),
):
    def validate(db: Session) -> None:
        if not any(body.model in (caps or []) for caps in db.scalars(select(Node.capabilities))):
            raise ApiError(503, 'dkol_capability_unavailable', 'No host reports BreezyVoice.')

    params = {'task_type': 'dkol_tts', 'dkol_task': 'tts.speech', 'vram_estimate_mb': 5120,
              'dkol_params': body.model_dump(include={'input', 'voice', 'speed', 'buffered'}),
              'sla_class': 'interactive'}
    job, reused = _enqueue_external_job(
        name='Digital KOL BreezyVoice 語音合成', source=_resolve_source(caller, body.source),
        model=body.model, priority=body.priority, parameters=params, sla_class='interactive',
        idempotency_key=idempotency_key, validate_new_job=validate,
    )
    return {'job_id': job['id'], 'job': job, 'reused': reused}


@router.post('/api/v1/dkol/asr/transcribe', status_code=202, tags=['External API v1'])
def enqueue_dkol_asr(
    body: DkolAsrRequest,
    caller: ApiCaller = Depends(require_api_role('infer')),
    idempotency_key: str | None = Header(default=None, alias='Idempotency-Key'),
):
    params = {'task_type': 'dkol_asr', 'dkol_task': 'asr.transcribe',
              'dkol_params': {'source_url': body.source_url, 'language': body.language},
              'sla_class': 'batch', 'vram_estimate_mb': 8000}

    def validate_host_capabilities(db: Session) -> None:
        if not any(body.model in (capabilities or []) for capabilities in db.scalars(select(Node.capabilities))):
            raise ApiError(503, 'dkol_capability_unavailable', 'No host reports the Digital KOL ASR capability this request needs.')

    job, reused = _enqueue_external_job(
        name=body.name, source=_resolve_source(caller, body.source), model=body.model,
        priority=body.priority, parameters=params, sla_class='batch', idempotency_key=idempotency_key,
        validate_new_job=validate_host_capabilities,
    )
    return {'job_id': job['id'], 'job': job, 'reused': reused}


@router.get('/api/v1/info', tags=['External API v1'])
def api_v1_info(caller: ApiCaller = Depends(require_api_role('read'))):
    with database.Session() as db:
        active_tokens = db.scalar(
            select(func.count()).select_from(McpToken).where(McpToken.revoked_at.is_(None))
        ) or 0
    return {
        'service': 'GPU Control Center External API',
        'version': 'v1',
        'base_paths': {'openai': '/v1', 'rest': '/api/v1'},
        'auth_enabled': active_tokens > 0 or _auth_enforced_by_env(),
        'caller': {
            'authenticated': caller.authenticated,
            'role': caller.role,
            'source_tag': caller.source_tag,
            'client_name': caller.client_name,
        },
        'capabilities': {
            'openai_chat': True,
            'openai_vision': True,
            'openai_images': True,
            'comfyui_txt2img': True,
            'comfyui_workflow': True,
            'sse_streaming': True,
            'webhooks': True,
            'idempotency_key': True,
            'rbac': True,
        },
        'endpoints': API_ENDPOINT_CATALOG,
    }


@router.get('/api/v1/models', tags=['External API v1'])
def api_v1_models(
    runtime: Literal['ollama', 'lmstudio', 'comfyui', 'vllm', 'llamacpp', 'mlx', 'dkol', 'demo'] | None = None,
    model_type: str | None = None,
    only_available: bool = False,
    include_hidden: bool = False,
    _caller: ApiCaller = Depends(require_api_role('read')),
):
    items = cluster_service.list_models()
    out = []
    for m in items:
        if not include_hidden and m.get('hidden'):
            continue
        if runtime and m.get('runtime') != runtime:
            continue
        if model_type and m.get('model_type', 'llm') != model_type:
            continue
        if only_available and not m.get('available'):
            continue
        out.append(m)
    return out


@router.get('/api/v1/nodes', tags=['External API v1'])
def api_v1_nodes(
    request: Request,
    _caller: ApiCaller = Depends(require_api_role('read')),
):
    return cluster_service.list_nodes(request)


@router.get('/api/v1/overview', tags=['External API v1'])
def api_v1_overview(_caller: ApiCaller = Depends(require_api_role('read'))):
    return cluster_service.cluster_overview()


@router.get('/api/v1/scheduler/state', tags=['External API v1'])
def api_v1_scheduler_state(
    decision_limit: int = Query(default=30, ge=1, le=200),
    _caller: ApiCaller = Depends(require_api_role('read')),
):
    return cluster_service.scheduler_state(decision_limit=decision_limit)


@router.post('/api/v1/text/generate', tags=['External API v1'])
async def api_v1_text_generate(
    body: NativeTextGenerateRequest,
    caller: ApiCaller = Depends(require_api_role('infer')),
    x_gcc_source: str | None = Header(default=None, alias='X-GCC-Source'),
    x_gcc_session_id: str | None = Header(default=None, alias='X-GCC-Session-ID'),
    idempotency_key: str | None = Header(default=None, alias='Idempotency-Key'),
):
    has_messages = bool(body.messages)
    has_prompt = bool(body.prompt and body.prompt.strip())
    if not has_messages and not has_prompt:
        raise HTTPException(422, 'Either prompt or messages is required')

    source = _resolve_source(caller, body.source, x_gcc_source)
    session_id = (body.session_id.strip() if body.session_id and body.session_id.strip() else None) or (
        x_gcc_session_id.strip() if x_gcc_session_id and x_gcc_session_id.strip() else None
    )
    resolved_model, candidate_models = _resolve_llm_candidates(
        body.model, source=source, preferred_node_id=body.preferred_node_id
    )
    fallbacks = _normalize_fallback_models(body.fallback_models, resolved_model)

    messages_dicts = [m.model_dump(exclude_none=True) for m in body.messages] if body.messages else None
    prompt_preview = (
        (body.prompt or '').strip()
        if has_prompt
        else _extract_prompt_preview(messages_dicts or [])
    )
    job_name = (
        body.name.strip()[:120]
        if body.name and body.name.strip()
        else _default_job_name('Text', prompt_preview)
    )

    params: dict[str, Any] = {
        'task_type': 'text_generate',
        'prompt': prompt_preview,
        'max_tokens': body.max_tokens,
        'timeout_seconds': body.timeout_seconds,
    }
    if len(candidate_models) > 1:
        params['candidate_models'] = candidate_models
        params['requested_model'] = (body.model or 'auto').strip()
    if session_id:
        params['session_id'] = session_id[:128]
    if messages_dicts:
        params['messages'] = messages_dicts
    if body.system_prompt and body.system_prompt.strip():
        params['system_prompt'] = body.system_prompt.strip()
    text_cache_keys = compute_cache_routing_keys(params)
    if text_cache_keys.get('session_hash') or text_cache_keys.get('prefix_hashes'):
        params['cache_routing'] = text_cache_keys
    if body.temperature is not None:
        params['temperature'] = body.temperature
    if body.top_p is not None:
        params['top_p'] = body.top_p
    if body.top_k is not None:
        params['top_k'] = body.top_k
    if body.min_p is not None:
        params['min_p'] = body.min_p
    if body.repeat_penalty is not None:
        params['repeat_penalty'] = body.repeat_penalty
    if body.presence_penalty is not None:
        params['presence_penalty'] = body.presence_penalty
    if body.frequency_penalty is not None:
        params['frequency_penalty'] = body.frequency_penalty
    if body.seed is not None:
        params['seed'] = body.seed
    if body.stop is not None:
        params['stop'] = body.stop
    if body.response_format is not None:
        params['response_format'] = body.response_format
    if body.reasoning_effort is not None:
        params['reasoning_effort'] = body.reasoning_effort
    if body.think is not None:
        params['think'] = body.think
    if body.num_ctx is not None:
        params['num_ctx'] = body.num_ctx
    if body.draft_num_predict is not None:
        params['draft_num_predict'] = body.draft_num_predict
    if body.context_overflow is not None:
        params['context_overflow'] = body.context_overflow
    if body.sla_class is not None:
        params['sla_class'] = body.sla_class
    if body.deadline_seconds is not None:
        params['deadline_seconds'] = body.deadline_seconds
    if body.preferred_node_id and body.preferred_node_id.strip():
        params['preferred_node_id'] = body.preferred_node_id.strip()
    if fallbacks:
        params['fallback_models'] = fallbacks
    if body.allow_defer is not None:
        params['allow_defer'] = body.allow_defer

    try:
        with database.Session() as db:
            params, ctx_meta = preflight_validate_context(
                db,
                candidate_models or [resolved_model],
                params,
            )
    except ContextLengthExceededError as exc:
        raise ApiError(400, 'context_length_exceeded', str(exc)) from exc
    if ctx_meta.get('truncated'):
        params['_context_truncated'] = ctx_meta

    job, reused = await asyncio.to_thread(
        _enqueue_external_job,
        name=job_name,
        source=source,
        model=resolved_model,
        priority=body.priority,
        parameters=params,
        sla_class=body.sla_class,
        idempotency_key=idempotency_key,
        webhook_url=body.webhook_url,
        webhook_secret=body.webhook_secret,
    )

    if not body.wait:
        return JSONResponse(
            status_code=202,
            content=jsonable_encoder({
                'job_id': job['id'],
                'status': job['status'],
                'idempotent_reused': reused,
                'job': job,
            }),
        )

    final_job, timed_out = await _wait_for_job_terminal(job['id'], body.timeout_seconds)
    result = final_job.get('result') if isinstance(final_job.get('result'), dict) else None
    text, thinking = _extract_text_and_thinking(final_job)
    return {
        'job_id': final_job['id'],
        'status': final_job.get('status'),
        'completed': final_job.get('status') == 'completed',
        'timed_out': timed_out,
        'idempotent_reused': reused,
        'model': final_job.get('model'),
        'node_id': final_job.get('node_id'),
        'source': final_job.get('source'),
        'text': text,
        'thinking': thinking,
        'tokens_generated': (
            result.get('tokens_generated')
            if result and result.get('tokens_generated') is not None
            else (result.get('completion_tokens') if result else None)
        ),
        'tokens_per_second': result.get('tokens_per_second') if result else None,
        'ttft_ms': result.get('ttft_ms') if result else None,
        'result': result,
        'error': final_job.get('error'),
        'job': final_job,
    }


@router.post('/api/v1/images/generate', tags=['External API v1'])
async def api_v1_images_generate(
    body: NativeImageGenerateRequest,
    caller: ApiCaller = Depends(require_api_role('infer')),
    x_gcc_source: str | None = Header(default=None, alias='X-GCC-Source'),
    idempotency_key: str | None = Header(default=None, alias='Idempotency-Key'),
):
    is_workflow = isinstance(body.workflow, dict) and len(body.workflow) > 0
    if not is_workflow and not (body.prompt and body.prompt.strip()):
        raise HTTPException(422, 'Either prompt or a non-empty ComfyUI workflow is required')

    default_model = 'comfyui:workflow' if is_workflow else 'comfyui:auto'
    resolved_model = _resolve_image_model(body.model or default_model, is_workflow=is_workflow)
    source = _resolve_source(caller, body.source, x_gcc_source)
    job_name = (
        body.name.strip()[:120]
        if body.name and body.name.strip()
        else _default_job_name('ComfyUI' if is_workflow else 'Image', body.prompt or 'custom workflow')
    )

    params = _build_image_parameters(
        is_workflow=is_workflow,
        prompt=body.prompt,
        negative_prompt=body.negative_prompt,
        width=body.width,
        height=body.height,
        steps=body.steps,
        cfg=body.cfg,
        seed=body.seed,
        sampler_name=body.sampler_name,
        scheduler=body.scheduler,
        batch_size=body.batch_size,
        input_image=body.input_image,
        denoise=body.denoise,
        lora_name=body.lora_name,
        lora_strength=body.lora_strength,
        lora_strength_model=body.lora_strength_model,
        lora_strength_clip=body.lora_strength_clip,
        gpu_index=body.gpu_index,
        workflow=body.workflow,
        overrides=body.overrides,
        input_images=body.input_images,
        sla_class=body.sla_class,
        deadline_seconds=body.deadline_seconds,
        preferred_node_id=body.preferred_node_id,
        allow_defer=body.allow_defer,
        timeout_seconds=body.timeout_seconds,
    )

    job, reused = await asyncio.to_thread(
        _enqueue_external_job,
        name=job_name,
        source=source,
        model=resolved_model,
        priority=body.priority,
        parameters=params,
        sla_class=body.sla_class,
        idempotency_key=idempotency_key,
        webhook_url=body.webhook_url,
        webhook_secret=body.webhook_secret,
    )

    if not body.wait:
        return JSONResponse(
            status_code=202,
            content=jsonable_encoder({
                'job_id': job['id'],
                'status': job['status'],
                'idempotent_reused': reused,
                'job': job,
            }),
        )

    final_job, timed_out = await _wait_for_job_terminal(job['id'], body.timeout_seconds)
    result = _as_dict(final_job.get('result'))
    raw_images = _as_list(result.get('images'))
    images = (
        await asyncio.to_thread(_enrich_images, raw_images, include_b64=True)
        if body.include_b64
        else raw_images
    )
    return {
        'job_id': final_job['id'],
        'status': final_job.get('status'),
        'completed': final_job.get('status') == 'completed',
        'timed_out': timed_out,
        'idempotent_reused': reused,
        'model': result.get('model') or final_job.get('model'),
        'node_id': final_job.get('node_id'),
        'source': final_job.get('source'),
        'images': images,
        'seed': result.get('seed'),
        'total_duration_ms': result.get('total_duration_ms'),
        'error': final_job.get('error'),
        'job': final_job,
    }


@router.post('/api/v1/jobs', status_code=201, tags=['External API v1'])
def api_v1_submit_job(
    body: UnifiedJobSubmitRequest,
    caller: ApiCaller = Depends(require_api_role('infer')),
    x_gcc_source: str | None = Header(default=None, alias='X-GCC-Source'),
    x_gcc_session_id: str | None = Header(default=None, alias='X-GCC-Session-ID'),
    idempotency_key: str | None = Header(default=None, alias='Idempotency-Key'),
):
    source = _resolve_source(caller, body.source, x_gcc_source)
    session_id = (body.session_id.strip() if body.session_id and body.session_id.strip() else None) or (
        x_gcc_session_id.strip() if x_gcc_session_id and x_gcc_session_id.strip() else None
    )

    if body.task_type == 'text_generate':
        has_messages = bool(body.messages)
        has_prompt = bool(body.prompt and body.prompt.strip())
        if not has_messages and not has_prompt:
            raise HTTPException(422, 'Either prompt or messages is required for text_generate')
        resolved_model, candidate_models = _resolve_llm_candidates(
            body.model or 'auto', source=source, preferred_node_id=body.preferred_node_id
        )
        fallbacks = _normalize_fallback_models(body.fallback_models, resolved_model)
        messages_dicts = [m.model_dump(exclude_none=True) for m in body.messages] if body.messages else None
        prompt_preview = (body.prompt or '').strip() if has_prompt else _extract_prompt_preview(messages_dicts or [])
        job_name = (
            body.name.strip()[:120]
            if body.name and body.name.strip()
            else _default_job_name('Text', prompt_preview)
        )
        params: dict[str, Any] = {
            'task_type': 'text_generate',
            'prompt': prompt_preview,
            'max_tokens': body.max_tokens,
            'timeout_seconds': body.timeout_seconds or 180.0,
        }
        if len(candidate_models) > 1:
            params['candidate_models'] = candidate_models
            params['requested_model'] = (body.model or 'auto').strip()
        if session_id:
            params['session_id'] = session_id[:128]
        if messages_dicts:
            params['messages'] = messages_dicts
        if body.system_prompt and body.system_prompt.strip():
            params['system_prompt'] = body.system_prompt.strip()
        unified_cache_keys = compute_cache_routing_keys(params)
        if unified_cache_keys.get('session_hash') or unified_cache_keys.get('prefix_hashes'):
            params['cache_routing'] = unified_cache_keys
        if body.temperature is not None:
            params['temperature'] = body.temperature
        if body.top_p is not None:
            params['top_p'] = body.top_p
        if body.top_k is not None:
            params['top_k'] = body.top_k
        if body.min_p is not None:
            params['min_p'] = body.min_p
        if body.repeat_penalty is not None:
            params['repeat_penalty'] = body.repeat_penalty
        if body.presence_penalty is not None:
            params['presence_penalty'] = body.presence_penalty
        if body.frequency_penalty is not None:
            params['frequency_penalty'] = body.frequency_penalty
        if body.seed is not None:
            params['seed'] = body.seed
        if body.stop is not None:
            params['stop'] = body.stop
        if body.response_format is not None:
            params['response_format'] = body.response_format
        if body.reasoning_effort is not None:
            params['reasoning_effort'] = body.reasoning_effort
        if body.think is not None:
            params['think'] = body.think
        if body.num_ctx is not None:
            params['num_ctx'] = body.num_ctx
        if body.draft_num_predict is not None:
            params['draft_num_predict'] = body.draft_num_predict
        if body.sla_class is not None:
            params['sla_class'] = body.sla_class
        if body.deadline_seconds is not None:
            params['deadline_seconds'] = body.deadline_seconds
        if body.preferred_node_id and body.preferred_node_id.strip():
            params['preferred_node_id'] = body.preferred_node_id.strip()
        if fallbacks:
            params['fallback_models'] = fallbacks
        if body.allow_defer is not None:
            params['allow_defer'] = body.allow_defer
    else:
        is_workflow = body.task_type == 'comfy_workflow' or (isinstance(body.workflow, dict) and len(body.workflow) > 0)
        if is_workflow and not (isinstance(body.workflow, dict) and len(body.workflow) > 0):
            raise HTTPException(422, 'A non-empty workflow object is required for comfy_workflow')
        if not is_workflow and not (body.prompt and body.prompt.strip()):
            raise HTTPException(422, 'prompt is required for image_generate')
        default_model = 'comfyui:workflow' if is_workflow else 'comfyui:auto'
        resolved_model = _resolve_image_model(body.model or default_model, is_workflow=is_workflow)
        job_name = (
            body.name.strip()[:120]
            if body.name and body.name.strip()
            else _default_job_name('ComfyUI' if is_workflow else 'Image', body.prompt or 'custom workflow')
        )
        params = _build_image_parameters(
            is_workflow=is_workflow,
            prompt=body.prompt,
            negative_prompt=body.negative_prompt,
            width=body.width,
            height=body.height,
            steps=body.steps,
            cfg=body.cfg,
            seed=body.seed,
            sampler_name=body.sampler_name,
            scheduler=body.scheduler,
            batch_size=body.batch_size,
            input_image=body.input_image,
            denoise=body.denoise,
            lora_name=body.lora_name,
            lora_strength=body.lora_strength,
            lora_strength_model=body.lora_strength_model,
            lora_strength_clip=body.lora_strength_clip,
            gpu_index=body.gpu_index,
            workflow=body.workflow,
            overrides=body.overrides,
            input_images=body.input_images,
            sla_class=body.sla_class,
            deadline_seconds=body.deadline_seconds,
            preferred_node_id=body.preferred_node_id,
            allow_defer=body.allow_defer,
            timeout_seconds=body.timeout_seconds or 300.0,
        )

    job, reused = _enqueue_external_job(
        name=job_name,
        source=source,
        model=resolved_model,
        priority=body.priority,
        parameters=params,
        sla_class=body.sla_class,
        idempotency_key=idempotency_key,
        webhook_url=body.webhook_url,
        webhook_secret=body.webhook_secret,
    )
    return {**job, 'idempotent_reused': reused}


@router.get('/api/v1/jobs', tags=['External API v1'])
def api_v1_list_jobs(
    limit: int = Query(default=100, ge=1, le=500),
    status: str | None = None,
    source: str | None = None,
    mine_only: bool = False,
    caller: ApiCaller = Depends(require_api_role('read')),
):
    effective_source = source
    if caller.authenticated and caller.role != 'admin':
        if not caller.source_tag:
            raise HTTPException(
                403,
                'Access denied: token scope cannot access jobs without a source tag',
            )
        effective_source = caller.source_tag
    elif mine_only and caller.source_tag:
        effective_source = caller.source_tag
    with database.Session() as db:
        stmt = select(Job)
        if status:
            stmt = stmt.where(Job.status == status)
        if effective_source:
            stmt = stmt.where(Job.source == effective_source)
        stmt = stmt.order_by(*job_queue_order()).limit(max(1, min(limit, 500)))
        return [public_job_dict(j) for j in db.scalars(stmt)]


@router.get('/api/v1/jobs/{job_id}', tags=['External API v1'])
def api_v1_get_job(
    job_id: str,
    caller: ApiCaller = Depends(require_api_role('read')),
):
    with database.Session() as db:
        job = db.get(Job, job_id)
        if not job:
            raise HTTPException(404, 'Job not found')
        _require_job_access(caller, job.source)
        events = [
            encode(e)
            for e in db.scalars(select(Event).where(Event.job_id == job_id).order_by(Event.id))
        ]
        artifacts = [
            {
                'artifact_id': a.id,
                'job_id': a.job_id,
                'url': f'/api/artifacts/{a.id}',
                'api_url': f'/api/v1/artifacts/{a.id}',
                'filename': a.filename,
                'mime_type': a.mime_type,
                'size_bytes': a.size_bytes,
                'width': a.width,
                'height': a.height,
                'sha256': a.sha256,
                'created_at': a.created_at,
            }
            for a in db.scalars(
                select(JobArtifact).where(JobArtifact.job_id == job_id).order_by(JobArtifact.created_at)
            )
        ]
        return {**public_job_dict(job), 'events': events, 'artifacts': artifacts}


@router.get('/api/v1/jobs/{job_id}/explain', tags=['External API v1'])
def api_v1_explain_job(
    job_id: str,
    caller: ApiCaller = Depends(require_api_role('read')),
):
    with database.Session() as db:
        job = db.get(Job, job_id)
        if not job:
            raise HTTPException(404, 'Job not found')
        _require_job_access(caller, job.source)
    return job_service.explain_job(job_id)


@router.get('/api/v1/jobs/{job_id}/stream', tags=['External API v1'])
async def api_v1_stream_job(
    job_id: str,
    timeout_seconds: float = Query(default=300.0, ge=5.0, le=600.0),
    caller: ApiCaller = Depends(require_api_role('read')),
):
    exists = await asyncio.to_thread(_read_job_snapshot, job_id)
    if exists is None:
        raise HTTPException(404, 'Job not found')
    _require_job_access(caller, exists.get('source'))
    return StreamingResponse(
        _stream_job_events(job_id, timeout_seconds),
        media_type='text/event-stream',
        headers={
            'Cache-Control': 'no-cache',
            'X-Accel-Buffering': 'no',
            'X-GCC-Job-Id': job_id,
        },
    )


@router.post('/api/v1/jobs/{job_id}/cancel', tags=['External API v1'])
def api_v1_cancel_job(
    job_id: str,
    caller: ApiCaller = Depends(require_api_role('infer')),
):
    with database.Session() as db:
        job = db.get(Job, job_id)
        if not job:
            raise HTTPException(404, 'Job not found')
        _require_job_access(caller, job.source)
    return job_service.cancel_job(job_id)


@router.post('/api/v1/jobs/{job_id}/retry', status_code=201, tags=['External API v1'])
def api_v1_retry_job(
    job_id: str,
    caller: ApiCaller = Depends(require_api_role('infer')),
):
    with database.Session() as db:
        job = db.get(Job, job_id)
        if not job:
            raise HTTPException(404, 'Job not found')
        _require_job_access(caller, job.source)
    return job_service.retry_job(job_id)


@router.get('/api/v1/artifacts/{artifact_id}', tags=['External API v1'])
def api_v1_get_artifact(
    artifact_id: str,
    caller: ApiCaller = Depends(require_api_role('read')),
):
    if caller.authenticated and caller.role != 'admin':
        with database.Session() as db:
            art = db.get(JobArtifact, artifact_id)
            if not art:
                raise HTTPException(404, 'Artifact not found')
            job = db.get(Job, art.job_id)
            if not job:
                raise HTTPException(404, 'Artifact job not found')
            _require_job_access(caller, job.source)
    return job_service.artifact_response(artifact_id)


@router.post('/api/v1/jobs/{job_id}/resolve', tags=['External API v1'])
def api_v1_resolve_job(
    job_id: str,
    body: ExternalResolveJob,
    request: Request,
    _caller: ApiCaller = Depends(require_api_role('admin')),
):
    verified_version: int | None = None
    if body.host_password:
        with database.Session() as db:
            job = db.get(Job, job_id)
            if not job:
                raise HTTPException(404, 'Job not found')
            node = db.get(Node, job.node_id) if job.node_id else None
            if node and node.auth_password_hash:
                check_rate_limit(request, node.id)
                if not verify_password(body.host_password, node.auth_password_hash):
                    record_auth_failure(request, node.id)
                    raise ApiError(401, 'host_password_invalid', 'Incorrect host operation password.')
                clear_auth_failures(request, node.id)
                verified_version = node.auth_version
    return job_service.resolve_job(job_id, body.resolution, body.reason, request, verified_auth_version=verified_version)


@router.post('/api/v1/nodes/{node_id}/model-actions', status_code=201, tags=['External API v1'])
def api_v1_model_action(
    node_id: str,
    body: ExternalModelAction,
    request: Request,
    caller: ApiCaller = Depends(require_api_role('admin')),
):
    # Verify an inline host password up front (rate limited, outside the row lock), then hand the
    # verified auth_version to the shared service instead of minting an unlock token.
    verified_version: int | None = None
    if body.host_password:
        with database.Session() as db:
            node = db.get(Node, node_id)
            if not node:
                raise ApiError(404, 'node_not_found', 'Node not found')
            if node.auth_password_hash:
                check_rate_limit(request, node_id)
                if not verify_password(body.host_password, node.auth_password_hash):
                    record_auth_failure(request, node_id)
                    raise ApiError(401, 'host_password_invalid', 'Incorrect host operation password.')
                clear_auth_failures(request, node_id)
                verified_version = node.auth_version

    def host_unlocked(node: Node) -> bool:
        if verified_version is not None and node.auth_version == verified_version:
            return True
        return get_node_unlock_expiry(request, node) is not None

    action_data = body.model_dump(exclude={'host_password'})
    if caller.authenticated and caller.source_tag:
        action_data['source'] = caller.source_tag
    with database.Session.begin() as db:
        return create_model_action_job(db, node_id, ModelAction(**action_data), host_unlocked=host_unlocked)
