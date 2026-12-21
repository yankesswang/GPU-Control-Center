"""OpenAI-compatible endpoints under /v1."""
from __future__ import annotations

import asyncio
import base64
import struct
import time
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException
from fastapi.responses import StreamingResponse

from .. import cluster_service
from .. import db as database
from ..context_guard import ContextLengthExceededError, is_context_overflow_job_snapshot, preflight_validate_context
from ..scheduler import compute_cache_routing_keys
from .auth import ApiCaller, _resolve_source, require_api_role
from .jobs import _build_image_parameters, _enqueue_external_job, _enrich_images, _extract_text_and_thinking, _stream_openai_chat, _wait_for_job_terminal
from .resolution import (
    RUNTIME_SORT_ORDER,
    TEXT_RUNTIMES,
    _as_dict,
    _as_list,
    _default_job_name,
    _extract_prompt_preview,
    _normalize_fallback_models,
    _online_nodes_snapshot,
    _parse_csv_header,
    _parse_image_size,
    _parse_optional_float_header,
    _parse_optional_int_header,
    _parse_sla_header,
    _resolve_embedding_candidates,
    _resolve_image_model,
    _resolve_llm_candidates,
)
from .schemas import OpenAIChatRequest, OpenAIEmbeddingRequest, OpenAIImageRequest

router = APIRouter()


@router.get('/v1/models', tags=['OpenAI-Compatible API'])
def openai_list_models(_caller: ApiCaller = Depends(require_api_role('read'))):
    catalog = cluster_service.list_models()
    online_nodes, _ = _online_nodes_snapshot()
    created_ts = int(time.time())
    data: list[dict[str, Any]] = []

    has_available_llm = False
    ordered_catalog = sorted(
        catalog,
        key=lambda m: (RUNTIME_SORT_ORDER.get(str(m.get('runtime') or ''), 99), str(m.get('id') or '')),
    )
    for m in ordered_catalog:
        if m.get('hidden'):
            continue
        if m.get('id') == 'demo.progress':
            continue
        if m.get('available') and m.get('runtime') in TEXT_RUNTIMES and m.get('model_type', 'llm') == 'llm':
            has_available_llm = True
        data.append({
            'id': m['id'],
            'object': 'model',
            'created': created_ts,
            'owned_by': m.get('runtime') or 'gpu-control-center',
            'runtime': m.get('runtime'),
            'model_type': m.get('model_type', 'llm'),
            'available': bool(m.get('available')),
            'nodes': list(m.get('nodes') or []),
            'display_name': m.get('display_name') or m.get('name') or m['id'],
        })

    if has_available_llm:
        llm_nodes = sorted({
            nid
            for m in catalog
            if not m.get('hidden') and m.get('available') and m.get('model_type', 'llm') == 'llm' and m.get('id') != 'demo.progress'
            for nid in (m.get('nodes') or [])
        })
        data.insert(0, {
            'id': 'auto',
            'object': 'model',
            'created': created_ts,
            'owned_by': 'gpu-control-center',
            'runtime': 'auto',
            'model_type': 'llm',
            'available': True,
            'nodes': llm_nodes,
            'display_name': 'Auto (best available LLM)',
        })

    comfy_nodes = sorted({
        n.id
        for n in online_nodes
        if 'comfyui.txt2img' in (n.capabilities or []) or 'comfyui.workflow' in (n.capabilities or [])
    })
    if comfy_nodes:
        data.append({
            'id': 'comfyui:auto',
            'object': 'model',
            'created': created_ts,
            'owned_by': 'comfyui',
            'runtime': 'comfyui',
            'model_type': 'checkpoint',
            'available': True,
            'nodes': comfy_nodes,
            'display_name': 'Auto (default ComfyUI checkpoint)',
        })

    return {'object': 'list', 'data': data}


@router.post('/v1/chat/completions', tags=['OpenAI-Compatible API'])
async def openai_chat_completions(
    body: OpenAIChatRequest,
    caller: ApiCaller = Depends(require_api_role('infer')),
    x_gcc_sla: str | None = Header(default=None, alias='X-GCC-SLA'),
    x_gcc_priority: str | None = Header(default=None, alias='X-GCC-Priority'),
    x_gcc_deadline_seconds: str | None = Header(default=None, alias='X-GCC-Deadline-Seconds'),
    x_gcc_preferred_node: str | None = Header(default=None, alias='X-GCC-Preferred-Node'),
    x_gcc_fallback_models: str | None = Header(default=None, alias='X-GCC-Fallback-Models'),
    x_gcc_timeout_seconds: str | None = Header(default=None, alias='X-GCC-Timeout-Seconds'),
    x_gcc_source: str | None = Header(default=None, alias='X-GCC-Source'),
    x_gcc_session_id: str | None = Header(default=None, alias='X-GCC-Session-ID'),
    idempotency_key: str | None = Header(default=None, alias='Idempotency-Key'),
):
    preferred_node_id = body.preferred_node_id or (x_gcc_preferred_node.strip() if x_gcc_preferred_node else None)
    session_id = (body.session_id.strip() if body.session_id and body.session_id.strip() else None) or (
        x_gcc_session_id.strip() if x_gcc_session_id and x_gcc_session_id.strip() else None
    )
    source = _resolve_source(caller, body.source, x_gcc_source)
    sla_class = body.sla_class or _parse_sla_header(x_gcc_sla)
    resolved_model, candidate_models = _resolve_llm_candidates(
        body.model,
        source=source,
        preferred_node_id=preferred_node_id,
        session_id=session_id,
        sla_class=sla_class,
    )
    priority = (
        body.priority
        if body.priority is not None
        else (_parse_optional_int_header(x_gcc_priority, 'X-GCC-Priority', 0, 10) or 0)
    )
    deadline_seconds = (
        body.deadline_seconds
        if body.deadline_seconds is not None
        else _parse_optional_int_header(x_gcc_deadline_seconds, 'X-GCC-Deadline-Seconds', 5, 86400)
    )
    raw_fallbacks = body.fallback_models if body.fallback_models is not None else _parse_csv_header(x_gcc_fallback_models)
    fallbacks = _normalize_fallback_models(raw_fallbacks, resolved_model)
    timeout_s = (
        body.timeout_seconds
        if body.timeout_seconds is not None
        else (_parse_optional_float_header(x_gcc_timeout_seconds, 'X-GCC-Timeout-Seconds', 5.0, 1800.0) or 180.0)
    )

    messages = [m.model_dump(exclude_none=True) for m in body.messages]
    prompt_preview = _extract_prompt_preview(messages)
    job_name = (body.name.strip()[:120] if body.name and body.name.strip() else _default_job_name('Chat', prompt_preview))

    params: dict[str, Any] = {
        'task_type': 'text_generate',
        'prompt': prompt_preview,
        'messages': messages,
        'max_tokens': body.max_tokens,
        'timeout_seconds': timeout_s,
    }
    if len(candidate_models) > 1:
        params['candidate_models'] = candidate_models
        params['requested_model'] = (body.model or 'auto').strip()
    if session_id:
        params['session_id'] = session_id[:128]
    chat_cache_keys = compute_cache_routing_keys(params)
    if chat_cache_keys.get('session_hash') or chat_cache_keys.get('prefix_hashes'):
        params['cache_routing'] = chat_cache_keys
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
    if body.tools:
        params['tools'] = body.tools
        if body.tool_choice is not None:
            params['tool_choice'] = body.tool_choice
        if body.parallel_tool_calls is not None:
            params['parallel_tool_calls'] = body.parallel_tool_calls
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
    if sla_class is not None:
        params['sla_class'] = sla_class
    if deadline_seconds is not None:
        params['deadline_seconds'] = deadline_seconds
    if preferred_node_id:
        params['preferred_node_id'] = preferred_node_id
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
        raise HTTPException(
            400,
            detail={
                'error': {
                    'message': str(exc),
                    'type': 'invalid_request_error',
                    'param': 'messages',
                    'code': 'context_length_exceeded',
                }
            },
        ) from exc
    if ctx_meta.get('truncated'):
        params['_context_truncated'] = ctx_meta

    job, _reused = await asyncio.to_thread(
        _enqueue_external_job,
        name=job_name,
        source=source,
        model=resolved_model,
        priority=priority,
        parameters=params,
        sla_class=sla_class,
        idempotency_key=idempotency_key,
        webhook_url=body.webhook_url,
        webhook_secret=body.webhook_secret,
    )

    if body.stream:
        return StreamingResponse(
            _stream_openai_chat(job['id'], resolved_model, timeout_s),
            media_type='text/event-stream',
            headers={
                'Cache-Control': 'no-cache',
                'X-Accel-Buffering': 'no',
                'X-GCC-Job-Id': job['id'],
            },
        )

    final_job, timed_out = await _wait_for_job_terminal(job['id'], timeout_s)
    if timed_out:
        raise HTTPException(
            504,
            detail={
                'message': f'Inference timed out after {int(timeout_s)}s; poll /api/v1/jobs/{job["id"]}',
                'job_id': job['id'],
                'status': final_job.get('status'),
            },
        )
    status = final_job.get('status')
    if status == 'failed':
        if is_context_overflow_job_snapshot(final_job):
            raise HTTPException(
                400,
                detail={
                    'error': {
                        'message': final_job.get('error') or 'Context length exceeded',
                        'type': 'invalid_request_error',
                        'param': 'messages',
                        'code': 'context_length_exceeded',
                    },
                    'job_id': job['id'],
                    'status': 'failed',
                },
            )
        raise HTTPException(
            502,
            detail={
                'message': final_job.get('error') or 'Inference failed',
                'job_id': job['id'],
                'status': 'failed',
            },
        )
    if status == 'cancelled':
        raise HTTPException(
            409,
            detail={
                'message': final_job.get('error') or 'Job was cancelled',
                'job_id': job['id'],
                'status': 'cancelled',
            },
        )
    if status != 'completed':
        raise HTTPException(
            502,
            detail={
                'message': final_job.get('error') or f'Job ended with status {status}',
                'job_id': job['id'],
                'status': status,
            },
        )

    result = _as_dict(final_job.get('result'))
    text, thinking = _extract_text_and_thinking(final_job)
    raw_tool_calls = result.get('tool_calls')
    tool_calls = raw_tool_calls if isinstance(raw_tool_calls, list) and raw_tool_calls else []
    prompt_tokens = int(result.get('prompt_tokens') or 0)
    completion_tokens = int(result.get('completion_tokens') or result.get('tokens_generated') or 0)
    message_obj: dict[str, Any] = {
        'role': 'assistant',
        'content': text if (text or not tool_calls) else None,
    }
    if thinking:
        message_obj['reasoning_content'] = thinking
    if tool_calls:
        message_obj['tool_calls'] = tool_calls
    finish_reason = str(result.get('finish_reason') or ('tool_calls' if tool_calls else 'stop'))

    return {
        'id': f"chatcmpl-{final_job['id']}",
        'object': 'chat.completion',
        'created': int(time.time()),
        'model': final_job.get('model') or resolved_model,
        'choices': [
            {
                'index': 0,
                'message': message_obj,
                'finish_reason': finish_reason,
            }
        ],
        'usage': {
            'prompt_tokens': prompt_tokens,
            'completion_tokens': completion_tokens,
            'total_tokens': prompt_tokens + completion_tokens,
        },
        'gcc': {
            'job_id': final_job['id'],
            'node_id': final_job.get('node_id'),
            'source': final_job.get('source'),
            'tokens_per_second': result.get('tokens_per_second'),
            'ttft_ms': result.get('ttft_ms'),
            'total_duration_ms': result.get('total_duration_ms'),
        },
    }


def _encode_embedding_b64(vec: list[float]) -> str:
    packed = struct.pack(f'<{len(vec)}f', *(float(v) for v in vec))
    return base64.b64encode(packed).decode('ascii')


@router.post('/v1/embeddings', tags=['OpenAI-Compatible API'])
async def openai_embeddings(
    body: OpenAIEmbeddingRequest,
    caller: ApiCaller = Depends(require_api_role('infer')),
    x_gcc_sla: str | None = Header(default=None, alias='X-GCC-SLA'),
    x_gcc_priority: str | None = Header(default=None, alias='X-GCC-Priority'),
    x_gcc_deadline_seconds: str | None = Header(default=None, alias='X-GCC-Deadline-Seconds'),
    x_gcc_preferred_node: str | None = Header(default=None, alias='X-GCC-Preferred-Node'),
    x_gcc_timeout_seconds: str | None = Header(default=None, alias='X-GCC-Timeout-Seconds'),
    x_gcc_source: str | None = Header(default=None, alias='X-GCC-Source'),
    idempotency_key: str | None = Header(default=None, alias='Idempotency-Key'),
):
    inputs = [body.input] if isinstance(body.input, str) else list(body.input)
    if not inputs or len(inputs) > 256:
        raise HTTPException(422, 'Embedding input must contain between 1 and 256 texts')
    if any(not isinstance(item, str) or not item for item in inputs):
        raise HTTPException(422, 'Each embedding input must be a non-empty string')

    preferred_node_id = body.preferred_node_id or (x_gcc_preferred_node.strip() if x_gcc_preferred_node else None)
    source = _resolve_source(caller, body.source, x_gcc_source)
    resolved_model, candidate_models = _resolve_embedding_candidates(
        body.model, source=source, preferred_node_id=preferred_node_id
    )
    sla_class = body.sla_class or _parse_sla_header(x_gcc_sla)
    priority = (
        body.priority
        if body.priority is not None
        else (_parse_optional_int_header(x_gcc_priority, 'X-GCC-Priority', 0, 10) or 0)
    )
    deadline_seconds = (
        body.deadline_seconds
        if body.deadline_seconds is not None
        else _parse_optional_int_header(x_gcc_deadline_seconds, 'X-GCC-Deadline-Seconds', 5, 86400)
    )
    timeout_s = (
        body.timeout_seconds
        if body.timeout_seconds is not None
        else (_parse_optional_float_header(x_gcc_timeout_seconds, 'X-GCC-Timeout-Seconds', 5.0, 600.0) or 120.0)
    )

    preview = inputs[0][:80]
    job_name = (
        body.name.strip()[:120]
        if body.name and body.name.strip()
        else _default_job_name('Embed', f'{len(inputs)} texts: {preview}')
    )
    params: dict[str, Any] = {
        'task_type': 'embedding',
        'input': inputs,
        'prompt': preview,
        'timeout_seconds': timeout_s,
    }
    if body.dimensions is not None:
        params['dimensions'] = body.dimensions
    if len(candidate_models) > 1:
        params['candidate_models'] = candidate_models
        params['requested_model'] = (body.model or 'auto').strip()
    if sla_class is not None:
        params['sla_class'] = sla_class
    if deadline_seconds is not None:
        params['deadline_seconds'] = deadline_seconds
    if preferred_node_id:
        params['preferred_node_id'] = preferred_node_id
    if body.allow_defer is not None:
        params['allow_defer'] = body.allow_defer

    job, _reused = await asyncio.to_thread(
        _enqueue_external_job,
        name=job_name,
        source=source,
        model=resolved_model,
        priority=priority,
        parameters=params,
        sla_class=sla_class,
        idempotency_key=idempotency_key,
    )

    final_job, timed_out = await _wait_for_job_terminal(job['id'], timeout_s)
    if timed_out:
        raise HTTPException(
            504,
            detail={
                'message': f'Embedding timed out after {int(timeout_s)}s; poll /api/v1/jobs/{job["id"]}',
                'job_id': job['id'],
                'status': final_job.get('status'),
            },
        )
    status = final_job.get('status')
    if status != 'completed':
        code = 409 if status == 'cancelled' else 502
        raise HTTPException(
            code,
            detail={
                'message': final_job.get('error') or f'Embedding job ended with status {status}',
                'job_id': job['id'],
                'status': status,
            },
        )

    result = _as_dict(final_job.get('result'))
    raw_embeddings = result.get('embeddings')
    if not isinstance(raw_embeddings, list):
        raise HTTPException(502, detail={'message': 'Worker returned invalid embeddings payload', 'job_id': job['id']})

    data_items: list[dict[str, Any]] = []
    for idx, vec in enumerate(raw_embeddings):
        if not isinstance(vec, list):
            continue
        encoded_vec: list[float] | str = _encode_embedding_b64(vec) if body.encoding_format == 'base64' else [float(v) for v in vec]
        data_items.append({
            'object': 'embedding',
            'index': idx,
            'embedding': encoded_vec,
        })

    prompt_tokens = int(result.get('prompt_tokens') or result.get('total_tokens') or 0)
    return {
        'object': 'list',
        'data': data_items,
        'model': final_job.get('model') or resolved_model,
        'usage': {
            'prompt_tokens': prompt_tokens,
            'total_tokens': prompt_tokens,
        },
        'gcc': {
            'job_id': final_job['id'],
            'node_id': final_job.get('node_id'),
            'source': final_job.get('source'),
            'dimensions': result.get('dimensions') or (len(raw_embeddings[0]) if raw_embeddings and isinstance(raw_embeddings[0], list) else 0),
            'total_duration_ms': result.get('total_duration_ms'),
        },
    }


@router.post('/v1/images/generations', tags=['OpenAI-Compatible API'])
async def openai_images_generations(
    body: OpenAIImageRequest,
    caller: ApiCaller = Depends(require_api_role('infer')),
    x_gcc_sla: str | None = Header(default=None, alias='X-GCC-SLA'),
    x_gcc_priority: str | None = Header(default=None, alias='X-GCC-Priority'),
    x_gcc_deadline_seconds: str | None = Header(default=None, alias='X-GCC-Deadline-Seconds'),
    x_gcc_preferred_node: str | None = Header(default=None, alias='X-GCC-Preferred-Node'),
    x_gcc_timeout_seconds: str | None = Header(default=None, alias='X-GCC-Timeout-Seconds'),
    x_gcc_source: str | None = Header(default=None, alias='X-GCC-Source'),
    idempotency_key: str | None = Header(default=None, alias='Idempotency-Key'),
):
    is_workflow = isinstance(body.workflow, dict) and len(body.workflow) > 0
    if not is_workflow and not (body.prompt and body.prompt.strip()):
        raise HTTPException(422, 'Either prompt or a non-empty ComfyUI workflow is required')

    width, height = _parse_image_size(body.size) if not is_workflow else (1024, 1024)
    resolved_model = _resolve_image_model(body.model, is_workflow=is_workflow)

    sla_class = body.sla_class or _parse_sla_header(x_gcc_sla)
    priority = (
        body.priority
        if body.priority is not None
        else (_parse_optional_int_header(x_gcc_priority, 'X-GCC-Priority', 0, 10) or 0)
    )
    deadline_seconds = (
        body.deadline_seconds
        if body.deadline_seconds is not None
        else _parse_optional_int_header(x_gcc_deadline_seconds, 'X-GCC-Deadline-Seconds', 5, 86400)
    )
    preferred_node_id = body.preferred_node_id or (x_gcc_preferred_node.strip() if x_gcc_preferred_node else None)
    timeout_s = (
        body.timeout_seconds
        if body.timeout_seconds is not None
        else (_parse_optional_float_header(x_gcc_timeout_seconds, 'X-GCC-Timeout-Seconds', 10.0, 600.0) or 300.0)
    )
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
        width=width,
        height=height,
        steps=body.steps,
        cfg=body.cfg,
        seed=body.seed,
        sampler_name=body.sampler_name,
        scheduler=body.scheduler,
        batch_size=body.n,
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
        sla_class=sla_class,
        deadline_seconds=deadline_seconds,
        preferred_node_id=preferred_node_id,
        allow_defer=body.allow_defer,
        timeout_seconds=timeout_s,
    )

    job, _reused = await asyncio.to_thread(
        _enqueue_external_job,
        name=job_name,
        source=source,
        model=resolved_model,
        priority=priority,
        parameters=params,
        sla_class=sla_class,
        idempotency_key=idempotency_key,
        webhook_url=body.webhook_url,
        webhook_secret=body.webhook_secret,
    )

    final_job, timed_out = await _wait_for_job_terminal(job['id'], timeout_s)
    if timed_out:
        raise HTTPException(
            504,
            detail={
                'message': f'Image generation timed out after {int(timeout_s)}s; poll /api/v1/jobs/{job["id"]}',
                'job_id': job['id'],
                'status': final_job.get('status'),
            },
        )
    status = final_job.get('status')
    if status == 'failed':
        raise HTTPException(
            502,
            detail={
                'message': final_job.get('error') or 'Image generation failed',
                'job_id': job['id'],
                'status': 'failed',
            },
        )
    if status == 'cancelled':
        raise HTTPException(
            409,
            detail={
                'message': final_job.get('error') or 'Image generation was cancelled',
                'job_id': job['id'],
                'status': 'cancelled',
            },
        )
    if status != 'completed':
        raise HTTPException(
            502,
            detail={
                'message': final_job.get('error') or f'Job ended with status {status}',
                'job_id': job['id'],
                'status': status,
            },
        )

    result = _as_dict(final_job.get('result'))
    raw_images = _as_list(result.get('images'))
    want_b64 = body.response_format == 'b64_json'
    enriched = await asyncio.to_thread(_enrich_images, raw_images, include_b64=want_b64)

    data_items: list[dict[str, Any]] = []
    for img in enriched:
        if want_b64:
            data_items.append({
                'b64_json': img.get('b64_json'),
                'url': img.get('api_url') or img.get('url'),
                'artifact_id': img.get('artifact_id'),
                'width': img.get('width'),
                'height': img.get('height'),
                'filename': img.get('filename'),
            })
        else:
            data_items.append({
                'url': img.get('api_url') or img.get('url'),
                'artifact_id': img.get('artifact_id'),
                'width': img.get('width'),
                'height': img.get('height'),
                'filename': img.get('filename'),
            })

    return {
        'created': int(time.time()),
        'data': data_items,
        'gcc': {
            'job_id': final_job['id'],
            'node_id': final_job.get('node_id'),
            'model': result.get('model') or final_job.get('model') or resolved_model,
            'seed': result.get('seed'),
            'total_duration_ms': result.get('total_duration_ms'),
        },
    }
