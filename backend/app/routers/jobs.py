"""Console job queue: create, list, inspect, cancel, retry, artifacts."""

from fastapi import APIRouter, HTTPException, Request
from sqlalchemy import select

from .. import cluster_service, job_service
from .. import db as database
from ..context_guard import ContextLengthExceededError, preflight_validate_context
from ..errors import ApiError
from ..job_records import job_queue_order, public_job_dict, record, strip_nul, summary_job_dict
from ..models import (
    Job,
)
from ..scheduler import (
    check_admission,
    compute_cache_routing_keys,
    bare_request_matches,
    equivalent_llm_candidates,
    pick_best_candidate_model,
)
from ..schemas import JobInput, ResolveJobInput

router = APIRouter()


@router.get('/api/jobs')
def jobs(limit: int = 100, status: str | None = None, source: str | None = None, view: str = 'full'):
    with database.Session() as db:
        stmt = select(Job)
        if status:
            stmt = stmt.where(Job.status == status)
        if source:
            stmt = stmt.where(Job.source == source)
        stmt = stmt.order_by(*job_queue_order()).limit(max(1, min(limit, 500)))
        encode_job = summary_job_dict if view == 'summary' else public_job_dict
        return [encode_job(j) for j in db.scalars(stmt)]


@router.post('/api/jobs', status_code=201)
def create_job(body: JobInput):
    catalog = {m['id']: m for m in cluster_service.list_models()}
    is_comfy = body.model.startswith('comfyui:') or body.task_type in ('image_generate', 'comfy_workflow')
    candidate_models: list[str] = []
    dynamic_request: str | None = None
    resolved_model = body.model
    if is_comfy:
        is_workflow = body.model == 'comfyui:workflow' or body.task_type == 'comfy_workflow' or bool(body.workflow)
        if body.model not in ('comfyui:workflow', 'comfyui:auto'):
            if body.model not in catalog:
                raise HTTPException(422, 'Unknown ComfyUI model; select one from /api/models')
            if catalog[body.model].get('model_type') not in ('checkpoint', 'diffusion', 'diffusion_gguf'):
                raise ApiError(422, 'comfyui_preload_only', 'This ComfyUI model can only be preloaded; choose a Checkpoint / Diffusion / GGUF model or a custom workflow.')
        if is_workflow:
            if not isinstance(body.workflow, dict) or not body.workflow:
                raise HTTPException(422, 'A non-empty ComfyUI workflow object is required')
        elif not body.prompt.strip():
            raise HTTPException(422, 'A prompt is required for ComfyUI image generation')
        cleaned_fallbacks: list[str] = []
    else:
        if body.model in catalog and catalog[body.model].get('model_type', 'llm') == 'llm' and catalog[body.model].get('runtime') in ('ollama', 'lmstudio', 'vllm', 'llamacpp'):
            equivalents = equivalent_llm_candidates(body.model, catalog)
            if len(equivalents) > 1:
                candidate_models = equivalents
                with database.Session() as db:
                    resolved_model = pick_best_candidate_model(
                        db,
                        candidate_models,
                        source=body.source,
                        preferred_node_id=body.preferred_node_id.strip() if body.preferred_node_id else None,
                    )
        if body.model not in catalog:
            req = body.model.strip()
            if req.lower() == 'auto':
                matched_specs = [
                    m for m in catalog.values()
                    if m.get('available')
                    and not m.get('hidden')
                    and m.get('id') != 'demo.progress'
                    and m.get('runtime') in ('ollama', 'lmstudio', 'vllm', 'llamacpp')
                    and m.get('model_type', 'llm') == 'llm'
                ]
            else:
                matched_specs = [
                    m for m in catalog.values()
                    if m.get('runtime') in ('ollama', 'lmstudio', 'vllm', 'llamacpp')
                    and m.get('model_type', 'llm') == 'llm'
                    and bare_request_matches(req, m)
                ]
            if not matched_specs:
                raise HTTPException(422, 'Unknown model; select one from /api/models')
            # The request named no runtime: keep it so dispatch can re-match it against hosts that come back later.
            dynamic_request = req
            candidate_models = [m['id'] for m in matched_specs]
            with database.Session() as db:
                resolved_model = pick_best_candidate_model(
                    db,
                    candidate_models,
                    source=body.source,
                    preferred_node_id=body.preferred_node_id.strip() if body.preferred_node_id else None,
                )
        if catalog[resolved_model].get('runtime') not in ('demo', 'ollama', 'lmstudio', 'vllm', 'llamacpp'):
            raise HTTPException(422, 'Unsupported runtime for text inference')
        if catalog[resolved_model].get('model_type', 'llm') != 'llm':
            raise ApiError(422, 'model_not_text_capable', 'This model does not support text inference; it can only be loaded or unloaded.')
        has_messages = any(m.content.strip() for m in (body.messages or []) if m.role != 'system')
        if resolved_model != 'demo.progress' and not body.prompt.strip() and not has_messages:
            raise HTTPException(422, 'A prompt or non-empty messages are required for real inference')
        cleaned_fallbacks = []
        if body.fallback_models:
            for fb in body.fallback_models:
                fb_id = fb.strip()
                if not fb_id or fb_id == resolved_model or fb_id in cleaned_fallbacks:
                    continue
                if fb_id not in catalog:
                    raise HTTPException(422, f'Unknown fallback model: {fb_id}')
                if catalog[fb_id].get('model_type', 'llm') != 'llm':
                    raise ApiError(422, 'fallback_not_text_capable', f'Fallback model {fb_id} does not support text inference.')
                cleaned_fallbacks.append(fb_id)

    rejection_reason: str | None = None
    with database.Session.begin() as db:
        allowed, reason = check_admission(
            db,
            source=body.source,
            model=resolved_model,
            sla_class=body.sla_class or 'standard',
            job_name=body.name,
        )
        if not allowed:
            rejection_reason = reason
        else:
            fields = {
                'name': body.name,
                'source': body.source,
                'model': resolved_model,
                'priority': body.priority,
                'steps': body.steps,
            }
            if is_comfy:
                is_workflow = body.model == 'comfyui:workflow' or body.task_type == 'comfy_workflow' or bool(body.workflow)
                params: dict = {
                    'task_type': 'comfy_workflow' if is_workflow else 'image_generate',
                }
                if is_workflow:
                    params['workflow'] = body.workflow
                    if body.prompt.strip():
                        params['prompt'] = body.prompt.strip()
                    if isinstance(body.overrides, dict) and body.overrides:
                        params['overrides'] = body.overrides
                else:
                    params['prompt'] = body.prompt.strip()
                    spec_type = catalog.get(body.model, {}).get('model_type')
                    if spec_type in ('checkpoint', 'diffusion', 'diffusion_gguf'):
                        params['model_type'] = spec_type
                    if body.negative_prompt is not None and body.negative_prompt.strip():
                        params['negative_prompt'] = body.negative_prompt.strip()
                    params['width'] = max(256, min(2048, int(round((body.width or 1024) / 8.0) * 8)))
                    params['height'] = max(256, min(2048, int(round((body.height or 1024) / 8.0) * 8)))
                    params['steps'] = body.steps
                    params['cfg'] = body.cfg if body.cfg is not None else 7.0
                    params['batch_size'] = body.batch_size or 1
                    if body.seed is not None:
                        params['seed'] = body.seed
                    if body.sampler_name and body.sampler_name.strip():
                        params['sampler_name'] = body.sampler_name.strip()
                    if body.scheduler and body.scheduler.strip():
                        params['scheduler'] = body.scheduler.strip()
                    if body.denoise is not None:
                        params['denoise'] = body.denoise
                    if body.weight_dtype:
                        params['weight_dtype'] = body.weight_dtype
                    if body.clip_name and body.clip_name.strip():
                        params['clip_name'] = body.clip_name.strip()
                    if body.clip_type and body.clip_type.strip():
                        params['clip_type'] = body.clip_type.strip()
                    if body.vae_name and body.vae_name.strip():
                        params['vae_name'] = body.vae_name.strip()
                    if body.lora_name and body.lora_name.strip():
                        params['lora_name'] = body.lora_name.strip()
                        if body.lora_strength_model is not None:
                            params['lora_strength_model'] = body.lora_strength_model
                            params['strength_model'] = body.lora_strength_model
                        if body.lora_strength_clip is not None:
                            params['lora_strength_clip'] = body.lora_strength_clip
                            params['strength_clip'] = body.lora_strength_clip
                    if body.gpu_index is not None:
                        params['gpu_index'] = body.gpu_index
                    if body.input_image and body.input_image.strip():
                        params['input_image'] = body.input_image.strip()
            else:
                params = {'prompt': body.prompt, 'max_tokens': body.max_tokens}
                if body.messages:
                    messages = [m.model_dump() for m in body.messages]
                    params['messages'] = messages
                    if not body.prompt.strip():
                        # Keep a readable preview (last user turn) for queue views and cache routing.
                        last_user = next((m['content'] for m in reversed(messages) if m['role'] == 'user'), '')
                        params['prompt'] = last_user or messages[-1]['content']
                if body.system_prompt is not None:
                    params['system_prompt'] = body.system_prompt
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
                if body.num_ctx is not None:
                    params['num_ctx'] = body.num_ctx
                if body.draft_num_predict is not None:
                    params['draft_num_predict'] = body.draft_num_predict
                if body.context_overflow is not None:
                    params['context_overflow'] = body.context_overflow
                if body.reasoning_effort is not None:
                    params['reasoning_effort'] = body.reasoning_effort
                if body.think is not None:
                    params['think'] = body.think
            if body.sla_class is not None:
                params['sla_class'] = body.sla_class
            if body.deadline_seconds is not None:
                params['deadline_seconds'] = body.deadline_seconds
            if body.preferred_node_id and body.preferred_node_id.strip():
                params['preferred_node_id'] = body.preferred_node_id.strip()
            if len(candidate_models) > 1:
                params['candidate_models'] = candidate_models
                params['requested_model'] = body.model.strip()
            if dynamic_request:
                params['requested_model'] = dynamic_request
            if cleaned_fallbacks:
                params['fallback_models'] = cleaned_fallbacks
            if body.allow_defer is not None:
                params['allow_defer'] = body.allow_defer
            if body.session_id and body.session_id.strip():
                params['session_id'] = body.session_id.strip()
            if body.experiment is not None:
                params['experiment'] = body.experiment.model_dump(exclude_none=True)
            if not is_comfy:
                try:
                    params, ctx_meta = preflight_validate_context(
                        db,
                        candidate_models or [resolved_model],
                        params,
                    )
                except ContextLengthExceededError as exc:
                    raise ApiError(400, 'context_length_exceeded', str(exc)) from exc
                if ctx_meta.get('truncated'):
                    params['_context_truncated'] = ctx_meta
                cache_keys = compute_cache_routing_keys(params)
                if cache_keys.get('session_hash') or cache_keys.get('prefix_hashes'):
                    params['cache_routing'] = cache_keys
            job = Job(**fields, parameters=strip_nul(params))
            db.add(job)
            db.flush()
            sla_note = f'（SLA={body.sla_class}）' if body.sla_class else ''
            record(db, job, f'任務已建立{sla_note}，交由動態排程引擎分配主機。')
            return public_job_dict(job)
    raise HTTPException(429, rejection_reason or 'Queue admission quota exceeded for this service')


@router.get('/api/jobs/{job_id}')
def get_job(job_id: str):
    return job_service.get_job_detail(job_id)


@router.post('/api/jobs/{job_id}/cancel')
def cancel(job_id: str):
    return job_service.cancel_job(job_id)


@router.post('/api/jobs/{job_id}/resolve')
def resolve(job_id: str, body: ResolveJobInput, request: Request):
    return job_service.resolve_job(job_id, body.resolution, body.reason, request)


@router.get('/api/jobs/{job_id}/explain')
def explain_wait(job_id: str):
    """A snapshot of dynamic scheduling scores and constraints, not an execution time guarantee."""
    return job_service.explain_job(job_id)


@router.post('/api/jobs/{job_id}/retry', status_code=201)
def retry(job_id: str):
    return job_service.retry_job(job_id)


@router.get('/api/artifacts/{artifact_id}')
def get_artifact(artifact_id: str):
    return job_service.artifact_response(artifact_id)
