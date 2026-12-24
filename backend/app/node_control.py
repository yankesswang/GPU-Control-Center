"""Model load/unload control: validation and job creation shared by the console API and External API.

Callers own authentication. `host_unlocked(node)` reports whether the caller may
operate a password-protected host (browser unlock cookie, header token, or a
password the caller already verified against the node's current auth_version).
"""
from __future__ import annotations

from collections.abc import Callable
from datetime import timedelta
from typing import Any, Literal

from pydantic import BaseModel, Field
from sqlalchemy import or_, select

from .errors import ApiError
from .job_records import ACTIVE, public_job_dict, record
from .manual_unload import pending_manual_unload
from .models import Job, Node, now


class LmStudioLoadConfig(BaseModel):
    context_length: int | None = Field(default=None, ge=256, le=262144)
    gpu_offload_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    eval_batch_size: int | None = Field(default=None, ge=16, le=8192)
    parallel_slots: int | None = Field(default=None, ge=1, le=16)
    mtp_draft_tokens: int | None = Field(default=None, ge=0, le=32, strict=True)
    prompt_cache: bool | None = None
    cache_reuse: int | None = Field(default=None, ge=0, le=8192)
    kv_cache_ram_mb: int | None = Field(default=None, ge=0, le=65536)
    flash_attention: bool | None = None
    offload_kv_cache_to_gpu: bool | None = None
    kv_cache_quantization: Literal['f16', 'q8_0', 'q4_0'] | None = None
    keep_model_in_memory: bool | None = None
    try_mmap: bool | None = None
    seed: int | None = Field(default=None, ge=0, le=2147483647)


class ModelAction(BaseModel):
    model: str = Field(min_length=1, max_length=100)
    action: Literal['load', 'unload']
    gpu_indices: list[int] | None = Field(default=None, max_length=32)
    pin: bool = True
    replace: bool = False
    source: str | None = Field(default=None, max_length=60)
    clip_type: str | None = Field(default=None, max_length=40)
    clip_device: Literal['default', 'cpu'] | None = None
    weight_dtype: Literal['default', 'fp8_e4m3fn', 'fp8_e4m3fn_fast', 'fp8_e5m2'] | None = None
    load_config: LmStudioLoadConfig | None = None


def create_model_action_job(db, node_id: str, body: ModelAction, *, host_unlocked: Callable[[Node], bool]) -> dict:
    node = db.get(Node, node_id, with_for_update=True)
    if not node:
        raise ApiError(404, 'node_not_found', 'Node not found')
    if node.auth_password_hash and not host_unlocked(node):
        raise ApiError(403, 'host_locked',
                       'This host is password protected; unlock it before running model operations.',
                       headers={'X-Host-Auth-Required': 'true'})
    provider = body.model.split(':', 1)[0]
    if provider in ('vllm', 'llamacpp'):
        raise ApiError(400, 'runtime_lifecycle_unsupported',
                       'vLLM and llama-server manage model lifecycle at server startup; '
                       'dynamic load/unload is not supported.')
    if provider not in ('ollama', 'lmstudio', 'comfyui'):
        raise ApiError(422, 'unsupported_runtime', 'Unsupported runtime')
    if node.mode != 'host' or provider + '.model_control' not in node.capabilities:
        raise ApiError(409, 'agent_update_required', 'Update the host agent to enable model load/unload controls.')
    manual_unload = body.action == 'unload'
    if node.last_seen < now() - timedelta(seconds=20) or (node.maintenance and not manual_unload):
        # Unloading stays available in maintenance: that is when an operator clears a host.
        raise ApiError(409, 'host_unavailable', 'Host is offline or in maintenance; model operations are disabled.')
    if provider == 'comfyui':
        if node.metrics.get('comfyui', {}).get('status') != 'online':
            raise ApiError(409, 'comfyui_offline', 'ComfyUI service is offline; model operations are disabled.')
        installed = {m['id'] for m in node.model_catalog if m.get('runtime') == 'comfyui'}
        if body.action == 'load' and body.model not in installed:
            raise ApiError(422, 'comfyui_model_invalid', "Select a model this host's ComfyUI can load.")
        if body.action == 'unload' and body.model != 'comfyui:*' and body.model not in installed:
            raise ApiError(422, 'comfyui_unload_target_invalid', 'Select a valid ComfyUI model or unload the whole cache.')
    else:
        if node.metrics.get(provider, {}).get('loaded_models_status') != 'online':
            raise ApiError(409, 'runtime_status_unavailable', 'Runtime status unavailable; waiting for the agent to sync.')
        loaded = node.metrics.get(provider, {}).get('loaded_models') or []
        installed = {m['id'] for m in node.model_catalog}
        resident = {provider + ':' + m['name'] for m in loaded}
        if body.model not in (installed if body.action == 'load' else installed | resident):
            raise ApiError(422, 'model_not_on_host', 'Select a model installed or loaded on this host.')
    normalized_gpus = None
    if body.gpu_indices is not None:
        if body.action != 'load':
            raise ApiError(422, 'gpu_selection_load_only', 'GPUs can only be selected when loading a model.')
        if provider == 'ollama':
            raise ApiError(422, 'ollama_gpu_selection_unsupported', 'Ollama does not support per-model GPU selection.')
        if provider == 'comfyui':
            if node.metrics.get('comfyui', {}).get('gpu_placement_supported') is False:
                raise ApiError(409, 'comfyui_gpu_placement_unsupported', 'This ComfyUI service does not support GPU placement.')
            if len(body.gpu_indices) != 1:
                raise ApiError(422, 'comfyui_single_gpu_only', 'ComfyUI supports one GPU per model.')
        if provider == 'lmstudio' and node.metrics.get('lmstudio', {}).get('gpu_placement_supported') is False:
            raise ApiError(409, 'lmstudio_gpu_placement_unavailable', 'LM Studio SDK is not ready; GPU placement is temporarily unavailable.')
        if not body.gpu_indices or any(i < 0 for i in body.gpu_indices) or len(set(body.gpu_indices)) != len(body.gpu_indices):
            raise ApiError(422, 'gpu_index_invalid', 'Select valid GPU indices.')
        host_gpus = {g.get('index') for g in node.metrics.get('gpus', []) if isinstance(g.get('index'), int)}
        if not host_gpus or any(i not in host_gpus for i in body.gpu_indices):
            raise ApiError(422, 'gpu_index_unknown', "The selected GPU indices are not available on this host.")
        normalized_gpus = sorted(body.gpu_indices)
    if body.replace and (body.action != 'load' or provider not in ('lmstudio', 'comfyui')):
        raise ApiError(422, 'replace_unsupported', 'Placement can only be switched when loading an LM Studio or ComfyUI model.')
    cleaned_load_config = body.load_config.model_dump(exclude_none=True) if body.load_config else {}
    if cleaned_load_config and (body.action != 'load' or provider != 'lmstudio'):
        raise ApiError(422, 'load_config_lmstudio_only', 'Load parameters are only supported when loading an LM Studio model.')
    if (body.weight_dtype or body.clip_device) and (body.action != 'load' or provider != 'comfyui'):
        raise ApiError(422, 'comfyui_load_options_only', 'weight_dtype and clip_device are only supported when loading a ComfyUI model.')
    if manual_unload:
        # A busy host still accepts an unload: it runs in its own lane once the model's jobs finish
        # (manual_unload). Asking twice returns the request already waiting.
        existing = pending_manual_unload(db, node_id, body.model)
        if existing is not None:
            return public_job_dict(existing)
    else:
        pending = db.scalars(select(Job).where(or_(Job.node_id == node_id, Job.parameters['target_node_id'].as_string() == node_id), Job.status.in_(('queued', *ACTIVE)))).all()
        if any(j.status in ACTIVE or j.parameters.get('model_action') for j in pending):
            raise ApiError(409, 'host_busy', 'The host has running or pending jobs; wait for them to finish before managing models.')
    raw_short = 'ComfyUI 快取' if body.model == 'comfyui:*' else body.model.split(':', 1)[1]
    short_model = (node.model_aliases or {}).get(body.model) or raw_short
    gpu_suffix = f"（{'、'.join(f'GPU {i:02d}' for i in normalized_gpus)}）" if normalized_gpus is not None else ('（自動分配）' if body.replace and provider == 'lmstudio' else '')
    ctx_suffix = f" · ctx {cleaned_load_config['context_length']}" if cleaned_load_config.get('context_length') else ''
    comfy_suffix = f" · {body.weight_dtype}" if (provider == 'comfyui' and body.weight_dtype and body.weight_dtype != 'default') else ''
    job_title = f"{'切換 GPU 載入' if (body.replace and provider == 'lmstudio' and not cleaned_load_config) else ('套用參數載入' if (cleaned_load_config and body.replace) else ('載入' if body.action == 'load' else '卸載'))} {short_model}{gpu_suffix}{ctx_suffix}{comfy_suffix}"
    params: dict[str, Any] = {'model_action': body.action, 'target_node_id': node_id}
    if provider == 'comfyui' and body.action == 'load' and not body.pin:
        params['pin'] = False
    if normalized_gpus is not None:
        params['gpu_indices'] = normalized_gpus
    if body.replace:
        params['replace'] = True
    if cleaned_load_config:
        params['load_config'] = cleaned_load_config
    cleaned_clip_type = (body.clip_type or '').strip()
    if cleaned_clip_type and provider == 'comfyui' and body.action == 'load':
        params['clip_type'] = cleaned_clip_type
    if body.clip_device and provider == 'comfyui' and body.action == 'load':
        params['clip_device'] = body.clip_device
    if body.weight_dtype and provider == 'comfyui' and body.action == 'load':
        params['weight_dtype'] = body.weight_dtype
    job_source = (body.source or '').strip() or 'model-control'
    job = Job(name=job_title[:120],
              source=job_source, model=body.model, priority=10,
              parameters=params)
    db.add(job)
    db.flush()
    record(db, job, f'已請求模型{body.action}{gpu_suffix}{ctx_suffix}{comfy_suffix}，等待指定主機 Agent。')
    return public_job_dict(job)
