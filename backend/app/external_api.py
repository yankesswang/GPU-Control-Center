"""External API Gateway: OpenAI-compatible (/v1/*) + Native REST (/api/v1/*).

All inference jobs, image generations, and custom ComfyUI workflows are enqueued
into the central PostgreSQL database via ``database.Session`` and dispatched through
the central dynamic scheduler to host agents. No parallel queue exists here.
"""
from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
from datetime import timedelta
import hmac
import json
import os
import re
import time
from typing import Any, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from . import cluster_service, job_service, web_auth
from . import db as database
from .api_tokens import active_token_exists, find_api_token, record_token_use
from .errors import ApiError
from .job_records import encode, public_job_dict, record
from .node_control import ModelAction, create_model_action_job
from .artifacts import load_artifact_bytes
from .host_auth import (
    check_rate_limit,
    clear_auth_failures,
    get_node_unlock_expiry,
    record_auth_failure,
    verify_password,
)
from .mcp_auth import (
    API_ENDPOINT_CATALOG,
    DEFAULT_ALLOWED_APIS,
    ROLE_LEVEL,
    role_allows,
)
from .models import Event, Job, JobArtifact, McpToken, Node, now
from .scheduler import check_admission, compute_cache_routing_keys, normalize_model_key, pick_best_candidate_model
from .webhooks import validate_webhook_url

router = APIRouter()


class DkolImageRequest(BaseModel):
    model: Literal['dkol:minimax', 'dkol:qwen']
    params: dict[str, Any]
    reference_image: str | None = Field(default=None, max_length=28_000_000)
    name: str = Field(default='Digital KOL 生圖', min_length=1, max_length=120)
    source: str = Field(default='digital_KOL', min_length=1, max_length=80)


TERMINAL_STATUSES = frozenset({'completed', 'failed', 'cancelled', 'unknown'})
VALID_SLA_CLASSES = frozenset({'realtime', 'interactive', 'standard', 'batch', 'background'})
TEXT_RUNTIMES = frozenset({'lmstudio', 'ollama', 'vllm', 'llamacpp'})
RUNTIME_SORT_ORDER: dict[str, int] = {
    'lmstudio': 0,
    'ollama': 1,
    'vllm': 2,
    'llamacpp': 3,
    'comfyui': 4,
    'demo': 5,
}
_SIZE_RE = re.compile(r'^\s*(\d{2,4})\s*[xX]\s*(\d{2,4})\s*$')

SlaClass = Literal['realtime', 'interactive', 'standard', 'batch', 'background']


@dataclass(frozen=True)
class ApiCaller:
    authenticated: bool
    role: str
    source_tag: str | None
    client_name: str
    token_id: str | None = None


def _extract_raw_token(authorization: str | None, x_api_key: str | None) -> str:
    if authorization:
        stripped = authorization.strip()
        if stripped.lower().startswith('bearer '):
            tok = stripped[7:].strip()
            if tok:
                return tok
    if x_api_key:
        return x_api_key.strip()
    return ''


def _default_api_role() -> str:
    raw = (
        os.getenv('EXTERNAL_API_DEFAULT_ROLE')
        or os.getenv('MCP_DEFAULT_ROLE')
        or 'admin'
    ).strip().lower()
    return raw if raw in ROLE_LEVEL else 'admin'


def _auth_enforced_by_env() -> bool:
    return (
        web_auth.is_enabled()
        or bool(os.getenv('EXTERNAL_API_KEY', '').strip())
        or bool(os.getenv('MCP_API_KEY', '').strip())
        or os.getenv('EXTERNAL_API_REQUIRE_AUTH', 'false').strip().lower() == 'true'
        or os.getenv('MCP_REQUIRE_AUTH', 'false').strip().lower() == 'true'
    )


def _authenticate_request(authorization: str | None, x_api_key: str | None) -> ApiCaller:
    raw = _extract_raw_token(authorization, x_api_key)
    ext_key = os.getenv('EXTERNAL_API_KEY', '').strip()
    mcp_key = os.getenv('MCP_API_KEY', '').strip()

    if raw:
        if (ext_key and hmac.compare_digest(raw, ext_key)) or (mcp_key and hmac.compare_digest(raw, mcp_key)):
            source_tag = os.getenv('EXTERNAL_API_SOURCE_TAG', '').strip() or 'api-client'
            return ApiCaller(
                authenticated=True,
                role='admin',
                source_tag=source_tag,
                client_name='static-api-key',
            )

    with database.Session.begin() as db:
        if raw:
            tok = find_api_token(db, raw)
            if not tok or tok.revoked_at is not None:
                raise HTTPException(
                    401,
                    'Invalid or revoked API token',
                    headers={'WWW-Authenticate': 'Bearer'},
                )
            allowed_apis = list(tok.allowed_apis or DEFAULT_ALLOWED_APIS)
            if 'api' not in allowed_apis:
                raise HTTPException(
                    403,
                    'This token is not authorized for External API access',
                )
            record_token_use(db, tok)
            return ApiCaller(
                authenticated=True,
                role=tok.role,
                source_tag=tok.source_tag,
                client_name=tok.name,
                token_id=tok.id,
            )

        enforced = _auth_enforced_by_env() or active_token_exists(db)
        if enforced:
            raise HTTPException(
                401,
                'API token required (Authorization: Bearer <token> or X-API-Key)',
                headers={'WWW-Authenticate': 'Bearer'},
            )
        return ApiCaller(
            authenticated=False,
            role=_default_api_role(),
            source_tag=None,
            client_name='local',
        )


def require_api_role(required: Literal['read', 'infer', 'admin']):
    def _dep(
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None, alias='X-API-Key'),
    ) -> ApiCaller:
        caller = _authenticate_request(authorization, x_api_key)
        if not role_allows(caller.role, required):
            raise HTTPException(
                403,
                f"Permission denied: requires '{required}' role, token has '{caller.role}' role",
            )
        return caller

    return _dep


def _resolve_source(
    caller: ApiCaller,
    requested: str | None = None,
    header_source: str | None = None,
) -> str:
    if caller.authenticated and caller.source_tag:
        return caller.source_tag
    cleaned = (requested or header_source or '').strip()
    return (cleaned[:80] if cleaned else 'api')


def _parse_optional_int_header(value: str | None, name: str, minimum: int, maximum: int) -> int | None:
    if value is None or not value.strip():
        return None
    try:
        parsed = int(value.strip())
    except ValueError as exc:
        raise HTTPException(422, f'Invalid integer header {name}') from exc
    if parsed < minimum or parsed > maximum:
        raise HTTPException(422, f'Header {name} must be between {minimum} and {maximum}')
    return parsed


def _parse_optional_float_header(value: str | None, name: str, minimum: float, maximum: float) -> float | None:
    if value is None or not value.strip():
        return None
    try:
        parsed = float(value.strip())
    except ValueError as exc:
        raise HTTPException(422, f'Invalid numeric header {name}') from exc
    if parsed < minimum or parsed > maximum:
        raise HTTPException(422, f'Header {name} must be between {minimum} and {maximum}')
    return parsed


def _parse_sla_header(value: str | None) -> str | None:
    if value is None or not value.strip():
        return None
    cleaned = value.strip().lower()
    if cleaned not in VALID_SLA_CLASSES:
        raise HTTPException(422, f'Invalid X-GCC-SLA value: {value!r}')
    return cleaned


def _parse_csv_header(value: str | None, limit: int = 5) -> list[str] | None:
    if value is None or not value.strip():
        return None
    items = [part.strip() for part in value.split(',') if part.strip()]
    return items[:limit] if items else None


def _round_dim8(val: int) -> int:
    clamped = max(256, min(2048, int(val)))
    rounded = int(round(clamped / 8.0) * 8)
    return max(256, min(2048, rounded))


def _parse_image_size(size_str: str) -> tuple[int, int]:
    match = _SIZE_RE.match(size_str or '')
    if not match:
        raise HTTPException(422, f"Invalid size format {size_str!r}; expected 'WIDTHxHEIGHT' (e.g. '1024x1024')")
    w, h = int(match.group(1)), int(match.group(2))
    if w < 256 or w > 2048 or h < 256 or h > 2048:
        raise HTTPException(422, 'Image width and height must be between 256 and 2048')
    return _round_dim8(w), _round_dim8(h)


def _online_nodes_snapshot() -> tuple[list[Node], dict[str, str]]:
    with database.Session() as db:
        all_nodes = db.scalars(select(Node)).all()
    cutoff = now() - timedelta(seconds=20)
    online_nodes: list[Node] = []
    preferred_runtimes: dict[str, str] = {}
    for n in all_nodes:
        if n.maintenance or n.last_seen < cutoff:
            continue
        metrics = n.metrics if isinstance(n.metrics, dict) else {}
        if n.connection_host and not any(
            isinstance(metrics.get(p), dict) and metrics[p].get('status') == 'online'
            for p in ('lmstudio', 'ollama', 'comfyui', 'vllm', 'llamacpp')
        ):
            continue
        online_nodes.append(n)
        if n.default_runtime:
            preferred_runtimes[n.id] = n.default_runtime
    return online_nodes, preferred_runtimes


def _resolve_llm_candidates(
    requested: str | None,
    *,
    source: str = 'api',
    preferred_node_id: str | None = None,
) -> tuple[str, list[str]]:
    """Resolve an LLM request into (primary_model_id, candidate_model_ids).

    When the caller asks for 'auto' or an unprefixed model name present across
    multiple runtimes/hosts, returns all matching available LLM candidates and
    picks the live-optimal initial primary via the central dynamic scheduler.
    """
    catalog = cluster_service.list_models()
    _, preferred_runtimes = _online_nodes_snapshot()

    def sort_key(m: dict[str, Any]) -> tuple[int, int, int, str]:
        matches_pref = any(preferred_runtimes.get(nid) == m.get('runtime') for nid in (m.get('nodes') or []))
        return (
            0 if m.get('available') else 1,
            0 if matches_pref else 1,
            RUNTIME_SORT_ORDER.get(str(m.get('runtime') or ''), 99),
            m['id'],
        )

    req = (requested or '').strip()
    if not req or req.lower() == 'auto':
        candidates = [
            m for m in catalog
            if m.get('available')
            and not m.get('hidden')
            and m.get('id') != 'demo.progress'
            and m.get('runtime') in TEXT_RUNTIMES
            and m.get('model_type', 'llm') == 'llm'
        ]
        if not candidates:
            raise HTTPException(503, 'No available LLM model on online hosts')
        candidates.sort(key=sort_key)
        candidate_ids = [m['id'] for m in candidates]
        with database.Session() as db:
            primary = pick_best_candidate_model(
                db, candidate_ids, source=source, preferred_node_id=preferred_node_id
            )
        ordered = [primary] + [mid for mid in candidate_ids if mid != primary]
        return primary, ordered

    by_id = {m['id']: m for m in catalog}
    if req in by_id:
        spec = by_id[req]
        if spec.get('model_type', 'llm') != 'llm':
            raise HTTPException(422, f"Model '{req}' does not support text generation")
        return spec['id'], [spec['id']]

    req_norm = normalize_model_key(req)
    llm_matches = [
        m for m in catalog
        if m.get('model_type', 'llm') == 'llm'
        and (
            req in {m.get('name'), m.get('display_name'), m.get('runtime_model')}
            or (req_norm and normalize_model_key(m.get('id')) == req_norm)
        )
    ]
    if llm_matches:
        llm_matches.sort(key=sort_key)
        candidate_ids = [m['id'] for m in llm_matches]
        if len(candidate_ids) > 1:
            with database.Session() as db:
                primary = pick_best_candidate_model(
                    db, candidate_ids, source=source, preferred_node_id=preferred_node_id
                )
            ordered = [primary] + [mid for mid in candidate_ids if mid != primary]
            return primary, ordered
        return candidate_ids[0], candidate_ids

    non_llm_matches = [
        m for m in catalog
        if m.get('model_type', 'llm') != 'llm'
        and req in {m.get('name'), m.get('display_name'), m.get('runtime_model')}
    ]
    if non_llm_matches:
        raise HTTPException(422, f"Model '{req}' does not support text generation")

    raise HTTPException(
        422,
        f"Unknown LLM model: '{req}'. Query GET /v1/models or GET /api/v1/models for available models.",
    )


def _resolve_llm_model(requested: str | None) -> str:
    primary, _ = _resolve_llm_candidates(requested)
    return primary


def _resolve_image_model(requested: str | None, *, is_workflow: bool = False) -> str:
    online_nodes, _ = _online_nodes_snapshot()
    catalog = cluster_service.list_models()

    has_workflow_host = any('comfyui.workflow' in (n.capabilities or []) for n in online_nodes)
    has_image_host = any(
        'comfyui.txt2img' in (n.capabilities or []) or 'comfyui.workflow' in (n.capabilities or [])
        for n in online_nodes
    )

    if is_workflow:
        if not has_workflow_host:
            raise HTTPException(503, 'No online ComfyUI host available for workflow execution')
        return 'comfyui:workflow'

    req = (requested or '').strip()
    if not req or req.lower() in ('auto', 'comfyui:auto'):
        checkpoints = [
            m for m in catalog
            if m.get('runtime') == 'comfyui'
            and m.get('model_type') == 'checkpoint'
            and m.get('available')
            and not m.get('hidden')
        ]
        if checkpoints:
            checkpoints.sort(key=lambda m: m['id'])
            return checkpoints[0]['id']
        if has_image_host:
            return 'comfyui:auto'
        raise HTTPException(503, 'No online ComfyUI host available for image generation')

    if req == 'comfyui:workflow':
        if not has_workflow_host:
            raise HTTPException(503, 'No online ComfyUI host available for workflow execution')
        return 'comfyui:workflow'

    comfy_models = [m for m in catalog if m.get('runtime') == 'comfyui']
    normalized_req = req if req.startswith('comfyui:') else f'comfyui:{req}'
    matched = [
        m for m in comfy_models
        if m['id'] in (req, normalized_req)
        or req in {m.get('name'), m.get('display_name'), m.get('runtime_model')}
    ]
    if matched:
        matched.sort(key=lambda m: (0 if m.get('available') else 1, m['id']))
        return matched[0]['id']

    raise HTTPException(
        422,
        f"Unknown ComfyUI image model: '{req}'. Query GET /v1/models or GET /api/v1/models?runtime=comfyui.",
    )


def _normalize_fallback_models(raw_fallbacks: list[str] | None, primary_model: str) -> list[str]:
    if not raw_fallbacks:
        return []
    catalog = {m['id']: m for m in cluster_service.list_models()}
    cleaned: list[str] = []
    for item in raw_fallbacks[:5]:
        fb = (item or '').strip()
        if not fb or fb == primary_model or fb in cleaned:
            continue
        if fb in catalog and catalog[fb].get('model_type', 'llm') == 'llm':
            cleaned.append(fb)
        else:
            # Allow short-name resolution for fallback models too
            resolved = _resolve_llm_model(fb)
            if resolved != primary_model and resolved not in cleaned:
                cleaned.append(resolved)
    return cleaned


def _extract_prompt_preview(messages: list[dict[str, Any]], fallback: str = '') -> str:
    if not messages:
        return fallback[:32000]
    target = None
    for msg in reversed(messages):
        if msg.get('role') == 'user':
            target = msg
            break
    if target is None:
        target = messages[-1]
    content = target.get('content')
    if isinstance(content, str):
        text = content.strip()
        return (text or fallback)[:32000]
    if isinstance(content, list):
        parts: list[str] = []
        image_count = 0
        for item in content:
            if isinstance(item, str) and item.strip():
                parts.append(item.strip())
            elif isinstance(item, dict):
                if item.get('type') == 'text' and isinstance(item.get('text'), str) and item['text'].strip():
                    parts.append(item['text'].strip())
                elif item.get('type') == 'image_url':
                    image_count += 1
        joined = '\n'.join(parts).strip()
        if image_count:
            suffix = f' [{image_count} image{"s" if image_count > 1 else ""}]'
            joined = (joined + suffix).strip()
        return (joined or fallback or '[multimodal message]')[:32000]
    return (fallback or str(content or ''))[:32000]


def _default_job_name(prefix: str, text_hint: str) -> str:
    snippet = ' '.join((text_hint or '').split())[:72]
    return f'{prefix}: {snippet}'[:120] if snippet else prefix[:120]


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

    try:
        with database.Session.begin() as db:
            if key:
                existing = db.scalar(
                    select(Job).where(Job.source == source, Job.idempotency_key == key)
                )
                if existing is not None:
                    return public_job_dict(existing), True

            allowed, reason = check_admission(
                db,
                source=source,
                model=model,
                sla_class=sla_class or 'standard',
                job_name=name,
            )
            if not allowed:
                raise HTTPException(429, reason or 'Queue admission quota exceeded for this service')

            job = Job(
                name=name[:120],
                source=source,
                idempotency_key=key,
                model=model,
                priority=priority,
                steps=20,
                parameters=params,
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
    with database.Session() as db:
        hosts = db.scalars(select(Node)).all()
        if not any({body.model, *required}.issubset(set(n.capabilities or [])) for n in hosts):
            raise ApiError(503, 'dkol_capability_unavailable', 'No host reports the Digital KOL runner, model, LoRA or pose capability this request needs.')
    if body.reference_image:
        try:
            base64.b64decode(body.reference_image, validate=True)
        except (ValueError, TypeError) as exc:
            raise HTTPException(422, 'Invalid base64 reference image') from exc
        params['reference_image'] = body.reference_image
    job, reused = _enqueue_external_job(name=body.name, source=_resolve_source(caller, body.source),
        model=body.model, priority=0, parameters=params, sla_class='interactive', idempotency_key=idempotency_key)
    return {'job_id': job['id'], 'job': job, 'reused': reused}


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
    result = job.get('result') if isinstance(job.get('result'), dict) else {}
    rt = job.get('runtime_state') if isinstance(job.get('runtime_state'), dict) else {}
    text = result.get('text') if isinstance(result.get('text'), str) and result.get('text') else (
        rt.get('text') if isinstance(rt.get('text'), str) else ''
    )
    thinking = result.get('thinking') if isinstance(result.get('thinking'), str) and result.get('thinking') else (
        rt.get('thinking') if isinstance(rt.get('thinking'), str) else ''
    )
    return text, thinking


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
            result = snap.get('result') if isinstance(snap.get('result'), dict) else {}
            prompt_tokens = int(result.get('prompt_tokens') or 0)
            completion_tokens = int(result.get('completion_tokens') or result.get('tokens_generated') or 0)
            usage = {
                'prompt_tokens': prompt_tokens,
                'completion_tokens': completion_tokens,
                'total_tokens': prompt_tokens + completion_tokens,
            }
            yield _chunk({}, finish_reason='stop', usage=usage)
            yield 'data: [DONE]\n\n'
            return
        if status in ('failed', 'cancelled', 'unknown'):
            err = {
                'error': {
                    'message': snap.get('error') or f'Job {status}',
                    'type': 'server_error',
                    'code': status,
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

        rt = snap.get('runtime_state') if isinstance(snap.get('runtime_state'), dict) else {}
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


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------


class ChatMessage(BaseModel):
    role: str = Field(min_length=1, max_length=32)
    content: str | list[Any] | None = ''
    images: list[str] | None = None


class OpenAIChatRequest(BaseModel):
    model: str = Field(default='auto', max_length=120)
    messages: list[ChatMessage] = Field(min_length=1, max_length=200)
    max_tokens: int = Field(default=512, ge=1, le=32768)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=0, le=500)
    min_p: float | None = Field(default=None, ge=0.0, le=1.0)
    repeat_penalty: float | None = Field(default=None, ge=0.5, le=2.5)
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    frequency_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    seed: int | None = Field(default=None, ge=0, le=2147483647)
    stop: str | list[str] | None = None
    stream: bool = False
    response_format: dict[str, Any] | None = None
    reasoning_effort: str | None = Field(default=None, max_length=32)
    think: bool | None = None
    num_ctx: int | None = Field(default=None, ge=256, le=262144)
    # Optional GCC extensions in body
    name: str | None = Field(default=None, max_length=120)
    source: str | None = Field(default=None, max_length=80)
    priority: int | None = Field(default=None, ge=0, le=10)
    sla_class: SlaClass | None = None
    deadline_seconds: int | None = Field(default=None, ge=5, le=86400)
    preferred_node_id: str | None = Field(default=None, max_length=100)
    fallback_models: list[str] | None = Field(default=None, max_length=5)
    allow_defer: bool | None = None
    session_id: str | None = Field(default=None, max_length=128)
    timeout_seconds: float | None = Field(default=None, ge=5.0, le=600.0)
    webhook_url: str | None = Field(default=None, max_length=1000)
    webhook_secret: str | None = Field(default=None, max_length=256)


class OpenAIImageRequest(BaseModel):
    prompt: str | None = Field(default=None, max_length=16000)
    model: str = Field(default='comfyui:auto', max_length=120)
    n: int = Field(default=1, ge=1, le=4)
    size: str = Field(default='1024x1024', max_length=32)
    response_format: Literal['b64_json', 'url'] = 'b64_json'
    # ComfyUI extensions
    negative_prompt: str | None = Field(default=None, max_length=16000)
    steps: int = Field(default=20, ge=1, le=100)
    cfg: float = Field(default=7.0, ge=1.0, le=20.0)
    seed: int | None = None
    sampler_name: str | None = Field(default=None, max_length=64)
    scheduler: str | None = Field(default=None, max_length=64)
    denoise: float | None = Field(default=None, ge=0.05, le=1.0)
    input_image: str | None = None
    lora_name: str | None = Field(default=None, max_length=200)
    lora_strength: float | None = Field(default=None, ge=-2.0, le=3.0)
    lora_strength_model: float | None = Field(default=None, ge=-2.0, le=3.0)
    lora_strength_clip: float | None = Field(default=None, ge=-2.0, le=3.0)
    gpu_index: int | None = Field(default=None, ge=0, le=32)
    workflow: dict[str, Any] | None = None
    overrides: dict[str, Any] | None = None
    input_images: dict[str, str] | None = None
    # GCC scheduling extensions
    name: str | None = Field(default=None, max_length=120)
    source: str | None = Field(default=None, max_length=80)
    priority: int | None = Field(default=None, ge=0, le=10)
    sla_class: SlaClass | None = None
    deadline_seconds: int | None = Field(default=None, ge=5, le=86400)
    preferred_node_id: str | None = Field(default=None, max_length=100)
    allow_defer: bool | None = None
    timeout_seconds: float | None = Field(default=None, ge=10.0, le=600.0)
    webhook_url: str | None = Field(default=None, max_length=1000)
    webhook_secret: str | None = Field(default=None, max_length=256)


class NativeTextGenerateRequest(BaseModel):
    prompt: str | None = Field(default=None, max_length=32000)
    system_prompt: str | None = Field(default=None, max_length=16000)
    messages: list[ChatMessage] | None = Field(default=None, max_length=200)
    model: str = Field(default='auto', max_length=120)
    max_tokens: int = Field(default=512, ge=1, le=32768)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=0, le=500)
    min_p: float | None = Field(default=None, ge=0.0, le=1.0)
    repeat_penalty: float | None = Field(default=None, ge=0.5, le=2.5)
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    frequency_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    seed: int | None = Field(default=None, ge=0, le=2147483647)
    stop: str | list[str] | None = None
    response_format: dict[str, Any] | None = None
    reasoning_effort: str | None = Field(default=None, max_length=32)
    think: bool | None = None
    num_ctx: int | None = Field(default=None, ge=256, le=262144)
    name: str | None = Field(default=None, max_length=120)
    source: str | None = Field(default=None, max_length=80)
    priority: int = Field(default=0, ge=0, le=10)
    sla_class: SlaClass | None = None
    deadline_seconds: int | None = Field(default=None, ge=5, le=86400)
    preferred_node_id: str | None = Field(default=None, max_length=100)
    fallback_models: list[str] | None = Field(default=None, max_length=5)
    allow_defer: bool | None = None
    session_id: str | None = Field(default=None, max_length=128)
    wait: bool = True
    timeout_seconds: float = Field(default=180.0, ge=5.0, le=600.0)
    webhook_url: str | None = Field(default=None, max_length=1000)
    webhook_secret: str | None = Field(default=None, max_length=256)


class NativeImageGenerateRequest(BaseModel):
    prompt: str | None = Field(default=None, max_length=16000)
    negative_prompt: str | None = Field(default=None, max_length=16000)
    model: str | None = Field(default=None, max_length=120)
    width: int = Field(default=1024, ge=256, le=2048)
    height: int = Field(default=1024, ge=256, le=2048)
    steps: int = Field(default=20, ge=1, le=100)
    cfg: float = Field(default=7.0, ge=1.0, le=20.0)
    seed: int | None = None
    sampler_name: str | None = Field(default=None, max_length=64)
    scheduler: str | None = Field(default=None, max_length=64)
    batch_size: int = Field(default=1, ge=1, le=4)
    input_image: str | None = None
    denoise: float | None = Field(default=None, ge=0.05, le=1.0)
    lora_name: str | None = Field(default=None, max_length=200)
    lora_strength: float | None = Field(default=None, ge=-2.0, le=3.0)
    lora_strength_model: float | None = Field(default=None, ge=-2.0, le=3.0)
    lora_strength_clip: float | None = Field(default=None, ge=-2.0, le=3.0)
    gpu_index: int | None = Field(default=None, ge=0, le=32)
    workflow: dict[str, Any] | None = None
    overrides: dict[str, Any] | None = None
    input_images: dict[str, str] | None = None
    include_b64: bool = False
    wait: bool = True
    timeout_seconds: float = Field(default=300.0, ge=10.0, le=600.0)
    name: str | None = Field(default=None, max_length=120)
    source: str | None = Field(default=None, max_length=80)
    priority: int = Field(default=0, ge=0, le=10)
    sla_class: SlaClass | None = None
    deadline_seconds: int | None = Field(default=None, ge=5, le=86400)
    preferred_node_id: str | None = Field(default=None, max_length=100)
    allow_defer: bool | None = None
    webhook_url: str | None = Field(default=None, max_length=1000)
    webhook_secret: str | None = Field(default=None, max_length=256)


class UnifiedJobSubmitRequest(BaseModel):
    task_type: Literal['text_generate', 'image_generate', 'comfy_workflow'] = 'text_generate'
    name: str | None = Field(default=None, max_length=120)
    source: str | None = Field(default=None, max_length=80)
    model: str | None = Field(default=None, max_length=120)
    priority: int = Field(default=0, ge=0, le=10)
    sla_class: SlaClass | None = None
    deadline_seconds: int | None = Field(default=None, ge=5, le=86400)
    preferred_node_id: str | None = Field(default=None, max_length=100)
    fallback_models: list[str] | None = Field(default=None, max_length=5)
    allow_defer: bool | None = None
    session_id: str | None = Field(default=None, max_length=128)
    timeout_seconds: float | None = Field(default=None, ge=5.0, le=600.0)
    webhook_url: str | None = Field(default=None, max_length=1000)
    webhook_secret: str | None = Field(default=None, max_length=256)
    # Text params
    prompt: str | None = Field(default=None, max_length=32000)
    system_prompt: str | None = Field(default=None, max_length=16000)
    messages: list[ChatMessage] | None = Field(default=None, max_length=200)
    max_tokens: int = Field(default=512, ge=1, le=32768)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=0, le=500)
    min_p: float | None = Field(default=None, ge=0.0, le=1.0)
    repeat_penalty: float | None = Field(default=None, ge=0.5, le=2.5)
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    frequency_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    stop: str | list[str] | None = None
    response_format: dict[str, Any] | None = None
    reasoning_effort: str | None = Field(default=None, max_length=32)
    think: bool | None = None
    num_ctx: int | None = Field(default=None, ge=256, le=262144)
    # Image / ComfyUI params
    negative_prompt: str | None = Field(default=None, max_length=16000)
    width: int = Field(default=1024, ge=256, le=2048)
    height: int = Field(default=1024, ge=256, le=2048)
    steps: int = Field(default=20, ge=1, le=100)
    cfg: float = Field(default=7.0, ge=1.0, le=20.0)
    seed: int | None = None
    sampler_name: str | None = Field(default=None, max_length=64)
    scheduler: str | None = Field(default=None, max_length=64)
    batch_size: int = Field(default=1, ge=1, le=4)
    input_image: str | None = None
    denoise: float | None = Field(default=None, ge=0.05, le=1.0)
    lora_name: str | None = Field(default=None, max_length=200)
    lora_strength: float | None = Field(default=None, ge=-2.0, le=3.0)
    lora_strength_model: float | None = Field(default=None, ge=-2.0, le=3.0)
    lora_strength_clip: float | None = Field(default=None, ge=-2.0, le=3.0)
    gpu_index: int | None = Field(default=None, ge=0, le=32)
    workflow: dict[str, Any] | None = None
    overrides: dict[str, Any] | None = None
    input_images: dict[str, str] | None = None


class ExternalModelAction(ModelAction):
    host_password: str | None = Field(default=None, max_length=128)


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


# ---------------------------------------------------------------------------
# A. OpenAI-Compatible Endpoints (/v1/*)
# ---------------------------------------------------------------------------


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
    resolved_model, candidate_models = _resolve_llm_candidates(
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
    raw_fallbacks = body.fallback_models if body.fallback_models is not None else _parse_csv_header(x_gcc_fallback_models)
    fallbacks = _normalize_fallback_models(raw_fallbacks, resolved_model)
    timeout_s = (
        body.timeout_seconds
        if body.timeout_seconds is not None
        else (_parse_optional_float_header(x_gcc_timeout_seconds, 'X-GCC-Timeout-Seconds', 5.0, 600.0) or 180.0)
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
    if body.reasoning_effort is not None:
        params['reasoning_effort'] = body.reasoning_effort
    if body.think is not None:
        params['think'] = body.think
    if body.num_ctx is not None:
        params['num_ctx'] = body.num_ctx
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

    job, _reused = _enqueue_external_job(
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

    result = final_job.get('result') if isinstance(final_job.get('result'), dict) else {}
    text, thinking = _extract_text_and_thinking(final_job)
    prompt_tokens = int(result.get('prompt_tokens') or 0)
    completion_tokens = int(result.get('completion_tokens') or result.get('tokens_generated') or 0)
    message_obj: dict[str, Any] = {'role': 'assistant', 'content': text}
    if thinking:
        message_obj['reasoning_content'] = thinking

    return {
        'id': f"chatcmpl-{final_job['id']}",
        'object': 'chat.completion',
        'created': int(time.time()),
        'model': final_job.get('model') or resolved_model,
        'choices': [
            {
                'index': 0,
                'message': message_obj,
                'finish_reason': 'stop',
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

    job, _reused = _enqueue_external_job(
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

    result = final_job.get('result') if isinstance(final_job.get('result'), dict) else {}
    raw_images = result.get('images') if isinstance(result.get('images'), list) else []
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


# ---------------------------------------------------------------------------
# B. Native External REST API v1 (/api/v1/*)
# ---------------------------------------------------------------------------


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
    runtime: Literal['ollama', 'lmstudio', 'comfyui', 'vllm', 'llamacpp', 'dkol', 'demo'] | None = None,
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
        body.prompt.strip()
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
    result = final_job.get('result') if isinstance(final_job.get('result'), dict) else {}
    raw_images = result.get('images') if isinstance(result.get('images'), list) else []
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
        prompt_preview = body.prompt.strip() if has_prompt else _extract_prompt_preview(messages_dicts or [])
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
    if mine_only and caller.source_tag:
        effective_source = caller.source_tag
    with database.Session() as db:
        stmt = select(Job)
        if status:
            stmt = stmt.where(Job.status == status)
        if effective_source:
            stmt = stmt.where(Job.source == effective_source)
        stmt = stmt.order_by(Job.created_at.desc()).limit(max(1, min(limit, 500)))
        return [public_job_dict(j) for j in db.scalars(stmt)]


@router.get('/api/v1/jobs/{job_id}', tags=['External API v1'])
def api_v1_get_job(
    job_id: str,
    _caller: ApiCaller = Depends(require_api_role('read')),
):
    with database.Session() as db:
        job = db.get(Job, job_id)
        if not job:
            raise HTTPException(404, 'Job not found')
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
    _caller: ApiCaller = Depends(require_api_role('read')),
):
    return job_service.explain_job(job_id)


@router.get('/api/v1/jobs/{job_id}/stream', tags=['External API v1'])
async def api_v1_stream_job(
    job_id: str,
    timeout_seconds: float = Query(default=300.0, ge=5.0, le=600.0),
    _caller: ApiCaller = Depends(require_api_role('read')),
):
    exists = await asyncio.to_thread(_read_job_snapshot, job_id)
    if exists is None:
        raise HTTPException(404, 'Job not found')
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
    _caller: ApiCaller = Depends(require_api_role('infer')),
):
    return job_service.cancel_job(job_id)


@router.post('/api/v1/jobs/{job_id}/retry', status_code=201, tags=['External API v1'])
def api_v1_retry_job(
    job_id: str,
    _caller: ApiCaller = Depends(require_api_role('infer')),
):
    return job_service.retry_job(job_id)


@router.get('/api/v1/artifacts/{artifact_id}', tags=['External API v1'])
def api_v1_get_artifact(
    artifact_id: str,
    _caller: ApiCaller = Depends(require_api_role('read')),
):
    return job_service.artifact_response(artifact_id)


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
