"""Header parsing and model/runtime resolution against the live cluster catalog."""
from __future__ import annotations

import re
from datetime import timedelta
from typing import Any, Literal

from fastapi import HTTPException
from sqlalchemy import select

from .. import cluster_service
from .. import db as database
from ..models import Node, now
from ..scheduler import equivalent_llm_candidates, model_family_key, normalize_model_key, pick_best_candidate_model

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

_CAPABILITY_ALIASES: dict[str, str] = {
    'auto:fast': 'fast',
    'fast': 'fast',
    'auto:coding': 'coding',
    'coding': 'coding',
    'code': 'coding',
    'auto:reasoning': 'reasoning',
    'reasoning': 'reasoning',
    'auto:vision': 'vision',
    'vision': 'vision',
}

_CAPABILITY_HINTS: dict[str, tuple[str, ...]] = {
    'coding': ('coder', 'codellama', 'starcoder', 'codestral', 'devstral', 'deepseek-coder', 'qwen2.5-coder', 'qwen3-coder'),
    'vision': ('-vl', '_vl', 'vl:', 'vision', 'llava', 'pixtral', 'minicpm-v', 'internvl', 'moondream', 'gemma3', 'qwen2.5vl', 'qwen3vl'),
    'reasoning': ('-r1', 'r1:', 'qwq', 'reason', 'think', 'gpt-oss', 'deepseek-r1'),
    'fast': ('mini', 'nano', 'flash', 'tiny', 'small', 'haiku'),
}
_FAST_SMALL_SIZE_RE = re.compile(r'(?:^|[^0-9])(?:[0-9]\.[0-9]|[1-9])b(?:[^0-9a-z]|$)')


def _matches_capability_alias(spec: dict[str, Any], capability: str) -> bool:
    haystack = ' '.join(
        str(spec.get(k) or '')
        for k in ('id', 'name', 'display_name', 'runtime_model', 'description')
    ).lower()
    if capability == 'fast' and _FAST_SMALL_SIZE_RE.search(haystack):
        return True
    hints = _CAPABILITY_HINTS.get(capability, ())
    return any(h in haystack for h in hints)


SlaClass = Literal['realtime', 'interactive', 'standard', 'batch', 'background']



def _as_dict(value: Any) -> dict[str, Any]:
    """`value` if it is a dict (e.g. a job's JSON `result`), else an empty dict."""
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    """`value` if it is a list, else an empty list."""
    return value if isinstance(value, list) else []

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
    session_id: str | None = None,
    sla_class: str | None = None,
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
    cap_alias = _CAPABILITY_ALIASES.get(req.lower())
    if not req or req.lower() == 'auto' or (cap_alias is not None and req not in {m['id'] for m in catalog}):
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
        if cap_alias is not None:
            specialized = [m for m in candidates if _matches_capability_alias(m, cap_alias)]
            if specialized:
                candidates = specialized
        candidates.sort(key=sort_key)
        candidate_ids = [m['id'] for m in candidates]
        with database.Session() as db:
            primary = pick_best_candidate_model(
                db,
                candidate_ids,
                source=source,
                preferred_node_id=preferred_node_id,
                session_id=session_id,
                sla_class=sla_class,
            )
        ordered = [primary] + [mid for mid in candidate_ids if mid != primary]
        return primary, ordered

    by_id = {m['id']: m for m in catalog}
    def _pick(candidate_ids: list[str]) -> tuple[str, list[str]]:
        with database.Session() as db:
            primary = pick_best_candidate_model(
                db,
                candidate_ids,
                source=source,
                preferred_node_id=preferred_node_id,
                session_id=session_id,
                sla_class=sla_class,
            )
        return primary, [primary] + [mid for mid in candidate_ids if mid != primary]

    if req in by_id:
        spec = by_id[req]
        if spec.get('model_type', 'llm') != 'llm':
            raise HTTPException(422, f"Model '{req}' does not support text generation")
        # The same model published under another name on another host (e.g. 'qwen/qwen3.8-27b') shares the load.
        candidate_ids = equivalent_llm_candidates(spec['id'], catalog)
        if len(candidate_ids) > 1:
            return _pick(candidate_ids)
        return spec['id'], [spec['id']]

    req_norm = normalize_model_key(req)
    req_family = model_family_key(req)
    llm_matches = [
        m for m in catalog
        if m.get('model_type', 'llm') == 'llm'
        and (
            req in {m.get('name'), m.get('display_name'), m.get('runtime_model')}
            or (req_norm and normalize_model_key(m.get('id')) == req_norm)
            or (req_family and model_family_key(m.get('id')) == req_family)
        )
    ]
    if llm_matches:
        llm_matches.sort(key=sort_key)
        candidate_ids = [m['id'] for m in llm_matches]
        if len(candidate_ids) > 1:
            return _pick(candidate_ids)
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


def _resolve_embedding_candidates(
    requested: str | None,
    *,
    source: str = 'api',
    preferred_node_id: str | None = None,
) -> tuple[str, list[str]]:
    """Resolve an embedding request into (primary_model_id, candidate_model_ids)."""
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
            and m.get('runtime') in TEXT_RUNTIMES
            and m.get('model_type') == 'embedding'
        ]
        if not candidates:
            raise HTTPException(503, 'No available embedding model on online hosts')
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
        if spec.get('runtime') not in TEXT_RUNTIMES or spec.get('model_type') not in ('embedding', 'llm'):
            raise HTTPException(422, f"Model '{req}' does not support embeddings")
        return spec['id'], [spec['id']]

    req_norm = normalize_model_key(req)
    embed_matches = [
        m for m in catalog
        if m.get('runtime') in TEXT_RUNTIMES
        and m.get('model_type') == 'embedding'
        and (
            req in {m.get('name'), m.get('display_name'), m.get('runtime_model')}
            or (req_norm and normalize_model_key(m.get('id')) == req_norm)
        )
    ]
    if embed_matches:
        embed_matches.sort(key=sort_key)
        candidate_ids = [m['id'] for m in embed_matches]
        if len(candidate_ids) > 1:
            with database.Session() as db:
                primary = pick_best_candidate_model(
                    db, candidate_ids, source=source, preferred_node_id=preferred_node_id
                )
            ordered = [primary] + [mid for mid in candidate_ids if mid != primary]
            return primary, ordered
        return candidate_ids[0], candidate_ids

    raise HTTPException(
        422,
        f"Unknown embedding model: '{req}'. Query GET /v1/models or GET /api/v1/models for available models.",
    )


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
