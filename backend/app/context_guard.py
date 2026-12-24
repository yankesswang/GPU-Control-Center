"""Defense-in-depth context window protection across admission, scheduling, and runtimes.

Prevents oversized prompts from:
  1. Wasting queue slots or cold-loading huge models only to crash with HTTP 400
  2. Starving sibling concurrent requests in unified KV pools
  3. Silently truncating system prompts on Ollama
  4. Tripping node/model circuit breakers on client input errors
  5. Returning HTTP 502 (causing SDK retry storms) instead of HTTP 400 context_length_exceeded
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import json
import os
import re
from datetime import timedelta
from typing import Any

from sqlalchemy import select

from .models import Node, now

_CONTEXT_OVERFLOW_PATTERNS = (
    'exceed_context_size_error',
    'exceeds the available context size',
    'context_length_exceeded',
    'maximum context length',
    'context length exceeded',
    'exceeds the context window',
    'exceeds context window',
    'prompt is too long',
    'input is too long',
    'too many tokens',
    'exceeds n_ctx',
    'n_ctx',
)

_CTX_BUCKETS = (2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144)

# Rough CJK Unicode blocks (Han, Hiragana, Katakana, Hangul, CJK symbols, full-width forms).
_CJK_RE = re.compile(r'[\u3000-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]')
_ASCII_DIGIT_RE = re.compile(r'[0-9]')
_ASCII_SPACE_RE = re.compile(r'[ \t\n\r\f\v]')
_ASCII_PUNCT_RE = re.compile(r'[!-/:-@\[-`{-~]')
_ASTRAL_RE = re.compile(r'[\U00010000-\U0010ffff]')


class ContextLengthExceededError(RuntimeError):
    """Raised when a prompt exceeds the active or maximum context window (client input error)."""

    def __init__(
        self,
        message: str,
        *,
        estimated_tokens: int | None = None,
        context_length: int | None = None,
    ) -> None:
        super().__init__(message)
        self.estimated_tokens = estimated_tokens
        self.context_length = context_length


def default_overflow_policy() -> str:
    raw = os.getenv('GCC_CONTEXT_OVERFLOW_POLICY', 'reject').strip().lower()
    return raw if raw in ('reject', 'truncate') else 'reject'


def resolve_overflow_policy(params: dict[str, Any] | None) -> str:
    if isinstance(params, dict):
        raw = params.get('context_overflow')
        if isinstance(raw, str) and raw.strip().lower() in ('reject', 'truncate'):
            return raw.strip().lower()
    return default_overflow_policy()


def is_context_overflow_error(text: str | None) -> bool:
    if not isinstance(text, str) or not text:
        return False
    low = text.lower()
    if any(pat in low for pat in _CONTEXT_OVERFLOW_PATTERNS):
        # Guard bare 'n_ctx' so unrelated log lines do not false-positive.
        if 'n_ctx' in low and not any(
            k in low for k in ('exceed', 'context', 'limit', 'too long', 'overflow', 'available', 'maximum')
        ):
            return False
        return True
    return False


def is_client_input_error_job(job: Any) -> bool:
    """Return True when a failed job represents a caller input error (must not trip circuit breakers)."""
    rt = getattr(job, 'runtime_state', None)
    if isinstance(rt, dict):
        if rt.get('client_error') is True:
            return True
        if rt.get('error_code') in ('context_length_exceeded', 'invalid_request', 'invalid_workflow'):
            return True
    err = getattr(job, 'error', None)
    if isinstance(err, str) and is_context_overflow_error(err):
        return True
    return False


def is_context_overflow_job_snapshot(job_dict: dict[str, Any] | None) -> bool:
    """Return True when a serialized job dict failed due to context-length overflow."""
    if not isinstance(job_dict, dict):
        return False
    rt = job_dict.get('runtime_state')
    if isinstance(rt, dict) and rt.get('error_code') == 'context_length_exceeded':
        return True
    err = job_dict.get('error')
    return isinstance(err, str) and (
        is_context_overflow_error(err) or '超過模型上下文上限' in err
    )


def estimate_text_tokens(text: str) -> tuple[int, int]:
    """Return (estimated_tokens, conservative_min_tokens) for a text string.

    Weights per character class, fitted against a BPE tokenizer (Qwen3.8) on 110 real prompts: ASCII letters
    ~0.14, digits ~1.15 (split one per token), ASCII punctuation ~0.85, whitespace ~0.5, other non-CJK Unicode
    (math symbols, Greek, zero-width spaces) ~2.2, astral (math alphanumerics) ~1.0. CJK stays at 1.05, above the
    measured ~0.71, so Chinese prompts keep their margin. A flat 3.8 chars/token for every non-CJK character
    underestimated math-heavy paper text up to 2.2x, so replicas got a per-slot context the request overflowed.
    `conservative_min_tokens` is intentionally lower so strict pre-flight rejection
    never falsely rejects a prompt that would actually fit the tokenizer.
    """
    if not text:
        return 0, 0
    cjk_count = len(_CJK_RE.findall(text))
    other_count = max(0, len(text) - cjk_count)
    non_ascii = len(text) - len(text.encode('ascii', 'ignore'))
    digits = len(_ASCII_DIGIT_RE.findall(text))
    spaces = len(_ASCII_SPACE_RE.findall(text))
    punct = len(_ASCII_PUNCT_RE.findall(text))
    astral = len(_ASTRAL_RE.findall(text)) if non_ascii else 0
    letters = max(0, len(text) - non_ascii - digits - spaces - punct)
    other_unicode = max(0, non_ascii - cjk_count - astral)
    est = int(round(cjk_count * 1.05 + letters * 0.14 + digits * 1.15 + punct * 0.85 + spaces * 0.5
                    + other_unicode * 2.2 + astral * 1.0))
    # Conservative lower bound: BPE can merge common CJK bigrams (~0.6 tok/char) and English words (~5.5 chars/tok).
    min_bound = int(cjk_count * 0.55 + other_count / 5.5)
    return max(1, est), max(1, min_bound) if len(text) >= 6 else 0


def _estimate_image_tokens(part: Any) -> tuple[int, int]:
    """Estimate vision tokens per image (higher for large base64 images)."""
    url = ''
    if isinstance(part, dict):
        img = part.get('image_url')
        if isinstance(img, dict) and isinstance(img.get('url'), str):
            url = img['url']
        elif isinstance(img, str):
            url = img
        elif isinstance(part.get('source'), dict) and isinstance(part['source'].get('data'), str):
            url = part['source']['data']
    elif isinstance(part, str):
        url = part
    # High-res screenshots / multi-tile images routinely expand to 1024-1536+ vision tokens.
    if len(url) > 400_000:
        return 1536, 256
    return 1024, 256


def _extract_content_tokens(content: Any) -> tuple[int, int]:
    if isinstance(content, str):
        return estimate_text_tokens(content)
    if isinstance(content, list):
        est_sum = 0
        min_sum = 0
        for part in content:
            if isinstance(part, str):
                e, m = estimate_text_tokens(part)
                est_sum += e
                min_sum += m
            elif isinstance(part, dict):
                ptype = part.get('type')
                if ptype == 'text' and isinstance(part.get('text'), str):
                    e, m = estimate_text_tokens(part['text'])
                    est_sum += e
                    min_sum += m
                elif ptype in ('image_url', 'image'):
                    ie, im = _estimate_image_tokens(part)
                    est_sum += ie
                    min_sum += im
        return est_sum, min_sum
    if content is None:
        return 0, 0
    return estimate_text_tokens(str(content))


def estimate_prompt_tokens(params: dict[str, Any] | None) -> tuple[int, int]:
    """Return (estimated_tokens, conservative_min_tokens) for an LLM job's parameters."""
    if not isinstance(params, dict):
        return 0, 0
    est_total = 0
    min_total = 0

    sys_prompt = params.get('system_prompt')
    raw_messages = params.get('messages')
    has_system_in_messages = False

    if isinstance(raw_messages, list) and raw_messages:
        for msg in raw_messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get('role') or 'user').lower()
            if role == 'system':
                has_system_in_messages = True
            e, m = _extract_content_tokens(msg.get('content'))
            est_total += e + 6
            min_total += m + 3
            if isinstance(msg.get('tool_calls'), list) and msg['tool_calls']:
                tc_raw = json.dumps(msg['tool_calls'], ensure_ascii=False)
                te, tm = estimate_text_tokens(tc_raw)
                est_total += te
                min_total += tm
            if isinstance(msg.get('images'), list) and msg['images']:
                for raw_img in msg['images']:
                    ie, im = _estimate_image_tokens(raw_img)
                    est_total += ie
                    min_total += im
        if isinstance(sys_prompt, str) and sys_prompt.strip() and not has_system_in_messages:
            se, sm = estimate_text_tokens(sys_prompt)
            est_total += se + 6
            min_total += sm + 3
    else:
        if isinstance(sys_prompt, str) and sys_prompt.strip():
            se, sm = estimate_text_tokens(sys_prompt)
            est_total += se + 6
            min_total += sm + 3
        prompt = params.get('prompt')
        if isinstance(prompt, str) and prompt:
            pe, pm = estimate_text_tokens(prompt)
            est_total += pe + 6
            min_total += pm + 3
        if isinstance(params.get('images'), list) and params['images']:
            for raw_img in params['images']:
                ie, im = _estimate_image_tokens(raw_img)
                est_total += ie
                min_total += im

    raw_tools = params.get('tools')
    if isinstance(raw_tools, list) and raw_tools:
        tools_raw = json.dumps(raw_tools, ensure_ascii=False)
        te, tm = estimate_text_tokens(tools_raw)
        est_total += te
        min_total += tm

    return est_total, min_total


def estimate_output_reserve_tokens(params: dict[str, Any] | None) -> int:
    """Estimate output token headroom, reserving extra chain-of-thought budget for thinking models."""
    p = params if isinstance(params, dict) else {}
    raw_max = p.get('max_tokens')
    max_tokens = int(raw_max) if isinstance(raw_max, int) and not isinstance(raw_max, bool) and raw_max > 0 else 256
    think = p.get('think')
    raw_effort = p.get('reasoning_effort')
    effort = raw_effort.strip().lower() if isinstance(raw_effort, str) else ''

    thinking_on = (think is True) or (think is not False and effort in ('on', 'low', 'medium', 'high'))
    if thinking_on:
        if effort == 'high':
            extra = 3072
        elif effort == 'low':
            extra = 1024
        else:
            extra = 2048
        # Ensure thinking budget respects explicit large max_tokens while capping runaway reserve.
        return min(max(max_tokens, extra), 6144)
    return min(max(64, max_tokens), 1024)


def estimate_needed_context_tokens(params: dict[str, Any] | None) -> tuple[int, int, int]:
    """Return (needed_ctx_tokens, estimated_prompt_tokens, conservative_min_prompt_tokens)."""
    est_prompt, min_prompt = estimate_prompt_tokens(params)
    reserve = estimate_output_reserve_tokens(params)
    needed = est_prompt + reserve + 64 if est_prompt > 0 else 0
    return needed, est_prompt, min_prompt


def estimate_full_output_context_tokens(params: dict[str, Any] | None) -> int:
    """Context needed for the prompt plus the caller's *whole* `max_tokens` budget.

    `estimate_needed_context_tokens` caps the output reserve (1k, or 6k when thinking) so routing stays
    cheap; long-form generation (e.g. a note over a 27k-token transcript asking for 16k output) then gets a
    context that only fits the prompt and the answer is cut off. Loaders try this first and fall back to
    the capped estimate when the hardware cannot hold it. Capped by GCC_MAX_OUTPUT_RESERVE (default 32768).
    """
    p = params if isinstance(params, dict) else {}
    raw_max = p.get('max_tokens')
    if not (isinstance(raw_max, int) and not isinstance(raw_max, bool) and raw_max > 0):
        return 0
    est_prompt, _ = estimate_prompt_tokens(p)
    if est_prompt <= 0:
        return 0
    try:
        cap = max(1024, int(os.getenv('GCC_MAX_OUTPUT_RESERVE', '32768')))
    except ValueError:
        cap = 32768
    return est_prompt + min(raw_max, cap) + 64


def pick_auto_context_size(
    estimated_prompt_tokens: int,
    max_tokens: int,
    *,
    default_ctx: int,
    max_auto_ctx: int,
) -> int:
    """Choose a safe context bucket that fits prompt + output without silent truncation."""
    needed = max(default_ctx, estimated_prompt_tokens + min(max(64, max_tokens), 2048) + 64)
    capped = min(needed, max(default_ctx, max_auto_ctx))
    for bucket in _CTX_BUCKETS:
        if bucket >= capped:
            return min(bucket, max(default_ctx, max_auto_ctx))
    return max(default_ctx, max_auto_ctx)


@dataclass(frozen=True)
class AdaptiveContextPlan:
    """Hardware-tuned runtime load plan chosen to satisfy an oversized context request safely."""
    context_length: int
    parallel_slots: int
    kv_cache_quantization: str | None
    flash_attention: bool
    offload_kv_cache_to_gpu: bool
    target_gpus: list[int] | None
    tier: str
    estimated_vram_mb: float
    reason: str
    tensor_split: list[float] | None = None
    gpu_offload_ratio: float = 1.0


def direct_llama_replica_context(params: dict, model_max_ctx: int | None) -> int | None:
    """Size a single-card replica for the request's full input and output budget."""
    needed = max(estimate_needed_context_tokens(params)[0], estimate_full_output_context_tokens(params))
    requested = params.get('num_ctx')
    limit = model_max_ctx or _CTX_BUCKETS[-1]
    if isinstance(requested, int) and not isinstance(requested, bool):
        return requested if max(256, needed) <= requested <= limit else None
    return _next_ctx_bucket(max(min(4096, limit), needed), limit)


def estimate_kv_vram_mb(model_size_mb: float, total_ctx_tokens: int, kv_quant: str | None = None) -> float:
    """Conservative KV-cache VRAM estimate (MiB) calibrated against 4B–35B GGUF models."""
    if total_ctx_tokens <= 0:
        return 0.0
    model_gb = max(1.0, model_size_mb / 1024.0)
    mb_per_1k_f16 = max(48.0, min(260.0, model_gb * 12.0))
    mult = 0.32 if kv_quant == 'q4_0' else (0.55 if kv_quant == 'q8_0' else 1.0)
    return round((total_ctx_tokens / 1000.0) * mb_per_1k_f16 * mult, 1)


def estimate_model_runtime_vram_mb(
    model_size_mb: float,
    ctx_per_slot: int,
    parallel_slots: int,
    *,
    kv_quant: str | None = None,
    offload_kv_to_gpu: bool = True,
    gpu_offload_ratio: float = 1.0,
    mmproj_size_mb: float = 0.0,
) -> float:
    ratio = max(0.0, min(1.0, float(gpu_offload_ratio)))
    weights_mb = max(256.0, model_size_mb * 1.06 * ratio) + (mmproj_size_mb * 1.05 if mmproj_size_mb > 0 and ratio > 0 else 0.0)
    compute_mb = max(450.0, min(1400.0, model_size_mb * 0.08 + 350.0)) if ratio > 0 else 0.0
    kv_mb = estimate_kv_vram_mb(model_size_mb, ctx_per_slot * max(1, parallel_slots), kv_quant) if (offload_kv_to_gpu and ratio > 0) else 0.0
    return round(weights_mb + compute_mb + kv_mb, 1)


def _gpu_is_unified(g: dict[str, Any]) -> bool:
    if g.get('unified_memory') is True:
        return True
    vendor = str(g.get('vendor') or '').strip().lower()
    return vendor == 'apple'


def _gpu_safety_margin_mb(g: dict[str, Any], total_mb: float) -> float:
    """Hardware-aware VRAM/memory reserve per GPU.

    - Unified memory (Apple Silicon / APU): reserve >= 25% (min 6 GiB) for OS & Metal wired limit.
    - Active desktop display GPU: reserve 2.5 GiB so UI / 4K monitor stays responsive.
    - Dedicated headless compute GPU: reserve 1.0 GiB.
    """
    if _gpu_is_unified(g):
        return max(6144.0, total_mb * 0.25)
    if g.get('display_active') is True:
        return 2560.0
    return 1024.0


def _per_gpu_usable_vram_mb(
    gpus: list[dict[str, Any]],
    selected_indices: list[int] | None,
    *,
    reclaim_from_indices: list[int] | None = None,
    reclaim_vram_mb: float = 0.0,
) -> dict[int, float]:
    by_idx = {
        int(g['index']): g
        for g in gpus
        if isinstance(g, dict) and isinstance(g.get('index'), int) and not isinstance(g.get('index'), bool)
    }
    if not by_idx:
        return {}
    targets = selected_indices if selected_indices else sorted(by_idx.keys())
    reclaim_set = set(reclaim_from_indices or [])
    result: dict[int, float] = {}
    for idx in targets:
        g = by_idx.get(idx)
        if not g:
            continue
        mt = g.get('memory_total_mb')
        mu = g.get('memory_used_mb')
        if not isinstance(mt, (int, float)) or mt <= 0:
            continue
        used = float(mu) if isinstance(mu, (int, float)) and mu >= 0 else 0.0
        free = max(0.0, float(mt) - used)
        if reclaim_vram_mb > 0 and (not reclaim_set or idx in reclaim_set):
            share = reclaim_vram_mb / max(1, len(reclaim_set) if reclaim_set else len(targets))
            free = min(float(mt), free + share)
        margin = _gpu_safety_margin_mb(g, float(mt))
        result[idx] = round(max(0.0, free - margin), 1)
    return result


def _gpu_usable_vram_mb(
    gpus: list[dict[str, Any]],
    selected_indices: list[int] | None,
    *,
    reclaim_from_indices: list[int] | None = None,
    reclaim_vram_mb: float = 0.0,
) -> float:
    return round(
        sum(
            _per_gpu_usable_vram_mb(
                gpus,
                selected_indices,
                reclaim_from_indices=reclaim_from_indices,
                reclaim_vram_mb=reclaim_vram_mb,
            ).values()
        ),
        1,
    )


def _compute_tensor_split(per_gpu_usable: dict[int, float], ordered_indices: list[int]) -> list[float] | None:
    """Compute proportional `--tensor-split` weights matching each GPU's usable free VRAM."""
    if len(ordered_indices) < 2:
        return None
    weights = [max(0.1, round(per_gpu_usable.get(idx, 0.0) / 1024.0, 2)) for idx in ordered_indices]
    # Emit explicit split whenever cards differ materially (> 12% spread) or heterogeneous sizes exist.
    lo, hi = min(weights), max(weights)
    if lo > 0 and (hi / lo) >= 1.12:
        return weights
    return None


def _healthy_gpu_indices(gpus: list[dict[str, Any]], current_indices: list[int] | None = None) -> list[int]:
    """Return healthy GPU indices ranked by: non-display, cooler (<78C), highest free VRAM, lowest temp."""
    keep = set(current_indices or [])
    candidates: list[tuple[int, int, float, float, int]] = []
    for g in gpus:
        if not isinstance(g, dict):
            continue
        idx = g.get('index')
        if not isinstance(idx, int) or isinstance(idx, bool):
            continue
        temp = g.get('temperature_c')
        temp_val = float(temp) if isinstance(temp, (int, float)) else 55.0
        if temp_val >= 84.0 and idx not in keep:
            continue
        mt = g.get('memory_total_mb')
        mu = g.get('memory_used_mb')
        free_mb = 0.0
        if isinstance(mt, (int, float)) and mt > 0:
            used = float(mu) if isinstance(mu, (int, float)) and mu >= 0 else 0.0
            free_mb = max(0.0, float(mt) - used)
            if idx not in keep and free_mb < 2048.0:
                continue
        disp_rank = 1 if g.get('display_active') is True else 0
        hot_rank = 1 if temp_val >= 78.0 else 0
        candidates.append((disp_rank, hot_rank, -free_mb, temp_val, idx))
    candidates.sort()
    return [c[4] for c in candidates]


def _next_ctx_bucket(needed_tokens: int, model_max_ctx: int) -> int | None:
    if needed_tokens > model_max_ctx:
        return None
    for bucket in _CTX_BUCKETS:
        if bucket >= needed_tokens and bucket <= model_max_ctx:
            return bucket
    return model_max_ctx


def plan_adaptive_context_candidates(
    *,
    needed_tokens: int,
    model_size_bytes: int | None,
    model_max_ctx: int | None,
    gpus: list[dict[str, Any]],
    ram_available_gb: float | None = None,
    current_target_gpus: list[int] | None = None,
    current_parallel_slots: int = 1,
    current_kv_quant: str | None = None,
    reclaim_vram_mb: float = 0.0,
    mmproj_size_bytes: int | None = None,
) -> list[AdaptiveContextPlan]:
    """Return an ordered list of hardware-safe load plans from least disruptive to maximum capacity.

    Supports heterogeneous multi-GPU `--tensor-split`, Apple Silicon / APU unified memory,
    desktop display GPU protection, thermal single-GPU migration, KV RAM offload, partial GPU
    layer offload for low-VRAM cards, and execution-time OOM auto-downgrade retries.
    """
    hard_model_max = model_max_ctx if isinstance(model_max_ctx, int) and model_max_ctx >= 256 else 131072
    target_ctx = _next_ctx_bucket(max(2048, needed_tokens), hard_model_max)
    if target_ctx is None:
        return []

    model_size_mb = (model_size_bytes / (1024.0 * 1024.0)) if (model_size_bytes and model_size_bytes > 0) else 4096.0
    mmproj_mb = (mmproj_size_bytes / (1024.0 * 1024.0)) if (mmproj_size_bytes and mmproj_size_bytes > 0) else 0.0
    plans: list[AdaptiveContextPlan] = []
    seen_keys: set[tuple[Any, ...]] = set()

    def _add(plan: AdaptiveContextPlan) -> None:
        key = (
            plan.context_length,
            plan.parallel_slots,
            plan.kv_cache_quantization,
            plan.offload_kv_cache_to_gpu,
            tuple(plan.target_gpus) if plan.target_gpus is not None else None,
            plan.gpu_offload_ratio,
        )
        if key not in seen_keys:
            seen_keys.add(key)
            plans.append(plan)

    if not gpus:
        if target_ctx <= 16384:
            _add(
                AdaptiveContextPlan(
                    context_length=target_ctx,
                    parallel_slots=1,
                    kv_cache_quantization=current_kv_quant or 'q8_0',
                    flash_attention=True,
                    offload_kv_cache_to_gpu=True,
                    target_gpus=current_target_gpus,
                    tier='keep_parallel',
                    estimated_vram_mb=0.0,
                    reason=f'自動擴展上下文至 {target_ctx:,} tokens',
                )
            )
        return plans

    any_unified = any(_gpu_is_unified(g) for g in gpus if isinstance(g, dict))
    ranked_healthy = _healthy_gpu_indices(gpus, current_target_gpus)
    if not ranked_healthy:
        return []

    # When cold loading (current_target_gpus is None), prefer the single best (non-display, coolest, freest) GPU first.
    if current_target_gpus:
        base_gpus = sorted(current_target_gpus)
        base_target_arg: list[int] | None = list(base_gpus)
    else:
        base_gpus = [ranked_healthy[0]]
        base_target_arg = [ranked_healthy[0]] if len(ranked_healthy) > 1 else None

    base_usable = _gpu_usable_vram_mb(
        gpus,
        base_gpus,
        reclaim_from_indices=current_target_gpus or base_gpus,
        reclaim_vram_mb=reclaim_vram_mb,
    )
    base_slots = max(1, min(16, current_parallel_slots))
    quant_order: list[str | None] = [current_kv_quant] if current_kv_quant in ('f16', 'q8_0', 'q4_0') else [None]
    for q in ('q8_0', 'q4_0'):
        if q not in quant_order:
            quant_order.append(q)

    # Check if current single GPU is hot (>=78C) or display-bound while a better single GPU exists.
    best_alt_single: int | None = None
    if len(base_gpus) == 1 and len(ranked_healthy) > 1:
        top_candidate = ranked_healthy[0]
        if top_candidate != base_gpus[0]:
            best_alt_single = top_candidate

    # Tier 1: Keep GPU(s), parallel slots, and current KV precision (or migrate to cooler/non-display single GPU if current is hot).
    est1 = estimate_model_runtime_vram_mb(model_size_mb, target_ctx, base_slots, kv_quant=quant_order[0], mmproj_size_mb=mmproj_mb)
    if best_alt_single is not None:
        alt_usable = _gpu_usable_vram_mb(gpus, [best_alt_single])
        cur_gpu_obj = next((g for g in gpus if isinstance(g, dict) and g.get('index') == base_gpus[0]), {})
        cur_hot_or_disp = (
            (isinstance(cur_gpu_obj.get('temperature_c'), (int, float)) and cur_gpu_obj['temperature_c'] >= 78.0)
            or cur_gpu_obj.get('display_active') is True
        )
        if cur_hot_or_disp and est1 <= alt_usable:
            _add(
                AdaptiveContextPlan(
                    context_length=target_ctx,
                    parallel_slots=base_slots,
                    kv_cache_quantization=quant_order[0],
                    flash_attention=True,
                    offload_kv_cache_to_gpu=True,
                    target_gpus=[best_alt_single],
                    tier='keep_parallel',
                    estimated_vram_mb=est1,
                    reason=f'避開高溫/顯示卡，自動遷至 GPU {best_alt_single} 並擴展至 ctx {target_ctx:,}（{base_slots} 槽 + FA）',
                )
            )

    if est1 <= base_usable:
        _add(
            AdaptiveContextPlan(
                context_length=target_ctx,
                parallel_slots=base_slots,
                kv_cache_quantization=quant_order[0],
                flash_attention=True,
                offload_kv_cache_to_gpu=True,
                target_gpus=base_target_arg,
                tier='keep_parallel',
                estimated_vram_mb=est1,
                reason=f'依顯存餘裕自動擴展至 ctx {target_ctx:,}（維持 {base_slots} 並發槽 + Flash Attention）',
            )
        )

    # Tier 2: Keep GPU(s) & parallel slots, enable KV quantization (q8_0 -> q4_0).
    for q in quant_order[1:]:
        est2 = estimate_model_runtime_vram_mb(model_size_mb, target_ctx, base_slots, kv_quant=q, mmproj_size_mb=mmproj_mb)
        if est2 <= base_usable:
            _add(
                AdaptiveContextPlan(
                    context_length=target_ctx,
                    parallel_slots=base_slots,
                    kv_cache_quantization=q,
                    flash_attention=True,
                    offload_kv_cache_to_gpu=True,
                    target_gpus=base_target_arg,
                    tier='kv_quant',
                    estimated_vram_mb=est2,
                    reason=f'自動啟用 KV {q} 量化並擴展至 ctx {target_ctx:,}（維持 {base_slots} 並發槽）',
                )
            )

    # Tier 3: Scale down parallel slots on current GPU(s) (e.g. 4 -> 2 -> 1) to free KV VRAM.
    slot_steps = [s for s in (base_slots // 2, 2, 1) if 1 <= s < base_slots]
    seen_slots: list[int] = []
    for s in slot_steps:
        if s not in seen_slots:
            seen_slots.append(s)
    for slots in seen_slots:
        for q in quant_order:
            est3 = estimate_model_runtime_vram_mb(model_size_mb, target_ctx, slots, kv_quant=q, mmproj_size_mb=mmproj_mb)
            if est3 <= base_usable:
                q_label = f' + KV {q}' if q else ''
                _add(
                    AdaptiveContextPlan(
                        context_length=target_ctx,
                        parallel_slots=slots,
                        kv_cache_quantization=q,
                        flash_attention=True,
                        offload_kv_cache_to_gpu=True,
                        target_gpus=base_target_arg,
                        tier='reduce_parallel',
                        estimated_vram_mb=est3,
                        reason=f'依單卡顯存動態調降並發槽 {base_slots}→{slots}{q_label}，擴展至 ctx {target_ctx:,}',
                    )
                )

    # Also check migrating to a freer single GPU (e.g. RTX 3060 12G -> RTX 4090 24G) before multi-GPU split!
    if best_alt_single is not None:
        alt_usable = _gpu_usable_vram_mb(gpus, [best_alt_single])
        if alt_usable > base_usable:
            for slots in [base_slots, *seen_slots]:
                for q in quant_order:
                    est_alt = estimate_model_runtime_vram_mb(model_size_mb, target_ctx, slots, kv_quant=q, mmproj_size_mb=mmproj_mb)
                    if est_alt <= alt_usable:
                        q_label = f' + KV {q}' if q else ''
                        _add(
                            AdaptiveContextPlan(
                                context_length=target_ctx,
                                parallel_slots=slots,
                                kv_cache_quantization=q,
                                flash_attention=True,
                                offload_kv_cache_to_gpu=True,
                                target_gpus=[best_alt_single],
                                tier='expand_gpus',
                                estimated_vram_mb=est_alt,
                                reason=f'自動遷至剩餘顯存較大的 GPU {best_alt_single}（{slots} 槽{q_label}），滿足 ctx {target_ctx:,}',
                            )
                        )
                        break

    # Tier 4: Expand across multiple healthy host GPUs with free-VRAM proportional `--tensor-split`.
    if len(ranked_healthy) > len(base_gpus):
        multi_indices = sorted(ranked_healthy)
        per_gpu_multi = _per_gpu_usable_vram_mb(
            gpus,
            multi_indices,
            reclaim_from_indices=current_target_gpus or base_gpus,
            reclaim_vram_mb=reclaim_vram_mb,
        )
        multi_usable = round(sum(per_gpu_multi.values()), 1)
        tsplit = _compute_tensor_split(per_gpu_multi, multi_indices)
        for slots in [base_slots, *seen_slots]:
            for q in ('q8_0', 'q4_0'):
                est4 = estimate_model_runtime_vram_mb(model_size_mb, target_ctx, slots, kv_quant=q, mmproj_size_mb=mmproj_mb)
                if est4 <= multi_usable:
                    gpu_list = '+'.join(f'GPU {i}' for i in multi_indices)
                    split_note = f'，顯存比例 {":".join(f"{w:.1f}" for w in tsplit)}' if tsplit else ''
                    _add(
                        AdaptiveContextPlan(
                            context_length=target_ctx,
                            parallel_slots=slots,
                            kv_cache_quantization=q,
                            flash_attention=True,
                            offload_kv_cache_to_gpu=True,
                            target_gpus=multi_indices,
                            tensor_split=tsplit,
                            tier='expand_gpus',
                            estimated_vram_mb=est4,
                            reason=f'自動跨卡擴展至 {gpu_list}（{slots} 槽 + KV {q}{split_note}），滿足 ctx {target_ctx:,}',
                        )
                    )

    # Tier 5: Keep weights on GPU, offload KV cache to host RAM (skip on unified memory where GPU == RAM!).
    best_gpus = sorted(ranked_healthy) if len(ranked_healthy) > len(base_gpus) else base_gpus
    per_gpu_best = _per_gpu_usable_vram_mb(
        gpus,
        best_gpus,
        reclaim_from_indices=current_target_gpus or base_gpus,
        reclaim_vram_mb=reclaim_vram_mb,
    )
    best_usable = round(sum(per_gpu_best.values()), 1)
    best_tsplit = _compute_tensor_split(per_gpu_best, best_gpus)
    kv_ram_mb = estimate_kv_vram_mb(model_size_mb, target_ctx, 'q8_0')
    weights_only_mb = estimate_model_runtime_vram_mb(
        model_size_mb, target_ctx, 1, kv_quant='q8_0', offload_kv_to_gpu=False, mmproj_size_mb=mmproj_mb,
    )
    if (
        not any_unified
        and weights_only_mb <= best_usable
        and ram_available_gb is not None
        and ram_available_gb >= (kv_ram_mb / 1024.0) + 6.0
    ):
        _add(
            AdaptiveContextPlan(
                context_length=target_ctx,
                parallel_slots=1,
                kv_cache_quantization='q8_0',
                flash_attention=True,
                offload_kv_cache_to_gpu=False,
                target_gpus=best_gpus if best_gpus != base_gpus else base_target_arg,
                tensor_split=best_tsplit,
                tier='kv_ram_offload',
                estimated_vram_mb=weights_only_mb,
                reason=f'顯存吃緊，自動將 KV Cache 轉放系統 RAM（1 槽 + KV q8_0）以完成 ctx {target_ctx:,}',
            )
        )

    # Tier 6: Partial GPU Layer Offload for low-VRAM / 8GB-12GB / laptop GPUs (skip on unified memory).
    compute_reserve = max(450.0, min(1200.0, model_size_mb * 0.08 + 350.0))
    if (
        not any_unified
        and best_usable > compute_reserve + 1024.0
        and weights_only_mb > best_usable
        and ram_available_gb is not None
    ):
        avail_for_weights = max(0.0, best_usable - compute_reserve - mmproj_mb * 1.05)
        feasible_ratio = round(max(0.25, min(0.85, avail_for_weights / max(1.0, model_size_mb * 1.06))), 2)
        spill_ram_gb = (model_size_mb * (1.0 - feasible_ratio) + kv_ram_mb) / 1024.0
        if ram_available_gb >= spill_ram_gb + 4.0:
            est6 = estimate_model_runtime_vram_mb(
                model_size_mb, target_ctx, 1, kv_quant='q8_0', offload_kv_to_gpu=False,
                gpu_offload_ratio=feasible_ratio, mmproj_size_mb=mmproj_mb,
            )
            _add(
                AdaptiveContextPlan(
                    context_length=target_ctx,
                    parallel_slots=1,
                    kv_cache_quantization='q8_0',
                    flash_attention=True,
                    offload_kv_cache_to_gpu=False,
                    target_gpus=best_gpus if best_gpus != base_gpus else base_target_arg,
                    tensor_split=best_tsplit,
                    gpu_offload_ratio=feasible_ratio,
                    tier='partial_offload',
                    estimated_vram_mb=est6,
                    reason=f'低顯存自動啟用混合卸載（GPU {int(feasible_ratio * 100)}% 層 + KV 放 RAM）以完成 ctx {target_ctx:,}',
                )
            )

    return plans


def plan_adaptive_context_load(
    *,
    needed_tokens: int,
    model_size_bytes: int | None,
    model_max_ctx: int | None,
    gpus: list[dict[str, Any]],
    ram_available_gb: float | None = None,
    current_target_gpus: list[int] | None = None,
    current_parallel_slots: int = 1,
    current_kv_quant: str | None = None,
    reclaim_vram_mb: float = 0.0,
    mmproj_size_bytes: int | None = None,
) -> AdaptiveContextPlan | None:
    """Return the single least-disruptive hardware-safe load plan, or None if impossible."""
    candidates = plan_adaptive_context_candidates(
        needed_tokens=needed_tokens,
        model_size_bytes=model_size_bytes,
        model_max_ctx=model_max_ctx,
        gpus=gpus,
        ram_available_gb=ram_available_gb,
        current_target_gpus=current_target_gpus,
        current_parallel_slots=current_parallel_slots,
        current_kv_quant=current_kv_quant,
        reclaim_vram_mb=reclaim_vram_mb,
        mmproj_size_bytes=mmproj_size_bytes,
    )
    return candidates[0] if candidates else None


def estimate_hardware_max_context(
    metrics: dict[str, Any] | None,
    *,
    model_size_bytes: int | None,
    model_max_ctx: int | None,
    reclaim_vram_mb: float = 0.0,
) -> int:
    """Return the largest context bucket achievable on this node's live GPU + RAM hardware."""
    gpus = (metrics or {}).get('gpus') if isinstance((metrics or {}).get('gpus'), list) else []
    ram_avail = (metrics or {}).get('ram_available_gb')
    ram_gb = float(ram_avail) if isinstance(ram_avail, (int, float)) else None
    hard_max = model_max_ctx if isinstance(model_max_ctx, int) and model_max_ctx >= 256 else 131072
    best = 4096
    for bucket in _CTX_BUCKETS:
        if bucket > hard_max:
            break
        plan = plan_adaptive_context_load(
            needed_tokens=bucket,
            model_size_bytes=model_size_bytes,
            model_max_ctx=hard_max,
            gpus=gpus,
            ram_available_gb=ram_gb,
            current_parallel_slots=1,
            reclaim_vram_mb=reclaim_vram_mb,
        )
        if plan is not None:
            best = plan.context_length
        else:
            break
    return min(best, hard_max)


def is_adaptive_context_node_model(node: Node, model_id: str) -> bool:
    """Return True when GCC can dynamically resize/reload `model_id`'s context on `node`."""
    if not model_id or ':' not in model_id:
        return False
    rt = model_id.split(':', 1)[0]
    metrics = node.metrics if isinstance(node.metrics, dict) else {}
    if rt == 'ollama':
        return True
    if rt == 'lmstudio':
        lms = metrics.get('lmstudio') if isinstance(metrics.get('lmstudio'), dict) else {}
        if node.connection_host or metrics.get('remote'):
            # Remote direct_llama hosts with CUDA replicas dynamically size/reload instances via the scheduler.
            return lms.get('backend') == 'direct_llama' and lms.get('cuda_replicas') is True
        # Direct local llama-server is fully controlled by the host agent and can adaptively reload.
        if lms.get('backend') == 'direct_llama':
            return True
        name = model_id.split(':', 1)[1]
        for m in lms.get('loaded_models') or []:
            if isinstance(m, dict) and m.get('name') == name and str(m.get('instance_id') or '').startswith('direct:'):
                return True
    return False


def clamp_max_tokens(
    requested_max_tokens: int,
    estimated_prompt_tokens: int,
    context_length: int | None,
    *,
    safety_margin: int = 32,
    min_output_tokens: int = 16,
) -> tuple[int, int | None]:
    """Clamp `max_tokens` when prompt fits `context_length` but `prompt + max_tokens` exceeds it.

    Returns (effective_max_tokens, original_if_clamped_else_None).
    """
    if not isinstance(context_length, int) or context_length <= 0:
        return requested_max_tokens, None
    if requested_max_tokens <= 0:
        return requested_max_tokens, None
    available = context_length - estimated_prompt_tokens - safety_margin
    if available < min_output_tokens:
        # Prompt itself is at/over the limit; let overflow handling decide instead of shrinking below minimum.
        return requested_max_tokens, None
    if requested_max_tokens > available:
        return available, requested_max_tokens
    return requested_max_tokens, None


def _truncate_text_middle(text: str, target_tokens: int) -> str:
    if target_tokens <= 16 or not text:
        return text[:64]
    est, _ = estimate_text_tokens(text)
    if est <= target_tokens:
        return text
    ratio = max(0.05, min(0.95, (target_tokens - 12) / max(1, est)))
    keep_chars = max(48, int(len(text) * ratio))
    head = int(keep_chars * 0.65)
    tail = max(16, keep_chars - head)
    return text[:head].rstrip() + '\n\n[... 中段內容超出上下文上限，已自動截斷 ...]\n\n' + text[-tail:].lstrip()


def truncate_params_to_context(
    params: dict[str, Any],
    context_length: int,
    *,
    reserve_output_tokens: int = 128,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Trim oldest non-system turns (or prompt middle) so estimated prompt fits within `context_length`.

    Always preserves system messages and the latest user turn.
    """
    est, _ = estimate_prompt_tokens(params)
    budget = max(128, context_length - max(32, min(reserve_output_tokens, context_length // 4)))
    if est <= budget:
        return params, {'truncated': False, 'dropped_messages': 0}

    updated = copy.deepcopy(params)
    dropped = 0
    raw_messages = updated.get('messages')

    if isinstance(raw_messages, list) and len(raw_messages) > 1:
        # Preserve leading system messages and the final message; drop oldest middle turns first.
        system_prefix: list[dict[str, Any]] = []
        rest: list[dict[str, Any]] = []
        for msg in raw_messages:
            if isinstance(msg, dict) and str(msg.get('role') or '').lower() == 'system' and not rest:
                system_prefix.append(msg)
            elif isinstance(msg, dict):
                rest.append(msg)

        while len(rest) > 1:
            updated['messages'] = system_prefix + rest
            cur_est, _ = estimate_prompt_tokens(updated)
            if cur_est <= budget:
                break
            rest.pop(0)
            dropped += 1
        updated['messages'] = system_prefix + rest

        # If still over budget with only system + last turn, trim the last turn's text middle.
        cur_est, _ = estimate_prompt_tokens(updated)
        if cur_est > budget and rest:
            last_msg = rest[-1]
            if isinstance(last_msg.get('content'), str):
                sys_est = sum(_extract_content_tokens(m.get('content'))[0] + 6 for m in system_prefix)
                avail = max(64, budget - sys_est - 16)
                last_msg['content'] = _truncate_text_middle(last_msg['content'], avail)
                updated['messages'] = system_prefix + rest
    else:
        raw_prompt = updated.get('prompt')
        if isinstance(raw_prompt, str) and raw_prompt:
            sys_str = updated.get('system_prompt') if isinstance(updated.get('system_prompt'), str) else ''
            sys_est = estimate_text_tokens(sys_str)[0] + 6 if sys_str else 0
            avail = max(64, budget - sys_est - 16)
            updated['prompt'] = _truncate_text_middle(raw_prompt, avail)

    new_est, _ = estimate_prompt_tokens(updated)
    return updated, {
        'truncated': True,
        'dropped_messages': dropped,
        'original_estimated_tokens': est,
        'truncated_estimated_tokens': new_est,
    }


def extract_node_model_context_limits(metrics: dict[str, Any] | None, catalog: list[dict[str, Any]] | None) -> tuple[dict[str, int], dict[str, int]]:
    """Return (warm_fixed_ctx, catalog_max_ctx) maps keyed by full model_id (e.g. 'lmstudio:qwen3.8-27b').

    `warm_fixed_ctx` holds the active context window of already-loaded fixed-context models
    (lmstudio / direct_llama / vllm / llamacpp).
    `catalog_max_ctx` holds the hardware/model maximum context reported in the catalog.
    """
    warm_fixed: dict[str, int] = {}
    catalog_max: dict[str, int] = {}
    if isinstance(catalog, list):
        for spec in catalog:
            if not isinstance(spec, dict):
                continue
            mid = spec.get('id')
            mctx = spec.get('max_context_length')
            if isinstance(mid, str) and isinstance(mctx, int) and not isinstance(mctx, bool) and mctx > 0:
                catalog_max[mid] = mctx

    if not isinstance(metrics, dict):
        return warm_fixed, catalog_max

    for rt in ('lmstudio', 'vllm', 'llamacpp'):
        info = metrics.get(rt)
        if not isinstance(info, dict) or info.get('status') != 'online':
            continue
        for item in info.get('loaded_models') or []:
            if not isinstance(item, dict):
                continue
            name = item.get('name')
            if not isinstance(name, str) or not name.strip():
                continue
            mid = f'{rt}:{name.strip()}'
            load_cfg = item.get('load_config') if isinstance(item.get('load_config'), dict) else {}
            ctx = load_cfg.get('context_length')
            if isinstance(ctx, int) and not isinstance(ctx, bool) and ctx > 0:
                warm_fixed[mid] = max(warm_fixed.get(mid, 0), ctx)
            elif rt in ('vllm', 'llamacpp') and mid in catalog_max:
                warm_fixed[mid] = max(warm_fixed.get(mid, 0), catalog_max[mid])

    return warm_fixed, catalog_max


def preflight_validate_context(
    db,
    candidate_models: list[str],
    params: dict[str, Any],
    *,
    target_node_id: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Pre-flight context window validation before enqueueing a job.

    - Checks all eligible online nodes for the candidate model(s).
    - If EVERY eligible node has a known context ceiling and the prompt's conservative
      lower-bound token count still exceeds the highest ceiling:
        - `context_overflow == 'truncate'`: trims params to fit the highest available ceiling.
        - `context_overflow == 'reject'` (default): raises `ContextLengthExceededError` (HTTP 400).
    - Never rejects when at least one eligible node has an unknown/dynamic ceiling.
    """
    if not candidate_models or params.get('model_action') or params.get('storage_delete'):
        return params, {}
    if any(m == 'demo.progress' or m.startswith(('comfyui:', 'dkol:', 'dkol.asr:')) for m in candidate_models):
        return params, {}

    est_tokens, min_tokens = estimate_prompt_tokens(params)
    if est_tokens <= 0:
        return params, {}

    cutoff = now() - timedelta(seconds=20)
    nodes = db.scalars(select(Node).where(Node.last_seen >= cutoff, Node.maintenance.is_(False))).all()
    if target_node_id:
        nodes = [n for n in nodes if n.id == target_node_id]

    known_ceilings: list[int] = []
    has_unbounded_option = False

    for node in nodes:
        caps = set(node.capabilities or [])
        warm_fixed, cat_max = extract_node_model_context_limits(node.metrics, node.model_catalog)
        cat_sizes = {
            spec['id']: spec.get('size_bytes')
            for spec in (node.model_catalog or [])
            if isinstance(spec, dict) and isinstance(spec.get('id'), str)
        }
        for mid in candidate_models:
            if mid not in caps:
                continue
            rt = mid.split(':', 1)[0] if ':' in mid else ''
            if is_adaptive_context_node_model(node, mid):
                raw_num_ctx = params.get('num_ctx')
                if rt == 'ollama' and isinstance(raw_num_ctx, int) and not isinstance(raw_num_ctx, bool) and raw_num_ctx > 0:
                    known_ceilings.append(raw_num_ctx)
                else:
                    reclaim_mb = 0.0
                    if mid in warm_fixed:
                        sz = cat_sizes.get(mid)
                        reclaim_mb = (sz / (1024.0 * 1024.0) * 1.15) if isinstance(sz, (int, float)) and sz > 0 else 4096.0
                    hw_cap = estimate_hardware_max_context(
                        node.metrics,
                        model_size_bytes=cat_sizes.get(mid) if isinstance(cat_sizes.get(mid), int) else None,
                        model_max_ctx=cat_max.get(mid),
                        reclaim_vram_mb=reclaim_mb,
                    )
                    known_ceilings.append(max(hw_cap, warm_fixed.get(mid, 0)))
            elif mid in warm_fixed:
                known_ceilings.append(warm_fixed[mid])
            elif mid in cat_max:
                known_ceilings.append(cat_max[mid])
            else:
                has_unbounded_option = True

    if not known_ceilings or has_unbounded_option:
        return params, {'estimated_prompt_tokens': est_tokens}

    max_available_ctx = max(known_ceilings)
    policy = resolve_overflow_policy(params)

    # For truncate mode, use the realistic estimate so the prompt comfortably fits.
    if policy == 'truncate' and est_tokens > max_available_ctx - 32:
        max_out = int(params.get('max_tokens') or 256)
        trimmed, meta = truncate_params_to_context(
            params,
            max_available_ctx,
            reserve_output_tokens=min(max_out, max(64, max_available_ctx // 4)),
        )
        return trimmed, meta

    # For strict reject mode, only reject at admission when the CONSERVATIVE lower bound exceeds max_available_ctx.
    if min_tokens > max_available_ctx:
        raise ContextLengthExceededError(
            f'請求提示詞預估約 {est_tokens:,} tokens（保守下限 {min_tokens:,} tokens），'
            f'超過目前可用模型的最大上下文上限（{max_available_ctx:,} tokens）。'
            f'請縮短提示詞、減少對話歷史、在模型載入設定調高 Context Length，或設定 context_overflow="truncate"。',
            estimated_tokens=est_tokens,
            context_length=max_available_ctx,
        )

    return params, {'estimated_prompt_tokens': est_tokens, 'max_available_ctx': max_available_ctx}
