"""Peak-EWMA throughput, TTFT, circuit breakers and hardware compute ratings."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import desc, func, select

from ..context_guard import is_client_input_error_job
from ..models import Job, SchedulerPolicy
from .cache import PREFIX_CACHE_TTL_S, compute_cache_routing_keys
from .policy import _ensure_utc, _finite


@dataclass
class ThroughputStats:
    """Empirical throughput, Peak-EWMA TTFT, circuit-breaker streaks, and KV-cache locality."""
    node_tps: dict[str, tuple[float, int]] = field(default_factory=dict)  # node_id -> (avg_tps, count)
    node_model_tps: dict[tuple[str, str], tuple[float, int]] = field(default_factory=dict)
    node_base_tps: dict[tuple[str, str], tuple[float, int]] = field(default_factory=dict)
    node_ttft_ms: dict[str, tuple[float, int]] = field(default_factory=dict)  # node_id -> (ewma_ttft_ms, count)
    node_model_ttft_ms: dict[tuple[str, str], tuple[float, int]] = field(default_factory=dict)
    node_base_ttft_ms: dict[tuple[str, str], tuple[float, int]] = field(default_factory=dict)
    last_finished_at: dict[str, datetime] = field(default_factory=dict)
    # Circuit breaker failure streaks: (consecutive_failures, most_recent_failure_ts)
    node_failures: dict[str, tuple[int, datetime | None]] = field(default_factory=dict)
    node_model_failures: dict[tuple[str, str], tuple[int, datetime | None]] = field(default_factory=dict)
    # KV-cache locality: (hash_key, base_model) -> node_id -> min_age_seconds
    session_hits: dict[tuple[str, str], dict[str, float]] = field(default_factory=dict)
    prefix_hits: dict[tuple[str, str], dict[str, float]] = field(default_factory=dict)


# Ordered from most specific to least specific so substring matching is deterministic.
_GPU_TIER_PATTERNS: tuple[tuple[str, float], ...] = (
    ('b200', 4.6),
    ('b100', 4.2),
    ('gb200', 4.8),
    ('h200', 4.0),
    ('h100', 3.7),
    ('rtx pro 6000', 3.4),
    ('rtx 6000 ada', 2.9),
    ('rtx 5090', 3.3),
    ('rtx 5080', 2.35),
    ('rtx 5070 ti', 1.95),
    ('rtx 5070', 1.65),
    ('rtx 5060 ti', 1.25),
    ('rtx 5060', 1.05),
    ('a100', 2.8),
    ('l40s', 2.55),
    ('l40', 2.3),
    ('rtx 4090', 2.55),
    ('rtx 4080 super', 2.0),
    ('rtx 4080', 1.9),
    ('rtx 4070 ti super', 1.75),
    ('rtx 4070 ti', 1.6),
    ('rtx 4070 super', 1.5),
    ('rtx 4070', 1.35),
    ('rtx 4060 ti', 1.1),
    ('rtx 4060', 0.95),
    ('rtx 5000 ada', 2.2),
    ('rtx 4500 ada', 1.8),
    ('rtx 4000 ada', 1.5),
    ('rtx a6000', 2.15),
    ('a6000', 2.15),
    ('rtx a5000', 1.6),
    ('a5000', 1.6),
    ('rtx a4500', 1.4),
    ('rtx a4000', 1.2),
    ('a40', 1.85),
    ('a30', 1.6),
    ('a10g', 1.3),
    ('a10', 1.25),
    ('l4', 1.2),
    ('rtx 3090 ti', 1.9),
    ('rtx 3090', 1.75),
    ('rtx 3080 ti', 1.5),
    ('rtx 3080', 1.4),
    ('rtx 3070 ti', 1.2),
    ('rtx 3070', 1.1),
    ('rtx 3060 ti', 1.0),
    ('rtx 3060', 0.82),
    ('rtx 3050', 0.62),
    ('rtx 2080 ti', 1.1),
    ('rtx 2080', 0.95),
    ('rtx 2070', 0.8),
    ('rtx 2060', 0.72),
    ('tesla v100', 1.45),
    ('v100', 1.45),
    ('tesla t4', 0.7),
    ('t4', 0.7),
    ('gtx 1660', 0.55),
    ('gtx 1080', 0.65),
    ('gtx 1070', 0.55),
    ('gtx 1060', 0.45),
    ('mi300', 3.6),
    ('mi250', 2.7),
    ('rx 7900 xtx', 1.85),
    ('rx 7900 xt', 1.6),
    ('rx 7800 xt', 1.25),
    ('m4 ultra', 2.3),
    ('m4 max', 1.75),
    ('m4 pro', 1.15),
    ('m4', 0.8),
    ('m3 ultra', 2.1),
    ('m3 max', 1.6),
    ('m3 pro', 1.05),
    ('m3', 0.72),
    ('m2 ultra', 1.85),
    ('m2 max', 1.4),
    ('m2 pro', 0.95),
    ('m2', 0.65),
    ('m1 ultra', 1.6),
    ('m1 max', 1.2),
    ('m1 pro', 0.85),
    ('m1', 0.58),
)


def normalize_model_key(model_id: str | None) -> str:
    """Strip runtime prefix and normalize case/whitespace for cross-runtime matching."""
    if not isinstance(model_id, str):
        return ''
    text = model_id.strip()
    for prefix in ('ollama:', 'lmstudio:', 'vllm:', 'llamacpp:', 'comfyui:'):
        if text.startswith(prefix):
            text = text[len(prefix):]
            break
    return text.strip().lower()


def model_family_key(model_id: str | None) -> str:
    """Runtime- and publisher-agnostic key: 'lmstudio:qwen/qwen3.8-27b' and 'lmstudio:qwen3.8-27b' match."""
    return normalize_model_key(model_id).rsplit('/', 1)[-1]


LLM_RUNTIMES = ('ollama', 'lmstudio', 'vllm', 'llamacpp')
_PINNED_PREFIXES = (*LLM_RUNTIMES, 'comfyui', 'dkol', 'dkol.asr')


def is_runtime_pinned(model_id: str | None) -> bool:
    """True when a request names its runtime ('lmstudio:x'). Ollama tags such as 'qwen3:8b' are not prefixes."""
    return isinstance(model_id, str) and ':' in model_id and model_id.split(':', 1)[0].strip().lower() in _PINNED_PREFIXES


def bare_request_matches(requested: str, spec: dict[str, Any]) -> bool:
    """Whether a catalog entry serves an unprefixed model request (same rules at submission and at dispatch)."""
    req = (requested or '').strip()
    mid = spec.get('id')
    if not req or not isinstance(mid, str):
        return False
    if req in {spec.get('name'), spec.get('display_name'), spec.get('runtime_model')}:
        return True
    req_norm = normalize_model_key(req)
    return bool(req_norm) and (normalize_model_key(mid) == req_norm or model_family_key(mid) == model_family_key(req))


def model_equivalence_enabled() -> bool:
    import os

    return os.getenv('GCC_MODEL_EQUIVALENCE', 'true').strip().lower() not in ('0', 'false', 'off', 'no')


def equivalent_llm_candidates(model_id: str, catalog: Any) -> list[str]:
    """[model_id] plus the same model published under another name on the same runtime (e.g. 'lmstudio:qwen3.8-27b'
    and 'lmstudio:qwen/qwen3.8-27b' on another host), so equivalent copies share the load.

    An explicit runtime prefix is honoured: cross-runtime matching stays limited to unprefixed requests.
    """
    if not model_equivalence_enabled() or ':' not in model_id:
        return [model_id]
    runtime = model_id.split(':', 1)[0]
    family = model_family_key(model_id)
    specs = catalog.values() if isinstance(catalog, dict) else catalog
    out = [model_id]
    for spec in specs or []:
        if not isinstance(spec, dict):
            continue
        mid = spec.get('id')
        if (
            isinstance(mid, str) and mid not in out
            and spec.get('available') and not spec.get('hidden')
            and spec.get('model_type', 'llm') == 'llm'
            and spec.get('runtime') == runtime
            and mid.startswith(f'{runtime}:')
            and family and model_family_key(mid) == family
        ):
            out.append(mid)
    return out


def estimate_hardware_compute_rating(gpus: list[dict[str, Any]]) -> tuple[float | None, str | None, bool]:
    """Estimate relative compute rating from live GPU telemetry.

    Returns (rating, primary_gpu_name, has_unified_memory).
    """
    if not gpus:
        return None, None, False

    ratings: list[float] = []
    primary_name: str | None = None
    best_single = -1.0
    any_unified = False

    for g in gpus:
        if not isinstance(g, dict):
            continue
        name = str(g.get('name') or '').strip()
        low = name.lower()
        vendor = str(g.get('vendor') or '').strip().lower()
        unified = bool(g.get('unified_memory')) or vendor == 'apple'
        if unified:
            any_unified = True

        if 'demo' in low or 'simulated' in low:
            rating = 0.5
        else:
            base_tier: float | None = None
            for pattern, tier_val in _GPU_TIER_PATTERNS:
                if pattern in low:
                    base_tier = tier_val
                    break

            vram_mb = _finite(g.get('memory_total_mb'))
            vram_gb = (vram_mb / 1024.0) if (vram_mb is not None and vram_mb > 0) else None
            power_limit = _finite(g.get('power_limit_w'))
            cores = _finite(g.get('cores'))

            if base_tier is not None:
                if any(tok in low for tok in ('laptop', 'mobile', 'max-q')):
                    base_tier *= 0.72
                if unified:
                    v_gb = vram_gb if vram_gb is not None else 32.0
                    vram_factor = 0.75 + 0.25 * min(2.0, (v_gb / 32.0) ** 0.4)
                    if cores is not None and cores > 0:
                        core_factor = max(0.8, min(1.35, (cores / 32.0) ** 0.35))
                        rating = base_tier * vram_factor * core_factor
                    else:
                        rating = base_tier * vram_factor
                else:
                    v_gb = vram_gb if vram_gb is not None else 16.0
                    vram_factor = 0.65 + 0.35 * min(3.0, (v_gb / 24.0) ** 0.55)
                    rating = base_tier * vram_factor
            else:
                # Unknown GPU name: estimate smoothly from VRAM capacity and TDP/power limit.
                v_gb = vram_gb if vram_gb is not None else 12.0
                est = max(0.35, min(3.2, 0.75 * ((v_gb / 12.0) ** 0.65)))
                if unified:
                    est *= 0.75
                elif power_limit is not None and power_limit > 0:
                    est *= max(0.7, min(1.45, (power_limit / 220.0) ** 0.35))
                rating = est

        ratings.append(max(0.2, rating))
        if rating > best_single:
            best_single = rating
            primary_name = name or primary_name

    if not ratings:
        return None, None, any_unified

    ratings.sort(reverse=True)
    # Multi-GPU hosts gain substantial capacity & throughput with gentle diminishing returns per extra card.
    combined = 0.0
    for idx, val in enumerate(ratings):
        scale = 1.0 if idx == 0 else (0.75 if idx == 1 else 0.60)
        combined += val * scale
    return round(combined, 4), primary_name, any_unified


def _ttft_latency_score(ttft_ms: float) -> float:
    """Map observed Time-To-First-Token (ms) into [0.05, 1.0]; lower TTFT scores higher."""
    if ttft_ms <= 150.0:
        return 1.0
    return max(0.05, 1.0 / (1.0 + ((ttft_ms - 150.0) / 1500.0) ** 0.85))


def _evaluate_circuit_state(
    consecutive_failures: int,
    last_failure_ts: datetime | None,
    policy: SchedulerPolicy,
    now_ts: datetime,
) -> tuple[str, float]:
    """Return (circuit_state: 'closed' | 'half_open' | 'open', cooldown_remaining_s)."""
    threshold = int(getattr(policy, 'circuit_breaker_threshold', 3) or 0)
    cooldown_s = max(5, int(getattr(policy, 'circuit_breaker_cooldown_s', 60) or 60))
    if threshold <= 0 or consecutive_failures < threshold or last_failure_ts is None:
        return 'closed', 0.0
    elapsed = max(0.0, (now_ts - last_failure_ts).total_seconds())
    if elapsed < cooldown_s:
        return 'open', round(cooldown_s - elapsed, 1)
    if elapsed < cooldown_s * 3.0:
        return 'half_open', 0.0
    return 'closed', 0.0


def compute_cluster_throughput(
    db,
    now_ts: datetime,
    policy: SchedulerPolicy | None = None,
) -> ThroughputStats:
    """Aggregate Peak-EWMA tok/s & TTFT, circuit-breaker streaks, and KV-cache prefix locality."""
    cutoff = now_ts - timedelta(days=7)
    cooldown_s = max(5, int(getattr(policy, 'circuit_breaker_cooldown_s', 60) or 60)) if policy else 60
    failure_window_s = max(600.0, float(cooldown_s) * 6.0)
    order_ts = func.coalesce(Job.finished_at, Job.started_at, Job.created_at)
    rows = db.scalars(
        select(Job)
        .where(
            Job.node_id.is_not(None),
            Job.status.in_(('completed', 'failed', 'cancelled', 'unknown')),
            order_ts >= cutoff,
        )
        .order_by(desc(order_ts), desc(Job.id))
        .limit(500)
    ).all()

    node_tps_acc: dict[str, list[float]] = {}  # [weighted_sum, weight_total, count]
    model_tps_acc: dict[tuple[str, str], list[float]] = {}
    base_tps_acc: dict[tuple[str, str], list[float]] = {}
    node_ttft_acc: dict[str, list[float]] = {}
    model_ttft_acc: dict[tuple[str, str], list[float]] = {}
    base_ttft_acc: dict[tuple[str, str], list[float]] = {}
    last_finished: dict[str, datetime] = {}

    node_streak_done: set[str] = set()
    model_streak_done: set[tuple[str, str]] = set()
    node_fail_counts: dict[str, int] = {}
    node_fail_ts: dict[str, datetime] = {}
    model_fail_counts: dict[tuple[str, str], int] = {}
    model_fail_ts: dict[tuple[str, str], datetime] = {}

    session_hits: dict[tuple[str, str], dict[str, float]] = {}
    prefix_hits: dict[tuple[str, str], dict[str, float]] = {}

    for j in rows:
        nid = j.node_id
        if not nid:
            continue
        params = j.parameters if isinstance(j.parameters, dict) else {}
        is_control = bool(params.get('model_action') or params.get('storage_delete'))
        fin = _ensure_utc(j.finished_at or j.started_at or j.created_at)
        if j.finished_at is not None:
            fin_exact = _ensure_utc(j.finished_at)
            if fin_exact is not None and (nid not in last_finished or fin_exact > last_finished[nid]):
                last_finished[nid] = fin_exact
        if is_control:
            continue

        # 1. Circuit-breaker trailing failure streaks (cancelled and client input errors like context overflow are not node failures).
        mkey = (nid, j.model)
        if j.status == 'completed':
            node_streak_done.add(nid)
            model_streak_done.add(mkey)
        elif j.status in ('failed', 'unknown'):
            if j.status == 'failed' and is_client_input_error_job(j):
                continue
            if j.status == 'failed' and (j.runtime_state or {}).get('error_code') == 'endpoint_unreachable':
                # The request never reached the engine (firewall, stopped process): not evidence the host is failing.
                continue
            age_s = max(0.0, (now_ts - (fin or now_ts)).total_seconds())
            if age_s <= failure_window_s:
                if nid not in node_streak_done:
                    node_fail_counts[nid] = node_fail_counts.get(nid, 0) + 1
                    if nid not in node_fail_ts and fin is not None:
                        node_fail_ts[nid] = fin
                if mkey not in model_streak_done:
                    model_fail_counts[mkey] = model_fail_counts.get(mkey, 0) + 1
                    if mkey not in model_fail_ts and fin is not None:
                        model_fail_ts[mkey] = fin
            else:
                node_streak_done.add(nid)
                model_streak_done.add(mkey)

        if j.status != 'completed':
            continue
        res = j.result if isinstance(j.result, dict) else {}
        if res.get('simulated') is True:
            continue

        age_s = max(0.0, (now_ts - (fin or now_ts)).total_seconds())
        base_m = normalize_model_key(j.model)

        # 2. KV-cache / Session / Prefix locality tracking (within PREFIX_CACHE_TTL_S).
        if age_s <= PREFIX_CACHE_TTL_S and base_m:
            keys = compute_cache_routing_keys(params)
            s_hash = keys.get('session_hash')
            if s_hash:
                bucket = session_hits.setdefault((s_hash, base_m), {})
                if nid not in bucket or age_s < bucket[nid]:
                    bucket[nid] = age_s
            for p_hash in keys.get('prefix_hashes') or ():
                bucket = prefix_hits.setdefault((p_hash, base_m), {})
                if nid not in bucket or age_s < bucket[nid]:
                    bucket[nid] = age_s

        # 3. Empirical tok/s (24h half-life) and Peak-EWMA TTFT (30m half-life, clamped floor so history still counts).
        age_hours = age_s / 3600.0
        tps = _finite(res.get('tokens_per_second'))
        if tps is not None and 0.1 <= tps <= 5000.0:
            decay = 0.5 ** (age_hours / 24.0)
            for bucket, key in (
                (node_tps_acc, nid),
                (model_tps_acc, (nid, j.model)),
                (base_tps_acc, (nid, base_m)),
            ):
                if isinstance(key, tuple) and not key[1]:
                    continue
                entry = bucket.setdefault(key, [0.0, 0.0, 0.0])
                entry[0] += tps * decay
                entry[1] += decay
                entry[2] += 1.0

        ttft_ms = _finite(res.get('ttft_ms'))
        if ttft_ms is not None and 1.0 <= ttft_ms <= 120000.0:
            # Peak-EWMA style faster decay (30-min half-life) so recent latency spikes dominate quickly.
            lat_decay = max(0.02, 0.5 ** (age_s / 1800.0))
            for bucket, key in (
                (node_ttft_acc, nid),
                (model_ttft_acc, (nid, j.model)),
                (base_ttft_acc, (nid, base_m)),
            ):
                if isinstance(key, tuple) and not key[1]:
                    continue
                entry = bucket.setdefault(key, [0.0, 0.0, 0.0])
                entry[0] += ttft_ms * lat_decay
                entry[1] += lat_decay
                entry[2] += 1.0

    def _finalize(acc: dict, digits: int = 2) -> dict:
        out = {}
        for k, (wsum, wtot, cnt) in acc.items():
            if wtot > 0 and cnt > 0:
                out[k] = (round(wsum / wtot, digits), int(cnt))
        return out

    node_failures = {
        nid: (cnt, node_fail_ts.get(nid))
        for nid, cnt in node_fail_counts.items()
        if cnt > 0
    }
    node_model_failures = {
        mkey: (cnt, model_fail_ts.get(mkey))
        for mkey, cnt in model_fail_counts.items()
        if cnt > 0
    }

    return ThroughputStats(
        node_tps=_finalize(node_tps_acc, 2),
        node_model_tps=_finalize(model_tps_acc, 2),
        node_base_tps=_finalize(base_tps_acc, 2),
        node_ttft_ms=_finalize(node_ttft_acc, 1),
        node_model_ttft_ms=_finalize(model_ttft_acc, 1),
        node_base_ttft_ms=_finalize(base_ttft_acc, 1),
        last_finished_at=last_finished,
        node_failures=node_failures,
        node_model_failures=node_model_failures,
        session_hits=session_hits,
        prefix_hits=prefix_hits,
    )
