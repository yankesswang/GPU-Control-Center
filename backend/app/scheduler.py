"""Dynamic multi-service GPU scheduling, fair-share prioritization, and state-aware routing engine.

All queue ownership and task transitions stay inside the central API/PostgreSQL.
This module evaluates incoming inference requests together with live host/GPU/runtime
telemetry and rolling per-service consumption to decide:
  1. Admission control (per-source queue limits)
  2. Multi-service fair-share ordering + SLA/deadline urgency + aging + SJF
  3. Node health, warm-model affinity, external GPU/ComfyUI pressure, and thermal/TOU guards
  4. Multi-host smart routing (yielding to a materially better ready host within reservation window)
  5. Optional fallback-model routing when primary model hosts are unavailable/blocked
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import hashlib
import math
from typing import Any

from sqlalchemy import desc, func, inspect, select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from .config import demo_enabled
from .energy import get_or_create_tariff, rate_at_timestamp
from .models import Event, Job, Node, SchedulerDecision, SchedulerPolicy, now

ACTIVE_STATUSES = ('running', 'cancelling', 'unknown')
SLA_CLASSES = ('realtime', 'interactive', 'standard', 'batch', 'background')
SLA_BASE_BOOST: dict[str, float] = {
    'realtime': 4.0,
    'interactive': 2.0,
    'standard': 0.0,
    'batch': -1.5,
    'background': -3.0,
}

POLICY_PRESETS: dict[str, dict[str, Any]] = {
    'balanced': {
        'label_zh': '動態加權均衡（推薦）',
        'label_en': 'Balanced Dynamic (Recommended)',
        'description_zh': '依「常駐熱命中 > 節點閒置度 > 算力速度」動態選機，兼顧多服務公平與溫控健康。',
        'description_en': 'Dynamically routes by Warm Hit > True Idleness > Compute Power while balancing fairness and health.',
        'weights': {
            'weight_priority': 1.0,
            'weight_aging': 1.0,
            'weight_deadline': 2.5,
            'weight_fairness': 2.2,
            'weight_warm_affinity': 2.8,
            'weight_cache_affinity': 1.6,
            'weight_compute': 1.8,
            'weight_idle': 2.2,
            'weight_node_health': 1.8,
            'weight_sjf': 0.8,
            'defer_batch_on_peak_tariff': False,
        },
    },
    'compute_first': {
        'label_zh': '算力速度優先',
        'label_en': 'Compute & Speed First',
        'description_zh': '優先派送給高算力 GPU 或歷史實測 tokens/s 最快的機器，其次才看熱命中與閒置。',
        'description_en': 'Strongly prefers the fastest GPU tier and highest observed tokens/s before warm hits or idleness.',
        'weights': {
            'weight_priority': 1.1,
            'weight_aging': 1.0,
            'weight_deadline': 2.5,
            'weight_fairness': 1.8,
            'weight_warm_affinity': 1.8,
            'weight_cache_affinity': 1.2,
            'weight_compute': 4.5,
            'weight_idle': 1.5,
            'weight_node_health': 1.6,
            'weight_sjf': 1.0,
            'defer_batch_on_peak_tariff': False,
        },
    },
    'idle_first': {
        'label_zh': '閒置分散優先',
        'label_en': 'Idle-First Spread',
        'description_zh': '優先選擇最空閒、無外部負載與低佔用的機器分散推論，避免集中拖慢單一主機。',
        'description_en': 'Spreads inference to the most truly idle host with lowest GPU/CPU/external load.',
        'weights': {
            'weight_priority': 1.0,
            'weight_aging': 1.0,
            'weight_deadline': 2.2,
            'weight_fairness': 2.2,
            'weight_warm_affinity': 1.6,
            'weight_cache_affinity': 1.0,
            'weight_compute': 1.4,
            'weight_idle': 4.5,
            'weight_node_health': 2.4,
            'weight_sjf': 0.8,
            'defer_batch_on_peak_tariff': False,
        },
    },
    'latency_first': {
        'label_zh': '低延遲互動優先',
        'label_en': 'Latency-First Interactive',
        'description_zh': '大幅強化即時 SLA、截止時間、短任務（SJF）、熱命中、KV-Cache 前綴命中與高算力，壓低首字延遲。',
        'description_en': 'Prioritizes realtime SLA, deadlines, SJF, warm hits, KV-cache prefix locality, and low-TTFT GPUs.',
        'weights': {
            'weight_priority': 1.4,
            'weight_aging': 0.8,
            'weight_deadline': 4.0,
            'weight_fairness': 1.5,
            'weight_warm_affinity': 3.2,
            'weight_cache_affinity': 2.6,
            'weight_compute': 2.8,
            'weight_idle': 2.0,
            'weight_node_health': 2.0,
            'weight_sjf': 1.8,
            'defer_batch_on_peak_tariff': False,
        },
    },
    'fair_share': {
        'label_zh': '多服務公平分配',
        'label_en': 'Strict Multi-Service Fair Share',
        'description_zh': '強化來源服務公平權重（DRR 思路），避免高流量批次服務餓死其他微服務。',
        'description_en': 'Strongly enforces weighted fair-share across services so bursty batch apps cannot starve others.',
        'weights': {
            'weight_priority': 0.9,
            'weight_aging': 1.2,
            'weight_deadline': 2.0,
            'weight_fairness': 4.5,
            'weight_warm_affinity': 1.8,
            'weight_cache_affinity': 1.2,
            'weight_compute': 1.5,
            'weight_idle': 1.8,
            'weight_node_health': 1.8,
            'weight_sjf': 0.6,
            'defer_batch_on_peak_tariff': False,
        },
    },
    'throughput_warm': {
        'label_zh': '熱模型吞吐優先',
        'label_en': 'Warm-Affinity Throughput',
        'description_zh': '強烈優先消化已常駐在 VRAM 與 KV-Cache 前綴命中的模型請求，大幅減少切換與冷載入抖動。',
        'description_en': 'Strongly prefers already-loaded VRAM models and KV-cache prefix hits to maximize throughput.',
        'weights': {
            'weight_priority': 0.9,
            'weight_aging': 0.9,
            'weight_deadline': 2.0,
            'weight_fairness': 1.5,
            'weight_warm_affinity': 4.8,
            'weight_cache_affinity': 2.4,
            'weight_compute': 2.0,
            'weight_idle': 1.6,
            'weight_node_health': 1.8,
            'weight_sjf': 0.5,
            'defer_batch_on_peak_tariff': False,
        },
    },
    'thermal_eco': {
        'label_zh': '溫控節能優先',
        'label_en': 'Thermal & Off-Peak Eco',
        'description_zh': '強化 GPU 溫度、閒置與顯存保護，並在尖峰電價時自動暫緩可延後的背景／批次任務。',
        'description_en': 'Emphasizes GPU thermal/VRAM headroom, idleness, and defers batch jobs during peak tariff hours.',
        'weights': {
            'weight_priority': 1.0,
            'weight_aging': 0.8,
            'weight_deadline': 2.2,
            'weight_fairness': 2.0,
            'weight_warm_affinity': 2.2,
            'weight_cache_affinity': 1.4,
            'weight_compute': 1.0,
            'weight_idle': 2.6,
            'weight_node_health': 4.0,
            'weight_sjf': 0.7,
            'defer_batch_on_peak_tariff': True,
        },
    },
}


def _encode(obj) -> dict[str, Any]:
    return {c.key: getattr(obj, c.key) for c in inspect(obj).mapper.column_attrs}


def _finite(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _ensure_utc(ts: datetime | None) -> datetime | None:
    if ts is None:
        return None
    return ts if ts.tzinfo is not None else ts.replace(tzinfo=timezone.utc)


def get_or_create_policy(db) -> SchedulerPolicy:
    policy = db.get(SchedulerPolicy, 'default')
    if policy is None:
        db.execute(
            pg_insert(SchedulerPolicy)
            .values(id='default', updated_at=now())
            .on_conflict_do_nothing(index_elements=['id'])
        )
        policy = db.get(SchedulerPolicy, 'default')
    return policy


def serialize_policy(policy: SchedulerPolicy) -> dict[str, Any]:
    data = _encode(policy)
    data['presets'] = POLICY_PRESETS
    return data


def get_job_sla_class(params: dict[str, Any] | None) -> str:
    raw = (params or {}).get('sla_class')
    if isinstance(raw, str) and raw in SLA_CLASSES:
        return raw
    return 'standard'


def get_job_allow_defer(params: dict[str, Any] | None) -> bool:
    p = params or {}
    if isinstance(p.get('allow_defer'), bool):
        return p['allow_defer']
    return get_job_sla_class(p) in ('batch', 'background')


PREFIX_CACHE_TTL_S = 900.0


def _short_hash(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8', errors='ignore')).hexdigest()[:16]


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str) and item.strip():
                parts.append(item.strip())
            elif isinstance(item, dict) and item.get('type') == 'text' and isinstance(item.get('text'), str):
                parts.append(item['text'].strip())
        return '\n'.join(p for p in parts if p)
    return ''


def compute_cache_routing_keys(params: dict[str, Any] | None) -> dict[str, Any]:
    """Compute privacy-preserving SHA-256 session & KV-cache prefix fingerprints.

    Produces hierarchical prefix tags so multi-turn conversations and shared-context
    RAG prompts naturally match the host that recently warmed the same KV-cache blocks.
    """
    p = params if isinstance(params, dict) else {}
    existing = p.get('cache_routing')
    if isinstance(existing, dict) and (existing.get('session_hash') or existing.get('prefix_hashes')):
        return {
            'session_hash': existing.get('session_hash') if isinstance(existing.get('session_hash'), str) else None,
            'prefix_hashes': [h for h in (existing.get('prefix_hashes') or []) if isinstance(h, str) and h],
        }

    session_hash: str | None = None
    raw_session = p.get('session_id')
    if isinstance(raw_session, str) and raw_session.strip():
        session_hash = _short_hash('session:' + raw_session.strip()[:128])

    prefix_hashes: list[str] = []
    seen: set[str] = set()

    def _add(tag: str) -> None:
        if tag not in seen:
            seen.add(tag)
            prefix_hashes.append(tag)

    system_parts: list[str] = []
    raw_sys = p.get('system_prompt')
    if isinstance(raw_sys, str) and raw_sys.strip():
        system_parts.append(raw_sys.strip())

    raw_messages = p.get('messages')
    canonical_turns: list[str] = []
    first_user_text = ''
    if isinstance(raw_messages, list) and raw_messages:
        for msg in raw_messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get('role') or 'user').strip().lower()
            txt = _extract_message_text(msg.get('content'))
            if not txt:
                continue
            if role == 'system':
                if txt not in system_parts:
                    system_parts.append(txt)
            else:
                if role == 'user' and not first_user_text:
                    first_user_text = txt
                canonical_turns.append(f'{role}:{txt}')
    else:
        raw_prompt = p.get('prompt')
        if isinstance(raw_prompt, str) and raw_prompt.strip():
            first_user_text = raw_prompt.strip()
            canonical_turns.append(f'user:{first_user_text}')

    sys_joined = '\n'.join(system_parts).strip()
    if len(sys_joined) >= 24:
        _add('sys:' + _short_hash('sys:' + sys_joined[:2048]))

    if len(first_user_text) >= 24:
        turn1_seed = (sys_joined[:512] + '\n' + first_user_text[:256]).strip()
        _add('turn1:' + _short_hash('turn1:' + turn1_seed))

    full_canonical = ((('sys:' + sys_joined + '\n') if sys_joined else '') + '\n'.join(canonical_turns)).strip()
    if len(full_canonical) >= 48:
        _add('p256:' + _short_hash('p256:' + full_canonical[:256]))
    if len(full_canonical) >= 256:
        _add('p1024:' + _short_hash('p1024:' + full_canonical[:1024]))

    return {'session_hash': session_hash, 'prefix_hashes': prefix_hashes}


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

        # 1. Circuit-breaker trailing failure streaks (cancelled is user-initiated, not a node failure).
        mkey = (nid, j.model)
        if j.status == 'completed':
            node_streak_done.add(nid)
            model_streak_done.add(mkey)
        elif j.status in ('failed', 'unknown'):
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


@dataclass
class NodeState:
    node: Node
    online: bool
    maintenance: bool
    holders: list[Job]
    ready_slot: bool
    is_remote: bool
    warm_models: set[str]
    gpu_count: int
    avg_util_pct: float | None
    max_util_pct: float | None
    max_temp_c: float | None
    avg_temp_c: float | None
    total_vram_mb: float | None
    used_vram_mb: float | None
    free_vram_mb: float | None
    vram_used_pct: float | None
    power_w: float | None
    comfyui_running: int
    comfyui_pending: int
    external_gpu_vram_mb: float
    health_score: float
    thermal_hard_blocked: bool
    vram_pressure_high: bool
    ram_available_gb: float | None
    ram_used_pct: float | None
    memory_psi_some_avg10: float | None
    resource_guard_blockers: list[str] = field(default_factory=list)
    health_notes: list[str] = field(default_factory=list)
    # Dynamic compute, Peak-EWMA TTFT, idle & circuit-breaker telemetry
    primary_gpu_name: str | None = None
    unified_memory: bool = False
    cpu_percent: float | None = None
    hardware_compute_rating: float | None = None
    observed_tps: float | None = None
    observed_tps_samples: int = 0
    observed_ttft_ms: float | None = None
    observed_ttft_samples: int = 0
    compute_score: float = 0.5
    compute_source: str = 'unknown'
    idle_score: float = 0.5
    idle_state: str = 'light'
    idle_seconds: float | None = None
    circuit_state: str = 'closed'
    consecutive_failures: int = 0
    circuit_cooldown_remaining_s: float = 0.0


@dataclass
class ServiceUsage:
    source: str
    weight: float
    active_jobs: int
    queued_jobs: int
    recent_completed_jobs: int
    recent_compute_s: float
    weighted_load: float
    fairness_pressure: float


@dataclass
class CandidateEval:
    job: Job
    node_state: NodeState
    effective_model: str
    used_fallback: bool
    blockers: list[str]
    guard_blockers: list[str]
    warm_hit: bool
    score: float
    breakdown: dict[str, Any]
    node_fit_score: float = 0.0
    model_fit: str = 'cold_ready'
    cache_hit: str | None = None
    observed_model_tps: float | None = None
    observed_model_ttft_ms: float | None = None
    compute_score: float = 0.5
    circuit_state: str = 'closed'

    @property
    def runnable(self) -> bool:
        return not self.blockers and not self.guard_blockers


def extract_warm_models(metrics: dict[str, Any] | None) -> set[str]:
    warm: set[str] = set()
    if not isinstance(metrics, dict):
        return warm
    for runtime in ('ollama', 'lmstudio', 'vllm', 'llamacpp'):
        info = metrics.get(runtime)
        if not isinstance(info, dict):
            continue
        for item in info.get('loaded_models') or []:
            if isinstance(item, dict) and isinstance(item.get('name'), str) and item['name'].strip():
                warm.add(f"{runtime}:{item['name'].strip()}")
    comfy = metrics.get('comfyui')
    if isinstance(comfy, dict):
        for key in ('loaded_models', 'active_models'):
            for item in comfy.get(key) or []:
                if isinstance(item, dict) and isinstance(item.get('name'), str) and item['name'].strip():
                    warm.add(f"comfyui:{item['name'].strip()}")
    return warm


def evaluate_node_state(
    node: Node,
    holders: list[Job],
    policy: SchedulerPolicy,
    now_ts: datetime,
    *,
    throughput: ThroughputStats | None = None,
) -> NodeState:
    metrics = node.metrics if isinstance(node.metrics, dict) else {}
    last_seen = _ensure_utc(node.last_seen) or now_ts
    online = last_seen >= now_ts - timedelta(seconds=20)
    if node.connection_host and not any(
        isinstance(metrics.get(p), dict) and metrics[p].get('status') == 'online'
        for p in ('lmstudio', 'ollama', 'comfyui', 'vllm', 'llamacpp')
    ):
        online = False

    is_remote = bool(node.connection_host or metrics.get('remote'))
    warm_models = extract_warm_models(metrics)
    gpus = metrics.get('gpus') if isinstance(metrics.get('gpus'), list) else []

    utils: list[float] = []
    temps: list[float] = []
    total_vram = 0.0
    used_vram = 0.0
    has_vram = False
    power_sum = 0.0
    has_power = False
    external_vram = 0.0
    gpu_vram_pcts: list[float] = []
    display_gpu_busy = False

    for g in gpus:
        if not isinstance(g, dict):
            continue
        u = _finite(g.get('utilization'))
        if u is not None:
            utils.append(max(0.0, min(100.0, u)))
        tc = _finite(g.get('temperature_c'))
        if tc is not None:
            temps.append(tc)
        mt = _finite(g.get('memory_total_mb'))
        mu = _finite(g.get('memory_used_mb'))
        if mt is not None and mt > 0 and mu is not None and mu >= 0:
            total_vram += mt
            used_vram += min(mu, mt)
            has_vram = True
            gpu_vram_pcts.append(min(mu, mt) / mt * 100.0)
        if g.get('display_active') is True:
            display_gpu_busy = display_gpu_busy or (u is not None and u >= 90.0) or (
                mt is not None and mt > 0 and mu is not None and mu / mt * 100.0 >= policy.vram_guard_pct
            )
        pw = _finite(g.get('power_w'))
        if pw is not None and pw >= 0:
            power_sum += pw
            has_power = True
        for proc in g.get('other_processes') or []:
            if isinstance(proc, dict):
                pm = _finite(proc.get('memory_used_mb'))
                if pm is not None and pm > 0:
                    external_vram += pm

    avg_util = (sum(utils) / len(utils)) if utils else None
    max_util = max(utils) if utils else None
    avg_temp = (sum(temps) / len(temps)) if temps else None
    max_temp = max(temps) if temps else None
    free_vram = max(0.0, total_vram - used_vram) if has_vram else None
    vram_pct = (used_vram / total_vram * 100.0) if (has_vram and total_vram > 0) else None

    comfy = metrics.get('comfyui') if isinstance(metrics.get('comfyui'), dict) else {}
    comfy_running = len(comfy.get('running') or []) if comfy.get('status') == 'online' else 0
    comfy_pending = len(comfy.get('pending') or []) if comfy.get('status') == 'online' else 0

    health_notes: list[str] = []
    # Compute normalized health score in roughly [-2.0, 1.0].
    if not gpus:
        # Remote service-only node or demo node without GPU telemetry: neutral baseline.
        health_score = 0.5
        if is_remote:
            health_notes.append('remote_no_gpu_telemetry')
    else:
        vram_score = (1.0 - (vram_pct / 100.0)) if vram_pct is not None else 0.5
        util_score = (1.0 - (avg_util / 100.0)) if avg_util is not None else 0.5

        if max_temp is None:
            temp_score = 0.6
        elif max_temp <= 65.0:
            temp_score = 1.0
        elif max_temp <= policy.thermal_soft_c:
            span = max(1.0, policy.thermal_soft_c - 65.0)
            temp_score = 1.0 - 0.6 * ((max_temp - 65.0) / span)
        elif max_temp < policy.thermal_hard_c:
            span = max(1.0, policy.thermal_hard_c - policy.thermal_soft_c)
            temp_score = 0.4 - 1.2 * ((max_temp - policy.thermal_soft_c) / span)
            health_notes.append(f'warm_gpu:{max_temp:.0f}C')
        else:
            temp_score = -1.2
            health_notes.append(f'overheat:{max_temp:.0f}C')

        health_score = 0.45 * vram_score + 0.20 * util_score + 0.35 * temp_score

    if comfy_running > 0:
        # Normalize penalty relative to default weight so it visibly discourages colliding with active ComfyUI renders.
        health_score -= min(1.5, float(policy.comfyui_busy_penalty) * 0.35 * comfy_running)
        health_notes.append(f'comfyui_busy:{comfy_running}')

    if vram_pct is not None and vram_pct >= policy.vram_guard_pct:
        health_notes.append(f'vram_high:{vram_pct:.0f}%')

    thermal_hard_blocked = max_temp is not None and max_temp >= policy.thermal_hard_c
    # A busy card must not disappear into an average with an idle card. We grant
    # one host slot and cannot promise runtime placement on the idle GPU.
    vram_pressure_high = any(pct >= policy.vram_guard_pct for pct in gpu_vram_pcts)
    cpu_pct = _finite(metrics.get('cpu_percent'))
    cpu_pct = cpu_pct if cpu_pct is not None and 0 <= cpu_pct <= 100 else None
    ram_pct = _finite(metrics.get('ram_percent'))
    ram_available = _finite(metrics.get('ram_available_gb'))
    memory_psi = _finite(metrics.get('memory_psi_some_avg10'))
    ram_pct = ram_pct if ram_pct is not None and 0 <= ram_pct <= 100 else None
    ram_available = ram_available if ram_available is not None and ram_available >= 0 else None
    memory_psi = memory_psi if memory_psi is not None and 0 <= memory_psi <= 100 else None
    resource_guards: list[str] = []
    if ram_pct is not None and ram_pct >= policy.ram_guard_pct:
        resource_guards.append('ram_pressure_guard')
    if ram_available is not None and ram_available < policy.ram_min_available_gb:
        resource_guards.append('ram_headroom_guard')
    if memory_psi is not None and policy.memory_psi_guard_pct > 0 and memory_psi >= policy.memory_psi_guard_pct:
        resource_guards.append('memory_stall_guard')
    if policy.protect_display_gpu and display_gpu_busy:
        resource_guards.append('display_gpu_guard')
    if comfy_running > 0:
        resource_guards.append('external_inference_busy')
    health_notes.extend(resource_guards)
    if ram_pct is None and ram_available is None:
        health_notes.append('ram_telemetry_unavailable')
    ready_slot = online and (not node.maintenance) and (len(holders) == 0)

    # Hardware compute rating + empirical throughput/TTFT + circuit breaker snapshot
    hw_rating, primary_gpu_name, unified_memory = estimate_hardware_compute_rating(gpus)
    obs_tps: float | None = None
    obs_samples = 0
    obs_ttft_ms: float | None = None
    obs_ttft_samples = 0
    idle_seconds: float | None = None
    consecutive_failures = 0
    circuit_state = 'closed'
    circuit_cooldown_remaining_s = 0.0
    if throughput is not None:
        tps_pair = throughput.node_tps.get(node.id)
        if tps_pair is not None:
            obs_tps, obs_samples = tps_pair
        ttft_pair = throughput.node_ttft_ms.get(node.id)
        if ttft_pair is not None:
            obs_ttft_ms, obs_ttft_samples = ttft_pair
        last_fin = throughput.last_finished_at.get(node.id)
        if last_fin is not None and len(holders) == 0:
            idle_seconds = round(max(0.0, (now_ts - last_fin).total_seconds()), 1)
        fail_pair = throughput.node_failures.get(node.id)
        if fail_pair is not None:
            consecutive_failures, last_fail_ts = fail_pair
            circuit_state, circuit_cooldown_remaining_s = _evaluate_circuit_state(
                consecutive_failures, last_fail_ts, policy, now_ts
            )
            if circuit_state == 'open':
                health_notes.append(f'circuit_open:{circuit_cooldown_remaining_s:.0f}s')
            elif circuit_state == 'half_open':
                health_notes.append('circuit_half_open')
            elif consecutive_failures > 0:
                health_notes.append(f'recent_failures:{consecutive_failures}')

    # True idle score in [0.0, 1.0]: accounts for active slot, peak/avg GPU util, external GPU VRAM, CPU/RAM & ComfyUI queue.
    if holders:
        idle_score = 0.0
        idle_state = 'occupied'
    else:
        if gpus and (max_util is not None or avg_util is not None):
            eff_util = (
                0.60 * max_util + 0.40 * avg_util
                if (max_util is not None and avg_util is not None)
                else (max_util if max_util is not None else avg_util or 0.0)
            )
            gpu_util_idle = 1.0 if eff_util <= 10.0 else max(0.0, 1.0 - (eff_util - 10.0) / 90.0)
            if has_vram and total_vram > 0:
                ext_ratio = external_vram / total_vram
                ext_vram_idle = max(0.0, 1.0 - ext_ratio * 1.5)
            else:
                ext_vram_idle = 1.0
            cpu_idle = 1.0 if (cpu_pct is None or cpu_pct <= 30.0) else max(0.0, 1.0 - (cpu_pct - 30.0) / 70.0)
            ram_idle = 1.0 if (ram_pct is None or ram_pct <= 65.0) else max(0.0, 1.0 - (ram_pct - 65.0) / 30.0)
            raw_idle = 0.50 * gpu_util_idle + 0.20 * ext_vram_idle + 0.15 * cpu_idle + 0.15 * ram_idle
        else:
            # Remote node without GPU telemetry or Apple Silicon without live GPU util: moderate idle baseline.
            cpu_idle = 0.7 if cpu_pct is None else (1.0 if cpu_pct <= 30.0 else max(0.0, 1.0 - (cpu_pct - 30.0) / 70.0))
            ram_idle = 0.7 if ram_pct is None else (1.0 if ram_pct <= 65.0 else max(0.0, 1.0 - (ram_pct - 65.0) / 30.0))
            raw_idle = 0.65 if (cpu_pct is None and ram_pct is None) else (0.50 * 0.75 + 0.25 * cpu_idle + 0.25 * ram_idle)

        if comfy_running > 0:
            raw_idle -= 0.60
        if comfy_pending > 0:
            raw_idle -= 0.25 * min(2, comfy_pending)
            health_notes.append(f'comfyui_pending:{comfy_pending}')
        if external_vram >= 1024.0:
            health_notes.append(f'external_gpu_vram:{external_vram / 1024.0:.1f}GiB')

        # Gentle spread tie-breaker: nodes idle longer get a slight boost to avoid hammering one node in bursts.
        if idle_seconds is not None and raw_idle > 0.2:
            raw_idle += 0.05 * min(1.0, idle_seconds / 60.0)
        elif throughput is not None and node.id not in throughput.last_finished_at and raw_idle > 0.2:
            raw_idle += 0.05

        idle_score = max(0.0, min(1.0, raw_idle))
        if idle_score >= 0.78:
            idle_state = 'idle'
        elif idle_score >= 0.45:
            idle_state = 'light'
        else:
            idle_state = 'busy'

    # Standalone single-node baseline compute_score (re-normalized across cluster in _cluster_snapshot).
    if hw_rating is not None:
        base_compute = _ratio_power_score(hw_rating, 2.5)
        compute_src = 'hardware'
    else:
        base_compute = 0.5
        compute_src = 'unknown'

    return NodeState(
        node=node,
        online=online,
        maintenance=bool(node.maintenance),
        holders=holders,
        ready_slot=ready_slot,
        is_remote=is_remote,
        warm_models=warm_models,
        gpu_count=len(gpus),
        avg_util_pct=round(avg_util, 1) if avg_util is not None else None,
        max_util_pct=round(max_util, 1) if max_util is not None else None,
        max_temp_c=round(max_temp, 1) if max_temp is not None else None,
        avg_temp_c=round(avg_temp, 1) if avg_temp is not None else None,
        total_vram_mb=round(total_vram, 1) if has_vram else None,
        used_vram_mb=round(used_vram, 1) if has_vram else None,
        free_vram_mb=round(free_vram, 1) if free_vram is not None else None,
        vram_used_pct=round(vram_pct, 1) if vram_pct is not None else None,
        power_w=round(power_sum, 1) if has_power else None,
        comfyui_running=comfy_running,
        comfyui_pending=comfy_pending,
        external_gpu_vram_mb=round(external_vram, 1),
        health_score=round(health_score, 4),
        thermal_hard_blocked=thermal_hard_blocked,
        vram_pressure_high=vram_pressure_high,
        ram_available_gb=ram_available,
        ram_used_pct=ram_pct,
        memory_psi_some_avg10=memory_psi,
        resource_guard_blockers=resource_guards,
        health_notes=health_notes,
        primary_gpu_name=primary_gpu_name,
        unified_memory=unified_memory,
        cpu_percent=round(cpu_pct, 1) if cpu_pct is not None else None,
        hardware_compute_rating=hw_rating,
        observed_tps=obs_tps,
        observed_tps_samples=obs_samples,
        observed_ttft_ms=obs_ttft_ms,
        observed_ttft_samples=obs_ttft_samples,
        compute_score=round(base_compute, 4),
        compute_source=compute_src,
        idle_score=round(idle_score, 4),
        idle_state=idle_state,
        idle_seconds=idle_seconds,
        circuit_state=circuit_state,
        consecutive_failures=consecutive_failures,
        circuit_cooldown_remaining_s=circuit_cooldown_remaining_s,
    )


def _ratio_power_score(value: float, reference: float, exponent: float = 0.75) -> float:
    """Smoothly map a positive speed/compute value into [0.0, 1.0] relative to `reference`."""
    if value <= 0.0 or reference <= 0.0:
        return 0.0
    ratio = min(1.0, value / reference)
    return ratio ** exponent


def _normalize_cluster_compute_scores(node_states: dict[str, NodeState]) -> None:
    """Normalize hardware + Peak-EWMA throughput & TTFT into cluster-relative compute_score in [0.0, 1.0]."""
    hw_ratings = [st.hardware_compute_rating for st in node_states.values() if st.hardware_compute_rating is not None]
    obs_tps_vals = [st.observed_tps for st in node_states.values() if st.observed_tps is not None]
    ref_hw = max([2.5, *hw_ratings]) if hw_ratings else 2.5
    ref_tps = max([60.0, *obs_tps_vals]) if obs_tps_vals else 60.0

    for st in node_states.values():
        hw_score: float | None = None
        if st.hardware_compute_rating is not None:
            hw_score = _ratio_power_score(st.hardware_compute_rating, ref_hw)
        tps_score: float | None = None
        if st.observed_tps is not None and st.observed_tps_samples > 0:
            tps_score = _ratio_power_score(st.observed_tps, ref_tps)
        ttft_score: float | None = None
        if st.observed_ttft_ms is not None and st.observed_ttft_samples > 0:
            ttft_score = _ttft_latency_score(st.observed_ttft_ms)

        emp_score: float | None = None
        emp_samples = max(st.observed_tps_samples, st.observed_ttft_samples)
        if tps_score is not None and ttft_score is not None:
            emp_score = 0.75 * tps_score + 0.25 * ttft_score
        elif tps_score is not None:
            emp_score = tps_score
        elif ttft_score is not None:
            emp_score = ttft_score

        if hw_score is not None and emp_score is not None:
            alpha = min(0.75, emp_samples / (emp_samples + 2.0))
            st.compute_score = round((1.0 - alpha) * hw_score + alpha * emp_score, 4)
            st.compute_source = 'hybrid'
        elif emp_score is not None:
            st.compute_score = round(emp_score, 4)
            st.compute_source = 'observed'
        elif hw_score is not None:
            st.compute_score = round(hw_score, 4)
            st.compute_source = 'hardware'
        else:
            st.compute_score = 0.5
            st.compute_source = 'unknown'


def compute_service_usage(
    db,
    policy: SchedulerPolicy,
    active_jobs: list[Job],
    queued_jobs: list[Job],
    now_ts: datetime,
) -> dict[str, ServiceUsage]:
    """Compute weighted rolling GPU consumption and fairness pressure per service `source`."""
    window_s = max(30, int(policy.fairness_window_s or 300))
    cutoff = now_ts - timedelta(seconds=window_s)
    recent_finished = db.scalars(
        select(Job).where(
            Job.status.in_(('completed', 'failed', 'cancelled')),
            Job.finished_at >= cutoff,
        )
    ).all()

    weights_map = policy.source_weights if isinstance(policy.source_weights, dict) else {}
    sources: set[str] = set()
    active_counts: dict[str, int] = {}
    queued_counts: dict[str, int] = {}
    recent_counts: dict[str, int] = {}
    compute_s: dict[str, float] = {}

    for j in active_jobs:
        if (j.parameters or {}).get('model_action'):
            continue
        s = j.source or 'unknown'
        sources.add(s)
        active_counts[s] = active_counts.get(s, 0) + 1
        started = _ensure_utc(j.started_at) or now_ts
        elapsed = max(1.0, (now_ts - started).total_seconds())
        compute_s[s] = compute_s.get(s, 0.0) + elapsed

    for j in queued_jobs:
        if (j.parameters or {}).get('model_action'):
            continue
        s = j.source or 'unknown'
        sources.add(s)
        queued_counts[s] = queued_counts.get(s, 0) + 1

    for j in recent_finished:
        if (j.parameters or {}).get('model_action'):
            continue
        s = j.source or 'unknown'
        sources.add(s)
        recent_counts[s] = recent_counts.get(s, 0) + 1
        started = _ensure_utc(j.started_at)
        finished = _ensure_utc(j.finished_at)
        if started and finished and finished >= started:
            dur = max(1.0, min(float(window_s), (finished - started).total_seconds()))
        else:
            dur = 5.0
        compute_s[s] = compute_s.get(s, 0.0) + dur

    raw_loads: dict[str, tuple[float, float]] = {}
    for s in sources:
        raw_w = _finite(weights_map.get(s))
        weight = max(0.1, min(10.0, raw_w)) if (raw_w is not None and raw_w > 0) else 1.0
        # Active jobs carry an immediate concurrency weight so bursty callers don't monopolize multi-node clusters.
        w_load = (active_counts.get(s, 0) * 35.0 + compute_s.get(s, 0.0)) / weight
        raw_loads[s] = (weight, w_load)

    if not raw_loads:
        return {}

    min_load = min(v[1] for v in raw_loads.values())
    max_load = max(v[1] for v in raw_loads.values())
    # Use a smooth denominator (at least 30s) so tiny 1-2s differences don't swing wildly.
    denom = max(30.0, max_load - min_load)

    result: dict[str, ServiceUsage] = {}
    for s in sorted(sources):
        weight, w_load = raw_loads[s]
        # Pressure in [0.0, 2.0]: 0.0 for the least-served service, scales smoothly for heavier consumers.
        relative = max(0.0, (w_load - min_load) / denom)
        # Also reward explicit high source_weight even when loads are equal.
        weight_offset = max(-0.5, min(0.5, (1.0 - weight) * 0.4))
        pressure = max(0.0, min(2.0, relative + max(0.0, weight_offset)))
        if weight > 1.0 and relative == 0.0:
            pressure = max(-0.5, (1.0 - min(weight, 3.0)) * 0.25)
        result[s] = ServiceUsage(
            source=s,
            weight=round(weight, 2),
            active_jobs=active_counts.get(s, 0),
            queued_jobs=queued_counts.get(s, 0),
            recent_completed_jobs=recent_counts.get(s, 0),
            recent_compute_s=round(compute_s.get(s, 0.0), 1),
            weighted_load=round(w_load, 1),
            fairness_pressure=round(pressure, 4),
        )
    return result


def _catalog_model_size_bytes(node: Node, model_id: str) -> int | None:
    for item in (node.model_catalog or []):
        if isinstance(item, dict) and item.get('id') == model_id:
            sz = _finite(item.get('size_bytes'))
            if sz is not None and sz > 0:
                return int(sz)
    return None


def _estimate_model_fit(node_state: NodeState, model_id: str | None, warm_hit: bool) -> str:
    """Classify how cleanly `model_id` fits on `node_state`: warm_resident | cold_fits | cold_ready | cold_evict | cold_spill."""
    if not model_id:
        return 'cold_ready'
    if warm_hit:
        return 'warm_resident'
    if node_state.unified_memory or node_state.free_vram_mb is None:
        return 'cold_ready'
    size_bytes = _catalog_model_size_bytes(node_state.node, model_id)
    if size_bytes is None:
        return 'cold_ready'
    # Include ~15% runtime/KV-cache overhead when estimating cold-load VRAM requirement.
    need_mb = (size_bytes / (1024.0 * 1024.0)) * 1.15
    if node_state.free_vram_mb >= need_mb:
        return 'cold_fits'
    if node_state.total_vram_mb is not None and node_state.total_vram_mb >= need_mb:
        return 'cold_evict'
    return 'cold_spill'


_MODEL_FIT_RANK: dict[str, int] = {
    'warm_resident': 0,
    'cold_fits': 1,
    'cold_ready': 2,
    'cold_evict': 3,
    'cold_spill': 4,
}


def _job_compatible_model_for_node(
    job: Job,
    node_state: NodeState,
    *,
    allow_fallback: bool,
    throughput: ThroughputStats | None = None,
) -> tuple[str | None, bool]:
    """Return (effective_model, used_fallback) if node can execute job, else (None, False)."""
    params = job.parameters or {}
    caps = set(node_state.node.capabilities or [])
    if params.get('storage_delete'):
        return (job.model, False) if 'storage.delete' in caps else (None, False)
    if params.get('model_action'):
        provider = job.model.split(':', 1)[0] if ':' in job.model else ''
        if provider + '.model_control' in caps:
            return job.model, False
        return None, False

    def _comfy_model_supported(model_id: str) -> bool:
        if model_id == 'comfyui:workflow':
            return 'comfyui.workflow' in caps
        if model_id == 'comfyui:auto':
            return 'comfyui.txt2img' in caps or 'comfyui.workflow' in caps
        if model_id in caps:
            return True
        if 'comfyui.txt2img' in caps or 'comfyui.workflow' in caps:
            catalog_ids = {
                m.get('id')
                for m in (node_state.node.model_catalog or [])
                if isinstance(m, dict) and isinstance(m.get('id'), str)
            }
            return model_id in catalog_ids
        return False

    def _supported(model_id: str) -> bool:
        if model_id.startswith('dkol:'):
            return model_id in caps and set(params.get('required_capabilities') or []).issubset(caps)
        if model_id.startswith('comfyui:'):
            return _comfy_model_supported(model_id)
        return model_id in caps

    # Collect primary candidates: job.model + any cross-runtime candidate_models attached at submission time.
    primary_list: list[str] = []
    seen_primary: set[str] = set()
    raw_candidates = params.get('candidate_models')
    candidate_seq = [job.model] + (list(raw_candidates) if isinstance(raw_candidates, list) else [])
    for m in candidate_seq:
        if isinstance(m, str) and m and m not in seen_primary:
            seen_primary.add(m)
            primary_list.append(m)

    supported_primaries = [m for m in primary_list if _supported(m)]
    if supported_primaries:
        if len(supported_primaries) == 1:
            return supported_primaries[0], False

        def _candidate_rank(m: str) -> tuple[int, int, int, float, int]:
            warm = m in node_state.warm_models
            fit = _estimate_model_fit(node_state, m, warm)
            rt = m.split(':', 1)[0] if ':' in m else ''
            pref_rt = 0 if rt == node_state.node.default_runtime else 1
            tps = 0.0
            if throughput is not None:
                pair = throughput.node_model_tps.get((node_state.node.id, m))
                if pair is not None:
                    tps = pair[0]
            return (0 if warm else 1, _MODEL_FIT_RANK.get(fit, 2), pref_rt, -tps, primary_list.index(m))

        best_primary = min(supported_primaries, key=_candidate_rank)
        return best_primary, False

    if allow_fallback:
        fallbacks = params.get('fallback_models') or []
        if isinstance(fallbacks, list):
            for fb in fallbacks:
                if not isinstance(fb, str):
                    continue
                if _supported(fb):
                    return fb, True
    return None, False


def _evaluate_cache_affinity(
    params: dict[str, Any],
    node_state: NodeState,
    effective_model: str | None,
    warm_hit: bool,
    throughput: ThroughputStats | None,
) -> tuple[float, str | None]:
    """Return (cache_factor in [0.0, 1.0], hit_kind) for session sticky / KV-cache prefix locality."""
    if throughput is None or not effective_model:
        return 0.0, None
    base_m = normalize_model_key(effective_model)
    if not base_m:
        return 0.0, None
    nid = node_state.node.id
    keys = compute_cache_routing_keys(params)
    s_hash = keys.get('session_hash')
    p_hashes = keys.get('prefix_hashes') or []
    if not s_hash and not p_hashes:
        return 0.0, None

    # KV-cache is only live if the model is still resident in VRAM, or for very fresh (<120s) hits on runtimes without loaded telemetry.
    def _eligible(age_s: float) -> bool:
        if warm_hit:
            return age_s <= PREFIX_CACHE_TTL_S
        return (not node_state.warm_models) and age_s <= 120.0

    def _decay(age_s: float) -> float:
        return max(0.35, min(1.0, 0.5 ** (age_s / 300.0)))

    best_factor = 0.0
    best_kind: str | None = None

    if s_hash:
        age_s = (throughput.session_hits.get((s_hash, base_m)) or {}).get(nid)
        if age_s is not None and _eligible(age_s):
            factor = 1.0 * _decay(age_s)
            if factor > best_factor:
                best_factor = factor
                best_kind = 'session'

    prefix_tiers = (
        ('p1024:', 0.90, 'prefix_deep'),
        ('turn1:', 0.78, 'prefix_turn'),
        ('p256:', 0.72, 'prefix_turn'),
        ('sys:', 0.52, 'prefix_system'),
    )
    for tag in p_hashes:
        age_s = (throughput.prefix_hits.get((tag, base_m)) or {}).get(nid)
        if age_s is None or not _eligible(age_s):
            continue
        for pfx, base_weight, kind in prefix_tiers:
            if tag.startswith(pfx):
                factor = base_weight * _decay(age_s)
                if factor > best_factor:
                    best_factor = factor
                    best_kind = kind
                break

    return round(best_factor, 4), best_kind


def _candidate_compute_score(
    node_state: NodeState,
    effective_model: str | None,
    throughput: ThroughputStats | None,
    all_node_states: dict[str, NodeState] | None = None,
    *,
    sla_class: str = 'standard',
    max_tokens: float = 256.0,
) -> tuple[float, float | None, float | None]:
    """Return (effective_compute_score in [0, 1], observed_model_tps, observed_model_ttft_ms)."""
    if throughput is None or not effective_model:
        return node_state.compute_score, node_state.observed_tps, node_state.observed_ttft_ms

    nid = node_state.node.id
    base_key = normalize_model_key(effective_model)
    tps_pair = throughput.node_model_tps.get((nid, effective_model))
    if tps_pair is None and base_key:
        tps_pair = throughput.node_base_tps.get((nid, base_key))
    ttft_pair = throughput.node_model_ttft_ms.get((nid, effective_model))
    if ttft_pair is None and base_key:
        ttft_pair = throughput.node_base_ttft_ms.get((nid, base_key))
    if ttft_pair is None:
        ttft_pair = throughput.node_ttft_ms.get(nid)

    if tps_pair is None and ttft_pair is None:
        return node_state.compute_score, node_state.observed_tps, node_state.observed_ttft_ms

    model_tps = tps_pair[0] if tps_pair is not None else node_state.observed_tps
    tps_samples = tps_pair[1] if tps_pair is not None else 0
    model_ttft = ttft_pair[0] if ttft_pair is not None else node_state.observed_ttft_ms
    ttft_samples = ttft_pair[1] if ttft_pair is not None else 0

    tps_score: float | None = None
    if tps_pair is not None:
        peer_tps: list[float] = [tps_pair[0]]
        for (_other_nid, m_id), (t_val, _cnt) in throughput.node_model_tps.items():
            if m_id == effective_model or (base_key and normalize_model_key(m_id) == base_key):
                peer_tps.append(t_val)
        if all_node_states:
            for st in all_node_states.values():
                if st.observed_tps is not None:
                    peer_tps.append(st.observed_tps)
        ref_tps = max([50.0, *peer_tps])
        tps_score = _ratio_power_score(tps_pair[0], ref_tps)

    ttft_score: float | None = _ttft_latency_score(ttft_pair[0]) if ttft_pair is not None else None
    if sla_class in ('realtime', 'interactive') or max_tokens <= 128.0:
        ttft_weight = 0.50
    elif max_tokens <= 256.0 and sla_class == 'standard':
        ttft_weight = 0.35
    else:
        ttft_weight = 0.15

    if tps_score is not None and ttft_score is not None:
        emp_model_score = (1.0 - ttft_weight) * tps_score + ttft_weight * ttft_score
    elif tps_score is not None:
        emp_model_score = tps_score
    elif ttft_score is not None:
        emp_model_score = ttft_score
    else:
        return node_state.compute_score, model_tps, model_ttft

    samples = max(tps_samples, ttft_samples)
    if node_state.hardware_compute_rating is not None:
        hw_ratings = [
            st.hardware_compute_rating
            for st in (all_node_states or {nid: node_state}).values()
            if st.hardware_compute_rating is not None
        ]
        ref_hw = max([2.5, *hw_ratings]) if hw_ratings else 2.5
        hw_score = _ratio_power_score(node_state.hardware_compute_rating, ref_hw)
        alpha = min(0.80, samples / (samples + 1.5))
        return round((1.0 - alpha) * hw_score + alpha * emp_model_score, 4), model_tps, model_ttft
    return round(emp_model_score, 4), model_tps, model_ttft


def evaluate_job_on_node(
    job: Job,
    node_state: NodeState,
    service_usage: dict[str, ServiceUsage],
    policy: SchedulerPolicy,
    tariff_tier: str,
    now_ts: datetime,
    *,
    allow_fallback: bool = True,
    throughput: ThroughputStats | None = None,
    all_node_states: dict[str, NodeState] | None = None,
) -> CandidateEval:
    params = job.parameters or {}
    blockers: list[str] = []
    guard_blockers: list[str] = []

    effective_model, used_fallback = _job_compatible_model_for_node(
        job, node_state, allow_fallback=allow_fallback, throughput=throughput
    )
    if effective_model is None:
        blockers.append('unsupported_capability')

    if params.get('target_node_id') not in (None, node_state.node.id):
        blockers.append('different_target_node')
    if not node_state.online:
        blockers.append('offline')
    if node_state.maintenance:
        blockers.append('maintenance')
    if node_state.holders:
        if any(h.status == 'unknown' for h in node_state.holders):
            blockers.append('unconfirmed_execution')
        else:
            blockers.append('slot_occupied')

    is_control = bool(params.get('model_action'))
    sla_class = get_job_sla_class(params)
    allow_defer = get_job_allow_defer(params)
    warm_hit = bool(effective_model and effective_model in node_state.warm_models)
    model_fit = _estimate_model_fit(node_state, effective_model, warm_hit)

    # Check both node-level and model-level circuit breakers (never block unload/load/delete controls).
    eff_circuit_state = node_state.circuit_state
    model_fail_count = 0
    if not is_control and throughput is not None and effective_model:
        mf_pair = throughput.node_model_failures.get((node_state.node.id, effective_model))
        if mf_pair is not None:
            model_fail_count, mf_ts = mf_pair
            m_state, _m_rem = _evaluate_circuit_state(model_fail_count, mf_ts, policy, now_ts)
            if m_state == 'open' and eff_circuit_state != 'open':
                eff_circuit_state = 'open'
            elif m_state == 'half_open' and eff_circuit_state == 'closed':
                eff_circuit_state = 'half_open'

    # Unloading can relieve pressure. Loading models consumes resources just like
    # inference, and realtime/allow_defer=False must never bypass safety guards.
    if params.get('model_action') not in ('unload', 'delete'):
        guard_blockers.extend(node_state.resource_guard_blockers)
        if node_state.vram_pressure_high and not warm_hit:
            guard_blockers.append('vram_cold_load_guard')
        if node_state.thermal_hard_blocked:
            guard_blockers.append('thermal_guard')
        if not is_control:
            if node_state.circuit_state == 'open':
                guard_blockers.append('circuit_breaker_open')
            elif eff_circuit_state == 'open':
                guard_blockers.append('model_circuit_open')
        if not is_control and policy.defer_batch_on_peak_tariff and tariff_tier == 'peak' and (sla_class == 'background' or allow_defer):
            guard_blockers.append('peak_tariff_deferred')

    created_at = _ensure_utc(job.created_at) or now_ts
    wait_s = max(0.0, (now_ts - created_at).total_seconds())

    if is_control:
        total = 100.0 + float(job.priority) + wait_s / max(1.0, float(policy.aging_interval_s))
        breakdown = {
            'control_boost': 100.0,
            'priority': round(float(job.priority), 3),
            'aging': round(wait_s / max(1.0, float(policy.aging_interval_s)), 3),
            'sla': 0.0,
            'deadline': 0.0,
            'fairness': 0.0,
            'warm_affinity': 0.0,
            'cache_affinity': 0.0,
            'compute': 0.0,
            'idle': 0.0,
            'node_health': 0.0,
            'reliability': 0.0,
            'sjf': 0.0,
            'preference': 0.0,
            'fallback_penalty': 0.0,
            'node_fit': 0.0,
            'total': round(total, 3),
        }
        return CandidateEval(
            job=job,
            node_state=node_state,
            effective_model=effective_model or job.model,
            used_fallback=False,
            blockers=blockers,
            guard_blockers=guard_blockers,
            warm_hit=False,
            score=round(total, 4),
            breakdown=breakdown,
            node_fit_score=0.0,
            model_fit='cold_ready',
            cache_hit=None,
            observed_model_tps=None,
            observed_model_ttft_ms=None,
            compute_score=node_state.compute_score,
            circuit_state='closed',
        )

    # 1. Priority & SLA urgency (task-level)
    sla_boost = SLA_BASE_BOOST.get(sla_class, 0.0)
    priority_term = float(policy.weight_priority) * float(job.priority)
    sla_term = float(policy.weight_priority) * sla_boost

    # 2. Anti-starvation aging (task-level)
    aging_term = float(policy.weight_aging) * (wait_s / max(1.0, float(policy.aging_interval_s)))

    # 3. Deadline urgency (EDF-like smooth boost, task-level)
    deadline_term = 0.0
    deadline_s = _finite(params.get('deadline_seconds'))
    if deadline_s is not None and deadline_s > 0:
        remaining = deadline_s - wait_s
        if remaining <= 0:
            urgency_factor = 4.0
        else:
            ratio = remaining / max(10.0, deadline_s)
            urgency_factor = min(4.0, max(0.0, (1.0 - ratio) * 2.5 + (0.6 if remaining <= 30 else 0.0)))
        deadline_term = float(policy.weight_deadline) * urgency_factor

    # 4. Multi-service fair-share adjustment (task-level)
    usage = service_usage.get(job.source)
    fairness_pressure = usage.fairness_pressure if usage else 0.0
    fairness_term = -float(policy.weight_fairness) * fairness_pressure

    # 5. Three-tier model affinity & VRAM capacity fit (node-fit)
    w_warm = float(policy.weight_warm_affinity)
    warm_term = 0.0
    if warm_hit:
        warm_term += w_warm
    else:
        if effective_model and ':' in effective_model:
            rt = effective_model.split(':', 1)[0]
            if rt == node_state.node.default_runtime:
                warm_term += 0.20 * w_warm
        if model_fit == 'cold_fits':
            warm_term += 0.20
        elif model_fit == 'cold_evict':
            warm_term -= 0.45 * w_warm
        elif model_fit == 'cold_spill':
            warm_term -= 0.85 * w_warm

    # 5b. Session sticky / KV-cache prefix locality affinity (node-fit)
    w_cache = float(getattr(policy, 'weight_cache_affinity', 1.6) or 0.0)
    cache_factor, cache_hit = _evaluate_cache_affinity(
        params, node_state, effective_model, warm_hit, throughput
    )
    cache_term = w_cache * cache_factor

    # 6. Compute power, Peak-EWMA TTFT & observed throughput score (node-fit)
    max_tokens = _finite(params.get('max_tokens'))
    if max_tokens is None:
        max_tokens = 256.0
    w_compute = float(getattr(policy, 'weight_compute', 1.8) or 0.0)
    cand_compute_score, obs_model_tps, obs_model_ttft = _candidate_compute_score(
        node_state,
        effective_model,
        throughput,
        all_node_states,
        sla_class=sla_class,
        max_tokens=max_tokens,
    )
    compute_term = w_compute * cand_compute_score

    # 7. True node idleness score (node-fit)
    w_idle = float(getattr(policy, 'weight_idle', 2.2) or 0.0)
    idle_term = w_idle * node_state.idle_score

    # 8. Node health & VRAM cold-load protection (node-fit)
    health_term = float(policy.weight_node_health) * node_state.health_score
    if node_state.vram_pressure_high and not warm_hit:
        health_term -= 2.5

    # 8b. Reliability / circuit-breaker caution penalty (node-fit)
    reliability_term = 0.0
    if eff_circuit_state == 'half_open':
        reliability_term = -1.2
    elif max(node_state.consecutive_failures, model_fail_count) > 0:
        reliability_term = -0.35 * min(3, max(node_state.consecutive_failures, model_fail_count))

    # 9. Short-Job-First (SJF) hint from max_tokens (task-level)
    sjf_term = float(policy.weight_sjf) * (1.0 - min(max(1.0, max_tokens), 2048.0) / 2048.0)

    # 10. Soft preferred node bonus & fallback penalty (node-fit)
    pref_term = 1.5 if params.get('preferred_node_id') == node_state.node.id else 0.0
    fallback_penalty = -0.75 if used_fallback else 0.0

    node_fit_score = (
        warm_term
        + cache_term
        + compute_term
        + idle_term
        + health_term
        + reliability_term
        + pref_term
        + fallback_penalty
    )
    total = (
        priority_term
        + sla_term
        + aging_term
        + deadline_term
        + fairness_term
        + sjf_term
        + node_fit_score
    )
    breakdown = {
        'priority': round(priority_term, 3),
        'sla': round(sla_term, 3),
        'aging': round(aging_term, 3),
        'deadline': round(deadline_term, 3),
        'fairness': round(fairness_term, 3),
        'warm_affinity': round(warm_term, 3),
        'cache_affinity': round(cache_term, 3),
        'compute': round(compute_term, 3),
        'idle': round(idle_term, 3),
        'node_health': round(health_term, 3),
        'reliability': round(reliability_term, 3),
        'sjf': round(sjf_term, 3),
        'preference': round(pref_term, 3),
        'fallback_penalty': round(fallback_penalty, 3),
        'node_fit': round(node_fit_score, 3),
        'total': round(total, 3),
    }
    return CandidateEval(
        job=job,
        node_state=node_state,
        effective_model=effective_model or job.model,
        used_fallback=used_fallback,
        blockers=blockers,
        guard_blockers=guard_blockers,
        warm_hit=warm_hit,
        score=round(total, 4),
        breakdown=breakdown,
        node_fit_score=round(node_fit_score, 4),
        model_fit=model_fit,
        cache_hit=cache_hit,
        observed_model_tps=obs_model_tps,
        observed_model_ttft_ms=obs_model_ttft,
        compute_score=cand_compute_score,
        circuit_state=eff_circuit_state,
    )


def _visible_nodes(db) -> list[Node]:
    enable_demo = demo_enabled()
    rows = db.scalars(select(Node).order_by(Node.name)).all()
    return [n for n in rows if enable_demo or n.mode != 'demo']


def _cluster_snapshot(db, now_ts: datetime):
    policy = get_or_create_policy(db)
    tariff = get_or_create_tariff(db)
    _, tariff_tier, _ = rate_at_timestamp(now_ts, tariff)
    nodes = _visible_nodes(db)
    active_jobs = db.scalars(select(Job).where(Job.status.in_(ACTIVE_STATUSES))).all()
    queued_jobs = db.scalars(select(Job).where(Job.status == 'queued').order_by(Job.created_at, Job.id)).all()
    throughput = compute_cluster_throughput(db, now_ts, policy=policy)

    holders_by_node: dict[str, list[Job]] = {}
    for j in active_jobs:
        if j.node_id:
            holders_by_node.setdefault(j.node_id, []).append(j)

    node_states: dict[str, NodeState] = {
        n.id: evaluate_node_state(n, holders_by_node.get(n.id, []), policy, now_ts, throughput=throughput)
        for n in nodes
    }
    _normalize_cluster_compute_scores(node_states)
    service_usage = compute_service_usage(db, policy, active_jobs, queued_jobs, now_ts)
    return policy, tariff, tariff_tier, node_states, active_jobs, queued_jobs, service_usage, throughput


def pick_best_candidate_model(
    db,
    candidate_models: list[str],
    *,
    source: str = 'api',
    preferred_node_id: str | None = None,
    now_ts: datetime | None = None,
) -> str:
    """Dynamically pick the best initial primary model from `candidate_models` using live cluster state."""
    if len(candidate_models) <= 1:
        return candidate_models[0]
    ts = now_ts or now()
    policy, _tariff, tariff_tier, node_states, _active_jobs, _queued_jobs, service_usage, throughput = _cluster_snapshot(db, ts)

    best_model = candidate_models[0]
    best_key: tuple[int, int, float, int] | None = None

    for idx, model_id in enumerate(candidate_models):
        params: dict[str, Any] = {'prompt': '(route-resolve)', 'max_tokens': 256}
        if preferred_node_id:
            params['preferred_node_id'] = preferred_node_id
        probe = Job(
            id='00000000-0000-0000-0000-000000000000',
            name='Model Route Probe',
            source=source,
            model=model_id,
            priority=0,
            steps=20,
            parameters=params,
            status='queued',
            created_at=ts,
        )
        evals = [
            evaluate_job_on_node(
                probe,
                st,
                service_usage,
                policy,
                tariff_tier,
                ts,
                allow_fallback=False,
                throughput=throughput,
                all_node_states=node_states,
            )
            for st in node_states.values()
        ]
        runnable = [e for e in evals if e.runnable]
        compatible = [e for e in evals if 'unsupported_capability' not in e.blockers]
        if runnable:
            top = max(runnable, key=lambda e: e.node_fit_score)
            rank_key = (0, 0 if top.warm_hit else 1, -top.node_fit_score, idx)
        elif compatible:
            top = max(compatible, key=lambda e: e.node_fit_score)
            rank_key = (1, 0 if top.warm_hit else 1, -top.node_fit_score, idx)
        else:
            rank_key = (2, 1, 0.0, idx)
        if best_key is None or rank_key < best_key:
            best_key = rank_key
            best_model = model_id
    return best_model


def _record_decision(
    db,
    *,
    action: str,
    policy: SchedulerPolicy,
    reason: str,
    job: Job | None = None,
    node_state: NodeState | None = None,
    score: float | None = None,
    breakdown: dict[str, Any] | None = None,
    model_override: str | None = None,
    source_override: str | None = None,
    sla_override: str | None = None,
    throttle_s: int = 0,
    now_ts: datetime | None = None,
) -> SchedulerDecision | None:
    ts = now_ts or now()
    job_id = job.id if job else None
    if throttle_s > 0 and job_id is not None:
        recent = db.scalar(
            select(SchedulerDecision.id).where(
                SchedulerDecision.job_id == job_id,
                SchedulerDecision.action == action,
                SchedulerDecision.recorded_at >= ts - timedelta(seconds=throttle_s),
            ).limit(1)
        )
        if recent is not None:
            return None

    dec = SchedulerDecision(
        recorded_at=ts,
        action=action,
        job_id=job_id,
        job_name=(job.name[:120] if job and job.name else None),
        source=(source_override or (job.source if job else None)),
        model=(model_override or (job.model if job else None)),
        sla_class=(sla_override or (get_job_sla_class(job.parameters) if job else None)),
        selected_node_id=(node_state.node.id if node_state else None),
        selected_node_name=(node_state.node.name if node_state else None),
        score=round(score, 3) if score is not None else None,
        policy_mode=policy.mode,
        reason=reason,
        breakdown=breakdown or {},
    )
    db.add(dec)
    return dec


def check_admission(
    db,
    *,
    source: str,
    model: str,
    sla_class: str,
    job_name: str,
    now_ts: datetime | None = None,
) -> tuple[bool, str | None]:
    """Enforce per-source admission quota if configured in SchedulerPolicy."""
    ts = now_ts or now()
    policy = get_or_create_policy(db)
    limit = int(policy.max_queued_per_source or 0)
    if limit <= 0:
        return True, None
    queued_count = len(
        db.scalars(select(Job.id).where(Job.status == 'queued', Job.source == source)).all()
    )
    if queued_count >= limit:
        reason = f'服務 {source} 排隊任務數已達上限（{queued_count}/{limit}），已啟動限流保護。'
        _record_decision(
            db,
            action='reject',
            policy=policy,
            reason=reason,
            source_override=source,
            model_override=model,
            sla_override=sla_class,
            breakdown={'queued_for_source': queued_count, 'max_queued_per_source': limit, 'job_name': job_name},
            now_ts=ts,
        )
        return False, reason
    return True, None


def _cache_hit_label_zh(cache_hit: str | None) -> str | None:
    if cache_hit == 'session':
        return '對話階段黏著'
    if cache_hit == 'prefix_deep':
        return 'KV-Cache 深層前綴命中'
    if cache_hit == 'prefix_turn':
        return 'KV-Cache 對話前綴命中'
    if cache_hit == 'prefix_system':
        return '系統提示詞前綴命中'
    return None


def _summarize_dispatch_reason(cand: CandidateEval, policy: SchedulerPolicy, service_usage: dict[str, ServiceUsage]) -> str:
    tags: list[str] = []
    params = cand.job.parameters or {}
    if params.get('model_action'):
        return f"模型控制任務優先派送至指定主機 {cand.node_state.node.name}。"
    sla = get_job_sla_class(params)
    if sla != 'standard':
        tags.append(f'SLA={sla}')
    if cand.warm_hit:
        tags.append('常駐模型熱命中')
    elif cand.model_fit == 'cold_fits':
        tags.append('VRAM 充裕冷載入')
    elif cand.model_fit == 'cold_evict':
        tags.append('需置換現有顯存')
    elif cand.model_fit == 'cold_spill':
        tags.append('可能溢出至系統記憶體')
    cache_label = _cache_hit_label_zh(cand.cache_hit)
    if cache_label:
        tags.append(cache_label)
    if cand.circuit_state == 'half_open':
        tags.append('熔斷半開探測')
    if cand.used_fallback:
        tags.append(f'備援降級至 {cand.effective_model}')
    speed_bits: list[str] = []
    if cand.observed_model_tps is not None:
        speed_bits.append(f'{cand.observed_model_tps:.1f} tok/s')
    if cand.observed_model_ttft_ms is not None:
        speed_bits.append(f'TTFT {cand.observed_model_ttft_ms:.0f}ms')
    if speed_bits:
        tags.append(f"算力 {cand.compute_score * 100:.0f}（{' / '.join(speed_bits)}）")
    elif cand.node_state.hardware_compute_rating is not None:
        tags.append(f'算力 {cand.compute_score * 100:.0f}')
    tags.append(f'閒置 {cand.node_state.idle_score * 100:.0f}%')
    if cand.node_state.vram_used_pct is not None:
        tags.append(f'VRAM {cand.node_state.vram_used_pct:.0f}%')
    if cand.node_state.max_temp_c is not None:
        tags.append(f'{cand.node_state.max_temp_c:.0f}°C')
    usage = service_usage.get(cand.job.source)
    if usage and len(service_usage) > 1:
        tags.append(f'公平壓力 {usage.fairness_pressure:.2f}')
    tag_str = '、'.join(tags) if tags else f'模式 {policy.mode}'
    return f"動態排程評分 {cand.score:.2f} 派送至 {cand.node_state.node.name}（{tag_str}）。"


def _summarize_yield_factors(claiming: CandidateEval, preferred: CandidateEval) -> str:
    diffs = [
        (float(preferred.breakdown.get('warm_affinity', 0.0)) - float(claiming.breakdown.get('warm_affinity', 0.0)), '常駐模型／顯存容納較佳'),
        (float(preferred.breakdown.get('cache_affinity', 0.0)) - float(claiming.breakdown.get('cache_affinity', 0.0)), 'KV-Cache／對話黏著命中'),
        (float(preferred.breakdown.get('idle', 0.0)) - float(claiming.breakdown.get('idle', 0.0)), '節點更閒置'),
        (float(preferred.breakdown.get('compute', 0.0)) - float(claiming.breakdown.get('compute', 0.0)), '算力／實測速度更高'),
        (float(preferred.breakdown.get('node_health', 0.0)) - float(claiming.breakdown.get('node_health', 0.0)), '溫控／健康度更佳'),
        (float(preferred.breakdown.get('reliability', 0.0)) - float(claiming.breakdown.get('reliability', 0.0)), '節點穩定度較高'),
        (float(preferred.breakdown.get('preference', 0.0)) - float(claiming.breakdown.get('preference', 0.0)), '偏好指定主機'),
    ]
    reasons = [label for delta, label in sorted(diffs, key=lambda x: -x[0]) if delta >= 0.25][:2]
    return '、'.join(reasons) if reasons else '綜合節點適配度較高'


def _latest_recovery(db, node_id: str) -> Job | None:
    return db.scalar(select(Job).where(
        Job.source == 'scheduler-recovery',
        Job.parameters['target_node_id'].as_string() == node_id,
    ).order_by(desc(Job.created_at), desc(Job.id)).limit(1))


def _schedule_resource_recovery(db, state, queued_jobs, node_states, usage, policy, tier, ts):
    """Create one bounded, host-locked unload job; clients never own recovery state.

    Called only after this host has no runnable job. Native agents advertise the
    cache/model ownership they can safely handle. External Ollama/LM Studio/vLLM
    services without an idle/lifecycle contract are intentionally not evicted.
    """
    node = state.node
    metrics = node.metrics or {}
    support = metrics.get('resource_recovery') or {}
    if (not policy.auto_resource_recovery or not state.ready_slot or state.is_remote
            or node.mode != 'host' or node.auth_password_hash
            or 'resource.recovery' not in (node.capabilities or [])
            or not isinstance(support, dict) or support.get('supported') is not True):
        return None
    # Never clear caches while work (including an external pending queue) is active.
    if state.comfyui_running or state.comfyui_pending or state.max_util_pct is None or state.max_util_pct > 20:
        return None
    previous = _latest_recovery(db, node.id)
    if previous:
        if previous.status in ('queued', *ACTIVE_STATUSES):
            return None
        last_attempt = _ensure_utc(previous.finished_at or previous.created_at)
        if last_attempt and (ts - last_attempt).total_seconds() < policy.recovery_cooldown_s:
            return None
    # The quiet interval starts after the last centrally managed work, or after a
    # blocked request arrived if this host has no work history.
    last_finished = db.scalar(select(Job.finished_at).where(
        Job.node_id == node.id, Job.finished_at.is_not(None),
    ).order_by(desc(Job.finished_at)).limit(1))
    if last_finished and (ts - _ensure_utc(last_finished)).total_seconds() < policy.recovery_idle_s:
        return None
    if any((j.parameters or {}).get('model_action') and
           (j.parameters or {}).get('target_node_id') == node.id for j in queued_jobs):
        return None
    for waiting in sorted(queued_jobs, key=lambda j: (-j.priority, _ensure_utc(j.created_at) or ts)):
        if (waiting.parameters or {}).get('model_action'):
            continue
        evaluation = evaluate_job_on_node(waiting, state, usage, policy, tier, ts)
        if evaluation.blockers or not evaluation.guard_blockers:
            continue
        if not set(evaluation.guard_blockers).intersection({
            'ram_pressure_guard', 'ram_headroom_guard', 'memory_stall_guard',
            'vram_cold_load_guard', 'display_gpu_guard',
        }):
            continue
        if (ts - (_ensure_utc(waiting.created_at) or ts)).total_seconds() < policy.recovery_idle_s:
            continue
        if any(other.node.id != node.id and evaluate_job_on_node(
            waiting, other, usage, policy, tier, ts).runnable for other in node_states.values()):
            continue
        attempts = db.scalar(select(func.count()).select_from(Job).where(
            Job.source == 'scheduler-recovery',
            Job.parameters['recovery_for_job_id'].as_string() == waiting.id,
        ))
        if attempts >= 3:
            continue
        pinned = set()
        controls = db.scalars(select(Job).where(
            Job.node_id == node.id, Job.status == 'completed',
            Job.parameters['model_action'].as_string().in_(('load', 'unload')),
        ).order_by(desc(Job.finished_at), desc(Job.created_at))).all()
        seen = set()
        comfy_reset = False
        for control in controls:
            if control.model == 'comfyui:*' and (control.parameters or {}).get('model_action') == 'unload':
                comfy_reset = True
            if comfy_reset and control.model.startswith('comfyui:'):
                continue
            if control.model not in seen:
                seen.add(control.model)
                if (control.parameters or {}).get('model_action') == 'load':
                    pinned.add(control.model)
        # Only the agent's own llama-server processes and idle ComfyUI cache.
        choices = [m for m in support.get('managed_models', [])
                   if isinstance(m, str) and len(m) <= 100 and m.startswith('lmstudio:') and m != evaluation.effective_model and m not in pinned]
        comfy = metrics.get('comfyui') or {}
        if (support.get('comfyui_cache') is True and comfy.get('queue_status') == 'online'
                and isinstance(comfy.get('running'), list) and not comfy['running']
                and isinstance(comfy.get('pending'), list) and not comfy['pending']
                and not any(m.startswith('comfyui:') for m in pinned)
                and not (waiting.model.startswith('comfyui:') and evaluation.warm_hit)):
            choices.append('comfyui:*')
        # Least recently used model first; clear one target then measure again.
        def last_used(model):
            used = db.scalar(select(Job.finished_at).where(Job.node_id == node.id,
                Job.model == model, Job.finished_at.is_not(None)).order_by(desc(Job.finished_at)).limit(1))
            return _ensure_utc(used) or datetime.min.replace(tzinfo=timezone.utc)
        choices = [m for m in choices if m.split(':', 1)[0] + '.model_control' in (node.capabilities or [])]
        if not choices:
            continue
        model = min(choices, key=lambda m: (last_used(m), m))
        recovery = Job(name='自動調整：釋放閒置模型 ' + model[:95],
            source='scheduler-recovery', model=model, priority=10, created_at=ts,
            parameters={'model_action': 'unload', 'target_node_id': node.id,
                        'resource_recovery': True, 'recovery_for_job_id': waiting.id,
                        'recovery_guards': evaluation.guard_blockers})
        db.add(recovery)
        db.flush()
        reason = f'資源不足，自動釋放閒置模型 {model}；完成後等待新的資源回報再派工。'
        db.add(Event(job_id=waiting.id, message=reason))
        db.add(Event(job_id=recovery.id, message=reason))
        meta = {'resource_recovery': True, 'recovery_for_job_id': waiting.id,
                'guard_blockers': evaluation.guard_blockers}
        _record_decision(db, action='dispatch', policy=policy, job=recovery,
            node_state=state, reason=reason, breakdown=meta, now_ts=ts)
        return recovery, reason, meta
    return None


def select_job_for_claim(
    db,
    claiming_node: Node,
    *,
    now_ts: datetime | None = None,
) -> tuple[Job, str, dict[str, Any]] | None:
    """Select and row-lock the optimal queued job for `claiming_node`.

    Returns (locked_job, event_message, decision_meta) or None if no job should be claimed.
    """
    # Idle agents poll every second; skip the full cluster snapshot (all jobs, 500-job
    # throughput history, per-node evaluation) when there is nothing to dispatch.
    if db.scalar(select(Job.id).where(Job.status == 'queued').limit(1)) is None:
        return None
    ts = now_ts or now()
    policy, _tariff, tariff_tier, node_states, _active_jobs, queued_jobs, service_usage, throughput = _cluster_snapshot(db, ts)
    claiming_state = node_states.get(claiming_node.id)
    if claiming_state is None:
        claiming_state = evaluate_node_state(claiming_node, [], policy, ts, throughput=throughput)
        node_states[claiming_node.id] = claiming_state
        _normalize_cluster_compute_scores(node_states)

    if not claiming_state.ready_slot or not queued_jobs:
        return None

    # Completion is not proof that RAM/VRAM was reclaimed. Require a subsequent
    # heartbeat before considering any more inference or cache adjustments.
    last_recovery = _latest_recovery(db, claiming_node.id)
    if last_recovery and last_recovery.finished_at:
        try:
            sampled_at = _ensure_utc(datetime.fromisoformat(
                (claiming_node.metrics or {}).get('resource_metrics_sampled_at', '')))
        except (ValueError, TypeError):
            sampled_at = None
        if (sampled_at is None or sampled_at <= _ensure_utc(last_recovery.finished_at)
                or (_ensure_utc(claiming_node.last_seen) or ts) <= _ensure_utc(last_recovery.finished_at)):
            return None

    other_ready_states = [
        st for nid, st in node_states.items()
        if nid != claiming_node.id and st.ready_slot
    ]

    runnable_candidates: list[CandidateEval] = []

    for job in queued_jobs:
        params = job.parameters or {}
        is_control = bool(params.get('model_action'))

        # Primary availability check across ALL ready nodes (determines whether fallback is permitted now).
        primary_ready_elsewhere = any(
            (not is_control)
            and (_job_compatible_model_for_node(job, st, allow_fallback=False, throughput=throughput)[0] is not None)
            and evaluate_job_on_node(
                job,
                st,
                service_usage,
                policy,
                tariff_tier,
                ts,
                allow_fallback=False,
                throughput=throughput,
                all_node_states=node_states,
            ).runnable
            for st in other_ready_states
        )
        primary_supported_here = _job_compatible_model_for_node(
            job, claiming_state, allow_fallback=False, throughput=throughput
        )[0] is not None
        allow_fallback_here = (not primary_ready_elsewhere) and (not primary_supported_here)

        cand = evaluate_job_on_node(
            job,
            claiming_state,
            service_usage,
            policy,
            tariff_tier,
            ts,
            allow_fallback=allow_fallback_here,
            throughput=throughput,
            all_node_states=node_states,
        )

        if cand.blockers:
            continue

        if cand.guard_blockers:
            _record_decision(
                db,
                action='defer',
                policy=policy,
                job=job,
                node_state=claiming_state,
                score=cand.score,
                reason=f"因系統保護（{', '.join(cand.guard_blockers)}）暫緩派送至 {claiming_node.name}。",
                breakdown={'guard_blockers': cand.guard_blockers, 'scores': cand.breakdown},
                throttle_s=20,
                now_ts=ts,
            )
            continue

        # Multi-host smart routing: yield if another READY idle host has a materially higher node-fit score within reservation window.
        if (
            not is_control
            and other_ready_states
            and int(policy.route_reservation_s or 0) > 0
            and params.get('target_node_id') != claiming_node.id
        ):
            created_at = _ensure_utc(job.created_at) or ts
            wait_s = max(0.0, (ts - created_at).total_seconds())
            if wait_s < float(policy.route_reservation_s):
                best_other: CandidateEval | None = None
                for other_st in other_ready_states:
                    other_eval = evaluate_job_on_node(
                        job,
                        other_st,
                        service_usage,
                        policy,
                        tariff_tier,
                        ts,
                        allow_fallback=False,
                        throughput=throughput,
                        all_node_states=node_states,
                    )
                    if other_eval.runnable and (best_other is None or other_eval.node_fit_score > best_other.node_fit_score):
                        best_other = other_eval
                if best_other is not None and (best_other.node_fit_score - cand.node_fit_score) >= float(policy.routing_margin):
                    why = _summarize_yield_factors(cand, best_other)
                    _record_decision(
                        db,
                        action='yield',
                        policy=policy,
                        job=job,
                        node_state=best_other.node_state,
                        score=best_other.score,
                        reason=(
                            f"{claiming_node.name}（適配 {cand.node_fit_score:.2f}）讓位給更適合的主機 "
                            f"{best_other.node_state.node.name}（適配 {best_other.node_fit_score:.2f}，{why}）。"
                        ),
                        breakdown={
                            'claiming_node_id': claiming_node.id,
                            'claiming_score': cand.score,
                            'claiming_node_fit': cand.node_fit_score,
                            'preferred_node_id': best_other.node_state.node.id,
                            'preferred_score': best_other.score,
                            'preferred_node_fit': best_other.node_fit_score,
                            'margin': round(best_other.node_fit_score - cand.node_fit_score, 3),
                            'yield_factors': why,
                            'claiming_breakdown': cand.breakdown,
                            'preferred_breakdown': best_other.breakdown,
                        },
                        throttle_s=10,
                        now_ts=ts,
                    )
                    continue

        runnable_candidates.append(cand)

    if not runnable_candidates:
        return _schedule_resource_recovery(db, claiming_state, queued_jobs,
            node_states, service_usage, policy, tariff_tier, ts)

    runnable_candidates.sort(
        key=lambda c: (
            0 if (c.job.parameters or {}).get('model_action') else 1,
            -c.score,
            _ensure_utc(c.job.created_at) or ts,
            c.job.id,
        )
    )

    for cand in runnable_candidates:
        locked = db.scalar(
            select(Job)
            .where(Job.id == cand.job.id, Job.status == 'queued')
            .with_for_update(skip_locked=True)
        )
        if locked is None:
            continue

        if cand.effective_model != locked.model:
            original_model = locked.model
            new_params = dict(locked.parameters or {})
            if cand.used_fallback:
                new_params['original_model'] = original_model
                locked.parameters = new_params
                locked.model = cand.effective_model
                _record_decision(
                    db,
                    action='fallback',
                    policy=policy,
                    job=locked,
                    node_state=claiming_state,
                    score=cand.score,
                    model_override=cand.effective_model,
                    reason=f"主模型 {original_model} 目前無可用閒置主機，自動降級改由 {claiming_node.name} 執行備援模型 {cand.effective_model}。",
                    breakdown={'original_model': original_model, 'fallback_model': cand.effective_model, 'scores': cand.breakdown},
                    now_ts=ts,
                )
            else:
                # Cross-runtime dynamic model candidate routing (e.g. bare model name or auto).
                new_params['routed_from_model'] = original_model
                new_params['dynamic_model_routed'] = True
                locked.parameters = new_params
                locked.model = cand.effective_model

        reason = _summarize_dispatch_reason(cand, policy, service_usage)
        meta = {
            'score': cand.score,
            'node_fit_score': cand.node_fit_score,
            'breakdown': cand.breakdown,
            'warm_hit': cand.warm_hit,
            'model_fit': cand.model_fit,
            'cache_hit': cand.cache_hit,
            'compute_score': cand.compute_score,
            'observed_model_tps': cand.observed_model_tps,
            'observed_model_ttft_ms': cand.observed_model_ttft_ms,
            'circuit_state': cand.circuit_state,
            'idle_score': claiming_state.idle_score,
            'idle_state': claiming_state.idle_state,
            'used_fallback': cand.used_fallback,
            'effective_model': cand.effective_model,
            'policy_mode': policy.mode,
            'node_health': claiming_state.health_score,
            'gpu_util_pct': claiming_state.avg_util_pct,
            'vram_used_pct': claiming_state.vram_used_pct,
            'max_temp_c': claiming_state.max_temp_c,
        }
        _record_decision(
            db,
            action='dispatch',
            policy=policy,
            job=locked,
            node_state=claiming_state,
            score=cand.score,
            model_override=cand.effective_model,
            reason=reason,
            breakdown=meta,
            now_ts=ts,
        )
        return locked, reason, meta

    return None


def _rank_queued_jobs(
    queued_jobs: list[Job],
    node_states: dict[str, NodeState],
    service_usage: dict[str, ServiceUsage],
    policy: SchedulerPolicy,
    tariff_tier: str,
    now_ts: datetime,
    *,
    throughput: ThroughputStats | None = None,
) -> list[dict[str, Any]]:
    """Compute a deterministic cluster-wide ranked dispatch preview for all queued jobs."""
    entries: list[dict[str, Any]] = []
    states_list = list(node_states.values())

    for job in queued_jobs:
        params = job.parameters or {}
        is_control = bool(params.get('model_action'))
        evals: list[CandidateEval] = []
        for st in states_list:
            ev = evaluate_job_on_node(
                job,
                st,
                service_usage,
                policy,
                tariff_tier,
                now_ts,
                allow_fallback=True,
                throughput=throughput,
                all_node_states=node_states,
            )
            evals.append(ev)

        runnable = [e for e in evals if e.runnable]
        compatible = [e for e in evals if 'unsupported_capability' not in e.blockers and 'different_target_node' not in e.blockers]
        guarded_only = [e for e in evals if (not e.blockers) and e.guard_blockers]

        if runnable:
            best = max(runnable, key=lambda e: (e.score, e.node_state.node.name))
            action = 'fallback_ready' if best.used_fallback else 'dispatch_ready'
        elif guarded_only:
            best = max(guarded_only, key=lambda e: (e.score, e.node_state.node.name))
            action = 'deferred'
        elif compatible:
            best = max(compatible, key=lambda e: (e.score, e.node_state.node.name))
            action = 'waiting_slot'
        else:
            # No compatible node at all: compute node-independent base priority score for global ordering.
            created_at = _ensure_utc(job.created_at) or now_ts
            wait_s = max(0.0, (now_ts - created_at).total_seconds())
            sla = get_job_sla_class(params)
            usage = service_usage.get(job.source)
            base = (
                (100.0 if is_control else 0.0)
                + float(policy.weight_priority) * (float(job.priority) + SLA_BASE_BOOST.get(sla, 0.0))
                + float(policy.weight_aging) * (wait_s / max(1.0, float(policy.aging_interval_s)))
                - float(policy.weight_fairness) * (usage.fairness_pressure if usage else 0.0)
            )
            best = None
            action = 'no_compatible_node'
            fallback_score = round(base, 4)

        entries.append({
            'job': job,
            'is_control': is_control,
            'score': best.score if best is not None else fallback_score,
            'best_eval': best,
            'evals': evals,
            'decision_action': action,
        })

    entries.sort(
        key=lambda item: (
            0 if item['is_control'] else 1,
            -item['score'],
            _ensure_utc(item['job'].created_at) or now_ts,
            item['job'].id,
        )
    )
    return entries


def explain_job_scheduling(db, job_id: str, *, now_ts: datetime | None = None) -> dict[str, Any] | None:
    """Build backward-compatible + enriched dynamic scheduling explanation for a single job."""
    ts = now_ts or now()
    job = db.get(Job, job_id)
    if not job:
        return None

    policy, _tariff, tariff_tier, node_states, _active_jobs, queued_jobs, service_usage, throughput = _cluster_snapshot(db, ts)
    ranked = _rank_queued_jobs(queued_jobs, node_states, service_usage, policy, tariff_tier, ts, throughput=throughput)
    rank_ids = [item['job'].id for item in ranked]

    evals = [
        evaluate_job_on_node(
            job,
            st,
            service_usage,
            policy,
            tariff_tier,
            ts,
            allow_fallback=True,
            throughput=throughput,
            all_node_states=node_states,
        )
        for st in node_states.values()
    ]
    runnable = [e for e in evals if e.runnable]
    best_ready = max(runnable, key=lambda e: e.score) if runnable else None
    guarded_only = [e for e in evals if (not e.blockers) and e.guard_blockers]

    candidates = []
    for ev in evals:
        all_blockers = list(ev.blockers) + list(ev.guard_blockers)
        candidates.append({
            'node_id': ev.node_state.node.id,
            'name': ev.node_state.node.name,
            'ready': ev.runnable,
            'blockers': all_blockers,
            'holders': [
                {'id': h.id, 'name': h.name, 'source': h.source, 'status': h.status}
                for h in ev.node_state.holders
            ],
            'score': ev.score,
            'node_fit_score': ev.node_fit_score,
            'warm_hit': ev.warm_hit,
            'model_fit': ev.model_fit,
            'cache_hit': ev.cache_hit,
            'compute_score': ev.compute_score,
            'observed_model_tps': ev.observed_model_tps,
            'observed_model_ttft_ms': ev.observed_model_ttft_ms,
            'circuit_state': ev.circuit_state,
            'idle_score': ev.node_state.idle_score,
            'idle_state': ev.node_state.idle_state,
            'health_score': ev.node_state.health_score,
            'vram_used_pct': ev.node_state.vram_used_pct,
            'max_temp_c': ev.node_state.max_temp_c,
            'recommended': bool(best_ready and best_ready.node_state.node.id == ev.node_state.node.id),
            'effective_model': ev.effective_model,
            'used_fallback': ev.used_fallback,
            'score_breakdown': ev.breakdown,
        })

    candidates.sort(key=lambda c: (0 if c['recommended'] else 1, 0 if c['ready'] else 1, -(c['score'] or -999), c['name']))

    compatible = [n for n in candidates if 'unsupported_capability' not in n['blockers']]
    if job.status == 'queued':
        if not compatible:
            reason, summary = 'no_compatible_node', '尚無支援此能力的主機，請啟動或接入對應 Agent。'
            decision_action = 'no_compatible_node'
        elif best_ready is not None:
            reason = 'awaiting_dispatch'
            warm_note = '（常駐模型熱命中）' if best_ready.warm_hit else ''
            summary = f"動態排程推薦派送至 {best_ready.node_state.node.name}{warm_note}（評分 {best_ready.score:.2f}），等待 Agent 輪詢。"
            decision_action = 'fallback_ready' if best_ready.used_fallback else 'dispatch_ready'
        elif guarded_only:
            guards = sorted({g for e in guarded_only for g in e.guard_blockers})
            reason = 'nodes_blocked'
            summary = f"有空閒主機但觸發系統保護條件（{'、'.join(guards)}），任務目前自動暫緩。"
            decision_action = 'deferred'
        else:
            reason, summary = 'nodes_blocked', '符合能力的主機目前無法接單，請查看各主機的阻擋原因。'
            decision_action = 'waiting_slot'
    elif job.status == 'unknown':
        reason, summary, decision_action = 'execution_unconfirmed', '原執行租約已逾時，尚未確認停止；保留主機工作槽，不會自動重派。', 'unknown'
    elif job.status == 'cancelling':
        reason, summary, decision_action = 'awaiting_cancel_ack', '取消請求已保存，等待 Agent 確認停止後釋放工作槽。', 'cancelling'
    elif job.status == 'running':
        reason, summary, decision_action = 'executing', f'任務正在 {job.node_id} 執行。', 'running'
    else:
        reason, summary, decision_action = 'terminal', '任務已結束，沒有等待排程。', 'terminal'

    usage = service_usage.get(job.source)
    return {
        'job_id': job.id,
        'status': job.status,
        'source': job.source,
        'sla_class': get_job_sla_class(job.parameters),
        'reason': reason,
        'decision_action': decision_action,
        'summary': summary,
        'queue_rank': rank_ids.index(job.id) + 1 if job.id in rank_ids else None,
        'queue_size': len(rank_ids),
        'recommended_node_id': best_ready.node_state.node.id if best_ready else None,
        'recommended_score': best_ready.score if best_ready else None,
        'candidates': candidates,
        'fairness': (
            {
                'source': usage.source,
                'weight': usage.weight,
                'active_jobs': usage.active_jobs,
                'queued_jobs': usage.queued_jobs,
                'recent_compute_s': usage.recent_compute_s,
                'fairness_pressure': usage.fairness_pressure,
            }
            if usage
            else None
        ),
        'policy': f'dynamic_{policy.mode}',
        'policy_mode': policy.mode,
        'tariff_tier': tariff_tier,
        'note': '排序位置與評分為即時叢集狀態快照；多主機環境會動態綜合常駐模型熱命中、節點閒置度、硬體與實測算力及健康度選擇主機。',
    }


def _expand_simulation_model_candidates(model: str, node_states: dict[str, NodeState]) -> list[str]:
    """Expand 'auto' or bare model names into matching cluster LLM candidates for dynamic simulation."""
    req = (model or '').strip()
    if not req:
        return []
    all_llm: list[str] = []
    seen: set[str] = set()
    by_norm: dict[str, list[str]] = {}
    for st in node_states.values():
        if not st.online or st.maintenance:
            continue
        caps = set(st.node.capabilities or [])
        for entry in (st.node.model_catalog or []):
            if not isinstance(entry, dict):
                continue
            mid = entry.get('id')
            if not isinstance(mid, str) or not mid or mid not in caps:
                continue
            if entry.get('model_type', 'llm') != 'llm' or entry.get('runtime') not in ('ollama', 'lmstudio', 'vllm', 'llamacpp'):
                continue
            if mid not in seen:
                seen.add(mid)
                all_llm.append(mid)
            for alias in (entry.get('name'), entry.get('runtime_model'), normalize_model_key(mid)):
                if isinstance(alias, str) and alias.strip():
                    k = alias.strip().lower()
                    bucket = by_norm.setdefault(k, [])
                    if mid not in bucket:
                        bucket.append(mid)
    if req.lower() == 'auto':
        return all_llm
    if req in seen:
        return [req]
    matched = by_norm.get(req.lower()) or by_norm.get(normalize_model_key(req))
    return matched if matched else [req]


def simulate_dispatch(
    db,
    *,
    model: str,
    source: str = 'simulator',
    priority: int = 0,
    max_tokens: int = 256,
    sla_class: str = 'standard',
    deadline_seconds: int | None = None,
    preferred_node_id: str | None = None,
    fallback_models: list[str] | None = None,
    allow_defer: bool | None = None,
    session_id: str | None = None,
    prompt_prefix: str | None = None,
    now_ts: datetime | None = None,
) -> dict[str, Any]:
    """Dry-run what the dynamic scheduler would decide right now for a hypothetical request."""
    ts = now_ts or now()
    policy, _tariff, tariff_tier, node_states, _active_jobs, queued_jobs, service_usage, throughput = _cluster_snapshot(db, ts)

    expanded_candidates = _expand_simulation_model_candidates(model, node_states)
    primary_model = expanded_candidates[0] if expanded_candidates else model

    params: dict[str, Any] = {'prompt': (prompt_prefix or '(simulation)'), 'max_tokens': max_tokens}
    if session_id and session_id.strip():
        params['session_id'] = session_id.strip()
    if len(expanded_candidates) > 1 or primary_model != model:
        params['candidate_models'] = expanded_candidates
        params['requested_model'] = model
    if sla_class:
        params['sla_class'] = sla_class
    if deadline_seconds is not None:
        params['deadline_seconds'] = deadline_seconds
    if preferred_node_id:
        params['preferred_node_id'] = preferred_node_id
    if fallback_models:
        params['fallback_models'] = fallback_models
    if allow_defer is not None:
        params['allow_defer'] = allow_defer

    fake_job = Job(
        id='00000000-0000-0000-0000-000000000000',
        name='Dry-Run Simulation',
        source=source,
        model=primary_model,
        priority=priority,
        steps=20,
        parameters=params,
        status='queued',
        created_at=ts,
    )

    # Check admission quota without mutating DB
    limit = int(policy.max_queued_per_source or 0)
    queued_for_source = sum(1 for j in queued_jobs if j.source == source)
    admission_allowed = not (limit > 0 and queued_for_source >= limit)

    evals = [
        evaluate_job_on_node(
            fake_job,
            st,
            service_usage,
            policy,
            tariff_tier,
            ts,
            allow_fallback=True,
            throughput=throughput,
            all_node_states=node_states,
        )
        for st in node_states.values()
    ]
    runnable = [e for e in evals if e.runnable]
    guarded_only = [e for e in evals if (not e.blockers) and e.guard_blockers]
    compatible = [e for e in evals if 'unsupported_capability' not in e.blockers]
    best = max(runnable, key=lambda e: e.score) if runnable else None

    if not admission_allowed:
        decision_action = 'reject_quota'
        summary = f'服務 {source} 排隊數已達上限（{queued_for_source}/{limit}），此請求將被限流拒絕（HTTP 429）。'
    elif best is not None:
        decision_action = 'fallback_dispatch' if best.used_fallback else 'dispatch'
        summary = _summarize_dispatch_reason(best, policy, service_usage)
    elif guarded_only:
        guards = sorted({g for e in guarded_only for g in e.guard_blockers})
        decision_action = 'defer'
        summary = f"請求將入列暫緩，因候選主機觸發保護條件：{', '.join(guards)}。"
    elif compatible:
        decision_action = 'queue_wait'
        summary = '請求將入列排隊，待相容主機釋放工作槽後依動態分數派送。'
    else:
        decision_action = 'no_compatible_node'
        summary = '目前沒有支援此模型或備援模型的在線主機。'

    ranked_candidates = sorted(
        evals,
        key=lambda e: (0 if e.runnable else 1, -e.score, e.node_state.node.name),
    )

    return {
        'generated_at': ts.isoformat(),
        'policy_mode': policy.mode,
        'tariff_tier': tariff_tier,
        'admission_allowed': admission_allowed,
        'decision_action': decision_action,
        'summary': summary,
        'selected_node_id': best.node_state.node.id if (admission_allowed and best) else None,
        'selected_node_name': best.node_state.node.name if (admission_allowed and best) else None,
        'selected_model': best.effective_model if (admission_allowed and best) else primary_model,
        'used_fallback': bool(best and best.used_fallback),
        'selected_score': best.score if best else None,
        'candidates': [
            {
                'node_id': e.node_state.node.id,
                'node_name': e.node_state.node.name,
                'runnable': e.runnable,
                'recommended': bool(best and best.node_state.node.id == e.node_state.node.id),
                'effective_model': e.effective_model,
                'used_fallback': e.used_fallback,
                'warm_hit': e.warm_hit,
                'model_fit': e.model_fit,
                'cache_hit': e.cache_hit,
                'score': e.score,
                'node_fit_score': e.node_fit_score,
                'compute_score': e.compute_score,
                'observed_model_tps': e.observed_model_tps,
                'observed_model_ttft_ms': e.observed_model_ttft_ms,
                'circuit_state': e.circuit_state,
                'idle_score': e.node_state.idle_score,
                'idle_state': e.node_state.idle_state,
                'health_score': e.node_state.health_score,
                'vram_used_pct': e.node_state.vram_used_pct,
                'max_temp_c': e.node_state.max_temp_c,
                'avg_util_pct': e.node_state.avg_util_pct,
                'blockers': list(e.blockers) + list(e.guard_blockers),
                'breakdown': e.breakdown,
            }
            for e in ranked_candidates
        ],
    }


def build_scheduler_state(db, *, decision_limit: int = 30, now_ts: datetime | None = None) -> dict[str, Any]:
    """Return full live cluster state, fairness table, ranked queue plan, and recent decisions."""
    ts = now_ts or now()
    policy, tariff, tariff_tier, node_states, active_jobs, queued_jobs, service_usage, throughput = _cluster_snapshot(db, ts)
    current_rate, _, _ = rate_at_timestamp(ts, tariff)
    ranked = _rank_queued_jobs(queued_jobs, node_states, service_usage, policy, tariff_tier, ts, throughput=throughput)

    recent_decisions = db.scalars(
        select(SchedulerDecision)
        .order_by(desc(SchedulerDecision.recorded_at), desc(SchedulerDecision.id))
        .limit(max(1, min(decision_limit, 200)))
    ).all()

    nodes_out = []
    for st in node_states.values():
        nodes_out.append({
            'node_id': st.node.id,
            'name': st.node.name,
            'mode': st.node.mode,
            'online': st.online,
            'maintenance': st.maintenance,
            'ready_slot': st.ready_slot,
            'default_runtime': st.node.default_runtime,
            'gpu_count': st.gpu_count,
            'primary_gpu_name': st.primary_gpu_name,
            'avg_util_pct': st.avg_util_pct,
            'max_util_pct': st.max_util_pct,
            'max_temp_c': st.max_temp_c,
            'vram_used_pct': st.vram_used_pct,
            'free_vram_mb': st.free_vram_mb,
            'total_vram_mb': st.total_vram_mb,
            'power_w': st.power_w,
            'comfyui_running': st.comfyui_running,
            'comfyui_pending': st.comfyui_pending,
            'external_gpu_vram_mb': st.external_gpu_vram_mb,
            'warm_models': sorted(st.warm_models),
            'health_score': st.health_score,
            'compute_score': st.compute_score,
            'compute_source': st.compute_source,
            'hardware_compute_rating': st.hardware_compute_rating,
            'observed_tps': st.observed_tps,
            'observed_tps_samples': st.observed_tps_samples,
            'observed_ttft_ms': st.observed_ttft_ms,
            'observed_ttft_samples': st.observed_ttft_samples,
            'idle_score': st.idle_score,
            'idle_state': st.idle_state,
            'idle_seconds': st.idle_seconds,
            'circuit_state': st.circuit_state,
            'consecutive_failures': st.consecutive_failures,
            'circuit_cooldown_remaining_s': st.circuit_cooldown_remaining_s,
            'thermal_hard_blocked': st.thermal_hard_blocked,
            'vram_pressure_high': st.vram_pressure_high,
            'ram_available_gb': st.ram_available_gb,
            'ram_used_pct': st.ram_used_pct,
            'memory_psi_some_avg10': st.memory_psi_some_avg10,
            'resource_guard_blockers': st.resource_guard_blockers,
            'resource_recovery_supported': 'resource.recovery' in (st.node.capabilities or []),
            'health_notes': st.health_notes,
            'active_holders': [
                {'id': h.id, 'name': h.name, 'source': h.source, 'model': h.model, 'status': h.status}
                for h in st.holders
            ],
        })

    services_out = [
        {
            'source': u.source,
            'weight': u.weight,
            'active_jobs': u.active_jobs,
            'queued_jobs': u.queued_jobs,
            'recent_completed_jobs': u.recent_completed_jobs,
            'recent_compute_s': u.recent_compute_s,
            'weighted_load': u.weighted_load,
            'fairness_pressure': u.fairness_pressure,
        }
        for u in sorted(service_usage.values(), key=lambda x: (-x.active_jobs, -x.queued_jobs, -x.recent_compute_s, x.source))
    ]

    queue_plan = []
    for idx, item in enumerate(ranked, start=1):
        j: Job = item['job']
        best: CandidateEval | None = item['best_eval']
        created_at = _ensure_utc(j.created_at) or ts
        queue_plan.append({
            'rank': idx,
            'job_id': j.id,
            'name': j.name,
            'source': j.source,
            'model': j.model,
            'effective_model': best.effective_model if best else j.model,
            'used_fallback': bool(best and best.used_fallback),
            'priority': j.priority,
            'sla_class': get_job_sla_class(j.parameters),
            'wait_seconds': round(max(0.0, (ts - created_at).total_seconds()), 1),
            'deadline_seconds': (j.parameters or {}).get('deadline_seconds'),
            'decision_action': item['decision_action'],
            'recommended_node_id': best.node_state.node.id if best else None,
            'recommended_node_name': best.node_state.node.name if best else None,
            'warm_hit': bool(best and best.warm_hit),
            'model_fit': best.model_fit if best else None,
            'cache_hit': best.cache_hit if best else None,
            'score': item['score'],
            'node_fit_score': best.node_fit_score if best else None,
            'breakdown': best.breakdown if best else {},
            'blockers': (list(best.blockers) + list(best.guard_blockers)) if best else ['no_compatible_node'],
        })

    return {
        'generated_at': ts.isoformat(),
        'policy': serialize_policy(policy),
        'cluster': {
            'total_nodes': len(nodes_out),
            'online_nodes': sum(1 for n in nodes_out if n['online'] and not n['maintenance']),
            'ready_nodes': sum(1 for n in nodes_out if n['ready_slot']),
            'active_jobs': len(active_jobs),
            'queued_jobs': len(queued_jobs),
            'active_services': len(services_out),
            'tariff_tier': tariff_tier,
            'current_rate': round(current_rate, 4),
            'currency': tariff.currency,
        },
        'nodes': nodes_out,
        'services': services_out,
        'queue_plan': queue_plan,
        'recent_decisions': [_encode(d) for d in recent_decisions],
    }
