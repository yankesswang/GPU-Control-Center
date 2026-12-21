"""Policy presets, SLA classes and shared numeric/time helpers."""
from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import inspect, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from ..models import SchedulerPolicy, now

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


def get_or_create_policy(db, for_update: bool = False) -> SchedulerPolicy:
    stmt = select(SchedulerPolicy).where(SchedulerPolicy.id == 'default')
    if for_update:
        stmt = stmt.with_for_update()
    policy = db.scalar(stmt)
    if policy is None:
        dialect = db.bind.dialect.name if db.bind is not None else 'postgresql'
        insert_fn = sqlite_insert if dialect == 'sqlite' else pg_insert
        db.execute(
            insert_fn(SchedulerPolicy)
            .values(id='default', updated_at=now())
            .on_conflict_do_nothing(index_elements=['id'])
        )
        policy = db.scalar(stmt)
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


BAND_LOW, BAND_NORMAL, BAND_HIGH = 0, 1, 2
BAND_NAMES = {BAND_LOW: 'low', BAND_NORMAL: 'normal', BAND_HIGH: 'high'}


def priority_band(priority: int | None) -> int:
    """Strict ordering tier taken from the job's priority alone: 8-10 high, 4-7 normal, 0-3 low."""
    p = int(priority or 0)
    if p >= 8:
        return BAND_HIGH
    if p >= 4:
        return BAND_NORMAL
    return BAND_LOW


def effective_band(job, now_ts: datetime, policy: SchedulerPolicy) -> int:
    """Band used for queue ordering. A low job that has waited long enough is promoted once,
    never above normal, so high-priority work always stays ahead."""
    if not getattr(policy, 'strict_priority_bands', True):
        return BAND_LOW
    band = priority_band(job.priority)
    promote_after = getattr(policy, 'band_promote_after_s', 0) or 0
    if band == BAND_LOW and promote_after > 0:
        created = _ensure_utc(job.created_at)
        if created is not None and (now_ts - created).total_seconds() >= promote_after:
            return BAND_NORMAL
    return band


def get_job_allow_defer(params: dict[str, Any] | None) -> bool:
    p = params or {}
    if isinstance(p.get('allow_defer'), bool):
        return p['allow_defer']
    return get_job_sla_class(p) in ('batch', 'background')
