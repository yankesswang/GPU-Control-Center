"""Electricity telemetry ingestion, Time-of-Use pricing, statistical analytics & bill reconciliation."""
from __future__ import annotations

import csv
import io
import math
import os
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from typing import Any

from sqlalchemy import delete, desc, func, inspect, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from .host_telemetry import host_telemetry
from .models import (
    DEFAULT_TIERED_RATES,
    DEFAULT_TOU_SCHEDULE,
    ElectricityBill,
    Job,
    Node,
    PowerSample,
    TariffSetting,
    now,
)
from .node_status import compute_node_status

RANGE_SPECS: dict[str, tuple[timedelta | None, int]] = {
    # range_key: (lookback_delta, bucket_seconds)
    '1h': (timedelta(hours=1), 120),        # 2-minute buckets (~30 points)
    '6h': (timedelta(hours=6), 600),        # 10-minute buckets (~36 points)
    '24h': (timedelta(hours=24), 1800),     # 30-minute buckets (~48 points)
    '7d': (timedelta(days=7), 10800),       # 3-hour buckets (~56 points)
    '30d': (timedelta(days=30), 86400),     # 1-day buckets (~30 points)
    '90d': (timedelta(days=90), 86400),     # 1-day buckets (~90 points)
    'all': (None, 86400),                   # adaptive later
}

MAX_SAMPLE_INTERVAL_S = 30.0
DEFAULT_SAMPLE_INTERVAL_S = 4.0
IDLE_UTIL_THRESHOLD = 5.0

# Reference cloud API prices (USD) for the self-hosted vs. cloud savings estimate, from the
# providers' official pricing pages, standard tier, short context, no caching or batch discount.
# Checked 2026-12-18. The operator picks one in the tariff dialog and can edit every rate.
# Anthropic has no embedding or image API, so its presets use OpenAI's for those two.
CLOUD_REF_PRICES_CHECKED = '2026-12-18'
CLOUD_REF_PRESETS: dict[str, dict[str, Any]] = {
    'openai_frontier': {
        'id': 'openai_frontier', 'provider': 'OpenAI',
        'name_zh': 'OpenAI 旗艦（GPT-6.3 Astra）', 'name_en': 'OpenAI flagship (GPT-6.3 Astra)',
        'description_zh': 'LLM GPT-6.3 Astra；Embedding text-embedding-3-large；生圖 GPT-Image-2 中畫質 1024²',
        'description_en': 'LLM GPT-6.3 Astra; embedding text-embedding-3-large; image GPT-Image-2 medium 1024²',
        'input_usd_per_1m': 8.0, 'output_usd_per_1m': 40.0, 'embed_usd_per_1m': 0.13, 'image_usd_each': 0.053,
    },
    'openai_mid': {
        'id': 'openai_mid', 'provider': 'OpenAI',
        'name_zh': 'OpenAI 中階（GPT-6.2 Sol）', 'name_en': 'OpenAI mid-tier (GPT-6.2 Sol)',
        'description_zh': 'LLM GPT-6.2 Sol；Embedding text-embedding-3-small；生圖 GPT-Image-2 中畫質 1024²',
        'description_en': 'LLM GPT-6.2 Sol; embedding text-embedding-3-small; image GPT-Image-2 medium 1024²',
        'input_usd_per_1m': 2.0, 'output_usd_per_1m': 10.0, 'embed_usd_per_1m': 0.02, 'image_usd_each': 0.053,
    },
    'openai_small': {
        'id': 'openai_small', 'provider': 'OpenAI',
        'name_zh': 'OpenAI 小模型（GPT-6 Luna）', 'name_en': 'OpenAI small (GPT-6 Luna)',
        'description_zh': 'LLM GPT-6 Luna；Embedding text-embedding-3-small；生圖 GPT-Image-2 低畫質 1024²',
        'description_en': 'LLM GPT-6 Luna; embedding text-embedding-3-small; image GPT-Image-2 low 1024²',
        'input_usd_per_1m': 0.10, 'output_usd_per_1m': 0.50, 'embed_usd_per_1m': 0.02, 'image_usd_each': 0.006,
    },
    'anthropic_opus': {
        'id': 'anthropic_opus', 'provider': 'Anthropic',
        'name_zh': 'Anthropic Claude Opus 5.5', 'name_en': 'Anthropic Claude Opus 5.5',
        'description_zh': 'LLM Claude Opus 5.5；Anthropic 無 Embedding／生圖 API，沿用 OpenAI 中階價格',
        'description_en': 'LLM Claude Opus 5.5; no Anthropic embedding/image API, OpenAI mid-tier rates used',
        'input_usd_per_1m': 4.0, 'output_usd_per_1m': 20.0, 'embed_usd_per_1m': 0.02, 'image_usd_each': 0.053,
    },
    'anthropic_sonnet': {
        'id': 'anthropic_sonnet', 'provider': 'Anthropic',
        'name_zh': 'Anthropic Claude Sonnet 5.5', 'name_en': 'Anthropic Claude Sonnet 5.5',
        'description_zh': 'LLM Claude Sonnet 5.5；Anthropic 無 Embedding／生圖 API，沿用 OpenAI 中階價格',
        'description_en': 'LLM Claude Sonnet 5.5; no Anthropic embedding/image API, OpenAI mid-tier rates used',
        'input_usd_per_1m': 2.0, 'output_usd_per_1m': 10.0, 'embed_usd_per_1m': 0.02, 'image_usd_each': 0.053,
    },
    'anthropic_haiku': {
        'id': 'anthropic_haiku', 'provider': 'Anthropic',
        'name_zh': 'Anthropic Claude Haiku 5.5', 'name_en': 'Anthropic Claude Haiku 5.5',
        'description_zh': 'LLM Claude Haiku 5.5（提示 ≤100K tokens）；Embedding／生圖沿用 OpenAI 小模型價格',
        'description_en': 'LLM Claude Haiku 5.5 (prompts ≤100K tokens); embedding/image at OpenAI small rates',
        'input_usd_per_1m': 0.10, 'output_usd_per_1m': 0.50, 'embed_usd_per_1m': 0.02, 'image_usd_each': 0.006,
    },
    'google_pro': {
        'id': 'google_pro', 'provider': 'Google',
        'name_zh': 'Google Gemini 3.1 Pro', 'name_en': 'Google Gemini 3.1 Pro',
        'description_zh': 'LLM Gemini 3.1 Pro Preview（提示 ≤200K）；Embedding gemini-embedding-2；生圖 Gemini 3 Pro Image 1K',
        'description_en': 'LLM Gemini 3.1 Pro Preview (prompts ≤200K); embedding gemini-embedding-2; image Gemini 3 Pro Image 1K',
        'input_usd_per_1m': 2.0, 'output_usd_per_1m': 12.0, 'embed_usd_per_1m': 0.20, 'image_usd_each': 0.134,
    },
    'google_flash': {
        'id': 'google_flash', 'provider': 'Google',
        'name_zh': 'Google Gemini 3.8 Flash', 'name_en': 'Google Gemini 3.8 Flash',
        'description_zh': 'LLM Gemini 3.8 Flash（2026-12-31 前價格，2027-01-01 起調為 $1.50／$7.50）；Embedding gemini-embedding-2；生圖 Nano Banana 3 1K',
        'description_en': 'LLM Gemini 3.8 Flash (price through 2026-12-31; $1.50/$7.50 from 2027-01-01); embedding gemini-embedding-2; image Nano Banana 3 1K',
        'input_usd_per_1m': 0.75, 'output_usd_per_1m': 3.75, 'embed_usd_per_1m': 0.20, 'image_usd_each': 0.0336,
    },
}
DEFAULT_CLOUD_REF_PRESET = 'openai_mid'
CLOUD_REF_RATE_FIELDS = {
    'input_usd_per_1m': 'cloud_ref_input_usd_per_1m',
    'output_usd_per_1m': 'cloud_ref_output_usd_per_1m',
    'embed_usd_per_1m': 'cloud_ref_embed_usd_per_1m',
    'image_usd_each': 'cloud_ref_image_usd_each',
}

# Local currency per USD when the operator has not set cloud_ref_fx_rate.
_DEFAULT_CLOUD_FX_TO_USD: dict[str, float] = {
    'USD': 1.0,
    'TWD': 32.0,
    'EUR': 0.92,
    'GBP': 0.79,
    'JPY': 150.0,
    'CNY': 7.25,
    'CAD': 1.38,
    'AUD': 1.54,
    'KRW': 1380.0,
    'SGD': 1.34,
    'HKD': 7.80,
}


def list_cloud_ref_presets() -> list[dict[str, Any]]:
    return [dict(v, checked=CLOUD_REF_PRICES_CHECKED) for v in CLOUD_REF_PRESETS.values()]


def _positive_or(value: Any, default: float) -> float:
    try:
        val = float(value)
    except (TypeError, ValueError):
        return default
    return val if math.isfinite(val) and val >= 0 else default


def _compute_cloud_savings(
    db,
    tariff: TariffSetting,
    *,
    start_utc: datetime | None,
    node_id: str | None,
    include_simulated: bool,
    electricity_cost: float,
) -> dict[str, Any]:
    """Compare completed local inference workloads against the tariff's cloud API reference rates."""
    defaults = CLOUD_REF_PRESETS[DEFAULT_CLOUD_REF_PRESET]
    input_usd_per_1m = _positive_or(tariff.cloud_ref_input_usd_per_1m, defaults['input_usd_per_1m'])
    output_usd_per_1m = _positive_or(tariff.cloud_ref_output_usd_per_1m, defaults['output_usd_per_1m'])
    embed_usd_per_1m = _positive_or(tariff.cloud_ref_embed_usd_per_1m, defaults['embed_usd_per_1m'])
    image_usd_each = _positive_or(tariff.cloud_ref_image_usd_each, defaults['image_usd_each'])

    cur = (tariff.currency or 'USD').upper()
    fx_rate = _positive_or(tariff.cloud_ref_fx_rate, 0.0)
    fx_auto = fx_rate <= 0
    if fx_auto:
        fx_rate = _DEFAULT_CLOUD_FX_TO_USD.get(cur, 1.0)
    preset_id = tariff.cloud_ref_preset or 'custom'
    preset = CLOUD_REF_PRESETS.get(preset_id)
    if preset is not None and any(
        abs(float(getattr(tariff, column) or 0.0) - float(preset[key])) > 1e-9
        for key, column in CLOUD_REF_RATE_FIELDS.items()
    ):
        preset_id, preset = 'custom', None

    # jobs.parameters/result are `json` (not jsonb) and hold whole prompts and outputs
    # (hundreds of MB a day), so never load the rows: json_to_record parses each result
    # once and returns only the keys used here, and maintenance jobs (model_action is set
    # for loads, unloads, storage deletes and resource recovery) are excluded through the
    # ix_jobs_param_model_action expression index instead of reading parameters.
    where = ["j.status = 'completed'", 'j.id NOT IN (SELECT id FROM jobs WHERE (parameters ->> \'model_action\') IS NOT NULL)']
    bind: dict[str, Any] = {}
    if start_utc is not None:
        where.append('COALESCE(j.finished_at, j.created_at) >= :start_utc')
        bind['start_utc'] = start_utc
    if node_id:
        where.append('j.node_id = :node_id')
        bind['node_id'] = node_id
    q = text(
        "SELECT j.model, r.simulated, r.task_type, r.model_action, r.resource_recovery,"
        " CASE WHEN json_typeof(r.images) = 'array' THEN json_array_length(r.images) ELSE 0 END AS image_count,"
        " json_typeof(r.embeddings) = 'array' AS has_embeddings,"
        " json_typeof(r.text) = 'string' AS has_text,"
        " r.completion_tokens, r.tokens_generated, r.prompt_tokens, r.total_tokens"
        " FROM jobs j CROSS JOIN LATERAL json_to_record("
        "   CASE WHEN json_typeof(j.result) = 'object' THEN j.result ELSE '{}'::json END"
        " ) AS r(simulated json, task_type json, model_action json, resource_recovery json, images json,"
        "        embeddings json, text json, completion_tokens json, tokens_generated json,"
        "        prompt_tokens json, total_tokens json)"
        " WHERE " + ' AND '.join(where)
    )

    llm_jobs = 0
    embedding_jobs = 0
    image_jobs = 0
    prompt_tokens = 0
    completion_tokens = 0
    embedding_tokens = 0
    images_generated = 0

    for row in db.execute(q, bind).mappings():
        result = {
            key: row[key] for key in (
                'simulated', 'task_type', 'model_action', 'resource_recovery',
                'completion_tokens', 'tokens_generated', 'prompt_tokens', 'total_tokens',
            )
        }
        if result['model_action'] or result['resource_recovery']:
            continue
        if (row['model'] == 'demo.progress' or bool(result.get('simulated'))) and not include_simulated:
            continue

        task_type = str(result.get('task_type') or ('embedding' if row['has_embeddings'] else ''))
        image_count = int(row['image_count'] or 0)
        if image_count > 0:
            image_jobs += 1
            images_generated += image_count
            continue

        if task_type == 'embedding':
            embedding_jobs += 1
            raw_et = result.get('prompt_tokens') or result.get('total_tokens') or 0
            if isinstance(raw_et, (int, float)) and not isinstance(raw_et, bool) and raw_et > 0:
                embedding_tokens += int(raw_et)
            continue

        raw_ct = result.get('completion_tokens')
        if not isinstance(raw_ct, (int, float)) or isinstance(raw_ct, bool):
            raw_ct = result.get('tokens_generated')
        raw_pt = result.get('prompt_tokens')
        ct = int(raw_ct) if isinstance(raw_ct, (int, float)) and not isinstance(raw_ct, bool) and raw_ct > 0 else 0
        pt = int(raw_pt) if isinstance(raw_pt, (int, float)) and not isinstance(raw_pt, bool) and raw_pt > 0 else 0
        if ct > 0 or pt > 0 or row['has_text']:
            llm_jobs += 1
            prompt_tokens += pt
            completion_tokens += ct

    llm_input_usd = (prompt_tokens / 1_000_000.0) * input_usd_per_1m
    llm_output_usd = (completion_tokens / 1_000_000.0) * output_usd_per_1m
    embed_usd = (embedding_tokens / 1_000_000.0) * embed_usd_per_1m
    image_usd = images_generated * image_usd_each
    cloud_equiv_usd = llm_input_usd + llm_output_usd + embed_usd + image_usd
    cloud_equiv_local = cloud_equiv_usd * fx_rate

    net_savings = cloud_equiv_local - electricity_cost
    savings_pct = round((net_savings / cloud_equiv_local) * 100.0, 1) if cloud_equiv_local > 0 else None
    roi_multiple = round(cloud_equiv_local / electricity_cost, 1) if (electricity_cost > 0 and cloud_equiv_local > 0) else None
    total_workloads = llm_jobs + embedding_jobs + image_jobs

    return {
        'currency': cur,
        'fx_rate_per_usd': round(fx_rate, 4),
        'total_workloads': total_workloads,
        'llm_jobs': llm_jobs,
        'embedding_jobs': embedding_jobs,
        'image_jobs': image_jobs,
        'prompt_tokens': prompt_tokens,
        'completion_tokens': completion_tokens,
        'total_tokens': prompt_tokens + completion_tokens,
        'embedding_tokens': embedding_tokens,
        'images_generated': images_generated,
        'cloud_equivalent_usd': round(cloud_equiv_usd, 4),
        'cloud_equivalent_cost': round(cloud_equiv_local, 3),
        'electricity_cost': round(electricity_cost, 3),
        'net_savings': round(net_savings, 3),
        'savings_pct': savings_pct,
        'roi_multiple': roi_multiple,
        'breakdown': {
            'llm_input_cost': round(llm_input_usd * fx_rate, 4),
            'llm_output_cost': round(llm_output_usd * fx_rate, 4),
            'embedding_cost': round(embed_usd * fx_rate, 4),
            'image_cost': round(image_usd * fx_rate, 4),
        },
        'reference_preset': preset_id,
        'reference_name_zh': preset['name_zh'] if preset else '自訂價格',
        'reference_name_en': preset['name_en'] if preset else 'Custom rates',
        'reference_checked': CLOUD_REF_PRICES_CHECKED if preset else None,
        'fx_rate_auto': fx_auto,
        'reference_rates_usd': {
            'llm_input_per_1m': input_usd_per_1m,
            'llm_output_per_1m': output_usd_per_1m,
            'embedding_per_1m': embed_usd_per_1m,
            'image_each': image_usd_each,
        },
        'estimated': True,
    }

TIER_SEVERITY = {'off_peak': 0, 'mid_peak': 1, 'peak': 2}

VALID_TARIFF_MODES = frozenset({'flat', 'tiered', 'tou_tw', 'tou_custom', 'tou_3tier'})

TARIFF_PRESETS: dict[str, dict[str, Any]] = {
    'tw_tiered': {
        'id': 'tw_tiered',
        'region': 'TW',
        'name_zh': '台灣・台電住宅累進',
        'name_en': 'Taiwan · Taipower Tiered',
        'description_zh': '一般非時間電價 6 級距累進（含夏月 6–9 月、雙月計費）',
        'description_en': '6-tier progressive residential tariff (summer Jun–Sep, bi-monthly)',
        'settings': {
            'currency': 'TWD',
            'tariff_mode': 'tiered',
            'use_seasonal_rates': True,
            'flat_rate': 3.85,
            'summer_months': [6, 7, 8, 9],
            'billing_cycle_months': 2,
            'tiered_baseline_kwh': 0.0,
            'tiered_rates': [dict(r) for r in DEFAULT_TIERED_RATES],
            'fixed_monthly_charge': 0.0,
            'tax_rate_pct': 0.0,
            'timezone_offset_hours': 8.0,
            'co2_kg_per_kwh': 0.494,
        },
    },
    'tw_tou_2tier': {
        'id': 'tw_tou_2tier',
        'region': 'TW',
        'name_zh': '台灣・台電二段式時間電價',
        'name_en': 'Taiwan · Taipower 2-Tier TOU',
        'description_zh': '夏月/非夏月二段式（平日 09:00–24:00 尖峰，週末離峰）',
        'description_en': 'Seasonal 2-tier TOU (weekdays 09:00–24:00 peak, weekends off-peak)',
        'settings': {
            'currency': 'TWD',
            'tariff_mode': 'tou_tw',
            'use_seasonal_rates': True,
            'flat_rate': 3.85,
            'peak_rate': 5.06,
            'off_peak_rate': 2.06,
            'non_summer_peak_rate': 4.86,
            'non_summer_off_peak_rate': 1.99,
            'peak_start_hour': 9,
            'peak_end_hour': 24,
            'weekend_off_peak': True,
            'summer_months': [6, 7, 8, 9],
            'fixed_monthly_charge': 75.0,
            'tax_rate_pct': 0.0,
            'timezone_offset_hours': 8.0,
            'co2_kg_per_kwh': 0.494,
        },
    },
    'tw_tou_3tier': {
        'id': 'tw_tou_3tier',
        'region': 'TW',
        'name_zh': '台灣・台電三段式時間電價',
        'name_en': 'Taiwan · Taipower 3-Tier TOU',
        'description_zh': '夏月 16–22 尖峰 / 09–16 & 22–24 半尖峰 / 週六半尖峰，非夏月兩段半尖峰',
        'description_en': 'Summer 16–22 peak + shoulder windows; non-summer morning/evening shoulder',
        'settings': {
            'currency': 'TWD',
            'tariff_mode': 'tou_3tier',
            'use_seasonal_rates': True,
            'flat_rate': 3.85,
            'peak_rate': 7.01,
            'mid_peak_rate': 4.46,
            'off_peak_rate': 1.96,
            'non_summer_peak_rate': 4.06,
            'non_summer_mid_peak_rate': 4.06,
            'non_summer_off_peak_rate': 1.89,
            'summer_months': [6, 7, 8, 9],
            'tou_schedule': {
                'weekday': [
                    {'start': 16, 'end': 22, 'tier': 'peak'},
                    {'start': 9, 'end': 16, 'tier': 'mid_peak'},
                    {'start': 22, 'end': 24, 'tier': 'mid_peak'},
                ],
                'saturday': [
                    {'start': 9, 'end': 24, 'tier': 'mid_peak'},
                ],
                'sunday': [],
            },
            'non_summer_tou_schedule': {
                'weekday': [
                    {'start': 6, 'end': 11, 'tier': 'mid_peak'},
                    {'start': 14, 'end': 24, 'tier': 'mid_peak'},
                ],
                'saturday': [
                    {'start': 6, 'end': 11, 'tier': 'mid_peak'},
                    {'start': 14, 'end': 24, 'tier': 'mid_peak'},
                ],
                'sunday': [],
            },
            'fixed_monthly_charge': 75.0,
            'tax_rate_pct': 0.0,
            'timezone_offset_hours': 8.0,
            'co2_kg_per_kwh': 0.494,
        },
    },
    'tw_flat': {
        'id': 'tw_flat',
        'region': 'TW',
        'name_zh': '台灣・單一固定電價',
        'name_en': 'Taiwan · Flat Rate',
        'description_zh': '以平均每度 NT$ 3.85 單一費率估算（適用租屋或均價計算）',
        'description_en': 'Simple flat NT$ 3.85/kWh estimate',
        'settings': {
            'currency': 'TWD',
            'tariff_mode': 'flat',
            'use_seasonal_rates': False,
            'flat_rate': 3.85,
            'fixed_monthly_charge': 0.0,
            'tax_rate_pct': 0.0,
            'timezone_offset_hours': 8.0,
            'co2_kg_per_kwh': 0.494,
        },
    },
    'us_flat': {
        'id': 'us_flat',
        'region': 'US',
        'name_zh': '美國・固定電價 ($0.17)',
        'name_en': 'US · Residential Flat ($0.17)',
        'description_zh': '美國住宅平均固定電價（$0.17/kWh，無季節差異）',
        'description_en': 'US residential average flat rate ($0.17/kWh)',
        'settings': {
            'currency': 'USD',
            'tariff_mode': 'flat',
            'use_seasonal_rates': False,
            'flat_rate': 0.17,
            'fixed_monthly_charge': 12.0,
            'tax_rate_pct': 0.0,
            'co2_kg_per_kwh': 0.386,
        },
    },
    'us_tou_3tier': {
        'id': 'us_tou_3tier',
        'region': 'US',
        'name_zh': '美國・加州 TOU (16–21 尖峰)',
        'name_en': 'US · California TOU (4–9 PM Peak)',
        'description_zh': '夏月 6–9 月、16:00–21:00 尖峰，其餘時段離峰/半尖峰',
        'description_en': '4–9 PM peak schedule with summer Jun–Sep rates',
        'settings': {
            'currency': 'USD',
            'tariff_mode': 'tou_3tier',
            'use_seasonal_rates': True,
            'flat_rate': 0.35,
            'peak_rate': 0.54,
            'mid_peak_rate': 0.42,
            'off_peak_rate': 0.31,
            'non_summer_peak_rate': 0.45,
            'non_summer_mid_peak_rate': 0.38,
            'non_summer_off_peak_rate': 0.29,
            'summer_months': [6, 7, 8, 9],
            'tou_schedule': {
                'weekday': [
                    {'start': 16, 'end': 21, 'tier': 'peak'},
                    {'start': 14, 'end': 16, 'tier': 'mid_peak'},
                    {'start': 21, 'end': 23, 'tier': 'mid_peak'},
                ],
                'saturday': [
                    {'start': 16, 'end': 21, 'tier': 'mid_peak'},
                ],
                'sunday': [
                    {'start': 16, 'end': 21, 'tier': 'mid_peak'},
                ],
            },
            'non_summer_tou_schedule': None,
            'fixed_monthly_charge': 15.0,
            'tax_rate_pct': 0.0,
            'co2_kg_per_kwh': 0.23,
        },
    },
    'eu_flat': {
        'id': 'eu_flat',
        'region': 'EU',
        'name_zh': '歐洲・固定電價 (€0.30 + 稅)',
        'name_en': 'Europe · Flat (€0.30 + VAT)',
        'description_zh': '歐盟典型固定電價範例（含月基本費與 19% VAT，可自由修改）',
        'description_en': 'Typical EU flat tariff with monthly base fee and 19% VAT',
        'settings': {
            'currency': 'EUR',
            'tariff_mode': 'flat',
            'use_seasonal_rates': False,
            'flat_rate': 0.30,
            'fixed_monthly_charge': 12.5,
            'tax_rate_pct': 19.0,
            'co2_kg_per_kwh': 0.251,
        },
    },
    'uk_tou': {
        'id': 'uk_tou',
        'region': 'UK',
        'name_zh': '英國・尖離峰 + 基本費 (£)',
        'name_en': 'UK · TOU + Standing Charge (£)',
        'description_zh': '07:00–24:00 尖峰 / 00:00–07:00 離峰 + 月基本費與 5% VAT',
        'description_en': 'Economy 7 style TOU with monthly standing charge & 5% VAT',
        'settings': {
            'currency': 'GBP',
            'tariff_mode': 'tou_custom',
            'use_seasonal_rates': False,
            'flat_rate': 0.24,
            'peak_rate': 0.29,
            'off_peak_rate': 0.13,
            'non_summer_peak_rate': 0.29,
            'non_summer_off_peak_rate': 0.13,
            'peak_start_hour': 7,
            'peak_end_hour': 24,
            'weekend_off_peak': False,
            'fixed_monthly_charge': 18.0,
            'tax_rate_pct': 5.0,
            'co2_kg_per_kwh': 0.207,
        },
    },
    'jp_tiered': {
        'id': 'jp_tiered',
        'region': 'JP',
        'name_zh': '日本・東京電力 従量電灯 累進 (¥)',
        'name_en': 'Japan · TEPCO Tiered (¥)',
        'description_zh': '日本 3 級距累進電價（120 / 300 / 300+ kWh）＋基本月費',
        'description_en': '3-tier progressive tariff (120 / 300 / 300+ kWh) + base fee',
        'settings': {
            'currency': 'JPY',
            'tariff_mode': 'tiered',
            'use_seasonal_rates': False,
            'flat_rate': 36.4,
            'billing_cycle_months': 1,
            'tiered_baseline_kwh': 0.0,
            'tiered_rates': [
                {'up_to_kwh': 120, 'rate': 29.8, 'non_summer_rate': 29.8},
                {'up_to_kwh': 300, 'rate': 36.4, 'non_summer_rate': 36.4},
                {'up_to_kwh': None, 'rate': 40.49, 'non_summer_rate': 40.49},
            ],
            'fixed_monthly_charge': 1247.0,
            'tax_rate_pct': 0.0,
            'timezone_offset_hours': 9.0,
            'co2_kg_per_kwh': 0.457,
        },
    },
    'cn_tiered': {
        'id': 'cn_tiered',
        'region': 'CN',
        'name_zh': '中國・居民階梯電價 (¥)',
        'name_en': 'China · Residential Tiered (¥)',
        'description_zh': '3 級距居民階梯電價（240 / 400 / 400+ kWh）',
        'description_en': '3-tier progressive residential tariff (240 / 400 / 400+ kWh)',
        'settings': {
            'currency': 'CNY',
            'tariff_mode': 'tiered',
            'use_seasonal_rates': False,
            'flat_rate': 0.62,
            'billing_cycle_months': 1,
            'tiered_baseline_kwh': 0.0,
            'tiered_rates': [
                {'up_to_kwh': 240, 'rate': 0.55, 'non_summer_rate': 0.55},
                {'up_to_kwh': 400, 'rate': 0.60, 'non_summer_rate': 0.60},
                {'up_to_kwh': None, 'rate': 0.85, 'non_summer_rate': 0.85},
            ],
            'fixed_monthly_charge': 0.0,
            'tax_rate_pct': 0.0,
            'timezone_offset_hours': 8.0,
            'co2_kg_per_kwh': 0.570,
        },
    },
}


def list_tariff_presets() -> list[dict[str, Any]]:
    return [dict(v) for v in TARIFF_PRESETS.values()]


def _env_float(name: str, lo: float, hi: float) -> float | None:
    raw = os.getenv(name, '').strip()
    if not raw:
        return None
    try:
        val = float(raw)
    except ValueError:
        return None
    if not math.isfinite(val) or val < lo or val > hi:
        return None
    return val


def _env_bool(name: str) -> bool | None:
    raw = os.getenv(name, '').strip().lower()
    if raw in ('1', 'true', 'yes', 'on'):
        return True
    if raw in ('0', 'false', 'no', 'off'):
        return False
    return None


def _default_tariff_values_from_env() -> dict[str, Any]:
    """Build initial TariffSetting column overrides from TARIFF_* environment variables."""
    values: dict[str, Any] = {'id': 'default', 'updated_at': now()}
    preset_id = os.getenv('TARIFF_PRESET', '').strip().lower()
    if preset_id and preset_id in TARIFF_PRESETS:
        values.update(TARIFF_PRESETS[preset_id]['settings'])

    cur = os.getenv('TARIFF_CURRENCY', '').strip().upper()
    if len(cur) == 3 and cur.isalpha():
        values['currency'] = cur

    mode = os.getenv('TARIFF_MODE', '').strip().lower()
    if mode in VALID_TARIFF_MODES:
        values['tariff_mode'] = mode

    use_seasonal = _env_bool('TARIFF_USE_SEASONAL')
    if use_seasonal is not None:
        values['use_seasonal_rates'] = use_seasonal

    for env_key, col, lo, hi in (
        ('TARIFF_FLAT_RATE', 'flat_rate', 0.0, 1000.0),
        ('TARIFF_TIMEZONE_OFFSET', 'timezone_offset_hours', -12.0, 14.0),
        ('TARIFF_CO2_KG_PER_KWH', 'co2_kg_per_kwh', 0.0, 5.0),
        ('TARIFF_PUE_FACTOR', 'pue_factor', 1.0, 3.0),
        ('TARIFF_BASE_HOST_WATTS', 'base_host_watts', 0.0, 5000.0),
        ('TARIFF_MONTHLY_BUDGET', 'monthly_budget', 0.0, 10000000.0),
        ('TARIFF_FIXED_MONTHLY_CHARGE', 'fixed_monthly_charge', 0.0, 1000000.0),
        ('TARIFF_TAX_RATE_PCT', 'tax_rate_pct', 0.0, 100.0),
        # Cloud reference rates: seed values only; the console edits them afterwards.
        ('CLOUD_REF_INPUT_USD_PER_1M', 'cloud_ref_input_usd_per_1m', 0.0, 10000.0),
        ('CLOUD_REF_OUTPUT_USD_PER_1M', 'cloud_ref_output_usd_per_1m', 0.0, 10000.0),
        ('CLOUD_REF_EMBED_USD_PER_1M', 'cloud_ref_embed_usd_per_1m', 0.0, 10000.0),
        ('CLOUD_REF_IMAGE_USD_EACH', 'cloud_ref_image_usd_each', 0.0, 100.0),
        ('CLOUD_REF_FX_RATE', 'cloud_ref_fx_rate', 0.0001, 1000000.0),
    ):
        val = _env_float(env_key, lo, hi)
        if val is not None:
            values[col] = val

    return values


def _encode(obj) -> dict[str, Any]:
    return {c.key: getattr(obj, c.key) for c in inspect(obj).mapper.column_attrs}


def _finite_number(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def get_or_create_tariff(db, for_update: bool = False) -> TariffSetting:
    stmt = select(TariffSetting).where(TariffSetting.id == 'default')
    if for_update:
        stmt = stmt.with_for_update()
    setting = db.scalar(stmt)
    if setting is None:
        dialect = db.bind.dialect.name if db.bind is not None else 'postgresql'
        insert_fn = sqlite_insert if dialect == 'sqlite' else pg_insert
        db.execute(
            insert_fn(TariffSetting)
            .values(**_default_tariff_values_from_env())
            .on_conflict_do_nothing(index_elements=['id'])
        )
        setting = db.scalar(stmt)
    return setting


def prune_old_power_samples(db, retention_days: int = 365, limit: int = 5000) -> int:
    """Batch-delete PowerSample rows older than `retention_days` (<= 0 disables pruning)."""
    if retention_days <= 0 or limit <= 0:
        return 0
    cutoff = now() - timedelta(days=int(retention_days))
    subq = (
        select(PowerSample.id)
        .where(PowerSample.recorded_at < cutoff)
        .order_by(PowerSample.recorded_at.asc(), PowerSample.id.asc())
        .limit(int(limit))
    )
    res = db.execute(delete(PowerSample).where(PowerSample.id.in_(subq)))
    return int(res.rowcount or 0)


def _union_interval_seconds(intervals: list[tuple[float, float]]) -> float:
    """Return total wall-clock seconds covered by the union of [start, end] intervals."""
    if not intervals:
        return 0.0
    sorted_iv = sorted(intervals, key=lambda pair: pair[0])
    total = 0.0
    cur_start, cur_end = sorted_iv[0]
    for start, end in sorted_iv[1:]:
        if start <= cur_end:
            if end > cur_end:
                cur_end = end
        else:
            total += cur_end - cur_start
            cur_start, cur_end = start, end
    total += cur_end - cur_start
    return max(0.0, total)


def _local_bucket_key(ts: datetime, bucket_s: int, tz_offset_hours: float) -> tuple[int, datetime, datetime]:
    """Align bucket boundaries to the configured local timezone offset."""
    epoch_s = int(ts.timestamp())
    tz_offset_s = int(round(float(tz_offset_hours) * 3600.0))
    local_epoch_s = epoch_s + tz_offset_s
    b_local_epoch = (local_epoch_s // bucket_s) * bucket_s
    b_key = b_local_epoch - tz_offset_s
    b_utc = datetime.fromtimestamp(b_key, tz=timezone.utc)
    b_local = _local_datetime(b_utc, tz_offset_hours)
    return b_key, b_utc, b_local


def _fetch_downsampled_samples(
    db,
    model_cls,
    *,
    start_utc: datetime | None,
    node_id: str | None,
    include_simulated: bool,
    max_rows: int,
) -> tuple[list[Any], int, dict[str, float]]:
    """Fetch samples bounded to `max_rows` using per-node stratified sampling so no node is dropped."""
    count_q = select(model_cls.node_id, func.count()).group_by(model_cls.node_id)
    if start_utc is not None:
        count_q = count_q.where(model_cls.recorded_at >= start_utc)
    if node_id:
        count_q = count_q.where(model_cls.node_id == node_id)
    if not include_simulated:
        count_q = count_q.where(model_cls.simulated.is_(False))

    node_counts = {nid: int(cnt) for nid, cnt in db.execute(count_q).all()}
    total_rows = sum(node_counts.values())
    if total_rows == 0:
        return [], 0, {}

    if total_rows <= max_rows:
        stmt = select(model_cls).order_by(model_cls.recorded_at.asc(), model_cls.id.asc())
        if start_utc is not None:
            stmt = stmt.where(model_cls.recorded_at >= start_utc)
        if node_id:
            stmt = stmt.where(model_cls.node_id == node_id)
        if not include_simulated:
            stmt = stmt.where(model_cls.simulated.is_(False))
        samples = db.scalars(stmt).all()
        return samples, total_rows, {nid: 1.0 for nid in node_counts}

    stride = max(2, math.ceil(total_rows / max_rows))
    rn_col = func.row_number().over(
        partition_by=model_cls.node_id,
        order_by=[model_cls.recorded_at.asc(), model_cls.id.asc()],
    ).label('rn')
    ranked_q = select(model_cls.id.label('sid'), rn_col)
    if start_utc is not None:
        ranked_q = ranked_q.where(model_cls.recorded_at >= start_utc)
    if node_id:
        ranked_q = ranked_q.where(model_cls.node_id == node_id)
    if not include_simulated:
        ranked_q = ranked_q.where(model_cls.simulated.is_(False))
    ranked_sub = ranked_q.subquery()
    stmt = (
        select(model_cls)
        .join(ranked_sub, model_cls.id == ranked_sub.c.sid)
        .where(((ranked_sub.c.rn - 1) % stride) == 0)
        .order_by(model_cls.recorded_at.asc(), model_cls.id.asc())
    )
    samples = db.scalars(stmt).all()
    kept_counts: dict[str, int] = defaultdict(int)
    for s in samples:
        kept_counts[s.node_id] += 1
    scale_by_node = {
        nid: (node_counts[nid] / kept_counts[nid]) if kept_counts.get(nid, 0) > 0 else float(stride)
        for nid in node_counts
    }
    return samples, total_rows, scale_by_node


def _local_datetime(ts: datetime, offset_hours: float) -> datetime:
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    tz = timezone(timedelta(hours=offset_hours))
    return ts.astimezone(tz)


def _tax_multiplier(tariff: TariffSetting) -> float:
    tax = float(tariff.tax_rate_pct or 0.0)
    return 1.0 + max(0.0, tax) / 100.0


def tariff_uses_seasonal(tariff: TariffSetting) -> bool:
    if tariff.use_seasonal_rates is None:
        return tariff.tariff_mode == 'tou_tw'
    return bool(tariff.use_seasonal_rates)


def _hour_in_window(hour: int, start: int, end: int) -> bool:
    if start == end:
        return False
    if start < end:
        return start <= hour < end
    return hour >= start or hour < end


def is_peak_hour(local_dt: datetime, tariff: TariffSetting) -> bool:
    if tariff.weekend_off_peak and local_dt.weekday() >= 5:
        return False
    h = local_dt.hour
    start = int(tariff.peak_start_hour)
    end = int(tariff.peak_end_hour)
    return _hour_in_window(h, start, end)


def schedule_tier_at(local_dt: datetime, tariff: TariffSetting, is_summer: bool) -> str:
    """Resolve 'peak', 'mid_peak', or 'off_peak' for a local datetime under tou_3tier schedule."""
    use_seasonal = tariff_uses_seasonal(tariff)
    schedule = (
        tariff.non_summer_tou_schedule
        if (use_seasonal and not is_summer and isinstance(tariff.non_summer_tou_schedule, dict))
        else tariff.tou_schedule
    )
    if not isinstance(schedule, dict):
        schedule = DEFAULT_TOU_SCHEDULE

    wd = local_dt.weekday()
    day_key = 'weekday' if wd < 5 else ('saturday' if wd == 5 else 'sunday')
    windows = schedule.get(day_key) or []
    h = local_dt.hour
    best = 'off_peak'
    for w in windows:
        if not isinstance(w, dict):
            continue
        try:
            start = int(w.get('start', 0))
            end = int(w.get('end', 0))
        except (TypeError, ValueError):
            continue
        tier = str(w.get('tier') or 'off_peak')
        if tier not in TIER_SEVERITY:
            continue
        if _hour_in_window(h, start, end) and TIER_SEVERITY[tier] > TIER_SEVERITY[best]:
            best = tier
    return best


def normalize_tiered_rates(raw_tiers: Any) -> list[dict[str, float | None]]:
    """Return sorted progressive tiers with optional unbounded final tier."""
    cleaned: list[dict[str, float | None]] = []
    if isinstance(raw_tiers, list):
        for item in raw_tiers:
            if not isinstance(item, dict):
                continue
            rate = _finite_number(item.get('rate'))
            if rate is None or rate < 0:
                continue
            ns_rate = _finite_number(item.get('non_summer_rate'))
            if ns_rate is None or ns_rate < 0:
                ns_rate = rate
            up_to_raw = item.get('up_to_kwh')
            if up_to_raw is None or up_to_raw == '':
                up_to = None
            else:
                up_to = _finite_number(up_to_raw)
                if up_to is None or up_to <= 0:
                    continue
            cleaned.append({'up_to_kwh': up_to, 'rate': rate, 'non_summer_rate': ns_rate})
    if not cleaned:
        cleaned = [dict(r) for r in DEFAULT_TIERED_RATES]
    bounded = sorted([t for t in cleaned if t['up_to_kwh'] is not None], key=lambda t: float(t['up_to_kwh'] or 0.0))
    unbounded = [t for t in cleaned if t['up_to_kwh'] is None]
    if unbounded:
        bounded.append(unbounded[-1])
    else:
        last = bounded[-1]
        bounded.append({'up_to_kwh': None, 'rate': last['rate'], 'non_summer_rate': last['non_summer_rate']})
    return bounded


def _tier_unit_rate(tier_row: dict[str, float | None], use_seasonal: bool, is_summer: bool) -> float:
    if use_seasonal and not is_summer and tier_row.get('non_summer_rate') is not None:
        return float(tier_row['non_summer_rate'])
    return float(tier_row['rate'])


def tiered_marginal_rate(
    cum_kwh: float,
    tariff: TariffSetting,
    is_summer: bool,
    cycle_scale: float = 1.0,
) -> tuple[float, int]:
    """Return (marginal_rate, 1-based tier index) at cumulative kWh within the billing cycle."""
    tiers = normalize_tiered_rates(tariff.tiered_rates)
    use_seasonal = tariff_uses_seasonal(tariff)
    scale = max(1.0, float(cycle_scale))
    pos = max(0.0, float(cum_kwh))
    for idx, row in enumerate(tiers, start=1):
        cap = row['up_to_kwh']
        if cap is None or pos < float(cap) * scale:
            return _tier_unit_rate(row, use_seasonal, is_summer), idx
    return _tier_unit_rate(tiers[-1], use_seasonal, is_summer), len(tiers)


def tiered_incremental_cost(
    start_kwh: float,
    delta_kwh: float,
    tariff: TariffSetting,
    is_summer: bool,
    cycle_scale: float = 1.0,
) -> tuple[float, float, int]:
    """Compute exact progressive cost for consuming delta_kwh starting from start_kwh.

    Returns (cost, effective_unit_rate, ending_1based_tier_index).
    """
    tiers = normalize_tiered_rates(tariff.tiered_rates)
    use_seasonal = tariff_uses_seasonal(tariff)
    scale = max(1.0, float(cycle_scale))
    start = max(0.0, float(start_kwh))
    rem = max(0.0, float(delta_kwh))
    if rem <= 0.0:
        rate, tier_idx = tiered_marginal_rate(start, tariff, is_summer, scale)
        return 0.0, rate, tier_idx

    cost = 0.0
    cursor = start
    end_tier_idx = len(tiers)
    prev_cap = 0.0
    for idx, row in enumerate(tiers, start=1):
        cap_raw = row['up_to_kwh']
        cap = float(cap_raw) * scale if cap_raw is not None else None
        unit_rate = _tier_unit_rate(row, use_seasonal, is_summer)
        if cap is not None and cursor >= cap:
            prev_cap = cap
            continue
        if cap is None:
            cost += rem * unit_rate
            cursor += rem
            rem = 0.0
            end_tier_idx = idx
            break
        room = max(0.0, cap - max(cursor, prev_cap))
        take = min(rem, room)
        cost += take * unit_rate
        cursor += take
        rem -= take
        end_tier_idx = idx
        prev_cap = cap
        if rem <= 1e-12:
            break
    return cost, (cost / delta_kwh if delta_kwh > 0 else 0.0), end_tier_idx


def rate_at_timestamp(
    ts: datetime,
    tariff: TariffSetting,
    cumulative_kwh: float | None = None,
) -> tuple[float, str, bool]:
    """Return (pre_tax_unit_rate, tier, is_summer) for a UTC timestamp under the configured tariff."""
    local_dt = _local_datetime(ts, tariff.timezone_offset_hours)
    summer_months = set(int(m) for m in (tariff.summer_months or [6, 7, 8, 9]))
    is_summer = local_dt.month in summer_months
    use_seasonal = tariff_uses_seasonal(tariff)

    if tariff.tariff_mode == 'flat':
        return float(tariff.flat_rate), 'flat', is_summer

    if tariff.tariff_mode == 'tiered':
        cycle_scale = float(int(tariff.billing_cycle_months or 1))
        base_pos = (
            float(cumulative_kwh)
            if cumulative_kwh is not None
            else float(tariff.tiered_baseline_kwh or 0.0) * cycle_scale
        )
        rate, _ = tiered_marginal_rate(base_pos, tariff, is_summer, cycle_scale=cycle_scale)
        return rate, 'tiered', is_summer

    if tariff.tariff_mode == 'tou_3tier':
        tier = schedule_tier_at(local_dt, tariff, is_summer)
        mid_summer = float(tariff.mid_peak_rate if tariff.mid_peak_rate is not None else tariff.peak_rate)
        mid_non_summer = float(
            tariff.non_summer_mid_peak_rate
            if tariff.non_summer_mid_peak_rate is not None
            else tariff.non_summer_peak_rate
        )
        if use_seasonal and not is_summer:
            rate = float(
                tariff.non_summer_peak_rate
                if tier == 'peak'
                else (mid_non_summer if tier == 'mid_peak' else tariff.non_summer_off_peak_rate)
            )
        else:
            rate = float(
                tariff.peak_rate
                if tier == 'peak'
                else (mid_summer if tier == 'mid_peak' else tariff.off_peak_rate)
            )
        return rate, tier, is_summer

    peak = is_peak_hour(local_dt, tariff)
    if use_seasonal and not is_summer:
        rate = float(tariff.non_summer_peak_rate if peak else tariff.non_summer_off_peak_rate)
    else:
        rate = float(tariff.peak_rate if peak else tariff.off_peak_rate)
    return rate, ('peak' if peak else 'off_peak'), is_summer


def tou_rate_at_timestamp(ts: datetime, tariff: TariffSetting) -> tuple[float, bool]:
    """Compute what the TOU rate would be at ts regardless of current tariff_mode (for comparison)."""
    local_dt = _local_datetime(ts, tariff.timezone_offset_hours)
    summer_months = set(int(m) for m in (tariff.summer_months or [6, 7, 8, 9]))
    is_summer = local_dt.month in summer_months
    use_seasonal = tariff_uses_seasonal(tariff)

    if tariff.tariff_mode == 'tou_3tier':
        tier = schedule_tier_at(local_dt, tariff, is_summer)
        mid_summer = float(tariff.mid_peak_rate if tariff.mid_peak_rate is not None else tariff.peak_rate)
        mid_non_summer = float(
            tariff.non_summer_mid_peak_rate
            if tariff.non_summer_mid_peak_rate is not None
            else tariff.non_summer_peak_rate
        )
        if use_seasonal and not is_summer:
            rate = float(
                tariff.non_summer_peak_rate
                if tier == 'peak'
                else (mid_non_summer if tier == 'mid_peak' else tariff.non_summer_off_peak_rate)
            )
        else:
            rate = float(
                tariff.peak_rate
                if tier == 'peak'
                else (mid_summer if tier == 'mid_peak' else tariff.off_peak_rate)
            )
        return rate, tier == 'peak'

    peak = is_peak_hour(local_dt, tariff)
    if use_seasonal and not is_summer:
        return float(tariff.non_summer_peak_rate if peak else tariff.non_summer_off_peak_rate), peak
    return float(tariff.peak_rate if peak else tariff.off_peak_rate), peak


def _off_peak_hint(tariff: TariffSetting) -> tuple[str, str]:
    """Return dynamic (zh, en) description of off-peak hours for insights."""
    if tariff.tariff_mode == 'tou_3tier':
        return ('離峰時段或週末', 'off-peak hours or weekends')
    start = int(tariff.peak_start_hour)
    end = int(tariff.peak_end_hour)
    if start == end:
        return ('離峰時段', 'off-peak hours')
    window = f'{end % 24:02d}:00–{start % 24:02d}:00'
    if tariff.weekend_off_peak:
        return (f'{window} 或週末', f'{window} or weekends')
    return (window, window)


def record_power_sample(
    db,
    *,
    node_id: str,
    node_name: str,
    mode: str,
    metrics: dict[str, Any],
    recorded_at: datetime | None = None,
) -> PowerSample | None:
    """Persist a power telemetry sample from a node heartbeat when GPU power readings exist."""
    gpus = metrics.get('gpus') if isinstance(metrics, dict) else None
    if not isinstance(gpus, list) or not gpus:
        return None

    per_gpu: list[dict[str, Any]] = []
    gpu_power_sum = 0.0
    utils: list[float] = []
    temps: list[float] = []

    for pos, gpu in enumerate(gpus):
        if not isinstance(gpu, dict):
            continue
        pw = _finite_number(gpu.get('power_w'))
        if pw is None or pw < 0:
            continue
        idx = gpu.get('index')
        gpu_index = idx if isinstance(idx, int) and not isinstance(idx, bool) else pos
        util = _finite_number(gpu.get('utilization'))
        temp = _finite_number(gpu.get('temperature_c'))
        mem_used = _finite_number(gpu.get('memory_used_mb'))
        mem_total = _finite_number(gpu.get('memory_total_mb'))
        if util is not None:
            utils.append(util)
        if temp is not None:
            temps.append(temp)
        gpu_power_sum += pw
        per_gpu.append({
            'index': gpu_index,
            'name': str(gpu.get('name') or f'GPU {gpu_index}')[:80],
            'power_w': round(pw, 2),
            'utilization': round(util, 1) if util is not None else None,
            'temperature_c': round(temp, 1) if temp is not None else None,
            'memory_used_mb': round(mem_used, 1) if mem_used is not None else None,
            'memory_total_mb': round(mem_total, 1) if mem_total is not None else None,
        })

    if not per_gpu:
        return None

    ts = recorded_at or now()
    prev_ts = db.scalar(
        select(PowerSample.recorded_at)
        .where(PowerSample.node_id == node_id)
        .order_by(PowerSample.recorded_at.desc(), PowerSample.id.desc())
        .limit(1)
    )
    if prev_ts is not None:
        if prev_ts.tzinfo is None:
            prev_ts = prev_ts.replace(tzinfo=timezone.utc)
        delta = (ts - prev_ts).total_seconds()
        if 0.05 <= delta <= MAX_SAMPLE_INTERVAL_S:
            interval_s = round(delta, 3)
        else:
            interval_s = DEFAULT_SAMPLE_INTERVAL_S
    else:
        interval_s = DEFAULT_SAMPLE_INTERVAL_S

    active_job = db.scalar(
        select(Job)
        .where(Job.node_id == node_id, Job.status.in_(('running', 'cancelling')))
        .order_by(Job.started_at.desc())
        .limit(1)
    )
    active_job_id = active_job.id if active_job else None
    active_model = active_job.model if active_job else None
    simulated = (mode == 'demo') or bool(metrics.get('simulated'))

    sample = PowerSample(
        node_id=node_id,
        node_name=node_name[:100],
        recorded_at=ts,
        interval_s=interval_s,
        gpu_power_w=round(gpu_power_sum, 2),
        gpu_count=len(per_gpu),
        avg_utilization=round(sum(utils) / len(utils), 2) if utils else None,
        avg_temperature_c=round(sum(temps) / len(temps), 2) if temps else None,
        per_gpu=per_gpu,
        active_job_id=active_job_id,
        active_model=active_model,
        simulated=simulated,
    )
    db.add(sample)
    return sample


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return sorted_vals[int(k)]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def _bucket_label(local_dt: datetime, bucket_s: int) -> str:
    if bucket_s >= 86400:
        return local_dt.strftime('%m/%d')
    if bucket_s >= 3600:
        return local_dt.strftime('%m/%d %H:00')
    return local_dt.strftime('%H:%M')


def _parse_iso_date(val: str) -> date | None:
    try:
        return date.fromisoformat(val)
    except (TypeError, ValueError):
        return None


def _billing_cycle_key(local_dt: datetime, cycle_months: int) -> tuple[int, int]:
    cm = 2 if cycle_months == 2 else 1
    return (local_dt.year, (local_dt.month - 1) // cm)


def _billing_cycle_start_utc(local_dt: datetime, cycle_months: int, offset_hours: float) -> datetime:
    cm = 2 if cycle_months == 2 else 1
    start_month = ((local_dt.month - 1) // cm) * cm + 1
    tz = timezone(timedelta(hours=offset_hours))
    cycle_local_start = datetime(local_dt.year, start_month, 1, 0, 0, 0, tzinfo=tz)
    return cycle_local_start.astimezone(timezone.utc)


def _compute_live_power(
    db,
    tariff: TariffSetting,
    node_id: str | None,
    include_simulated: bool,
    current_cycle_kwh: float | None = None,
) -> dict[str, Any]:
    cutoff = now() - timedelta(seconds=20)
    stmt = select(Node).order_by(Node.name)
    if node_id:
        stmt = stmt.where(Node.id == node_id)
    nodes = [
        n for n in db.scalars(stmt).all()
        if compute_node_status(n, cutoff) != 'offline'
    ]

    gpu_w = 0.0
    host_overhead_w = 0.0
    active_nodes: list[dict[str, Any]] = []
    live_gpus: list[dict[str, Any]] = []

    for node in nodes:
        is_sim = (node.mode == 'demo') or bool((node.metrics or {}).get('simulated'))
        if is_sim and not include_simulated:
            continue
        gpus = host_telemetry(node.metrics or {}).get('gpus') or []
        node_gpu_w = 0.0
        has_power = False
        for pos, g in enumerate(gpus):
            pw = _finite_number(g.get('power_w'))
            if pw is None or pw < 0:
                continue
            has_power = True
            node_gpu_w += pw
            idx = g.get('index') if isinstance(g.get('index'), int) else pos
            live_gpus.append({
                'node_id': node.id,
                'node_name': node.name,
                'index': idx,
                'name': g.get('name') or f'GPU {idx}',
                'power_w': round(pw, 1),
                'utilization': _finite_number(g.get('utilization')),
                'temperature_c': _finite_number(g.get('temperature_c')),
                'simulated': is_sim,
            })
        if has_power:
            gpu_w += node_gpu_w
            host_overhead_w += float(tariff.base_host_watts)
            node_total_w = (node_gpu_w + float(tariff.base_host_watts)) * float(tariff.pue_factor)
            active_nodes.append({
                'node_id': node.id,
                'node_name': node.name,
                'gpu_power_w': round(node_gpu_w, 1),
                'total_power_w': round(node_total_w, 1),
                'gpu_count': len([g for g in gpus if _finite_number(g.get('power_w')) is not None]),
                'simulated': is_sim,
            })

    subtotal_w = gpu_w + host_overhead_w
    total_w = subtotal_w * float(tariff.pue_factor)
    psu_loss_w = max(0.0, total_w - subtotal_w)

    tax_mult = _tax_multiplier(tariff)
    fixed_monthly = float(tariff.fixed_monthly_charge or 0.0)
    cycle_months = int(tariff.billing_cycle_months or 1)
    baseline_monthly = float(tariff.tiered_baseline_kwh or 0.0)
    cycle_pos = (
        current_cycle_kwh
        if current_cycle_kwh is not None
        else baseline_monthly * cycle_months
    )

    current_rate, current_tier, is_summer = rate_at_timestamp(now(), tariff, cumulative_kwh=cycle_pos)
    current_tier_index: int | None = None
    if tariff.tariff_mode == 'tiered':
        _, current_tier_index = tiered_marginal_rate(cycle_pos, tariff, is_summer, cycle_scale=cycle_months)

    kw = total_w / 1000.0
    cost_per_hour = kw * current_rate * tax_mult
    if tariff.tariff_mode == 'tiered':
        day_energy_cost, _, _ = tiered_incremental_cost(
            cycle_pos, kw * 24.0, tariff, is_summer, cycle_scale=cycle_months
        )
        cost_per_day = day_energy_cost * tax_mult
        month_energy_cost, _, _ = tiered_incremental_cost(
            baseline_monthly, kw * 24.0 * 30.0, tariff, is_summer, cycle_scale=1.0
        )
        projected_month_cost = (month_energy_cost + fixed_monthly) * tax_mult
    else:
        # Project 24h using actual hourly TOU schedule at constant current load
        ref_utc = now().replace(minute=0, second=0, microsecond=0)
        cost_per_day = (
            sum(kw * rate_at_timestamp(ref_utc + timedelta(hours=h), tariff)[0] for h in range(24)) * tax_mult
        )
        projected_month_cost = cost_per_day * 30.0 + fixed_monthly * tax_mult

    return {
        'gpu_power_w': round(gpu_w, 2),
        'host_overhead_w': round(host_overhead_w, 2),
        'psu_loss_w': round(psu_loss_w, 2),
        'total_power_w': round(total_w, 2),
        'current_rate': round(current_rate, 4),
        'effective_current_rate': round(current_rate * tax_mult, 4),
        'current_tier': current_tier,
        'current_tier_index': current_tier_index,
        'is_summer': is_summer,
        'cost_per_hour': round(cost_per_hour, 4),
        'cost_per_day': round(cost_per_day, 2),
        'projected_month_cost_at_current': round(projected_month_cost, 2),
        'active_nodes': active_nodes,
        'live_gpus': live_gpus,
    }


def _compute_bill_analytics(
    db,
    tariff: TariffSetting,
    *,
    node_id: str | None,
    telemetry_by_date: dict[str, dict[str, float]],
    bills: list[ElectricityBill] | None = None,
) -> dict[str, Any]:
    if bills is None:
        stmt = select(ElectricityBill).order_by(desc(ElectricityBill.billing_date), desc(ElectricityBill.created_at))
        if node_id:
            stmt = stmt.where((ElectricityBill.node_id == node_id) | (ElectricityBill.node_id.is_(None)))
        bills = db.scalars(stmt).all()

    bill_items = []
    for b in bills:
        item = _encode(b)
        item['unit_rate'] = round(b.cost / b.kwh, 4) if b.kwh > 0 else 0.0
        # Reconcile against telemetry captured during [period_start, period_end]
        p_start = _parse_iso_date(b.period_start)
        p_end = _parse_iso_date(b.period_end)
        tel_kwh = 0.0
        tel_cost = 0.0
        tel_days = 0
        if p_start and p_end and p_end >= p_start:
            for d_str, agg in telemetry_by_date.items():
                d_obj = _parse_iso_date(d_str)
                if d_obj and p_start <= d_obj <= p_end:
                    tel_kwh += agg['kwh']
                    tel_cost += agg['cost']
                    tel_days += 1
        item['telemetry_kwh'] = round(tel_kwh, 3)
        item['telemetry_cost'] = round(tel_cost, 2)
        item['telemetry_days'] = tel_days
        item['gpu_share_pct'] = round(min(100.0, (tel_kwh / b.kwh) * 100.0), 1) if (b.kwh > 0 and tel_kwh > 0) else None
        bill_items.append(item)

    total_kwh = sum(b.kwh for b in bills)
    total_cost = sum(b.cost for b in bills)
    avg_unit_rate = (total_cost / total_kwh) if total_kwh > 0 else 0.0

    mom_cost_change_pct = None
    mom_kwh_change_pct = None
    if len(bills) >= 2:
        latest, prev = bills[0], bills[1]
        if prev.cost > 0:
            mom_cost_change_pct = round(((latest.cost - prev.cost) / prev.cost) * 100.0, 1)
        if prev.kwh > 0:
            mom_kwh_change_pct = round(((latest.kwh - prev.kwh) / prev.kwh) * 100.0, 1)

    return {
        'count': len(bills),
        'total_kwh': round(total_kwh, 3),
        'total_cost': round(total_cost, 2),
        'avg_unit_rate': round(avg_unit_rate, 4),
        'mom_cost_change_pct': mom_cost_change_pct,
        'mom_kwh_change_pct': mom_kwh_change_pct,
        'latest_bill': bill_items[0] if bill_items else None,
        'bills': bill_items,
    }


def _build_insights(
    summary: dict[str, Any],
    live: dict[str, Any],
    tariff: TariffSetting,
    gpu_breakdown: list[dict[str, Any]],
    bill_analytics: dict[str, Any],
) -> list[dict[str, Any]]:
    insights: list[dict[str, Any]] = []
    cur = tariff.currency

    if summary['sample_count'] > 0:
        if tariff.tariff_mode == 'tiered' and live.get('current_tier_index'):
            tier_idx = live['current_tier_index']
            cycle_kwh = summary.get('current_cycle_kwh', 0.0)
            cycle_zh = '雙月' if int(tariff.billing_cycle_months or 1) == 2 else '單月'
            cycle_en = 'bi-monthly' if int(tariff.billing_cycle_months or 1) == 2 else 'monthly'
            insights.append({
                'id': 'tiered_bracket',
                'severity': 'info',
                'title_zh': f'累進電價目前位於第 {tier_idx} 級距',
                'title_en': f'Currently in Progressive Tier {tier_idx}',
                'body_zh': f"本{cycle_zh}週期累計約 {cycle_kwh:.1f} 度，目前邊際電價 {live['current_rate']:.2f} {cur}/kWh，區間平均有效單價 {summary['effective_rate']:.2f} {cur}/kWh。",
                'body_en': f"Accumulated {cycle_kwh:.1f} kWh this {cycle_en} cycle — marginal rate {live['current_rate']:.2f} {cur}/kWh (effective avg {summary['effective_rate']:.2f}).",
                'metric': f'Tier {tier_idx}',
            })
        else:
            # 1. TOU vs Flat tariff optimization insight
            tou_diff = summary['flat_equivalent_cost'] - summary['tou_equivalent_cost']
            if abs(tou_diff) >= 0.05:
                if tou_diff > 0:
                    pct = (tou_diff / summary['flat_equivalent_cost'] * 100.0) if summary['flat_equivalent_cost'] > 0 else 0.0
                    insights.append({
                        'id': 'tou_advantage',
                        'severity': 'positive',
                        'title_zh': '時間電價優於單一費率',
                        'title_en': 'Time-of-Use outperforms Flat Rate',
                        'body_zh': f"依目前用電時段分布，採用時間電價較單一費率（{tariff.flat_rate:.2f} {cur}/kWh）節省約 {tou_diff:.2f} {cur}（-{pct:.1f}%）。",
                        'body_en': f"Based on your load schedule, Time-of-Use saves ~{tou_diff:.2f} {cur} (-{pct:.1f}%) versus flat-rate ({tariff.flat_rate:.2f} {cur}/kWh).",
                        'metric': f'-{pct:.1f}%',
                    })
                else:
                    if tariff.tariff_mode != 'flat':
                        extra = abs(tou_diff)
                        off_zh, off_en = _off_peak_hint(tariff)
                        insights.append({
                            'id': 'peak_exposure',
                            'severity': 'warning',
                            'title_zh': '尖峰時段負載偏高，可透過離峰排程節費',
                            'title_en': 'High peak-hour exposure — off-peak shifting recommended',
                            'body_zh': f"目前尖峰用電佔比 {summary['peak_kwh_share_pct']:.1f}%。若將批次推論或訓練移至離峰時段（{off_zh}），可降低約 {summary['shift_50_peak_savings']:.2f} {cur}；改用單一費率亦可少付 {extra:.2f} {cur}。",
                            'body_en': f"{summary['peak_kwh_share_pct']:.1f}% of energy ran during peak hours. Shifting 50% of peak load to {off_en} saves ~{summary['shift_50_peak_savings']:.2f} {cur}.",
                            'metric': f"{summary['peak_kwh_share_pct']:.0f}% peak",
                        })

        # 2. Idle power waste insight
        total_idle_cost = sum(g['idle_cost'] for g in gpu_breakdown)
        total_gpu_cost = sum(g['cost'] for g in gpu_breakdown)
        if total_gpu_cost > 0:
            idle_share = (total_idle_cost / total_gpu_cost) * 100.0
            if idle_share >= 35.0:
                insights.append({
                    'id': 'idle_waste',
                    'severity': 'warning',
                    'title_zh': 'GPU 待機耗電佔比顯著',
                    'title_en': 'Significant GPU idle power overhead',
                    'body_zh': f"在分析區間內，GPU 利用率低於 5% 的待機功耗佔 GPU 電費約 {idle_share:.1f}%（{total_idle_cost:.2f} {cur}）。建議卸載閒置大型模型或調整持久模式省電狀態。",
                    'body_en': f"Idle time (<5% util) accounts for {idle_share:.1f}% ({total_idle_cost:.2f} {cur}) of GPU electricity cost. Consider unloading idle models.",
                    'metric': f'{idle_share:.1f}% idle',
                })

        # 3. Load factor / stability insight
        lf = summary['stats']['load_factor']
        if lf > 0:
            if lf >= 0.72:
                insights.append({
                    'id': 'load_factor_high',
                    'severity': 'info',
                    'title_zh': '負載因數高（穩定高輸出運轉）',
                    'title_en': 'High load factor (sustained compute)',
                    'body_zh': f"平均功率 {summary['stats']['mean_w']:.0f} W、P95 達 {summary['stats']['p95_w']:.0f} W，負載因數 {lf * 100:.1f}%，表示顯示卡持續高負載運作，需留意散熱與預算。",
                    'body_en': f"Mean {summary['stats']['mean_w']:.0f} W with P95 at {summary['stats']['p95_w']:.0f} W (load factor {lf * 100:.1f}%), indicating sustained heavy compute.",
                    'metric': f'LF {lf * 100:.0f}%',
                })
            elif lf <= 0.35 and summary['stats']['max_w'] >= 150:
                insights.append({
                    'id': 'load_factor_bursty',
                    'severity': 'info',
                    'title_zh': '突發型推論負載特徵',
                    'title_en': 'Bursty inference load profile',
                    'body_zh': f"峰值功率 {summary['stats']['max_w']:.0f} W 但平均僅 {summary['stats']['mean_w']:.0f} W（負載因數 {lf * 100:.1f}%），屬於典型互動式/突發型 AI 推論負載。",
                    'body_en': f"Peak {summary['stats']['max_w']:.0f} W vs mean {summary['stats']['mean_w']:.0f} W (load factor {lf * 100:.1f}%), typical of interactive bursty inference.",
                    'metric': f'LF {lf * 100:.0f}%',
                })

        # 4. Budget projection insight
        budget = tariff.monthly_budget
        proj_cost = summary['forecast']['projected_30d_cost']
        if budget and budget > 0 and proj_cost > 0:
            pct = (proj_cost / budget) * 100.0
            if pct >= 100.0:
                insights.append({
                    'id': 'budget_exceed',
                    'severity': 'warning',
                    'title_zh': '預估 30 天電費將超出月預算',
                    'title_en': '30-day projection exceeds monthly budget',
                    'body_zh': f"依目前區間日均耗電推算，30 天預估電費約 {proj_cost:.0f} {cur}，為設定預算 {budget:.0f} {cur} 的 {pct:.0f}%。",
                    'body_en': f"At the observed daily burn rate, projected 30-day cost ({proj_cost:.0f} {cur}) reaches {pct:.0f}% of your {budget:.0f} {cur} budget.",
                    'metric': f'{pct:.0f}%',
                })
            elif pct <= 60.0:
                insights.append({
                    'id': 'budget_healthy',
                    'severity': 'positive',
                    'title_zh': '月電費預測位於預算安全區間',
                    'title_en': 'Projected spend is well within budget',
                    'body_zh': f"預估 30 天電費約 {proj_cost:.0f} {cur}，僅佔月預算 {budget:.0f} {cur} 的 {pct:.1f}%，尚有充裕算力額度。",
                    'body_en': f"Projected 30-day spend ({proj_cost:.0f} {cur}) is {pct:.1f}% of your {budget:.0f} {cur} budget.",
                    'metric': f'{pct:.0f}%',
                })
    else:
        insights.append({
            'id': 'collecting_samples',
            'severity': 'info',
            'title_zh': '正在累積即時電力遙測樣本',
            'title_en': 'Collecting live power telemetry samples',
            'body_zh': '主機 Agent 每 4 秒自動回報各 GPU 瓦數並寫入資料庫；您也可立即在下方「電費紀錄簿」手動新增歷史帳單或電表紀錄。',
            'body_en': 'Host agents log per-GPU wattage every 4 seconds automatically. You can also add utility bills or meter readings in the Bill Ledger below.',
            'metric': f"{live['total_power_w']:.0f} W",
        })

    if bill_analytics['count'] >= 2 and bill_analytics['mom_cost_change_pct'] is not None:
        chg = bill_analytics['mom_cost_change_pct']
        direction_zh = '上升' if chg > 0 else '下降'
        direction_en = 'increased' if chg > 0 else 'decreased'
        insights.append({
            'id': 'bill_mom',
            'severity': 'warning' if chg > 15 else ('positive' if chg < -5 else 'info'),
            'title_zh': f'最新紀錄電費較前期{direction_zh} {abs(chg):.1f}%',
            'title_en': f'Latest recorded bill {direction_en} {abs(chg):.1f}% vs prior',
            'body_zh': f"已紀錄 {bill_analytics['count']} 筆帳單/電表資料，累計 {bill_analytics['total_kwh']:.1f} kWh（平均單價 {bill_analytics['avg_unit_rate']:.2f} {cur}/kWh）。",
            'body_en': f"{bill_analytics['count']} recorded bills totaling {bill_analytics['total_kwh']:.1f} kWh (avg {bill_analytics['avg_unit_rate']:.2f} {cur}/kWh).",
            'metric': f'{chg:+.1f}%',
        })

    return insights[:5]


def compute_energy_analytics(
    db,
    *,
    range_key: str = '24h',
    node_id: str | None = None,
    include_simulated: bool = False,
) -> dict[str, Any]:
    if range_key not in RANGE_SPECS:
        range_key = '24h'
    tariff = get_or_create_tariff(db)
    lookback, bucket_s = RANGE_SPECS[range_key]
    current_utc = now()
    start_utc = (current_utc - lookback) if lookback is not None else None

    # Stratified per-node sampling keeps huge multi-month datasets fast without dropping nodes.
    samples, total_rows, scale_by_node = _fetch_downsampled_samples(
        db,
        PowerSample,
        start_utc=start_utc,
        node_id=node_id,
        include_simulated=include_simulated,
        max_rows=30000,
    )

    if range_key == 'all' and samples:
        span_s = max(1.0, (samples[-1].recorded_at - samples[0].recorded_at).total_seconds())
        if span_s <= 3600:
            bucket_s = 120
        elif span_s <= 21600:
            bucket_s = 600
        elif span_s <= 86400:
            bucket_s = 1800
        elif span_s <= 7 * 86400:
            bucket_s = 10800
        else:
            bucket_s = 86400

    pue = float(tariff.pue_factor)
    base_w = float(tariff.base_host_watts)
    co2_factor = float(tariff.co2_kg_per_kwh)
    tax_mult = _tax_multiplier(tariff)
    fixed_monthly = float(tariff.fixed_monthly_charge or 0.0)
    cycle_months = int(tariff.billing_cycle_months or 1)
    baseline_monthly = float(tariff.tiered_baseline_kwh or 0.0)
    cycle_baseline_kwh = baseline_monthly * cycle_months
    summer_months = set(int(m) for m in (tariff.summer_months or [6, 7, 8, 9]))
    use_seasonal = tariff_uses_seasonal(tariff)

    # For tiered mode, pre-compute cycle-to-date prior kWh before start_utc (and current cycle total)
    cycle_cum_kwh: dict[tuple[int, int], float] = {}
    current_local = _local_datetime(current_utc, tariff.timezone_offset_hours)
    current_cycle_key = _billing_cycle_key(current_local, cycle_months)
    if tariff.tariff_mode == 'tiered':
        def _query_window_kwh(w_start: datetime, w_end: datetime) -> float:
            q = select(PowerSample.gpu_power_w, PowerSample.interval_s).where(
                PowerSample.recorded_at >= w_start,
                PowerSample.recorded_at < w_end,
            )
            if node_id:
                q = q.where(PowerSample.node_id == node_id)
            if not include_simulated:
                q = q.where(PowerSample.simulated.is_(False))
            acc = 0.0
            for g_pw, iv_s in db.execute(q):
                acc += ((max(0.0, float(g_pw)) + base_w) * pue * (float(iv_s) / 3600.0)) / 1000.0
            return acc

        if start_utc is not None:
            start_local = _local_datetime(start_utc, tariff.timezone_offset_hours)
            start_ckey = _billing_cycle_key(start_local, cycle_months)
            start_cstart = _billing_cycle_start_utc(start_local, cycle_months, tariff.timezone_offset_hours)
            prior_kwh = _query_window_kwh(start_cstart, start_utc) if start_utc > start_cstart else 0.0
            cycle_cum_kwh[start_ckey] = cycle_baseline_kwh + prior_kwh
            if current_cycle_key != start_ckey:
                cycle_cum_kwh[current_cycle_key] = cycle_baseline_kwh
        else:
            cycle_cum_kwh[current_cycle_key] = cycle_baseline_kwh

    total_gpu_kwh = 0.0
    total_host_kwh = 0.0
    total_psu_kwh = 0.0
    total_kwh = 0.0
    base_energy_cost = 0.0
    total_energy_cost = 0.0
    peak_kwh = 0.0
    mid_peak_kwh = 0.0
    off_peak_kwh = 0.0
    peak_cost = 0.0
    mid_peak_cost = 0.0
    off_peak_cost = 0.0
    flat_equiv_cost = 0.0
    tou_equiv_cost = 0.0
    shift_50_peak_savings = 0.0
    observed_intervals: list[tuple[float, float]] = []
    has_simulated = False

    sample_power_records: list[tuple[float, str, float, float]] = []
    util_values: list[float] = []
    temp_values: list[float] = []

    buckets: dict[int, dict[str, Any]] = {}
    heatmap_acc: list[list[dict[str, Any]]] = [
        [{'node_w': {}, 'kwh': 0.0, 'cost': 0.0, 'n': 0} for _ in range(24)]
        for _ in range(7)
    ]
    gpu_acc: dict[tuple[str, int], dict[str, Any]] = {}
    node_acc: dict[str, dict[str, Any]] = {}
    model_acc: dict[str, dict[str, Any]] = {}
    telemetry_by_date: dict[str, dict[str, float]] = defaultdict(lambda: {'kwh': 0.0, 'cost': 0.0})

    for s in samples:
        if s.simulated:
            has_simulated = True
        ts = s.recorded_at
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        local_dt = _local_datetime(ts, tariff.timezone_offset_hours)
        dt_s = float(s.interval_s) * scale_by_node.get(s.node_id, 1.0)
        hours = dt_s / 3600.0
        ts_epoch = ts.timestamp()
        observed_intervals.append((ts_epoch, ts_epoch + dt_s))

        gpu_w = max(0.0, float(s.gpu_power_w))
        host_w = base_w
        subtotal_w = gpu_w + host_w
        total_w = subtotal_w * pue
        psu_w = max(0.0, total_w - subtotal_w)

        s_gpu_kwh = (gpu_w * hours) / 1000.0
        s_host_kwh = (host_w * hours) / 1000.0
        s_psu_kwh = (psu_w * hours) / 1000.0
        s_total_kwh = (total_w * hours) / 1000.0

        if tariff.tariff_mode == 'tiered':
            ckey = _billing_cycle_key(local_dt, cycle_months)
            cum_before = cycle_cum_kwh.get(ckey, cycle_baseline_kwh)
            is_summer = local_dt.month in summer_months
            s_base_cost, rate, _ = tiered_incremental_cost(
                cum_before, s_total_kwh, tariff, is_summer, cycle_scale=cycle_months
            )
            cycle_cum_kwh[ckey] = cum_before + s_total_kwh
            tier = 'tiered'
        else:
            rate, tier, is_summer = rate_at_timestamp(ts, tariff)
            s_base_cost = s_total_kwh * rate

        s_cost = s_base_cost * tax_mult
        s_flat_cost = s_total_kwh * float(tariff.flat_rate) * tax_mult
        tou_rate, is_tou_peak = tou_rate_at_timestamp(ts, tariff)
        s_tou_cost = s_total_kwh * tou_rate * tax_mult

        total_gpu_kwh += s_gpu_kwh
        total_host_kwh += s_host_kwh
        total_psu_kwh += s_psu_kwh
        total_kwh += s_total_kwh
        base_energy_cost += s_base_cost
        total_energy_cost += s_cost
        flat_equiv_cost += s_flat_cost
        tou_equiv_cost += s_tou_cost

        if tier == 'peak' or (tier in ('flat', 'tiered') and is_tou_peak):
            peak_kwh += s_total_kwh
            peak_cost += s_cost
            if tariff.tariff_mode != 'flat':
                off_rate = float(
                    tariff.non_summer_off_peak_rate if (use_seasonal and not is_summer) else tariff.off_peak_rate
                )
                if rate > off_rate:
                    shift_50_peak_savings += (s_total_kwh * 0.5) * (rate - off_rate) * tax_mult
        elif tier == 'mid_peak':
            mid_peak_kwh += s_total_kwh
            mid_peak_cost += s_cost
        else:
            off_peak_kwh += s_total_kwh
            off_peak_cost += s_cost

        sample_power_records.append((ts_epoch, s.node_id, total_w, dt_s))
        if s.avg_utilization is not None:
            util_values.append(float(s.avg_utilization))
        if s.avg_temperature_c is not None:
            temp_values.append(float(s.avg_temperature_c))

        # Daily tally for bill reconciliation
        day_key = local_dt.strftime('%Y-%m-%d')
        telemetry_by_date[day_key]['kwh'] += s_total_kwh
        telemetry_by_date[day_key]['cost'] += s_cost

        # Time-series bucket (aligned to local timezone)
        b_key, b_utc, b_local = _local_bucket_key(ts, bucket_s, tariff.timezone_offset_hours)
        b = buckets.get(b_key)
        if b is None:
            b = {
                'ts': b_utc.isoformat(),
                'label': _bucket_label(b_local, bucket_s),
                'node_w': {},
                'node_gpu_w': {},
                'max_total_w': total_w,
                'min_total_w': total_w,
                'kwh': 0.0,
                'cost': 0.0,
                'peak_kwh': 0.0,
                'mid_peak_kwh': 0.0,
                'off_peak_kwh': 0.0,
                'util_sum': 0.0,
                'util_n': 0,
                'temp_sum': 0.0,
                'temp_n': 0,
                'samples': 0,
                'tier': tier,
            }
            buckets[b_key] = b
        nw = b['node_w'].setdefault(s.node_id, [0.0, 0])
        nw[0] += total_w
        nw[1] += 1
        ngw = b['node_gpu_w'].setdefault(s.node_id, [0.0, 0])
        ngw[0] += gpu_w
        ngw[1] += 1
        if total_w > b['max_total_w']:
            b['max_total_w'] = total_w
        if total_w < b['min_total_w']:
            b['min_total_w'] = total_w
        b['kwh'] += s_total_kwh
        b['cost'] += s_cost
        if tier == 'peak':
            b['peak_kwh'] += s_total_kwh
        elif tier == 'mid_peak':
            b['mid_peak_kwh'] += s_total_kwh
        else:
            b['off_peak_kwh'] += s_total_kwh
        if s.avg_utilization is not None:
            b['util_sum'] += float(s.avg_utilization)
            b['util_n'] += 1
        if s.avg_temperature_c is not None:
            b['temp_sum'] += float(s.avg_temperature_c)
            b['temp_n'] += 1
        b['samples'] += 1

        # 7x24 Heatmap cell (Mon=0..Sun=6)
        cell = heatmap_acc[local_dt.weekday()][local_dt.hour]
        cw = cell['node_w'].setdefault(s.node_id, [0.0, 0])
        cw[0] += total_w
        cw[1] += 1
        cell['kwh'] += s_total_kwh
        cell['cost'] += s_cost
        cell['n'] += 1

        # Node breakdown
        na = node_acc.get(s.node_id)
        if na is None:
            na = {
                'node_id': s.node_id,
                'node_name': s.node_name,
                'kwh': 0.0,
                'gpu_kwh': 0.0,
                'cost': 0.0,
                'w_sum': 0.0,
                'max_w': total_w,
                'samples': 0,
                'hours': 0.0,
                'simulated': s.simulated,
            }
            node_acc[s.node_id] = na
        na['kwh'] += s_total_kwh
        na['gpu_kwh'] += s_gpu_kwh
        na['cost'] += s_cost
        na['w_sum'] += total_w
        if total_w > na['max_w']:
            na['max_w'] = total_w
        na['samples'] += 1
        na['hours'] += hours

        # Per-GPU breakdown
        for g in (s.per_gpu or []):
            if not isinstance(g, dict):
                continue
            g_idx = int(g.get('index', 0))
            g_pw = _finite_number(g.get('power_w'))
            if g_pw is None or g_pw < 0:
                continue
            g_util = _finite_number(g.get('utilization'))
            g_temp = _finite_number(g.get('temperature_c'))
            g_key = (s.node_id, g_idx)
            ga = gpu_acc.get(g_key)
            if ga is None:
                ga = {
                    'node_id': s.node_id,
                    'node_name': s.node_name,
                    'gpu_index': g_idx,
                    'gpu_name': str(g.get('name') or f'GPU {g_idx}'),
                    'kwh': 0.0,
                    'cost': 0.0,
                    'w_sum': 0.0,
                    'max_w': g_pw,
                    'util_sum': 0.0,
                    'util_n': 0,
                    'temp_sum': 0.0,
                    'temp_n': 0,
                    'idle_samples': 0,
                    'idle_kwh': 0.0,
                    'idle_cost': 0.0,
                    'samples': 0,
                    'hours': 0.0,
                }
                gpu_acc[g_key] = ga
            g_kwh = (g_pw * pue * hours) / 1000.0
            g_cost = g_kwh * rate * tax_mult
            ga['kwh'] += g_kwh
            ga['cost'] += g_cost
            ga['w_sum'] += g_pw
            if g_pw > ga['max_w']:
                ga['max_w'] = g_pw
            if g_util is not None:
                ga['util_sum'] += g_util
                ga['util_n'] += 1
                if g_util < IDLE_UTIL_THRESHOLD:
                    ga['idle_samples'] += 1
                    ga['idle_kwh'] += g_kwh
                    ga['idle_cost'] += g_cost
            if g_temp is not None:
                ga['temp_sum'] += g_temp
                ga['temp_n'] += 1
            ga['samples'] += 1
            ga['hours'] += hours

        # Workload / Model attribution
        m_key = s.active_model or '__idle__'
        ma = model_acc.get(m_key)
        if ma is None:
            ma = {
                'model': m_key,
                'kwh': 0.0,
                'cost': 0.0,
                'w_sum': 0.0,
                'samples': 0,
                'hours': 0.0,
                'job_ids': set(),
            }
            model_acc[m_key] = ma
        ma['kwh'] += s_total_kwh
        ma['cost'] += s_cost
        ma['w_sum'] += total_w
        ma['samples'] += 1
        ma['hours'] += hours
        if s.active_job_id:
            ma['job_ids'].add(s.active_job_id)

    # Enrich model attribution with completed job token counts
    all_job_ids = {jid for m in model_acc.values() for jid in m['job_ids']}
    job_tokens: dict[str, int] = {}
    if all_job_ids:
        # Only the one key: full Job rows carry whole prompts in parameters.
        token_rows = db.execute(
            select(Job.id, Job.result['tokens_generated']).where(
                Job.id.in_(all_job_ids), func.json_typeof(Job.result) == 'object',
            )
        )
        for job_id, toks in token_rows:
            if isinstance(toks, (int, float)) and not isinstance(toks, bool) and toks > 0:
                job_tokens[job_id] = int(toks)

    # Statistical distribution of cluster total power
    if len(node_acc) <= 1:
        power_values = [rec[2] for rec in sample_power_records]
    else:
        max_dt = max((rec[3] for rec in sample_power_records), default=4.0)
        slot_s = max(10, min(bucket_s, int(round(max_dt))))
        slot_nodes: dict[int, dict[str, list[float]]] = {}
        for ts_epoch, nid, tw, _ in sample_power_records:
            sl = int(ts_epoch // slot_s)
            pair = slot_nodes.setdefault(sl, {}).setdefault(nid, [0.0, 0.0])
            pair[0] += tw
            pair[1] += 1.0
        power_values = [
            sum(pair[0] / pair[1] for pair in nodes_map.values())
            for nodes_map in slot_nodes.values()
        ]
    sorted_pw = sorted(power_values)
    n_pw = len(sorted_pw)
    mean_w = (sum(sorted_pw) / n_pw) if n_pw else 0.0
    median_w = _percentile(sorted_pw, 50.0)
    p95_w = _percentile(sorted_pw, 95.0)
    max_w = sorted_pw[-1] if n_pw else 0.0
    min_w = sorted_pw[0] if n_pw else 0.0
    variance = (sum((x - mean_w) ** 2 for x in sorted_pw) / n_pw) if n_pw else 0.0
    std_w = math.sqrt(variance)
    load_factor = (mean_w / max_w) if max_w > 0 else 0.0

    # Fixed monthly charge (prorated across observed wall-clock window) + Tax accounting
    total_observed_s = _union_interval_seconds(observed_intervals)
    observed_hours = total_observed_s / 3600.0
    prorated_fixed_pre_tax = (
        fixed_monthly * (observed_hours / (30.0 * 24.0))
        if (fixed_monthly > 0.0 and observed_hours > 0.0)
        else 0.0
    )
    fixed_charge_cost = prorated_fixed_pre_tax * tax_mult
    tax_cost = (base_energy_cost + prorated_fixed_pre_tax) * max(0.0, tax_mult - 1.0)
    total_cost = total_energy_cost + fixed_charge_cost

    # Forecast (30-day projection from observed burn rate, or fallback to live burn rate)
    current_cycle_total_kwh = cycle_cum_kwh.get(current_cycle_key, cycle_baseline_kwh)
    live = _compute_live_power(
        db,
        tariff,
        node_id,
        include_simulated,
        current_cycle_kwh=current_cycle_total_kwh if tariff.tariff_mode == 'tiered' else None,
    )
    if observed_hours >= 0.005:  # >= 18 seconds of telemetry
        daily_avg_kwh = (total_kwh / observed_hours) * 24.0
        energy_daily_cost = (total_energy_cost / observed_hours) * 24.0
    else:
        daily_avg_kwh = (live['total_power_w'] / 1000.0) * 24.0
        energy_daily_cost = live['cost_per_day']
    projected_30d_kwh = daily_avg_kwh * 30.0
    if tariff.tariff_mode == 'tiered':
        month_energy_pre_tax, _, _ = tiered_incremental_cost(
            baseline_monthly, projected_30d_kwh, tariff, live['is_summer'], cycle_scale=1.0
        )
        projected_30d_cost = (month_energy_pre_tax + fixed_monthly) * tax_mult
        daily_avg_cost = projected_30d_cost / 30.0
    else:
        projected_30d_cost = energy_daily_cost * 30.0 + fixed_monthly * tax_mult
        daily_avg_cost = projected_30d_cost / 30.0
    projected_30d_co2 = projected_30d_kwh * co2_factor

    budget = float(tariff.monthly_budget) if tariff.monthly_budget and tariff.monthly_budget > 0 else None
    budget_util_pct = round((projected_30d_cost / budget) * 100.0, 1) if budget else None
    days_to_budget = round(budget / daily_avg_cost, 1) if (budget and daily_avg_cost > 0) else None

    effective_rate = (total_cost / total_kwh) if total_kwh > 0 else live['effective_current_rate']
    peak_kwh_share_pct = (peak_kwh / total_kwh * 100.0) if total_kwh > 0 else 0.0

    # Format timeseries
    timeseries = []
    for k in sorted(buckets.keys()):
        b = buckets[k]
        tier = b['tier']
        if tariff.tariff_mode in ('tou_tw', 'tou_custom', 'tou_3tier'):
            tier_weights = [
                ('peak', b['peak_kwh']),
                ('mid_peak', b['mid_peak_kwh']),
                ('off_peak', b['off_peak_kwh']),
            ]
            tier = max(tier_weights, key=lambda item: item[1])[0]
        avg_total_w = sum(pair[0] / pair[1] for pair in b['node_w'].values() if pair[1] > 0)
        avg_gpu_w = sum(pair[0] / pair[1] for pair in b['node_gpu_w'].values() if pair[1] > 0)
        timeseries.append({
            'ts': b['ts'],
            'label': b['label'],
            'avg_total_w': round(avg_total_w, 1),
            'avg_gpu_w': round(avg_gpu_w, 1),
            'max_total_w': round(b['max_total_w'], 1),
            'min_total_w': round(b['min_total_w'], 1),
            'kwh': round(b['kwh'], 4),
            'cost': round(b['cost'], 4),
            'tariff_tier': tier,
            'avg_utilization': round(b['util_sum'] / b['util_n'], 1) if b['util_n'] else None,
            'avg_temperature_c': round(b['temp_sum'] / b['temp_n'], 1) if b['temp_n'] else None,
            'samples': b['samples'],
        })

    # Format 7x24 heatmap
    ref_monday = datetime(2026, 1, 5, 0, 0, tzinfo=timezone(timedelta(hours=tariff.timezone_offset_hours)))
    heatmap_max_w = 0.0
    heatmap_days = []
    for d_idx in range(7):
        hours_out = []
        for h_idx in range(24):
            c = heatmap_acc[d_idx][h_idx]
            avg_hw = sum(pair[0] / pair[1] for pair in c['node_w'].values() if pair[1] > 0) if c['node_w'] else 0.0
            if avg_hw > heatmap_max_w:
                heatmap_max_w = avg_hw
            sample_local = ref_monday + timedelta(days=d_idx, hours=h_idx)
            if tariff.tariff_mode in ('flat', 'tiered'):
                cell_tier = tariff.tariff_mode
            elif tariff.tariff_mode == 'tou_3tier':
                cell_tier = schedule_tier_at(sample_local, tariff, live['is_summer'])
            else:
                cell_tier = 'peak' if is_peak_hour(sample_local, tariff) else 'off_peak'
            hours_out.append({
                'hour': h_idx,
                'avg_w': round(avg_hw, 1),
                'kwh': round(c['kwh'], 4),
                'cost': round(c['cost'], 4),
                'samples': int(c['n']),
                'is_peak': cell_tier == 'peak',
                'tier': cell_tier,
            })
        heatmap_days.append({'day': d_idx, 'hours': hours_out})

    # Format GPU breakdown
    gpu_total_kwh = sum(g['kwh'] for g in gpu_acc.values())
    gpu_breakdown = []
    for g in sorted(gpu_acc.values(), key=lambda x: x['cost'], reverse=True):
        cnt = max(1, g['samples'])
        avg_w = g['w_sum'] / cnt
        avg_u = (g['util_sum'] / g['util_n']) if g['util_n'] else None
        avg_t = (g['temp_sum'] / g['temp_n']) if g['temp_n'] else None
        idle_pct = (g['idle_samples'] / g['util_n'] * 100.0) if g['util_n'] else 0.0
        eff = (avg_w / (avg_u / 10.0)) if (avg_u is not None and avg_u >= 5.0) else None
        gpu_breakdown.append({
            'node_id': g['node_id'],
            'node_name': g['node_name'],
            'gpu_index': g['gpu_index'],
            'gpu_name': g['gpu_name'],
            'kwh': round(g['kwh'], 4),
            'cost': round(g['cost'], 3),
            'share_pct': round((g['kwh'] / gpu_total_kwh * 100.0), 1) if gpu_total_kwh > 0 else 0.0,
            'avg_w': round(avg_w, 1),
            'max_w': round(g['max_w'], 1),
            'avg_utilization': round(avg_u, 1) if avg_u is not None else None,
            'avg_temperature_c': round(avg_t, 1) if avg_t is not None else None,
            'idle_pct': round(idle_pct, 1),
            'idle_kwh': round(g['idle_kwh'], 4),
            'idle_cost': round(g['idle_cost'], 3),
            'w_per_10pct_util': round(eff, 1) if eff is not None else None,
            'hours': round(g['hours'], 2),
        })

    # Format Node breakdown
    node_breakdown = []
    for na in sorted(node_acc.values(), key=lambda x: x['cost'], reverse=True):
        node_breakdown.append({
            'node_id': na['node_id'],
            'node_name': na['node_name'],
            'kwh': round(na['kwh'], 4),
            'gpu_kwh': round(na['gpu_kwh'], 4),
            'cost': round(na['cost'], 3),
            'share_pct': round((na['kwh'] / total_kwh * 100.0), 1) if total_kwh > 0 else 0.0,
            'avg_w': round(na['w_sum'] / max(1, na['samples']), 1),
            'max_w': round(na['max_w'], 1),
            'hours': round(na['hours'], 2),
            'simulated': na['simulated'],
        })

    # Format Model breakdown
    model_breakdown = []
    for ma in sorted(model_acc.values(), key=lambda x: x['cost'], reverse=True):
        j_count = len(ma['job_ids'])
        toks = sum(job_tokens.get(jid, 0) for jid in ma['job_ids'])
        model_breakdown.append({
            'model': ma['model'],
            'is_idle': ma['model'] == '__idle__',
            'kwh': round(ma['kwh'], 4),
            'cost': round(ma['cost'], 3),
            'share_pct': round((ma['kwh'] / total_kwh * 100.0), 1) if total_kwh > 0 else 0.0,
            'avg_w': round(ma['w_sum'] / max(1, ma['samples']), 1),
            'hours': round(ma['hours'], 2),
            'job_count': j_count,
            'cost_per_job': round(ma['cost'] / j_count, 4) if j_count > 0 else None,
            'total_tokens': toks,
            'cost_per_1k_tokens': round((ma['cost'] / toks) * 1000.0, 5) if toks > 0 else None,
        })

    summary = {
        'sample_count': total_rows,
        'observed_hours': round(observed_hours, 3),
        'has_simulated': has_simulated,
        'total_kwh': round(total_kwh, 4),
        'gpu_kwh': round(total_gpu_kwh, 4),
        'host_overhead_kwh': round(total_host_kwh, 4),
        'psu_loss_kwh': round(total_psu_kwh, 4),
        'base_energy_cost': round(base_energy_cost, 3),
        'fixed_charge_cost': round(fixed_charge_cost, 3),
        'tax_cost': round(tax_cost, 3),
        'total_cost': round(total_cost, 3),
        'current_cycle_kwh': round(current_cycle_total_kwh, 3) if tariff.tariff_mode == 'tiered' else None,
        'peak_kwh': round(peak_kwh, 4),
        'mid_peak_kwh': round(mid_peak_kwh, 4),
        'off_peak_kwh': round(off_peak_kwh, 4),
        'peak_kwh_share_pct': round(peak_kwh_share_pct, 1),
        'peak_cost': round(peak_cost, 3),
        'mid_peak_cost': round(mid_peak_cost, 3),
        'off_peak_cost': round(off_peak_cost, 3),
        'effective_rate': round(effective_rate, 4),
        'flat_equivalent_cost': round(flat_equiv_cost, 3),
        'tou_equivalent_cost': round(tou_equiv_cost, 3),
        'shift_50_peak_savings': round(shift_50_peak_savings, 3),
        'co2_kg': round(total_kwh * co2_factor, 4),
        'stats': {
            'mean_w': round(mean_w, 1),
            'median_w': round(median_w, 1),
            'p95_w': round(p95_w, 1),
            'max_w': round(max_w, 1),
            'min_w': round(min_w, 1),
            'std_w': round(std_w, 1),
            'load_factor': round(load_factor, 3),
            'avg_utilization': round(sum(util_values) / len(util_values), 1) if util_values else None,
            'avg_temperature_c': round(sum(temp_values) / len(temp_values), 1) if temp_values else None,
        },
        'forecast': {
            'daily_avg_kwh': round(daily_avg_kwh, 3),
            'daily_avg_cost': round(daily_avg_cost, 2),
            'projected_30d_kwh': round(projected_30d_kwh, 2),
            'projected_30d_cost': round(projected_30d_cost, 2),
            'projected_30d_co2_kg': round(projected_30d_co2, 2),
            'monthly_budget': budget,
            'budget_utilization_pct': budget_util_pct,
            'projected_days_to_budget': days_to_budget,
        },
    }

    # Query bills once and bound reconciliation telemetry scan strictly to bill periods
    bill_stmt = select(ElectricityBill).order_by(desc(ElectricityBill.billing_date), desc(ElectricityBill.created_at))
    if node_id:
        bill_stmt = bill_stmt.where((ElectricityBill.node_id == node_id) | (ElectricityBill.node_id.is_(None)))
    bills = db.scalars(bill_stmt).all()

    if range_key != 'all' and bills:
        valid_ranges: list[tuple[date, date]] = []
        for b in bills:
            ps = _parse_iso_date(b.period_start)
            pe = _parse_iso_date(b.period_end)
            if ps and pe and pe >= ps:
                valid_ranges.append((ps, pe))
        if valid_ranges:
            min_p_start = min(ps for ps, _ in valid_ranges)
            max_p_end = max(pe for _, pe in valid_ranges)
            tz = timezone(timedelta(hours=float(tariff.timezone_offset_hours)))
            recon_start_local = datetime(min_p_start.year, min_p_start.month, min_p_start.day, 0, 0, 0, tzinfo=tz)
            recon_end_local = datetime(max_p_end.year, max_p_end.month, max_p_end.day, 0, 0, 0, tzinfo=tz) + timedelta(days=1)
            query_start_utc = (
                _billing_cycle_start_utc(recon_start_local, cycle_months, tariff.timezone_offset_hours)
                if tariff.tariff_mode == 'tiered'
                else recon_start_local.astimezone(timezone.utc)
            )
            query_end_utc = recon_end_local.astimezone(timezone.utc)
            all_by_date: dict[str, dict[str, float]] = defaultdict(lambda: {'kwh': 0.0, 'cost': 0.0})
            recon_q = (
                select(PowerSample.recorded_at, PowerSample.interval_s, PowerSample.gpu_power_w)
                .where(
                    PowerSample.recorded_at >= query_start_utc,
                    PowerSample.recorded_at < query_end_utc,
                )
                .order_by(PowerSample.recorded_at.asc(), PowerSample.id.asc())
            )
            if not include_simulated:
                recon_q = recon_q.where(PowerSample.simulated.is_(False))
            if node_id:
                recon_q = recon_q.where(PowerSample.node_id == node_id)
            recon_cycle_cum: dict[tuple[int, int], float] = {}
            for rec_at, iv_s, g_pw in db.execute(recon_q):
                ts = rec_at if rec_at.tzinfo else rec_at.replace(tzinfo=timezone.utc)
                local_dt = _local_datetime(ts, tariff.timezone_offset_hours)
                local_d = local_dt.strftime('%Y-%m-%d')
                s_kwh = ((max(0.0, float(g_pw)) + base_w) * pue * (float(iv_s) / 3600.0)) / 1000.0
                if tariff.tariff_mode == 'tiered':
                    ckey = _billing_cycle_key(local_dt, cycle_months)
                    cum_before = recon_cycle_cum.get(ckey, cycle_baseline_kwh)
                    r_cost, _, _ = tiered_incremental_cost(
                        cum_before, s_kwh, tariff, local_dt.month in summer_months, cycle_scale=cycle_months
                    )
                    recon_cycle_cum[ckey] = cum_before + s_kwh
                else:
                    r_unit, _, _ = rate_at_timestamp(ts, tariff)
                    r_cost = s_kwh * r_unit
                all_by_date[local_d]['kwh'] += s_kwh
                all_by_date[local_d]['cost'] += r_cost * tax_mult
            telemetry_by_date = all_by_date

    bill_analytics = _compute_bill_analytics(
        db, tariff, node_id=node_id, telemetry_by_date=telemetry_by_date, bills=bills
    )
    cloud_savings = _compute_cloud_savings(
        db,
        tariff,
        start_utc=start_utc,
        node_id=node_id,
        include_simulated=include_simulated,
        electricity_cost=total_cost,
    )
    insights = _build_insights(summary, live, tariff, gpu_breakdown, bill_analytics)

    # Available recorded node options (exclude demo/simulated when include_simulated=False regardless of ENABLE_DEMO)
    seen_nodes: dict[str, str] = {}
    for n in db.scalars(select(Node).order_by(Node.name)).all():
        is_sim = (n.mode == 'demo') or bool((n.metrics or {}).get('simulated'))
        if is_sim and not include_simulated:
            continue
        seen_nodes[n.id] = n.name
    hist_nodes_q = select(PowerSample.node_id, PowerSample.node_name).distinct()
    if not include_simulated:
        hist_nodes_q = hist_nodes_q.where(PowerSample.simulated.is_(False))
    for nid, nname in db.execute(hist_nodes_q).all():
        seen_nodes.setdefault(nid, nname)

    return {
        'range': range_key,
        'bucket_seconds': bucket_s,
        'generated_at': current_utc.isoformat(),
        'tariff': _encode(tariff),
        'live': live,
        'summary': summary,
        'cloud_savings': cloud_savings,
        'timeseries': timeseries,
        'heatmap': {'max_w': round(heatmap_max_w, 1), 'days': heatmap_days},
        'gpu_breakdown': gpu_breakdown,
        'node_breakdown': node_breakdown,
        'model_breakdown': model_breakdown,
        'bill_analytics': bill_analytics,
        'insights': insights,
        'available_nodes': [{'id': k, 'name': v} for k, v in sorted(seen_nodes.items(), key=lambda kv: kv[1])],
    }


def export_energy_csv(
    db,
    *,
    target: str = 'timeseries',
    range_key: str = '24h',
    node_id: str | None = None,
    include_simulated: bool = False,
) -> tuple[str, str]:
    """Build a UTF-8 BOM CSV export and suggested filename."""
    data = compute_energy_analytics(db, range_key=range_key, node_id=node_id, include_simulated=include_simulated)
    cur = data['tariff']['currency']
    buf = io.StringIO()
    buf.write('\ufeff')  # UTF-8 BOM for clean Excel CJK display
    writer = csv.writer(buf)

    if target == 'bills':
        writer.writerow([
            'ID', 'Billing Date', 'Period Start', 'Period End', 'Label', 'Category',
            'Node ID', 'kWh', f'Cost ({cur})', f'Unit Rate ({cur}/kWh)',
            'Peak kWh', 'Off-Peak kWh', 'Telemetry kWh', 'GPU Share (%)', 'Notes',
        ])
        for b in data['bill_analytics']['bills']:
            writer.writerow([
                b['id'], b['billing_date'], b['period_start'], b['period_end'],
                b['label'], b['category'], b['node_id'] or '',
                b['kwh'], b['cost'], b['unit_rate'],
                b['peak_kwh'] if b['peak_kwh'] is not None else '',
                b['off_peak_kwh'] if b['off_peak_kwh'] is not None else '',
                b['telemetry_kwh'],
                b['gpu_share_pct'] if b['gpu_share_pct'] is not None else '',
                b['notes'] or '',
            ])
        return buf.getvalue(), f'gpu-electricity-bills-{range_key}.csv'

    if target == 'gpu':
        writer.writerow([
            'Node', 'GPU Index', 'GPU Name', 'Avg Power (W)', 'Peak Power (W)',
            'Energy (kWh)', f'Cost ({cur})', 'Share (%)', 'Avg Util (%)',
            'Avg Temp (C)', 'Idle Time (%)', 'Idle kWh', f'Idle Cost ({cur})', 'Hours',
        ])
        for g in data['gpu_breakdown']:
            writer.writerow([
                g['node_name'], g['gpu_index'], g['gpu_name'], g['avg_w'], g['max_w'],
                g['kwh'], g['cost'], g['share_pct'],
                g['avg_utilization'] if g['avg_utilization'] is not None else '',
                g['avg_temperature_c'] if g['avg_temperature_c'] is not None else '',
                g['idle_pct'], g['idle_kwh'], g['idle_cost'], g['hours'],
            ])
        return buf.getvalue(), f'gpu-power-breakdown-{range_key}.csv'

    # Default: timeseries
    writer.writerow([
        'Timestamp (UTC)', 'Local Label', 'Tariff Tier',
        'Avg Total Power (W)', 'Avg GPU Power (W)', 'Peak Power (W)', 'Min Power (W)',
        'Energy (kWh)', f'Estimated Cost ({cur})', 'Avg Util (%)', 'Avg Temp (C)', 'Samples',
    ])
    for pt in data['timeseries']:
        writer.writerow([
            pt['ts'], pt['label'], pt['tariff_tier'],
            pt['avg_total_w'], pt['avg_gpu_w'], pt['max_total_w'], pt['min_total_w'],
            pt['kwh'], pt['cost'],
            pt['avg_utilization'] if pt['avg_utilization'] is not None else '',
            pt['avg_temperature_c'] if pt['avg_temperature_c'] is not None else '',
            pt['samples'],
        ])
    return buf.getvalue(), f'gpu-energy-timeseries-{range_key}.csv'
