"""Claim-time dispatch: cluster snapshot, routing/yield, admission, resource recovery."""
from __future__ import annotations

import hashlib
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import desc, func, or_, select, text

from ..config import demo_enabled
from ..context_guard import estimate_needed_context_tokens
from ..energy import get_or_create_tariff, rate_at_timestamp
from ..manual_unload import draining_models, is_draining, is_manual_unload
from ..models import Event, Job, Node, SchedulerDecision, SchedulerPolicy, now
from .evaluation import (
    _job_compatible_model_for_node,
    evaluate_job_on_node,
    is_gpu_pinned_job,
    pinned_job_min_vram_mb,
    vram_recovery_candidate_gpus,
)
from .instances import mark_instance_demand
from .node_state import CandidateEval, GpuSlotInfo, NodeState, ServiceUsage, _normalize_cluster_compute_scores, compute_service_usage, evaluate_node_state, mark_comfy_demand
from .policy import (
    ACTIVE_STATUSES,
    BAND_NAMES,
    _ensure_utc,
    effective_band,
    get_job_sla_class,
    get_or_create_policy,
    priority_band,
)
from .throughput import ThroughputStats, compute_cluster_throughput
from .timeline import request_features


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
    mark_comfy_demand(node_states, queued_jobs)
    mark_instance_demand(node_states, queued_jobs)
    service_usage = compute_service_usage(db, policy, active_jobs, queued_jobs, now_ts)
    return policy, tariff, tariff_tier, node_states, active_jobs, queued_jobs, service_usage, throughput


def pick_best_candidate_model(
    db,
    candidate_models: list[str],
    *,
    source: str = 'api',
    preferred_node_id: str | None = None,
    session_id: str | None = None,
    sla_class: str | None = None,
    cache_routing: dict[str, Any] | None = None,
    now_ts: datetime | None = None,
) -> str:
    """Dynamically pick the best initial primary model from `candidate_models` using live cluster state."""
    if len(candidate_models) <= 1:
        return candidate_models[0]
    ts = now_ts or now()
    policy, _tariff, tariff_tier, node_states, _active_jobs, _queued_jobs, service_usage, throughput = _cluster_snapshot(db, ts)

    best_model = candidate_models[0]
    best_key: tuple[int, float, int, int] | None = None

    for idx, model_id in enumerate(candidate_models):
        params: dict[str, Any] = {'prompt': '(route-resolve)', 'max_tokens': 256}
        if preferred_node_id:
            params['preferred_node_id'] = preferred_node_id
        if session_id:
            params['session_id'] = session_id
        if sla_class:
            params['sla_class'] = sla_class
        if cache_routing:
            params['cache_routing'] = cache_routing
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
            rank_key = (0, -top.node_fit_score, 0 if top.warm_hit else 1, idx)
        elif compatible:
            top = max(compatible, key=lambda e: e.node_fit_score)
            rank_key = (1, -top.node_fit_score, 0 if top.warm_hit else 1, idx)
        else:
            rank_key = (2, 0.0, 1, idx)
        if best_key is None or rank_key < best_key:
            best_key = rank_key
            best_model = model_id
    return best_model


def _telemetry_age_s(node: Node, ts: datetime) -> float | None:
    raw = (node.metrics or {}).get('resource_metrics_sampled_at') if isinstance(node.metrics, dict) else None
    sampled = None
    if isinstance(raw, str) and raw:
        try:
            sampled = _ensure_utc(datetime.fromisoformat(raw))
        except ValueError:
            sampled = None
    ref = sampled or _ensure_utc(node.last_seen)
    return round(max(0.0, (ts - ref).total_seconds()), 1) if ref else None


def _candidate_snapshot(ev: CandidateEval, ts: datetime) -> dict[str, Any]:
    """One host's view of a job at decision time: eligibility, residency, slots, load, freshness."""
    st = ev.node_state
    return {
        'node_id': st.node.id,
        'effective_model': ev.effective_model,
        'runnable': ev.runnable,
        'blockers': list(ev.blockers),
        'guard_blockers': list(ev.guard_blockers),
        'warm_hit': ev.warm_hit,
        'model_fit': ev.model_fit,
        'cache_hit': ev.cache_hit,
        'node_fit_score': round(ev.node_fit_score, 3),
        'score': round(ev.score, 3),
        'slots': {
            'ready': st.ready_slot,
            'ready_gpu': st.ready_gpu_slot,
            'ready_batch': st.ready_batch_slot,
            'holders': len(st.holders),
            'free_gpus': len(st.free_gpu_indices),
        },
        'load': {
            'avg_util_pct': st.avg_util_pct,
            'vram_used_pct': st.vram_used_pct,
            'idle_score': round(st.idle_score, 3),
            'external_gpu_vram_mb': st.external_gpu_vram_mb,
        },
        'observed_model_ttft_ms': ev.observed_model_ttft_ms,
        'telemetry_age_s': _telemetry_age_s(st.node, ts),
    }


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


BLOCKED_LOG_INTERVAL_S = 60
BLOCKED_LOG_MAX_JOBS = 20


def _record_blocked(db, *, policy: SchedulerPolicy, node_state: NodeState, ts: datetime, reason_code: str,
                    queued_count: int, blocked: list[tuple[Job, list[str]]] | None = None) -> None:
    """Why a host with a claim attempt took nothing: one summary per host per interval.

    Hard blockers (no capability, wrong target, no slot, ...) skip a job silently in the claim loop;
    without this record an idle GPU next to a waiting queue cannot be explained afterwards.
    """
    node = node_state.node
    recent = db.scalar(select(SchedulerDecision.id).where(
        SchedulerDecision.action == 'blocked',
        SchedulerDecision.selected_node_id == node.id,
        SchedulerDecision.recorded_at >= ts - timedelta(seconds=BLOCKED_LOG_INTERVAL_S),
    ).limit(1))
    if recent is not None:
        return
    blocked = blocked or []
    counts = Counter(b for _, blockers in blocked for b in blockers)
    jobs = [
        {'job_id': j.id, 'model': j.model, 'source': j.source, 'blockers': blockers}
        for j, blockers in blocked[:BLOCKED_LOG_MAX_JOBS]
    ]
    top = '、'.join(f'{k}×{v}' for k, v in counts.most_common(3))
    reason = f'{node.name} 有認領請求但未派工（{reason_code}' + (f'；{top}' if top else '') + '）。'
    _record_decision(db, action='blocked', policy=policy, node_state=node_state, reason=reason, now_ts=ts, breakdown={
        'reason_code': reason_code,
        'queued': queued_count,
        'blocker_counts': dict(counts),
        'jobs': jobs,
        'jobs_truncated': max(0, len(blocked) - BLOCKED_LOG_MAX_JOBS),
        'slots': {
            'ready': node_state.ready_slot,
            'ready_gpu': node_state.ready_gpu_slot,
            'ready_batch': node_state.ready_batch_slot,
            'holders': len(node_state.holders),
            'free_gpus': len(node_state.free_gpu_indices),
        },
        'resource_guards': list(node_state.resource_guard_blockers),
        'telemetry_age_s': _telemetry_age_s(node, ts),
    })


def _admission_lock_key(source: str) -> int:
    digest = hashlib.sha256(f'gcc_admission:{source}'.encode('utf-8')).digest()[:8]
    return int.from_bytes(digest, 'big', signed=True)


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
    dialect = db.bind.dialect.name if db.bind is not None else 'postgresql'
    if dialect == 'postgresql':
        # Transaction-scoped per-source advisory lock prevents TOCTOU bursts past max_queued_per_source.
        db.execute(text('SELECT pg_advisory_xact_lock(:k)'), {'k': _admission_lock_key(source)})
    policy = get_or_create_policy(db)
    limit = int(policy.max_queued_per_source or 0)
    if limit <= 0:
        return True, None
    queued_count = int(
        db.scalar(select(func.count()).select_from(Job).where(Job.status == 'queued', Job.source == source)) or 0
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


HOST_PREFERENCE_TAGS_ZH = {
    'local_first': '本機優先',
    'remote_first': '遠端優先',
    'compute_first': '算力主機優先',
    'custom': '自訂主機順序',
}


def _summarize_dispatch_reason(cand: CandidateEval, policy: SchedulerPolicy, service_usage: dict[str, ServiceUsage]) -> str:
    tags: list[str] = []
    params = cand.job.parameters or {}
    if params.get('model_action'):
        return f"模型控制任務優先派送至指定主機 {cand.node_state.node.name}。"
    if cand.assigned_gpu_index is not None:
        tags.append(f'GPU {cand.assigned_gpu_index}')
    if cand.concurrent_llm_slots > 1:
        shared_in_flight = sum(1 for h in cand.node_state.holders if getattr(h, 'assigned_gpu_index', None) is None)
        tags.append(f'並發批次 {shared_in_flight + 1}/{cand.concurrent_llm_slots}')
    sla = get_job_sla_class(params)
    if sla != 'standard':
        tags.append(f'SLA={sla}')
    if float(cand.breakdown.get('host_preference', 0.0)) > 0.0:
        tags.append(HOST_PREFERENCE_TAGS_ZH.get(getattr(policy, 'host_preference', 'auto'), '主機優先順序'))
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
        (float(preferred.breakdown.get('host_preference', 0.0)) - float(claiming.breakdown.get('host_preference', 0.0)), '符合主機優先順序設定'),
    ]
    reasons = [label for delta, label in sorted(diffs, key=lambda x: -x[0]) if delta >= 0.25][:2]
    return '、'.join(reasons) if reasons else '綜合節點適配度較高'


def _latest_recovery(db, node_id: str) -> Job | None:
    return db.scalar(select(Job).where(
        Job.source == 'scheduler-recovery',
        Job.parameters['target_node_id'].as_string() == node_id,
    ).order_by(desc(Job.created_at), desc(Job.id)).limit(1))


def _recovery_attempts(db) -> dict[str, int]:
    """Recovery jobs created so far, by the waiting job each one was for."""
    counts: dict[str, int] = {}
    for job_id in db.scalars(select(Job.parameters['recovery_for_job_id'].as_string()).where(
            Job.source == 'scheduler-recovery')):
        if job_id:
            counts[job_id] = counts.get(job_id, 0) + 1
    return counts


def _pinned_models(db, node_id: str, comfy=None) -> set[str]:
    """Models an operator's latest completed load/unload left loaded on a host; recovery never evicts them."""
    controls = db.scalars(select(Job).where(
        Job.node_id == node_id, Job.status == 'completed',
        Job.parameters['model_action'].as_string().in_(('load', 'unload')),
    ).order_by(desc(Job.finished_at), desc(Job.created_at))).all()
    pinned: set[str] = set()
    seen: set[str] = set()
    comfy_reset = False
    for control in controls:
        if control.model == 'comfyui:*' and (control.parameters or {}).get('model_action') == 'unload':
            comfy_reset = True
        if comfy_reset and control.model.startswith('comfyui:'):
            continue
        # A temporary prefetch must neither create a pin nor erase an older manual pin.
        if (control.model.startswith('comfyui:') and control.parameters.get('model_action') == 'load'
                and control.parameters.get('pin') is False):
            continue
        if control.model not in seen:
            seen.add(control.model)
            if (control.parameters or {}).get('model_action') == 'load':
                pinned.add(control.model)
    return _resident_pins(pinned, comfy)


def _resident_pins(pinned, comfy):
    """Discard stale ComfyUI load history only when every resident file is identified."""
    if not isinstance(comfy, dict) or comfy.get('loaded_models_telemetry') != 'online':
        return pinned
    models = comfy.get('loaded_models')
    if not isinstance(models, list) or not models or len(models) >= 32:
        return pinned
    def filename(path):
        return path.replace(chr(92), '/').rsplit('/', 1)[-1].casefold()
    resident = set()
    for model in models:
        if not isinstance(model, dict) or model.get('name_source') != 'cached_init':
            return pinned
        files = model.get('files')
        if not isinstance(files, list) or not files or len(files) >= 6:
            return pinned
        for file in files:
            if not isinstance(file, str) or not file or len(file) >= 180:
                return pinned
            resident.add(filename(file))
    return {m for m in pinned if not m.startswith('comfyui:') or filename(m.split(':', 1)[1]) in resident}


def _positive_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if val > 0.0 else None


def _gpu_slots_by_index(state: NodeState) -> dict[int, GpuSlotInfo]:
    return {g.index: g for g in state.gpu_slots}


def _gpu_is_quiet(gpu: GpuSlotInfo | None) -> bool:
    return gpu is not None and gpu.util_pct is not None and 0.0 <= gpu.util_pct <= 20.0


def _comfyui_reclaimable_on_gpu(state: NodeState, gpu_index: int) -> float:
    """Reclaimable MiB from an idle ComfyUI cache on `gpu_index`, or 0 when absent/unsafe/unknown."""
    comfy_gpus = state.comfy_gpus
    if not comfy_gpus or gpu_index not in comfy_gpus:
        return 0.0
    if state.comfyui_running or state.comfyui_pending:
        return 0.0
    if comfy_gpus & state.occupied_gpu_indices:
        return 0.0
    by_idx = _gpu_slots_by_index(state)
    if any(not _gpu_is_quiet(by_idx.get(idx)) for idx in comfy_gpus):
        return 0.0

    metrics = state.node.metrics if isinstance(state.node.metrics, dict) else {}
    proc_mb = 0.0
    for pos, raw_gpu in enumerate(metrics.get('gpus') or []):
        if not isinstance(raw_gpu, dict):
            continue
        raw_idx = raw_gpu.get('index')
        idx = raw_idx if isinstance(raw_idx, int) and not isinstance(raw_idx, bool) else pos
        if idx != gpu_index:
            continue
        for proc in raw_gpu.get('other_processes') or []:
            if isinstance(proc, dict) and proc.get('category') == 'comfyui':
                mb = _positive_float(proc.get('memory_used_mb'))
                if mb is not None:
                    proc_mb += mb

    if len(comfy_gpus) == 1:
        comfy = metrics.get('comfyui') if isinstance(metrics.get('comfyui'), dict) else {}
        torch_reserved = sum(
            _positive_float(d.get('torch_vram_total')) or 0.0
            for d in comfy.get('devices') or []
            if isinstance(d, dict)
        )
        cached_models = sum(
            _positive_float(m.get('vram_bytes')) or 0.0
            for m in comfy.get('loaded_models') or []
            if isinstance(m, dict)
        )
        cache_mb = max(torch_reserved, cached_models) / (1024.0 * 1024.0)
        if cache_mb > 0.0:
            return cache_mb
    return proc_mb


def _managed_llama_reclaimable_on_gpu(state: NodeState, model_id: str, gpu_index: int) -> float:
    """Reclaimable MiB from an idle agent-managed llama-server instance on `gpu_index`."""
    if not model_id.startswith('lmstudio:'):
        return 0.0
    model_name = model_id.split(':', 1)[1]
    metrics = state.node.metrics if isinstance(state.node.metrics, dict) else {}
    lms = metrics.get('lmstudio') if isinstance(metrics.get('lmstudio'), dict) else {}
    loaded = lms.get('loaded_models') if isinstance(lms.get('loaded_models'), list) else []
    entry = next(
        (
            item for item in loaded
            if isinstance(item, dict) and item.get('name') == model_name and not item.get('replica_gpu_uuid')
        ),
        None,
    )
    if entry is None:
        return 0.0

    def _entry_fallback_mb(gpu_count: int) -> float:
        raw_bytes = _positive_float(entry.get('vram_bytes')) or _positive_float(entry.get('size_bytes'))
        if raw_bytes is None or gpu_count <= 0:
            return 0.0
        return (raw_bytes / (1024.0 * 1024.0)) / gpu_count

    observed = entry.get('observed_gpus')
    model_gpus: set[int] = set()
    on_gpu_mb = 0.0
    if isinstance(observed, list) and observed:
        for row in observed:
            if not isinstance(row, dict):
                continue
            idx = row.get('index')
            if isinstance(idx, int) and not isinstance(idx, bool):
                model_gpus.add(idx)
                if idx == gpu_index:
                    mb = _positive_float(row.get('memory_used_mb'))
                    if mb is not None:
                        on_gpu_mb += mb
        if gpu_index not in model_gpus:
            return 0.0
        if on_gpu_mb <= 0.0:
            on_gpu_mb = _entry_fallback_mb(len(model_gpus))
    else:
        placement = entry.get('configured_placement') if isinstance(entry.get('configured_placement'), dict) else {}
        indices = placement.get('gpu_indices')
        if not isinstance(indices, list) or not indices:
            return 0.0
        model_gpus = {i for i in indices if isinstance(i, int) and not isinstance(i, bool)}
        if gpu_index not in model_gpus:
            return 0.0
        on_gpu_mb = _entry_fallback_mb(len(model_gpus))

    if on_gpu_mb <= 0.0 or (model_gpus & state.occupied_gpu_indices):
        return 0.0
    by_idx = _gpu_slots_by_index(state)
    if any(not _gpu_is_quiet(by_idx.get(idx)) for idx in model_gpus):
        return 0.0
    return on_gpu_mb


def _gpu_fits_after_reclaim(gpu: GpuSlotInfo, reclaim_mb: float, min_vram_mb: int, policy: SchedulerPolicy) -> bool:
    if reclaim_mb <= 0.0 or gpu.free_vram_mb is None:
        return False
    if min_vram_mb > 0 and (gpu.free_vram_mb + reclaim_mb) < min_vram_mb:
        return False
    if gpu.total_vram_mb is not None and gpu.total_vram_mb > 0.0 and gpu.used_vram_mb is not None:
        projected_used = max(0.0, gpu.used_vram_mb - reclaim_mb)
        if (projected_used / gpu.total_vram_mb * 100.0) >= policy.vram_guard_pct:
            return False
    return True


def _schedule_resource_recovery(db, state, queued_jobs, node_states, usage, policy, tier, ts):
    """Create one bounded, host-locked unload job; clients never own recovery state.

    Called only after this host has no runnable job. Native agents advertise the
    cache/model ownership they can safely handle. External Ollama/LM Studio/vLLM
    services without an idle/lifecycle contract are intentionally not evicted.
    """
    node = state.node
    metrics = node.metrics or {}
    support = metrics.get('resource_recovery') or {}
    if (not policy.auto_resource_recovery or not (state.ready_slot or state.ready_gpu_slot)
            or state.is_remote or node.mode != 'host' or node.auth_password_hash
            or 'resource.recovery' not in (node.capabilities or [])
            or not isinstance(support, dict) or support.get('supported') is not True):
        return None
    previous = _latest_recovery(db, node.id)
    if previous:
        if previous.status in ('queued', *ACTIVE_STATUSES):
            return None
        last_attempt = _ensure_utc(previous.finished_at or previous.created_at)
        if last_attempt and (ts - last_attempt).total_seconds() < policy.recovery_cooldown_s:
            return None
    if any((j.parameters or {}).get('model_action') and
           (j.parameters or {}).get('target_node_id') == node.id for j in queued_jobs):
        return None

    # Whole-host recovery requires every card on the host to be idle and quiet.
    host_last_finished = db.scalar(select(Job.finished_at).where(
        Job.node_id == node.id, Job.finished_at.is_not(None),
    ).order_by(desc(Job.finished_at)).limit(1))
    host_quiet = (
        state.ready_slot
        and not state.comfyui_running
        and not state.comfyui_pending
        and state.max_util_pct is not None
        and state.max_util_pct <= 20
        and (not host_last_finished or (ts - _ensure_utc(host_last_finished)).total_seconds() >= policy.recovery_idle_s)
    )

    caps = set(node.capabilities or [])
    comfy = metrics.get('comfyui') or {}
    comfy_cache_idle = (
        support.get('comfyui_cache') is True
        and 'comfyui.model_control' in caps
        and comfy.get('queue_status') == 'online'
        and isinstance(comfy.get('running'), list) and not comfy['running']
        and isinstance(comfy.get('pending'), list) and not comfy['pending']
        and not state.comfyui_running
        and not state.comfyui_pending
    )

    attempts_by_job: dict[str, int] | None = None
    pinned: set[str] | None = None
    gpu_last_finished_cache: dict[int, datetime | None] = {}

    def _gpu_quiet_interval_elapsed(gpu_index: int) -> bool:
        if gpu_index not in gpu_last_finished_cache:
            gpu_last_finished_cache[gpu_index] = db.scalar(select(Job.finished_at).where(
                Job.node_id == node.id,
                Job.finished_at.is_not(None),
                or_(Job.assigned_gpu_index == gpu_index, Job.assigned_gpu_index.is_(None)),
            ).order_by(desc(Job.finished_at)).limit(1))
        last_fin = gpu_last_finished_cache[gpu_index]
        return not last_fin or (ts - _ensure_utc(last_fin)).total_seconds() >= policy.recovery_idle_s

    def last_used(model: str) -> datetime:
        cond = Job.model.like('comfyui:%') if model == 'comfyui:*' else (Job.model == model)
        used = db.scalar(select(Job.finished_at).where(
            Job.node_id == node.id, cond, Job.finished_at.is_not(None),
        ).order_by(desc(Job.finished_at)).limit(1))
        return _ensure_utc(used) or datetime.min.replace(tzinfo=timezone.utc)

    def _emit_recovery(waiting: Job, evaluation: CandidateEval, model: str, gpu: GpuSlotInfo | None = None):
        params: dict[str, Any] = {
            'model_action': 'unload',
            'target_node_id': node.id,
            'resource_recovery': True,
            'recovery_for_job_id': waiting.id,
            'recovery_guards': evaluation.guard_blockers,
        }
        if gpu is not None:
            params['gpu_index'] = gpu.index
        recovery = Job(
            name='自動調整：釋放閒置模型 ' + model[:95],
            source='scheduler-recovery',
            model=model,
            priority=10,
            created_at=ts,
            parameters=params,
        )
        db.add(recovery)
        db.flush()
        gpu_note = f'（GPU {gpu.index}）' if gpu is not None else ''
        reason = f'資源不足，自動釋放閒置模型 {model}{gpu_note}；完成後等待新的資源回報再派工。'
        db.add(Event(job_id=waiting.id, message=reason))
        db.add(Event(job_id=recovery.id, message=reason))
        meta: dict[str, Any] = {
            'resource_recovery': True,
            'recovery_for_job_id': waiting.id,
            'guard_blockers': evaluation.guard_blockers,
        }
        if gpu is not None:
            meta['gpu_index'] = gpu.index
            meta['assigned_gpu_index'] = gpu.index
            meta['assigned_gpu_uuid'] = gpu.uuid
        _record_decision(
            db, action='dispatch', policy=policy, job=recovery,
            node_state=state, reason=reason, breakdown=meta, now_ts=ts,
        )
        return recovery, reason, meta

    for waiting in sorted(queued_jobs, key=lambda j: (-j.priority, _ensure_utc(j.created_at) or ts)):
        if (waiting.parameters or {}).get('model_action'):
            continue
        evaluation = evaluate_job_on_node(waiting, state, usage, policy, tier, ts)
        if evaluation.blockers or not evaluation.guard_blockers:
            continue
        guard_set = set(evaluation.guard_blockers)
        if not guard_set.intersection({
            'ram_pressure_guard', 'ram_headroom_guard', 'memory_stall_guard',
            'vram_cold_load_guard', 'display_gpu_guard',
        }):
            continue
        if (ts - (_ensure_utc(waiting.created_at) or ts)).total_seconds() < policy.recovery_idle_s:
            continue
        if any(other.node.id != node.id and evaluate_job_on_node(
            waiting, other, usage, policy, tier, ts).runnable for other in node_states.values()):
            continue
        # Both lookups read jobs.parameters (it holds whole prompts) and run inside the claim's node lock: once per
        # host per claim, not once per waiting job. Per job they held the lock for minutes with many guard-blocked jobs.
        if attempts_by_job is None:
            attempts_by_job = _recovery_attempts(db)
        if attempts_by_job.get(waiting.id, 0) >= 3:
            continue
        if pinned is None:
            pinned = _pinned_models(db, node.id, comfy)
        # Only the agent's own llama-server processes and idle ComfyUI cache.
        managed_choices = [
            m for m in support.get('managed_models', [])
            if isinstance(m, str) and len(m) <= 100 and m.startswith('lmstudio:')
            and m != evaluation.effective_model and m not in pinned
            and (m.split(':', 1)[0] + '.model_control') in caps
        ]
        comfy_eligible = (
            comfy_cache_idle
            and not any(m.startswith('comfyui:') for m in pinned)
            and not (waiting.model.startswith('comfyui:') and evaluation.warm_hit)
        )

        # Per-GPU recovery for single-GPU pinned jobs blocked by VRAM on otherwise-eligible cards:
        # check each card's own idle state and reclaimable VRAM (ComfyUI cache + managed llama) rather than the whole host.
        ram_or_stall_blocked = bool(guard_set.intersection({'ram_pressure_guard', 'ram_headroom_guard', 'memory_stall_guard'}))
        if is_gpu_pinned_job(waiting, evaluation.effective_model) and 'vram_cold_load_guard' in guard_set and not ram_or_stall_blocked:
            min_vram_mb = pinned_job_min_vram_mb(waiting, evaluation.effective_model)
            for gpu in vram_recovery_candidate_gpus(waiting, evaluation.effective_model, state, policy):
                if not _gpu_is_quiet(gpu) or not _gpu_quiet_interval_elapsed(gpu.index):
                    continue
                items_on_gpu: list[tuple[str, float]] = []
                if comfy_eligible:
                    comfy_mb = _comfyui_reclaimable_on_gpu(state, gpu.index)
                    if comfy_mb > 0.0:
                        items_on_gpu.append(('comfyui:*', comfy_mb))
                for m in managed_choices:
                    llama_mb = _managed_llama_reclaimable_on_gpu(state, m, gpu.index)
                    if llama_mb > 0.0:
                        items_on_gpu.append((m, llama_mb))
                total_reclaim_mb = sum(mb for _, mb in items_on_gpu)
                if not _gpu_fits_after_reclaim(gpu, total_reclaim_mb, min_vram_mb, policy):
                    continue
                model = min((m for m, _ in items_on_gpu), key=lambda m: (last_used(m), m))
                return _emit_recovery(waiting, evaluation, model, gpu=gpu)
            continue

        if not host_quiet:
            continue
        choices = list(managed_choices) + (['comfyui:*'] if comfy_eligible else [])
        if not choices:
            continue
        model = min(choices, key=lambda m: (last_used(m), m))
        return _emit_recovery(waiting, evaluation, model)
    return None


# Blockers a host clears by itself once its current work finishes (jobs are never interrupted).
_DRAINABLE_BLOCKERS = frozenset({'slot_occupied'})
_DRAINABLE_GUARDS = frozenset({'vram_cold_load_guard', 'ram_pressure_guard', 'ram_headroom_guard', 'memory_stall_guard'})


def _is_service_job(job: Job) -> bool:
    params = job.parameters or {}
    return any(params.get(k) for k in ('model_action', 'storage_delete', 'resource_recovery'))


def _drainable(ev: CandidateEval) -> bool:
    """Waiting on this host only for running work to finish or for resources that work holds."""
    return (
        not ev.runnable
        and set(ev.blockers) <= _DRAINABLE_BLOCKERS
        and set(ev.guard_blockers) <= _DRAINABLE_GUARDS
    )


def _drain_for_higher_priority(
    db,
    claiming_state: NodeState,
    queued_jobs: list[Job],
    runnable_candidates: list[CandidateEval],
    evals_here: dict[str, CandidateEval],
    node_states: dict[str, NodeState],
    service_usage,
    policy: SchedulerPolicy,
    tariff_tier: str,
    throughput,
    ts: datetime,
) -> list[CandidateEval]:
    """Stop starting lower-priority work on a host a higher-priority job is waiting for.

    Running jobs are never interrupted: the host finishes them, then the waiting job takes the
    freed slot (or resource recovery frees memory for it). Only one host drains per waiting job,
    the one it fits best, and only while the job cannot run anywhere right now.
    Returns the candidates that must not start on this host.
    """
    if not getattr(policy, 'strict_priority_bands', True):
        return []
    lower = [c for c in runnable_candidates if not _is_service_job(c.job)]
    if not lower:
        return []
    lowest_band = min(effective_band(c.job, ts, policy) for c in lower)
    drain_after = float(getattr(policy, 'drain_after_s', 10) or 0)
    drain_max = float(getattr(policy, 'drain_max_s', 900) or 0)

    waiting = sorted(
        (j for j in queued_jobs if not _is_service_job(j) and priority_band(j.priority) > lowest_band),
        key=lambda j: (-priority_band(j.priority), _ensure_utc(j.created_at) or ts, j.id),
    )
    for held in waiting:
        here = evals_here.get(held.id)
        if here is None or not _drainable(here):
            continue
        wait_s = max(0.0, (ts - (_ensure_utc(held.created_at) or ts)).total_seconds())
        if wait_s < drain_after or (drain_max > 0 and wait_s >= drain_after + drain_max):
            continue
        best: CandidateEval | None = here
        runnable_elsewhere = False
        for nid, st in node_states.items():
            if nid == claiming_state.node.id:
                continue
            ev = evaluate_job_on_node(held, st, service_usage, policy, tariff_tier, ts,
                                      allow_fallback=False, throughput=throughput, all_node_states=node_states)
            if ev.runnable:
                runnable_elsewhere = True
                break
            if _drainable(ev) and (ev.node_fit_score, nid) > (best.node_fit_score, best.node_state.node.id):
                best = ev
        if runnable_elsewhere or best is not here:
            continue

        held_band = priority_band(held.priority)
        scoped_gpu = here.assigned_gpu_index
        drained = [
            c for c in lower
            if effective_band(c.job, ts, policy) < held_band
            and (scoped_gpu is None or c.assigned_gpu_index is None or c.assigned_gpu_index == scoped_gpu)
        ]
        if not drained:
            continue
        reasons = list(here.blockers) + list(here.guard_blockers)
        _record_decision(
            db,
            action='drain',
            policy=policy,
            job=held,
            node_state=claiming_state,
            score=here.score,
            reason=(
                f"{claiming_state.node.name} 暫停開始較低優先任務（{len(drained)} 筆），"
                f"執行中的任務照常完成後改派高優先任務（{'、'.join(reasons)}）。"
            ),
            breakdown={
                'held_job_id': held.id,
                'held_band': BAND_NAMES.get(held_band, str(held_band)),
                'held_priority': held.priority,
                'held_wait_s': round(wait_s, 1),
                'held_blockers': reasons,
                'scoped_gpu_index': scoped_gpu,
                'drained_job_ids': [c.job.id for c in drained[:20]],
                'drained_count': len(drained),
            },
            throttle_s=30,
            now_ts=ts,
        )
        return drained
    return []


def _prefer_work_only_this_host_can_run(
    candidates: list[CandidateEval],
    node_id: str,
    node_states: dict[str, NodeState],
    throughput: ThroughputStats | None,
    policy: SchedulerPolicy,
    ts: datetime,
) -> list[CandidateEval]:
    """A host that can run queued work no other online host can take runs that work first.

    Work other hosts can also serve then waits for them rather than taking the one host able to drain the rest
    of the queue (e.g. chat requests filling the only ComfyUI host while images pile up). It applies only while
    such work is runnable here, never against a higher priority band, and never to model actions.
    """
    others = [st for nid, st in node_states.items() if nid != node_id and st.online and not st.maintenance]

    def only_here(cand: CandidateEval) -> bool:
        params = cand.job.parameters or {}
        if any(params.get(k) for k in ('model_action', 'storage_delete', 'resource_recovery')):
            return False
        if params.get('target_node_id') == node_id:
            return True
        return not any(
            _job_compatible_model_for_node(cand.job, st, allow_fallback=True, throughput=throughput,
                                           policy=policy, now_ts=ts)[0] is not None
            for st in others
        )

    scarce = {c.job.id for c in candidates if only_here(c)}
    if not scarce or len(scarce) == len(candidates):
        return candidates
    top_band = max(effective_band(c.job, ts, policy) for c in candidates if c.job.id in scarce)
    return [
        c for c in candidates
        if c.job.id in scarce or (c.job.parameters or {}).get('model_action') or effective_band(c.job, ts, policy) > top_band
    ]


def pick_idle_comfy_release(db, node, ts):
    """Called under the claim's node lock. Unrelated LLM traffic need not drain."""
    metrics = node.metrics or {}
    recovery = metrics.get('resource_recovery') or {}
    comfy = metrics.get('comfyui') or {}
    if (node.maintenance or node.connection_host or node.auth_password_hash or node.mode != 'host'
            or not {'comfyui.model_control', 'resource.recovery'}.issubset(node.capabilities or [])
            or not isinstance(recovery, dict) or recovery.get('supported') is not True
            or recovery.get('comfyui_cache') is not True or not isinstance(comfy, dict)
            or comfy.get('queue_status') != 'online' or comfy.get('running') != [] or comfy.get('pending') != []):
        return None
    idle = _positive_float(recovery.get('comfyui_idle_s'))
    if not idle:
        return None
    policy = get_or_create_policy(db)
    ttl = policy.idle_cache_release_s
    if not ttl or not policy.auto_resource_recovery:
        return None
    swap = _positive_float(metrics.get('swap_total_gb'))
    if ((_positive_float(metrics.get('ram_percent')) or 0) >= 80
            or (swap and (_positive_float(metrics.get('swap_used_gb')) or 0) >= swap * .7)):
        ttl = min(ttl, policy.recovery_idle_s)
    if idle < ttl:
        return None
    previous = _latest_recovery(db, node.id)
    if previous and (previous.status in ('queued', *ACTIVE_STATUSES)
                     or not previous.finished_at
                     or (ts - _ensure_utc(previous.finished_at)).total_seconds() < policy.recovery_cooldown_s):
        return None
    # Agent samples can miss short jobs between heartbeats. Check the central history too.
    target = Job.parameters['target_node_id'].as_string()
    conflict = db.scalar(select(Job.id).where(Job.model.like('comfyui:%'), or_(
        (Job.status == 'queued') & (target.is_(None) | (target == node.id)),
        (Job.node_id == node.id) & (Job.status.in_(ACTIVE_STATUSES) |
                                  (Job.finished_at > ts - timedelta(seconds=ttl))),
    )).limit(1))
    if conflict or any(m.startswith('comfyui:') for m in _pinned_models(db, node.id, comfy)):
        return None
    job = Job(name='自動釋放閒置 ComfyUI 快取', source='scheduler-recovery', model='comfyui:*',
              priority=10, created_at=ts, parameters={'model_action': 'unload', 'target_node_id': node.id,
                                                       'resource_recovery': True, 'idle_cache_release': True})
    db.add(job)
    db.flush()
    return job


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

    if not queued_jobs:
        return None
    if not (claiming_state.ready_slot or claiming_state.ready_gpu_slot or claiming_state.ready_batch_slot):
        _record_blocked(db, policy=policy, node_state=claiming_state, ts=ts, reason_code='no_ready_slot',
                        queued_count=len(queued_jobs))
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
            _record_blocked(db, policy=policy, node_state=claiming_state, ts=ts,
                            reason_code='awaiting_recovery_heartbeat', queued_count=len(queued_jobs))
            return None

    other_ready_states = [
        st for nid, st in node_states.items()
        if nid != claiming_node.id and (st.ready_slot or st.ready_gpu_slot or st.ready_batch_slot)
    ]

    runnable_candidates: list[CandidateEval] = []
    evals_here: dict[str, CandidateEval] = {}
    blocked_jobs: list[tuple[Job, list[str]]] = []
    deferred_or_yielded = 0
    untargeted_llm_demand = Counter(
        job.model for job in queued_jobs if job.model.startswith('lmstudio:')
        and not any((job.parameters or {}).get(k) for k in ('target_node_id', 'model_action', 'storage_delete', 'resource_recovery'))
    )

    draining = draining_models(queued_jobs, claiming_node.id)
    for job in queued_jobs:
        params = job.parameters or {}
        is_control = bool(params.get('model_action'))
        if is_manual_unload(job):
            continue  # Manual unloads have their own lane (manual_unload.pick_manual_unload), not a slot.

        # Primary availability check across ALL ready nodes (determines whether fallback is permitted now).
        primary_ready_elsewhere = any(
            (not is_control)
            and (_job_compatible_model_for_node(job, st, allow_fallback=False, throughput=throughput, policy=policy, now_ts=ts)[0] is not None)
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
        cand = evaluate_job_on_node(
            job,
            claiming_state,
            service_usage,
            policy,
            tariff_tier,
            ts,
            allow_fallback=False,
            throughput=throughput,
            all_node_states=node_states,
        )

        # Permit fallback on this host when no other ready host can run the primary AND
        # this host either lacks the primary or the primary is blocked only by model-level guards
        # (model circuit open or cold-load VRAM guard where a warm healthy fallback may exist).
        _MODEL_SCOPED_GUARDS = {'model_circuit_open', 'vram_cold_load_guard'}
        primary_blocked_only_by_model = (
            (cand.blockers == ['unsupported_capability'] and not cand.guard_blockers)
            or (
                not cand.blockers
                and bool(cand.guard_blockers)
                and set(cand.guard_blockers).issubset(_MODEL_SCOPED_GUARDS)
            )
        )
        if (
            not is_control
            and not cand.runnable
            and not primary_ready_elsewhere
            and primary_blocked_only_by_model
            and params.get('fallback_models')
        ):
            fb_cand = evaluate_job_on_node(
                job,
                claiming_state,
                service_usage,
                policy,
                tariff_tier,
                ts,
                allow_fallback=True,
                force_fallback=True,
                throughput=throughput,
                all_node_states=node_states,
            )
            if fb_cand.runnable:
                cand = fb_cand
        evals_here[job.id] = cand

        if not is_control and is_draining(draining, cand.effective_model):
            # A manual unload of this model is waiting for its in-flight jobs on this host.
            blocked_jobs.append((job, ['model_unloading']))
            continue

        if cand.blockers:
            blocked_jobs.append((job, list(cand.blockers)))
            continue

        if cand.guard_blockers:
            deferred_or_yielded += 1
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
            # Reserve enough work for the faster hosts without leaving usable capacity
            # idle through the reservation window when the same model has a backlog.
            other_capacity = sum(
                max(len(st.free_gpu_indices), st.warm_model_slots.get(job.model, 1) - len(st.holders), 1)
                for st in other_ready_states
                if job.model in (st.node.capabilities or [])
            ) if job.model in untargeted_llm_demand else 0
            spread_backlog = (
                not params.get('target_node_id') and cand.effective_model == job.model
                and 0 < other_capacity < untargeted_llm_demand.get(job.model, 0)
            )
            if not spread_backlog and wait_s < float(policy.route_reservation_s):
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
                            'request': request_features(params, cand.cache_hit),
                            'candidates': [_candidate_snapshot(cand, ts), _candidate_snapshot(best_other, ts)],
                        },
                        throttle_s=10,
                        now_ts=ts,
                    )
                    deferred_or_yielded += 1
                    continue

        runnable_candidates.append(cand)

    drained = _drain_for_higher_priority(
        db, claiming_state, queued_jobs, runnable_candidates, evals_here, node_states,
        service_usage, policy, tariff_tier, throughput, ts,
    )
    if drained:
        drained_ids = {c.job.id for c in drained}
        runnable_candidates = [c for c in runnable_candidates if c.job.id not in drained_ids]
        blocked_jobs.extend((c.job, ['drain_for_higher_priority']) for c in drained)

    runnable_candidates = _prefer_work_only_this_host_can_run(
        runnable_candidates, claiming_node.id, node_states, throughput, policy, ts)

    if not runnable_candidates:
        if blocked_jobs:
            # Guard defers and yields keep their own per-job records; this covers the silent skips.
            _record_blocked(db, policy=policy, node_state=claiming_state, ts=ts,
                            reason_code='all_blocked' if not deferred_or_yielded else 'blocked_or_deferred',
                            queued_count=len(queued_jobs), blocked=blocked_jobs)
        return _schedule_resource_recovery(db, claiming_state, queued_jobs,
            node_states, service_usage, policy, tariff_tier, ts)

    runnable_candidates.sort(
        key=lambda c: (
            0 if (c.job.parameters or {}).get('model_action') else 1,
            -effective_band(c.job, ts, policy),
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

        # Queue lookahead for the same model: lets adaptive runtimes size context once for a burst
        # (anti-thrashing) and detect short-request bursts eligible for baseline auto-revert.
        lookahead_needed_tokens = 0
        queued_same_model_short_count = 0
        for qj in queued_jobs:
            if qj.id == locked.id or qj.model != cand.effective_model:
                continue
            q_params = qj.parameters if isinstance(qj.parameters, dict) else {}
            if q_params.get('model_action') or q_params.get('storage_delete') or q_params.get('resource_recovery'):
                continue
            q_needed, _, _ = estimate_needed_context_tokens(q_params)
            if q_needed > lookahead_needed_tokens:
                lookahead_needed_tokens = q_needed
            if q_needed <= 4096:
                queued_same_model_short_count += 1

        reason = _summarize_dispatch_reason(cand, policy, service_usage)
        # Decision snapshot: the chosen host and every other host's evaluation of the same job.
        candidate_rows = [_candidate_snapshot(cand, ts)]
        if not (locked.parameters or {}).get('model_action'):
            for nid, other_st in node_states.items():
                if nid == claiming_node.id:
                    continue
                candidate_rows.append(_candidate_snapshot(evaluate_job_on_node(
                    locked, other_st, service_usage, policy, tariff_tier, ts,
                    allow_fallback=False, throughput=throughput, all_node_states=node_states,
                ), ts))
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
            'assigned_gpu_index': cand.assigned_gpu_index,
            'assigned_gpu_uuid': cand.assigned_gpu_uuid,
            'concurrent_llm_slots': cand.concurrent_llm_slots,
            'needs_ctx_expand': cand.needs_ctx_expand,
            'lookahead_needed_tokens': lookahead_needed_tokens,
            'queued_same_model_short_count': queued_same_model_short_count,
            'request': request_features(locked.parameters, cand.cache_hit),
            'candidates': candidate_rows,
        }
        if cand.replica_load_config is not None:
            meta['replica_load_config'] = cand.replica_load_config
        if cand.shares_host:
            meta['shares_host'] = True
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
