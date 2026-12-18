"""Read-only views: queue ranking, wait explanations, dispatch simulation and scheduler state."""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import desc, select

from ..energy import rate_at_timestamp
from ..models import Job, SchedulerDecision, SchedulerPolicy, now
from .dispatch import _cluster_snapshot, _summarize_dispatch_reason
from .evaluation import evaluate_job_on_node
from .instances import LiveInstance, live_instances
from .node_state import CandidateEval, NodeState, ServiceUsage, is_confined_comfyui_holder, replica_model_id
from .policy import (
    BAND_NAMES,
    SLA_BASE_BOOST,
    _encode,
    _ensure_utc,
    effective_band,
    get_job_sla_class,
    priority_band,
    serialize_policy,
)
from .throughput import ThroughputStats, normalize_model_key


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
            -effective_band(item['job'], now_ts, policy),
            -item['score'],
            _ensure_utc(item['job'].created_at) or now_ts,
            item['job'].id,
        )
    )
    return entries


def _recent_drain(db, job_id: str, ts: datetime, window_s: int = 60) -> SchedulerDecision | None:
    """Latest drain decision that holds a host for this job or keeps this job off a host."""
    rows = db.scalars(
        select(SchedulerDecision)
        .where(SchedulerDecision.action == 'drain', SchedulerDecision.recorded_at >= ts - timedelta(seconds=window_s))
        .order_by(desc(SchedulerDecision.recorded_at))
        .limit(20)
    ).all()
    for row in rows:
        meta = row.breakdown if isinstance(row.breakdown, dict) else {}
        if row.job_id == job_id or job_id in (meta.get('drained_job_ids') or []):
            return row
    return None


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
        elif compatible and all('context_length_exceeded' in n['blockers'] for n in compatible):
            reason = 'context_length_exceeded'
            summary = '提示詞長度超過所有相容主機目前載入的上下文上限（Context Length），請縮短輸入、調高模型 Context Length 或啟用 context_overflow="truncate"。'
            decision_action = 'context_length_exceeded'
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

    band = effective_band(job, ts, policy)
    priority_note = None
    if job.status == 'queued':
        ahead = 0
        for item in ranked:
            if item['job'].id == job.id:
                break
            if not item['is_control'] and effective_band(item['job'], ts, policy) > band:
                ahead += 1
        drain = _recent_drain(db, job.id, ts)
        if drain is not None:
            node_name = node_states[drain.selected_node_id].node.name if drain.selected_node_id in node_states else drain.selected_node_id
            if drain.job_id == job.id:
                priority_note = f'{node_name} 已暫停開始較低優先任務，執行中的任務完成後改派此任務。'
            else:
                priority_note = f'{node_name} 正在為較高優先任務排空（執行中任務完成後換手），此任務暫不在該主機開始。'
        elif ahead:
            priority_note = f'前方有 {ahead} 筆較高優先任務，會先派送。'
        if priority_note:
            summary = f'{summary} {priority_note}'

    usage = service_usage.get(job.source)
    return {
        'job_id': job.id,
        'status': job.status,
        'source': job.source,
        'sla_class': get_job_sla_class(job.parameters),
        'priority': job.priority,
        'priority_band': BAND_NAMES.get(priority_band(job.priority)),
        'effective_band': BAND_NAMES.get(band),
        'priority_note': priority_note,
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


def _gpu_activity(st: NodeState, instances: list[LiveInstance]) -> dict[str, Any]:
    """Keep process placement, resident models and scheduler work separate."""
    metrics = st.node.metrics or {}
    comfy = metrics.get('comfyui')
    cards = {g.index for g in st.gpu_slots}
    comfy_cards = st.comfy_gpus or frozenset()
    # A partial process map cannot identify the card used by a particular prompt.
    return {
        'comfyui_gpu_indices': sorted(comfy_cards) if comfy_cards and comfy_cards <= cards else None,
        'comfyui_queue_known': isinstance(comfy, dict) and comfy.get('status') == 'online'
        and comfy.get('queue_status') == 'online',
        'gpu_activity': [
            {
                'index': g.index,
                'utilization': g.util_pct,
                'loaded_models': sorted({inst.model for inst in instances if g.index in inst.gpu_indices}),
            }
            for g in sorted(st.gpu_slots, key=lambda slot: slot.index)
        ],
    }


def _holder_cards(st: NodeState, holder: Job, instances: list[LiveInstance]) -> list[int]:
    """Report known scheduler/instance scope without changing assigned_gpu_index."""
    index = holder.assigned_gpu_index
    if is_confined_comfyui_holder(holder, st.comfy_gpus):
        return sorted(st.comfy_gpus or ())
    model = replica_model_id(holder.model)
    if model:
        matches = [inst for inst in instances if inst.model == model and
                   (inst.gpu == index if index is not None else not inst.replica)]
        if len(matches) == 1:
            return list(matches[0].gpu_indices)
        config = (holder.runtime_state or {}).get('instance_config')
        if index is not None and isinstance(config, dict):
            indices = config.get('gpu_indices')
            if isinstance(indices, list) and index in indices and all(type(i) is int for i in indices):
                return indices
    return [index] if index is not None else []


def build_scheduler_state(db, *, decision_limit: int = 30, now_ts: datetime | None = None) -> dict[str, Any]:
    """Return full live cluster state, fairness table, ranked queue plan, and recent decisions."""
    ts = now_ts or now()
    policy, tariff, tariff_tier, node_states, active_jobs, queued_jobs, service_usage, throughput = _cluster_snapshot(db, ts)
    current_rate, _, _ = rate_at_timestamp(ts, tariff)
    ranked = _rank_queued_jobs(queued_jobs, node_states, service_usage, policy, tariff_tier, ts, throughput=throughput)

    recent_decisions = db.scalars(
        select(SchedulerDecision)
        .where(SchedulerDecision.action != 'blocked')
        .order_by(desc(SchedulerDecision.recorded_at), desc(SchedulerDecision.id))
        .limit(max(1, min(decision_limit, 200)))
    ).all()

    nodes_out = []
    for st in node_states.values():
        instances = live_instances(st)
        nodes_out.append({
            **_gpu_activity(st, instances),
            'node_id': st.node.id,
            'name': st.node.name,
            'mode': st.node.mode,
            'is_remote': st.is_remote,
            'online': st.online,
            'maintenance': st.maintenance,
            'ready_slot': st.ready_slot,
            'ready_gpu_slot': st.ready_gpu_slot,
            'ready_batch_slot': st.ready_batch_slot,
            'warm_model_slots': dict(st.warm_model_slots),
            'gpu_slots_total': len(st.gpu_slots),
            'occupied_gpu_indices': sorted(st.occupied_gpu_indices),
            'free_gpu_indices': list(st.free_gpu_indices),
            'reserved_gpu_indices': sorted(st.reserved_gpu_indices),
            'display_guard_gpu_indices': (
                sorted(g.index for g in st.gpu_slots if g.display_busy)
                if 'display_gpu_guard' in st.resource_guard_blockers else []
            ),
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
            'disk_used_pct': st.disk_used_pct,
            'disk_free_gb': st.disk_free_gb,
            'disk_total_gb': st.disk_total_gb,
            'resource_guard_blockers': st.resource_guard_blockers,
            'resource_recovery_supported': 'resource.recovery' in (st.node.capabilities or []),
            'health_notes': st.health_notes,
            'active_holders': [
                {
                    'id': h.id,
                    'name': h.name,
                    'source': h.source,
                    'model': h.model,
                    'status': h.status,
                    'assigned_gpu_index': h.assigned_gpu_index,
                    'gpu_indices': _holder_cards(st, h, instances),
                }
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
