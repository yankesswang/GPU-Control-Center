"""Claim-time dispatch: cluster snapshot, routing/yield, admission, resource recovery."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import desc, func, select

from ..config import demo_enabled
from ..context_guard import estimate_needed_context_tokens
from ..energy import get_or_create_tariff, rate_at_timestamp
from ..models import Event, Job, Node, SchedulerDecision, SchedulerPolicy, now
from .evaluation import _job_compatible_model_for_node, evaluate_job_on_node
from .node_state import CandidateEval, NodeState, ServiceUsage, _normalize_cluster_compute_scores, compute_service_usage, evaluate_node_state
from .policy import ACTIVE_STATUSES, _ensure_utc, get_job_sla_class, get_or_create_policy
from .throughput import compute_cluster_throughput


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

    if not (claiming_state.ready_slot or claiming_state.ready_gpu_slot or claiming_state.ready_batch_slot) or not queued_jobs:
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
        if nid != claiming_node.id and (st.ready_slot or st.ready_gpu_slot or st.ready_batch_slot)
    ]

    runnable_candidates: list[CandidateEval] = []
    untargeted_llm_demand = Counter(
        job.model for job in queued_jobs if job.model.startswith('lmstudio:')
        and not any((job.parameters or {}).get(k) for k in ('target_node_id', 'model_action', 'storage_delete', 'resource_recovery'))
    )

    for job in queued_jobs:
        params = job.parameters or {}
        is_control = bool(params.get('model_action'))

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
        }
        if cand.replica_load_config is not None:
            meta['replica_load_config'] = cand.replica_load_config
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
