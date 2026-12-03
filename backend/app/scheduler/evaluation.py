"""Scoring one job on one node: model fit, cache affinity, compute and blockers."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from ..models import Job, Node, SchedulerPolicy
from .cache import PREFIX_CACHE_TTL_S, compute_cache_routing_keys
from .node_state import CandidateEval, GpuSlotInfo, NodeState, ServiceUsage, _ratio_power_score
from .policy import SLA_BASE_BOOST, _ensure_utc, _finite, get_job_allow_defer, get_job_sla_class
from .throughput import ThroughputStats, _evaluate_circuit_state, _ttft_latency_score, normalize_model_key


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
    single_free = node_state.max_gpu_free_vram_mb if node_state.max_gpu_free_vram_mb is not None else node_state.free_vram_mb
    single_total = node_state.max_gpu_total_vram_mb if node_state.max_gpu_total_vram_mb is not None else node_state.total_vram_mb
    if single_free >= need_mb:
        return 'cold_fits'
    if node_state.gpu_count > 1 and node_state.free_vram_mb >= need_mb:
        # Only fits if sharded across multiple GPUs; avoid falsely awarding single-card cold_fits.
        return 'cold_ready'
    if (single_total is not None and single_total >= need_mb) or (
        node_state.total_vram_mb is not None and node_state.total_vram_mb >= need_mb
    ):
        return 'cold_evict'
    return 'cold_spill'


_LLM_HANDOFF_RUNTIMES = frozenset({'ollama', 'lmstudio', 'vllm', 'llamacpp'})


def _can_cooperative_vram_handoff(node_state: NodeState, effective_model: str | None) -> bool:
    """Return True if the host agent has opt-in AUTO_VRAM_HANDOFF enabled and idle cross-runtime VRAM to evict."""
    if not node_state.vram_handoff_enabled or not effective_model or ':' not in effective_model:
        return False
    target_rt = effective_model.split(':', 1)[0]
    if target_rt == 'comfyui':
        return node_state.ollama_has_loaded_models
    if target_rt in _LLM_HANDOFF_RUNTIMES:
        return (
            node_state.comfyui_has_vram_cache
            and node_state.comfyui_running == 0
            and node_state.comfyui_pending == 0
        )
    return False


def _model_circuit_state(
    node_state: NodeState,
    model_id: str,
    throughput: ThroughputStats | None,
    policy: SchedulerPolicy | None,
    now_ts: datetime | None,
) -> tuple[str, int]:
    if throughput is None or policy is None or now_ts is None:
        return 'closed', 0
    mf_pair = throughput.node_model_failures.get((node_state.node.id, model_id))
    if mf_pair is None:
        return 'closed', 0
    count, ts = mf_pair
    state, _rem = _evaluate_circuit_state(count, ts, policy, now_ts)
    return state, count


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
    force_fallback: bool = False,
    throughput: ThroughputStats | None = None,
    policy: SchedulerPolicy | None = None,
    now_ts: datetime | None = None,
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

    supported_primaries = [] if force_fallback else [m for m in primary_list if _supported(m)]
    if supported_primaries:
        if len(supported_primaries) == 1:
            return supported_primaries[0], False

        def _candidate_rank(m: str) -> tuple[int, int, int, int, int, float, int]:
            warm = m in node_state.warm_models
            c_state, _ = _model_circuit_state(node_state, m, throughput, policy, now_ts)
            circuit_pen = 1 if c_state == 'open' else 0
            vram_blocked = 1 if (node_state.vram_pressure_high and not warm and not _can_cooperative_vram_handoff(node_state, m)) else 0
            fit = _estimate_model_fit(node_state, m, warm)
            rt = m.split(':', 1)[0] if ':' in m else ''
            pref_rt = 0 if rt == node_state.node.default_runtime else 1
            tps = 0.0
            if throughput is not None:
                pair = throughput.node_model_tps.get((node_state.node.id, m))
                if pair is not None:
                    tps = pair[0]
            return (circuit_pen, vram_blocked, 0 if warm else 1, _MODEL_FIT_RANK.get(fit, 2), pref_rt, -tps, primary_list.index(m))

        best_primary = min(supported_primaries, key=_candidate_rank)
        return best_primary, False

    if allow_fallback:
        fallbacks = params.get('fallback_models') or []
        if isinstance(fallbacks, list):
            supported_fbs = [fb for fb in fallbacks if isinstance(fb, str) and fb and _supported(fb)]
            if supported_fbs:
                def _fb_rank(fb: str) -> tuple[int, int, int, int]:
                    warm = fb in node_state.warm_models
                    c_state, _ = _model_circuit_state(node_state, fb, throughput, policy, now_ts)
                    circuit_pen = 1 if c_state == 'open' else 0
                    vram_blocked = 1 if (node_state.vram_pressure_high and not warm and not _can_cooperative_vram_handoff(node_state, fb)) else 0
                    return (circuit_pen, vram_blocked, 0 if warm else 1, supported_fbs.index(fb))

                return min(supported_fbs, key=_fb_rank), True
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


def is_gpu_pinned_job(job: Job, effective_model: str | None) -> bool:
    """Return True when a job runs in a strictly GPU-isolated process that can share a multi-GPU host."""
    params = job.parameters or {}
    if params.get('model_action') or params.get('storage_delete') or params.get('resource_recovery'):
        return False
    return effective_model == 'dkol:minimax'


def estimated_pinned_job_ram_gb(job: Job) -> float:
    """Conservative host RAM budget for an isolated GPU-pinned job before OS telemetry settles."""
    params = job.parameters or {}
    dkol = params.get('dkol_params') if isinstance(params.get('dkol_params'), dict) else {}
    has_pose = bool(dkol.get('pose_id'))
    has_ref = bool(dkol.get('reference_id') or params.get('reference_image'))
    return 13.0 if (has_pose and has_ref) else 8.0


def _pick_free_gpu_slot(
    node_state: NodeState,
    preferred_gpu_index: int | None,
    policy: SchedulerPolicy,
) -> tuple[GpuSlotInfo | None, list[str], list[str]]:
    """Choose a free GPU slot for a GPU-pinned job, returning (slot, blockers, guard_blockers)."""
    if node_state.has_exclusive_holder:
        excl_unknown = any(
            getattr(h, 'assigned_gpu_index', None) is None and h.status == 'unknown'
            for h in node_state.holders
        )
        return None, ['unconfirmed_execution' if excl_unknown else 'slot_occupied'], []

    def _gpu_guards(g: GpuSlotInfo) -> list[str]:
        guards: list[str] = []
        if g.vram_pressure_high:
            guards.append('vram_cold_load_guard')
        if g.thermal_hard_blocked:
            guards.append('thermal_guard')
        if policy.protect_display_gpu and g.display_busy:
            guards.append('display_gpu_guard')
        return guards

    if preferred_gpu_index is not None:
        target = next((g for g in node_state.gpu_slots if g.index == preferred_gpu_index), None)
        if target is None:
            return None, ['gpu_index_unknown'], []
        if target.occupied_by_job_id is not None:
            holder = next((h for h in node_state.holders if h.id == target.occupied_by_job_id), None)
            blocker = 'unconfirmed_execution' if (holder and holder.status == 'unknown') else 'slot_occupied'
            return None, [blocker], []
        return target, [], _gpu_guards(target)

    unoccupied = [g for g in node_state.gpu_slots if g.occupied_by_job_id is None]
    if not unoccupied:
        blocker = 'unconfirmed_execution' if any(h.status == 'unknown' for h in node_state.holders) else 'slot_occupied'
        return None, [blocker], []

    healthy = [g for g in unoccupied if not _gpu_guards(g)]
    if healthy:
        chosen = min(
            healthy,
            key=lambda g: (
                1 if (policy.protect_display_gpu and g.display_active) else 0,
                -(g.free_vram_mb if g.free_vram_mb is not None else 0.0),
                g.temp_c if g.temp_c is not None else 50.0,
                g.index,
            ),
        )
        return chosen, [], []

    guards: list[str] = []
    for g in unoccupied:
        for reason in _gpu_guards(g):
            if reason not in guards:
                guards.append(reason)
    return None, [], guards


def evaluate_job_on_node(
    job: Job,
    node_state: NodeState,
    service_usage: dict[str, ServiceUsage],
    policy: SchedulerPolicy,
    tariff_tier: str,
    now_ts: datetime,
    *,
    allow_fallback: bool = True,
    force_fallback: bool = False,
    throughput: ThroughputStats | None = None,
    all_node_states: dict[str, NodeState] | None = None,
) -> CandidateEval:
    params = job.parameters or {}
    blockers: list[str] = []
    guard_blockers: list[str] = []
    assigned_gpu: GpuSlotInfo | None = None
    gpu_guard_blockers: list[str] = []

    effective_model, used_fallback = _job_compatible_model_for_node(
        job,
        node_state,
        allow_fallback=allow_fallback,
        force_fallback=force_fallback,
        throughput=throughput,
        policy=policy,
        now_ts=now_ts,
    )
    if effective_model is None:
        blockers.append('unsupported_capability')

    if params.get('target_node_id') not in (None, node_state.node.id):
        blockers.append('different_target_node')
    if not node_state.online:
        blockers.append('offline')
    if node_state.maintenance:
        blockers.append('maintenance')

    gpu_pinned = (
        is_gpu_pinned_job(job, effective_model)
        and (not node_state.is_remote)
        and bool(node_state.gpu_slots)
    )
    raw_pref_gpu = params.get('gpu_index')
    preferred_gpu_index = raw_pref_gpu if isinstance(raw_pref_gpu, int) and not isinstance(raw_pref_gpu, bool) else None

    if gpu_pinned:
        assigned_gpu, slot_blockers, gpu_guard_blockers = _pick_free_gpu_slot(
            node_state, preferred_gpu_index, policy
        )
        blockers.extend(slot_blockers)
    elif node_state.holders:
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

    created_at = _ensure_utc(job.created_at) or now_ts
    wait_s = max(0.0, (now_ts - created_at).total_seconds())
    deadline_s = _finite(params.get('deadline_seconds'))
    deadline_urgent = (
        deadline_s is not None
        and deadline_s > 0
        and (deadline_s - wait_s) <= max(300.0, 0.25 * deadline_s)
    )

    # Unloading can relieve pressure. Loading models consumes resources just like
    # inference, and realtime/allow_defer=False must never bypass safety guards.
    if params.get('model_action') not in ('unload', 'delete'):
        if gpu_pinned:
            for gb in node_state.resource_guard_blockers:
                if gb != 'display_gpu_guard' and gb not in guard_blockers:
                    guard_blockers.append(gb)
            for gb in gpu_guard_blockers:
                if gb not in guard_blockers:
                    guard_blockers.append(gb)
            if node_state.holders and node_state.ram_available_gb is not None:
                unsettled_ram_gb = sum(
                    estimated_pinned_job_ram_gb(h)
                    for h in node_state.holders
                    if (now_ts - (_ensure_utc(h.started_at) or now_ts)).total_seconds() < 45.0
                )
                projected_ram_gb = (
                    node_state.ram_available_gb
                    - unsettled_ram_gb
                    - estimated_pinned_job_ram_gb(job)
                )
                if projected_ram_gb < float(policy.ram_min_available_gb) and 'ram_headroom_guard' not in guard_blockers:
                    guard_blockers.append('ram_headroom_guard')
        else:
            guard_blockers.extend(node_state.resource_guard_blockers)
            if (
                node_state.vram_pressure_high
                and not warm_hit
                and not _can_cooperative_vram_handoff(node_state, effective_model)
            ):
                guard_blockers.append('vram_cold_load_guard')
            if node_state.thermal_hard_blocked:
                guard_blockers.append('thermal_guard')
        if not is_control:
            if node_state.circuit_state == 'open':
                guard_blockers.append('circuit_breaker_open')
            elif eff_circuit_state == 'open':
                guard_blockers.append('model_circuit_open')
        if (
            not is_control
            and policy.defer_batch_on_peak_tariff
            and tariff_tier == 'peak'
            and (sla_class == 'background' or allow_defer)
            and not deadline_urgent
        ):
            guard_blockers.append('peak_tariff_deferred')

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
    if (not gpu_pinned and node_state.vram_pressure_high and not warm_hit) or (
        gpu_pinned and assigned_gpu is not None and assigned_gpu.vram_pressure_high
    ):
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
        assigned_gpu_index=assigned_gpu.index if assigned_gpu is not None else None,
        assigned_gpu_uuid=assigned_gpu.uuid if assigned_gpu is not None else None,
    )
