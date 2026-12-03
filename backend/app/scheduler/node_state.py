"""Per-node readiness, resource guards and per-service fair-share usage."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import select

from ..models import Job, Node, SchedulerPolicy
from .policy import _ensure_utc, _finite
from .throughput import ThroughputStats, _evaluate_circuit_state, _ttft_latency_score, estimate_hardware_compute_rating


@dataclass
class GpuSlotInfo:
    index: int
    uuid: str | None
    util_pct: float | None
    temp_c: float | None
    total_vram_mb: float | None
    used_vram_mb: float | None
    free_vram_mb: float | None
    vram_pct: float | None
    display_active: bool
    occupied_by_job_id: str | None
    thermal_hard_blocked: bool
    vram_pressure_high: bool
    display_busy: bool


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
    max_gpu_free_vram_mb: float | None = None
    max_gpu_total_vram_mb: float | None = None
    vram_handoff_enabled: bool = False
    ollama_has_loaded_models: bool = False
    comfyui_has_vram_cache: bool = False
    has_exclusive_holder: bool = False
    occupied_gpu_indices: set[int] = field(default_factory=set)
    gpu_slots: list[GpuSlotInfo] = field(default_factory=list)
    free_gpu_indices: list[int] = field(default_factory=list)
    ready_gpu_slot: bool = False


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
    assigned_gpu_index: int | None = None
    assigned_gpu_uuid: str | None = None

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
    gpu_free_vrams: list[float] = []
    gpu_total_vrams: list[float] = []
    display_gpu_busy = False
    has_exclusive_holder = any(getattr(h, 'assigned_gpu_index', None) is None for h in holders)
    occupied_gpu_map: dict[int, str] = {}
    for h in holders:
        g_idx = getattr(h, 'assigned_gpu_index', None)
        if isinstance(g_idx, int) and not isinstance(g_idx, bool):
            occupied_gpu_map[g_idx] = h.id
    gpu_slots: list[GpuSlotInfo] = []

    for pos, g in enumerate(gpus):
        if not isinstance(g, dict):
            continue
        raw_idx = g.get('index')
        gpu_idx = raw_idx if isinstance(raw_idx, int) and not isinstance(raw_idx, bool) else pos
        raw_uuid = g.get('uuid')
        gpu_uuid = raw_uuid.strip() if isinstance(raw_uuid, str) and raw_uuid.strip() else None
        u = _finite(g.get('utilization'))
        gpu_util = max(0.0, min(100.0, u)) if u is not None else None
        if gpu_util is not None:
            utils.append(gpu_util)
        tc = _finite(g.get('temperature_c'))
        if tc is not None:
            temps.append(tc)
        mt = _finite(g.get('memory_total_mb'))
        mu = _finite(g.get('memory_used_mb'))
        gpu_vram_pct: float | None = None
        gpu_free_mb: float | None = None
        gpu_used_mb: float | None = None
        if mt is not None and mt > 0 and mu is not None and mu >= 0:
            clamped_mu = min(mu, mt)
            total_vram += mt
            used_vram += clamped_mu
            has_vram = True
            gpu_used_mb = clamped_mu
            gpu_vram_pct = clamped_mu / mt * 100.0
            gpu_free_mb = max(0.0, mt - clamped_mu)
            gpu_vram_pcts.append(gpu_vram_pct)
            gpu_free_vrams.append(gpu_free_mb)
            gpu_total_vrams.append(mt)
        disp_active = g.get('display_active') is True
        gpu_vram_high = gpu_vram_pct is not None and gpu_vram_pct >= policy.vram_guard_pct
        gpu_disp_busy = disp_active and ((gpu_util is not None and gpu_util >= 90.0) or gpu_vram_high)
        if gpu_disp_busy:
            display_gpu_busy = True
        gpu_thermal_blocked = tc is not None and tc >= policy.thermal_hard_c
        gpu_slots.append(
            GpuSlotInfo(
                index=gpu_idx,
                uuid=gpu_uuid,
                util_pct=gpu_util,
                temp_c=tc,
                total_vram_mb=mt if (mt is not None and mt > 0) else None,
                used_vram_mb=gpu_used_mb,
                free_vram_mb=gpu_free_mb,
                vram_pct=gpu_vram_pct,
                display_active=disp_active,
                occupied_by_job_id=occupied_gpu_map.get(gpu_idx),
                thermal_hard_blocked=gpu_thermal_blocked,
                vram_pressure_high=gpu_vram_high,
                display_busy=gpu_disp_busy,
            )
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
    ollama_info = metrics.get('ollama') if isinstance(metrics.get('ollama'), dict) else {}
    ollama_has_loaded = bool(ollama_info.get('loaded_models'))
    comfy_has_vram_cache = comfy.get('status') == 'online' and bool(
        comfy.get('loaded_models')
        or comfy.get('active_models')
        or any((_finite(d.get('torch_vram_total')) or 0.0) > 0 for d in (comfy.get('devices') or []) if isinstance(d, dict))
    )
    handoff_info = metrics.get('vram_handoff') if isinstance(metrics.get('vram_handoff'), dict) else {}
    vram_handoff_enabled = bool(handoff_info.get('enabled') is True)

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
    free_gpu_indices = [g.index for g in gpu_slots if g.occupied_by_job_id is None] if not has_exclusive_holder else []
    ready_gpu_slot = online and (not node.maintenance) and (not is_remote) and (not has_exclusive_holder) and bool(free_gpu_indices)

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
    if holders and (has_exclusive_holder or not free_gpu_indices):
        idle_score = 0.0
        idle_state = 'occupied'
    elif holders and free_gpu_indices and gpu_slots:
        idle_score = round(max(0.0, min(0.65, 0.55 * (len(free_gpu_indices) / len(gpu_slots)))), 4)
        idle_state = 'light'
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
        max_gpu_free_vram_mb=round(max(gpu_free_vrams), 1) if gpu_free_vrams else None,
        max_gpu_total_vram_mb=round(max(gpu_total_vrams), 1) if gpu_total_vrams else None,
        vram_handoff_enabled=vram_handoff_enabled,
        ollama_has_loaded_models=ollama_has_loaded,
        comfyui_has_vram_cache=comfy_has_vram_cache,
        has_exclusive_holder=has_exclusive_holder,
        occupied_gpu_indices=set(occupied_gpu_map.keys()),
        gpu_slots=gpu_slots,
        free_gpu_indices=free_gpu_indices,
        ready_gpu_slot=ready_gpu_slot,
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
            Job.status.in_(('completed', 'cancelled')),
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
