"""Per-node readiness, resource guards and per-service fair-share usage."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import select

from ..context_guard import extract_node_model_context_limits
from ..models import Job, Node, SchedulerPolicy
from ..node_status import compute_node_status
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
    disk_used_pct: float | None = None
    disk_free_gb: float | None = None
    disk_total_gb: float | None = None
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
    direct_llama_has_loaded_models: bool = False
    comfyui_has_vram_cache: bool = False
    llm_has_loaded_models: bool = False
    # VRAM pressure comes only from an idle ComfyUI's own model cache (no LLM runtime holds a model): ComfyUI
    # evicts that cache itself when the next workflow loads different weights, so it must not block ComfyUI jobs.
    comfyui_owns_vram_pressure: bool = False
    has_exclusive_holder: bool = False
    occupied_gpu_indices: set[int] = field(default_factory=set)
    gpu_slots: list[GpuSlotInfo] = field(default_factory=list)
    free_gpu_indices: list[int] = field(default_factory=list)
    ready_gpu_slot: bool = False
    warm_model_slots: dict[str, int] = field(default_factory=dict)
    warm_model_ctx: dict[str, int] = field(default_factory=dict)
    catalog_model_ctx: dict[str, int] = field(default_factory=dict)
    active_batch_model: str | None = None
    ready_batch_slot: bool = False
    # GPUs of the host's ComfyUI process (None = unknown): its generations hold only those cards.
    comfy_gpus: frozenset[int] | None = None
    # Queued image work this host can run: its ComfyUI cards are kept free of new LLM instances.
    comfy_demand: bool = False
    # Agent-managed llama-server layout: shared process GPUs (None = unknown placement) and per-GPU replicas.
    shared_llm_gpus: frozenset[int] | None = frozenset()
    shared_llm_models: frozenset[str] = frozenset()
    replica_holder_counts: dict[int, int] = field(default_factory=dict)
    # Requests running in each scheduler-placed instance, keyed (first GPU, `lmstudio:<file>`).
    instance_inflight: dict[tuple[int, str], int] = field(default_factory=dict)
    # Context each queued request for an instance model needs on this host, by `lmstudio:<file>`.
    instance_demand: dict[str, list[int]] = field(default_factory=dict)
    # Remote host serving its SSD models only through scheduler-placed instances (see scheduler/instances.py).
    instance_host: bool = False
    # A llama.cpp server in router mode (`--models-max`): loading a model beyond the cap evicts a resident one.
    router_resident_cap: int | None = None
    router_loaded_models: frozenset[str] = frozenset()
    # GPUs the user keeps for personal use (Node.reserved_gpus): never placed on; whole-host jobs skip the host.
    reserved_gpu_indices: frozenset[int] = frozenset()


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
    concurrent_llm_slots: int = 1
    needs_ctx_expand: bool = False
    replica_load_config: dict[str, Any] | None = None
    # Remote instance host: this request runs in an operator-loaded instance pinned to known GPUs, so it coexists
    # with the host's other work. The scheduler bounds that concurrency; the agent must not serialize it.
    shares_host: bool = False

    @property
    def runnable(self) -> bool:
        return not self.blockers and not self.guard_blockers


def _online_router(metrics: dict[str, Any] | None) -> dict[str, Any] | None:
    info = metrics.get('llamacpp') if isinstance(metrics, dict) else None
    if isinstance(info, dict) and info.get('router') is True and info.get('status') == 'online':
        return info
    return None


def _loaded_names(info: dict[str, Any] | None) -> list[str]:
    if not isinstance(info, dict):
        return []
    return [item['name'].strip() for item in info.get('loaded_models') or []
            if isinstance(item, dict) and isinstance(item.get('name'), str) and item['name'].strip()]


def router_residency(metrics: dict[str, Any] | None) -> tuple[int | None, frozenset[str]]:
    """(resident-model cap, resident models) of a llama.cpp server running in router mode on the host."""
    router = _online_router(metrics)
    if router is None:
        return None, frozenset()
    return _positive_slot_int(router.get('max_resident_models')), frozenset(_loaded_names(router))


def remote_instance_host(metrics: dict[str, Any] | None) -> bool:
    """Remote host whose SSD models GCC serves only through scheduler-placed llama-server instances."""
    if not isinstance(metrics, dict) or not metrics.get('remote'):
        return False
    lms = metrics.get('lmstudio')
    gpus = metrics.get('gpus')
    return (
        isinstance(lms, dict) and lms.get('status') == 'online' and lms.get('backend') == 'direct_llama'
        and lms.get('cuda_replicas') is True and isinstance(gpus, list) and len(gpus) >= 1
    )


def extract_warm_models(metrics: dict[str, Any] | None) -> set[str]:
    warm: set[str] = set()
    if not isinstance(metrics, dict):
        return warm
    for runtime in ('ollama', 'lmstudio', 'vllm', 'llamacpp', 'mlx'):
        for name in _loaded_names(metrics.get(runtime)):
            warm.add(f'{runtime}:{name}')
    comfy = metrics.get('comfyui')
    if isinstance(comfy, dict):
        for key in ('loaded_models', 'active_models'):
            for item in comfy.get(key) or []:
                if isinstance(item, dict) and isinstance(item.get('name'), str) and item['name'].strip():
                    warm.add(f"comfyui:{item['name'].strip()}")
    return warm


_PARALLEL_LLM_RUNTIMES = frozenset({'ollama', 'lmstudio', 'vllm', 'llamacpp'})


def _positive_slot_int(raw: Any) -> int | None:
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 1:
        return min(32, raw)
    return None


def extract_warm_model_parallel_slots(metrics: dict[str, Any] | None) -> dict[str, int]:
    """Return max concurrent slots per warm LLM model reported in node metrics."""
    slots: dict[str, int] = {}
    if not isinstance(metrics, dict):
        return slots
    for runtime in ('ollama', 'lmstudio', 'vllm', 'llamacpp'):
        info = metrics.get(runtime)
        if not isinstance(info, dict):
            continue
        rt_slots = _positive_slot_int(info.get('parallel_slots'))
        for item in info.get('loaded_models') or []:
            if not isinstance(item, dict):
                continue
            name = item.get('name')
            if not isinstance(name, str) or not name.strip():
                continue
            model_id = f'{runtime}:{name.strip()}'
            load_cfg = item.get('load_config') if isinstance(item.get('load_config'), dict) else {}
            cap = (
                _positive_slot_int(item.get('parallel_slots'))
                or _positive_slot_int(load_cfg.get('parallel_slots'))
                or rt_slots
                or 1
            )
            slots[model_id] = max(slots.get(model_id, 1), cap)
    return slots


def replica_model_id(model: str | None) -> str | None:
    """The instance identity of an SSD-served model: `llamacpp:X` and `lmstudio:X` name the same GGUF file."""
    if not model or ':' not in model:
        return None
    runtime, name = model.split(':', 1)
    return f'lmstudio:{name}' if runtime in ('lmstudio', 'llamacpp') and name else None


def is_direct_replica_holder(holder: Job) -> bool:
    """A request served by a single-GPU llama-server replica (scheduler-assigned GPU)."""
    return replica_model_id(holder.model) is not None and getattr(holder, 'assigned_gpu_index', None) is not None


def _direct_llama_entries(metrics: dict[str, Any] | None) -> list[dict[str, Any]]:
    runtime = metrics.get('lmstudio') if isinstance(metrics, dict) else None
    if not isinstance(runtime, dict) or runtime.get('backend') != 'direct_llama':
        return []
    return [item for item in runtime.get('loaded_models') or [] if isinstance(item, dict)]


def shared_direct_llama_placement(metrics: dict[str, Any] | None) -> tuple[frozenset[int] | None, frozenset[str]]:
    """GPUs and models of agent-managed shared (non-replica) llama-server processes.

    GPU set is None when any shared process's placement is unknown, so it cannot be isolated from replicas.
    """
    gpus: set[int] = set()
    models: set[str] = set()
    for item in _direct_llama_entries(metrics):
        if item.get('replica_gpu_uuid'):
            continue
        name = item.get('name')
        if isinstance(name, str) and name.strip():
            models.add(f'lmstudio:{name.strip()}')
        placement = item.get('configured_placement') if isinstance(item.get('configured_placement'), dict) else {}
        if placement.get('mode') == 'cpu':
            continue
        indices = placement.get('gpu_indices')
        if not isinstance(indices, list) or not indices:
            return None, frozenset(models)
        gpus.update(i for i in indices if isinstance(i, int) and not isinstance(i, bool))
    return frozenset(gpus), frozenset(models)


def is_comfyui_job(job: Job) -> bool:
    """A ComfyUI generation (not a model action, deletion or recovery)."""
    params = job.parameters if isinstance(job.parameters, dict) else {}
    return (job.model or '').startswith('comfyui:') and not any(
        params.get(k) for k in ('model_action', 'storage_delete', 'resource_recovery'))


def comfyui_gpu_placement(metrics: dict[str, Any] | None) -> frozenset[int] | None:
    """GPUs the host's ComfyUI process runs on, or None when unknown.

    Read from the per-GPU process list (a ComfyUI started with CUDA_VISIBLE_DEVICES shows up on its own card
    only); a single-GPU host has nowhere else to run it.
    """
    if not isinstance(metrics, dict):
        return None
    comfy = metrics.get('comfyui')
    gpus = [g for g in metrics.get('gpus') or [] if isinstance(g, dict)]
    if not isinstance(comfy, dict) or comfy.get('status') != 'online' or not gpus:
        return None
    # SSH-monitored hosts store the cards found in the sampled process list.
    sampled = comfy.get('gpu_indices')
    if isinstance(sampled, list) and sampled and all(isinstance(i, int) and not isinstance(i, bool) for i in sampled):
        return frozenset(sampled)
    found = set()
    for pos, g in enumerate(gpus):
        index = g.get('index') if isinstance(g.get('index'), int) and not isinstance(g.get('index'), bool) else pos
        if any(isinstance(p, dict) and p.get('category') == 'comfyui' for p in g.get('other_processes') or []):
            found.add(index)
    if found:
        return frozenset(found)
    if len(gpus) == 1:
        index = gpus[0].get('index')
        return frozenset({index if isinstance(index, int) and not isinstance(index, bool) else 0})
    return None


def comfy_cards_reserved(node_state: 'NodeState') -> frozenset[int]:
    """ComfyUI cards to keep free for queued images; never every card, so the host still serves LLMs."""
    comfy = node_state.comfy_gpus
    if not node_state.comfy_demand or not comfy:
        return frozenset()
    others = [g for g in node_state.gpu_slots if g.index not in comfy]
    return comfy if others else frozenset()


def mark_comfy_demand(node_states: dict[str, 'NodeState'], queued_jobs) -> None:
    """Flag hosts with a known ComfyUI card that some queued image job could run on."""
    wanted = {j.model for j in queued_jobs if is_comfyui_job(j)}
    if not wanted:
        return
    for st in node_states.values():
        if st.comfy_gpus:
            caps = set(st.node.capabilities or [])
            st.comfy_demand = bool(wanted & caps)


def is_confined_comfyui_holder(holder: Job, comfy_gpus: frozenset[int] | None) -> bool:
    """A ComfyUI generation running in a ComfyUI process pinned to known GPUs."""
    return getattr(holder, 'assigned_gpu_index', None) is None and comfy_gpus is not None and is_comfyui_job(holder)


def is_confined_shared_holder(holder: Job, shared_gpus: frozenset[int] | None, shared_models: frozenset[str]) -> bool:
    """A shared-instance request whose process is pinned to known GPUs, so the other GPUs stay usable."""
    return (
        getattr(holder, 'assigned_gpu_index', None) is None
        and shared_gpus is not None
        and (holder.model or '') in shared_models
    )


def _is_batchable_llm_holder(holder: Job) -> bool:
    if holder.status == 'unknown' or getattr(holder, 'assigned_gpu_index', None) is not None:
        return False
    params = holder.parameters if isinstance(holder.parameters, dict) else {}
    if params.get('model_action') or params.get('storage_delete') or params.get('resource_recovery'):
        return False
    model = holder.model or ''
    if ':' not in model:
        return False
    runtime = model.split(':', 1)[0]
    return runtime in _PARALLEL_LLM_RUNTIMES


def active_llm_batch_model(metrics: dict[str, Any] | None, holders: list[Job]) -> tuple[str | None, int]:
    """If all shared (non-GPU-pinned) holders use one warm parallel-capable LLM model, return (model_id, max_slots).

    Single-GPU replica requests run in their own processes on other GPUs and do not consume shared batch slots.
    """
    holders = [h for h in holders if not is_direct_replica_holder(h)]
    if not holders:
        return None, 1
    if not all(_is_batchable_llm_holder(h) for h in holders):
        return None, 1
    models = {h.model for h in holders}
    if len(models) != 1:
        return None, 1
    model_id = next(iter(models))
    max_slots = extract_warm_model_parallel_slots(metrics).get(model_id, 1)
    if max_slots <= 1:
        return None, 1
    return model_id, max_slots


def node_has_free_llm_batch_slot(metrics: dict[str, Any] | None, holders: list[Job]) -> bool:
    """Fast-path check for /claim: whether active holders leave at least one same-model batch slot."""
    model_id, max_slots = active_llm_batch_model(metrics, holders)
    shared = [h for h in holders if not is_direct_replica_holder(h)]
    return model_id is not None and len(shared) < max_slots


def evaluate_node_state(
    node: Node,
    holders: list[Job],
    policy: SchedulerPolicy,
    now_ts: datetime,
    *,
    throughput: ThroughputStats | None = None,
) -> NodeState:
    metrics = node.metrics if isinstance(node.metrics, dict) else {}
    cutoff = now_ts - timedelta(seconds=20)
    online = compute_node_status(node, cutoff) != 'offline'

    is_remote = bool(node.connection_host or metrics.get('remote'))
    warm_models = extract_warm_models(metrics)
    warm_model_slots = extract_warm_model_parallel_slots(metrics)
    router_cap, router_loaded = router_residency(metrics)
    warm_model_ctx, catalog_model_ctx = extract_node_model_context_limits(metrics, node.model_catalog)
    active_batch_model, active_batch_cap = active_llm_batch_model(metrics, holders)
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
    shared_gpus, shared_models = shared_direct_llama_placement(metrics)
    shared_holders = [h for h in holders if getattr(h, 'assigned_gpu_index', None) is None]
    instance_host = is_remote and remote_instance_host(metrics)
    comfy_gpus = comfyui_gpu_placement(metrics)
    # Shared llama-server requests and ComfyUI generations confined to known GPUs leave the other GPUs usable.
    has_exclusive_holder = any(
        not is_confined_shared_holder(h, shared_gpus, shared_models) and not is_confined_comfyui_holder(h, comfy_gpus)
        for h in shared_holders
    )
    occupied_gpu_map: dict[int, str] = {}
    replica_holder_counts: dict[int, int] = {}
    instance_inflight: dict[tuple[int, str], int] = {}
    for h in holders:
        g_idx = getattr(h, 'assigned_gpu_index', None)
        if isinstance(g_idx, int) and not isinstance(g_idx, bool):
            occupied_gpu_map[g_idx] = h.id
            if is_direct_replica_holder(h):
                replica_holder_counts[g_idx] = replica_holder_counts.get(g_idx, 0) + 1
                key = (g_idx, replica_model_id(h.model))
                instance_inflight[key] = instance_inflight.get(key, 0) + 1
    if shared_holders and not has_exclusive_holder:
        for h in shared_holders:
            cards = comfy_gpus if is_confined_comfyui_holder(h, comfy_gpus) else shared_gpus
            for g_idx in cards or ():
                occupied_gpu_map.setdefault(g_idx, h.id)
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
    lmstudio_info = metrics.get('lmstudio') if isinstance(metrics.get('lmstudio'), dict) else {}
    direct_llama_has_loaded = bool(
        lmstudio_info.get('backend') == 'llama_server_direct' and lmstudio_info.get('loaded_models')
    )
    comfy_has_vram_cache = comfy.get('status') == 'online' and bool(
        comfy.get('loaded_models')
        or comfy.get('active_models')
        or any((_finite(d.get('torch_vram_total')) or 0.0) > 0 for d in (comfy.get('devices') or []) if isinstance(d, dict))
    )
    llm_has_loaded = any(
        bool((metrics.get(rt) or {}).get('loaded_models')) for rt in ('ollama', 'lmstudio', 'vllm', 'llamacpp')
        if isinstance(metrics.get(rt), dict)
    )
    comfy_owns_vram_pressure = comfy_has_vram_cache and comfy_running == 0 and comfy_pending == 0 and not llm_has_loaded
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
    disk_pct = _finite(metrics.get('disk_percent'))
    disk_pct = round(disk_pct, 1) if disk_pct is not None and 0 <= disk_pct <= 100 else None
    disk_free_b = _finite(metrics.get('disk_free_bytes'))
    disk_total_b = _finite(metrics.get('disk_total_bytes'))
    disk_free_gb = round(disk_free_b / (1024**3), 2) if disk_free_b is not None and disk_free_b >= 0 else None
    disk_total_gb = round(disk_total_b / (1024**3), 2) if disk_total_b is not None and disk_total_b > 0 else None
    disk_guard_pct = float(getattr(policy, 'disk_guard_pct', 95.0))
    disk_min_free_gb = float(getattr(policy, 'disk_min_free_gb', 10.0))
    if (disk_pct is not None and disk_pct >= 92.0) or (disk_free_gb is not None and disk_min_free_gb > 0 and disk_free_gb < disk_min_free_gb):
        health_score -= 0.6
        if disk_pct is not None:
            health_notes.append(f'disk_critical:{disk_pct:.0f}%')
    elif (disk_pct is not None and disk_pct >= 85.0) or (disk_free_gb is not None and disk_free_gb < 20.0):
        health_score -= 0.25
        if disk_pct is not None:
            health_notes.append(f'disk_high:{disk_pct:.0f}%')
    resource_guards: list[str] = []
    if ram_pct is not None and ram_pct >= policy.ram_guard_pct:
        resource_guards.append('ram_pressure_guard')
    if ram_available is not None and ram_available < policy.ram_min_available_gb:
        resource_guards.append('ram_headroom_guard')
    if memory_psi is not None and policy.memory_psi_guard_pct > 0 and memory_psi >= policy.memory_psi_guard_pct:
        resource_guards.append('memory_stall_guard')
    if disk_pct is not None and disk_pct >= disk_guard_pct:
        resource_guards.append('disk_pressure_guard')
    if disk_free_gb is not None and disk_min_free_gb > 0 and disk_free_gb < disk_min_free_gb:
        resource_guards.append('disk_headroom_guard')
    if policy.protect_display_gpu and display_gpu_busy:
        resource_guards.append('display_gpu_guard')
    if comfy_running > 0:
        resource_guards.append('external_inference_busy')
    health_notes.extend(resource_guards)
    if ram_pct is None and ram_available is None:
        health_notes.append('ram_telemetry_unavailable')
    reserved_gpu_indices = frozenset(
        i for i in (node.reserved_gpus or []) if isinstance(i, int) and not isinstance(i, bool)
    ) & frozenset(g.index for g in gpu_slots)
    # Instance requests run in their own processes, so the host is free whenever no shared request holds it.
    ready_slot = online and (not node.maintenance) and (not reserved_gpu_indices) and (
        len(holders) == 0 or (instance_host and not shared_holders)
    )
    free_gpu_indices = [
        g.index for g in gpu_slots if g.occupied_by_job_id is None and g.index not in reserved_gpu_indices
    ] if not has_exclusive_holder else []
    # Where instances run, a card busy with one model may still take an instance of another: VRAM decides.
    instance_capable = isinstance(metrics.get('lmstudio'), dict) and metrics['lmstudio'].get('backend') == 'direct_llama' \
        and metrics['lmstudio'].get('cuda_replicas') is True
    open_gpus = [g.index for g in gpu_slots if g.index not in reserved_gpu_indices] if not has_exclusive_holder else []
    ready_gpu_slot = (
        online and (not node.maintenance) and (not is_remote or instance_host or 'dkol:breezyvoice' in (node.capabilities or []))
        and (not has_exclusive_holder)
        and bool(open_gpus if instance_capable else free_gpu_indices)
    )
    uuid_to_index = {g.uuid: g.index for g in gpu_slots if g.uuid}
    instance_slot_caps: dict[tuple[int, str], int] = {}
    for item in _direct_llama_entries(metrics):
        g_idx = uuid_to_index.get(item.get('replica_gpu_uuid'))
        if g_idx is None or not isinstance(item.get('name'), str):
            continue
        load_cfg = item.get('load_config') if isinstance(item.get('load_config'), dict) else {}
        instance_slot_caps[(g_idx, f"lmstudio:{item['name'].strip()}")] = (
            _positive_slot_int(item.get('parallel_slots')) or _positive_slot_int(load_cfg.get('parallel_slots')) or 1
        )
    replica_spare = any(count < instance_slot_caps.get(key, 1) for key, count in instance_inflight.items())
    ready_batch_slot = (
        online
        and (not node.maintenance)
        and (
            (active_batch_model is not None and len(shared_holders) < active_batch_cap)
            or replica_spare
        )
    )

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
    if holders and ready_batch_slot and active_batch_cap > 1:
        free_batch = max(0, active_batch_cap - len(shared_holders))
        idle_score = round(max(0.0, min(0.55, 0.45 * (free_batch / active_batch_cap))), 4)
        idle_state = 'light'
    elif holders and (has_exclusive_holder or not free_gpu_indices):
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
        disk_used_pct=disk_pct,
        disk_free_gb=disk_free_gb,
        disk_total_gb=disk_total_gb,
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
        direct_llama_has_loaded_models=direct_llama_has_loaded,
        comfyui_has_vram_cache=comfy_has_vram_cache,
        llm_has_loaded_models=llm_has_loaded,
        comfyui_owns_vram_pressure=comfy_owns_vram_pressure,
        has_exclusive_holder=has_exclusive_holder,
        occupied_gpu_indices=set(occupied_gpu_map.keys()),
        gpu_slots=gpu_slots,
        free_gpu_indices=free_gpu_indices,
        ready_gpu_slot=ready_gpu_slot,
        warm_model_slots=warm_model_slots,
        warm_model_ctx=warm_model_ctx,
        catalog_model_ctx=catalog_model_ctx,
        active_batch_model=active_batch_model,
        ready_batch_slot=ready_batch_slot,
        shared_llm_gpus=shared_gpus,
        shared_llm_models=shared_models,
        replica_holder_counts=replica_holder_counts,
        instance_inflight=instance_inflight,
        instance_host=instance_host,
        comfy_gpus=comfy_gpus,
        reserved_gpu_indices=reserved_gpu_indices,
        router_resident_cap=router_cap,
        router_loaded_models=router_loaded,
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
