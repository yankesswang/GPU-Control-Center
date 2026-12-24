"""One placement algorithm for every llama-server instance the scheduler starts.

An instance is one llama-server process serving one GGUF model on a set of GPUs (one card whenever the model
fits on one). Every model is placed by the same rules; nothing here depends on which model it is:

1. Idle warm: an idle instance of the model with enough context per slot takes the request.
2. Spread: otherwise a new instance starts on a card where it fits, so concurrent demand runs on several
   cards at once instead of queueing for one card. A card may hold instances of several models; VRAM decides:
   what the card reports in use, plus instances assigned to it that are still starting, plus fixed headroom.
3. Batch: with no room for another copy, a busy instance with a free slot takes the request.
4. Evict: a model with no usable instance on the host may unload idle instances of other models on one
   card to make room. It never unloads busy instances or operator-loaded ones. A model that already has
   instances waits for their slots, so two models never take turns evicting each other.
5. Span: on hosts where the scheduler serves every model this way, a model larger than any one card spans
   the fewest cards whose free VRAM holds it.

A context far larger than the demand costs batch slots, and a busy host never idles long enough to unload it.
So an idle instance holding at least twice the context the queued requests need is reloaded (same card, same
model) with less context and more slots while requests are waiting. In the other direction, when a queued
request needs more context than any instance has, smaller requests stop using the largest one so it can drain
and be reloaded for it.

An operator-loaded instance counts as a warm instance of its model (it is used in steps 1 and 3). So does an
instance still loading (step 3): it is busy with the request that started it, and later requests wait in the
same process for the load to finish instead of queueing until the host reports it.

`llamacpp:X` and `lmstudio:X` name the same GGUF file there, so they share instances.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from ..context_guard import direct_llama_replica_context, estimate_model_runtime_vram_mb
from ..models import SchedulerPolicy
from .node_state import GpuSlotInfo, NodeState, comfy_cards_reserved, is_confined_comfyui_holder, is_direct_replica_holder, replica_model_id
from .policy import _finite

MIB = 1024 * 1024
HEADROOM_MB = 1024.0
DISPLAY_HEADROOM_MB = 2560.0
EMBED_CTX = 8192  # llama-server's embedding default (2048) rejects a full resume.
DEMAND_SAMPLE = 32  # Queued requests per model that sizing a reload looks at.
RESIZE_ABOVE_CTX = 8192  # Instances this small already batch well and are never reloaded to shrink.
RESIZE_BACKLOG = 2  # Waiting requests that fit a smaller context before a reload is worth it.
KV_PROFILES = ('f16', 'q8_0')


def max_parallel_slots() -> int:
    try:
        return max(1, min(8, int(os.getenv('GCC_REPLICA_PARALLEL_SLOTS', '4'))))
    except ValueError:
        return 4


@dataclass(frozen=True)
class LiveInstance:
    model: str                    # `lmstudio:<file key>`
    gpu_indices: tuple[int, ...]
    replica: bool                 # False: an operator-loaded shared instance, never placed on or evicted
    ctx_per_slot: int
    slots: int
    load_config: dict[str, Any]
    reachable: bool
    observed_mb: dict[int, float] = field(default_factory=dict)
    loading: bool = False         # Assigned to a request but not reported by the host yet.

    @property
    def gpu(self) -> int:
        return self.gpu_indices[0]


@dataclass
class Placement:
    gpu: GpuSlotInfo | None = None
    warm: bool = False
    config: dict[str, Any] | None = None
    # Set when the model must run in an instance on this host but none can take it now.
    blocker: str | None = None


def instance_runtime(node_state: NodeState) -> dict[str, Any] | None:
    runtime = (node_state.node.metrics or {}).get('lmstudio')
    if isinstance(runtime, dict) and runtime.get('backend') == 'direct_llama' and runtime.get('cuda_replicas') is True:
        return runtime
    return None


def live_instances(node_state: NodeState) -> list[LiveInstance]:
    runtime = instance_runtime(node_state) or {}
    by_uuid = {g.uuid: g.index for g in node_state.gpu_slots if g.uuid}
    found = []
    for item in runtime.get('loaded_models') or []:
        if not isinstance(item, dict) or not isinstance(item.get('name'), str) or not item['name'].strip():
            continue
        placement = item.get('configured_placement') if isinstance(item.get('configured_placement'), dict) else {}
        gpus = [i for i in placement.get('gpu_indices') or [] if isinstance(i, int) and not isinstance(i, bool)]
        replica = bool(item.get('replica_gpu_uuid'))
        if replica and item['replica_gpu_uuid'] in by_uuid:
            first = by_uuid[item['replica_gpu_uuid']]
            gpus = [first, *[i for i in gpus if i != first]]
        if not gpus:
            continue
        config = dict(item.get('load_config') or {}) if isinstance(item.get('load_config'), dict) else {}
        slots = item.get('parallel_slots') if isinstance(item.get('parallel_slots'), int) else config.get('parallel_slots')
        slots = slots if isinstance(slots, int) and not isinstance(slots, bool) and slots >= 1 else 1
        ctx = _finite(config.get('context_length'))
        observed = {}
        for obs in item.get('observed_gpus') or []:
            if isinstance(obs, dict) and isinstance(obs.get('index'), int) and _finite(obs.get('memory_used_mb')):
                observed[obs['index']] = float(obs['memory_used_mb'])
        found.append(LiveInstance(
            model=f"lmstudio:{item['name'].strip()}", gpu_indices=tuple(gpus), replica=replica,
            ctx_per_slot=int(ctx) if ctx else 0, slots=slots, load_config=config,
            reachable=item.get('reachable') is not False, observed_mb=observed,
        ))
    return found


def _catalog_entry(node_state: NodeState, model: str) -> dict[str, Any] | None:
    """The SSD scan lists the file under `lmstudio:`; a `llamacpp:` entry for the same file may carry the size."""
    name = model.split(':', 1)[1]
    catalog = {item.get('id'): item for item in node_state.node.model_catalog or [] if isinstance(item, dict)}
    for cid in (f'lmstudio:{name}', f'llamacpp:{name}'):
        entry = catalog.get(cid)
        if entry and (_finite(entry.get('size_bytes')) or 0) > 0:
            return entry
    return None


def _sizes_mb(node_state: NodeState, model: str) -> tuple[float, float] | None:
    entry = _catalog_entry(node_state, model)
    if entry is None:
        return None
    return float(entry['size_bytes']) / MIB, (_finite(entry.get('mmproj_size_bytes')) or 0.0) / MIB


def _required_mb(sizes: tuple[float, float], ctx: int, slots: int, kv: str | None) -> float:
    size_mb, mmproj_mb = sizes
    return estimate_model_runtime_vram_mb(size_mb, ctx, slots, kv_quant=kv, mmproj_size_mb=mmproj_mb)


def _footprint_mb(node_state: NodeState, inst: LiveInstance, gpu: int) -> float:
    """VRAM an instance holds on one card: measured when the host reports it, else estimated."""
    if gpu in inst.observed_mb:
        return inst.observed_mb[gpu]
    sizes = _sizes_mb(node_state, inst.model)
    if sizes is None or not inst.ctx_per_slot:
        return 0.0
    kv = inst.load_config.get('kv_cache_quantization')
    return _required_mb(sizes, inst.ctx_per_slot, inst.slots, kv if kv in ('q8_0', 'q4_0') else None) / len(inst.gpu_indices)


def _request_ctx(node_state: NodeState, model: str, params: dict) -> int | None:
    model_max = node_state.catalog_model_ctx.get(model)
    if params.get('task_type') == 'embedding':
        return min(EMBED_CTX, model_max) if model_max else EMBED_CTX
    return direct_llama_replica_context(params, model_max)


def _profiles(sizes: tuple[float, float], ctx: int) -> list[tuple[int, str, float]]:
    """(slots, KV quantization, MiB) from most to least batching; q4_0 only as a single-slot last resort."""
    top = max_parallel_slots()
    slot_options = sorted({top, max(1, top // 2), 1}, reverse=True)
    pairs = [(s, q) for s in slot_options for q in KV_PROFILES] + [(1, 'q4_0')]
    return [(s, q, _required_mb(sizes, ctx, s, q)) for s, q in pairs]


def _headroom(gpu: GpuSlotInfo) -> float:
    return DISPLAY_HEADROOM_MB if gpu.display_active else HEADROOM_MB


def _loading_instances(node_state: NodeState, loaded: set[tuple[int, str]]) -> tuple[list[LiveInstance], dict[int, float]]:
    """Instances assigned to requests whose process the host has not reported yet, and the VRAM they will take.

    The claim stores the config it chose on the job (`runtime_state.instance_config`). A job claimed before
    that existed only reserves VRAM (estimated with the most slots) and takes no further requests.
    """
    found: list[LiveInstance] = []
    pending: dict[int, float] = {}
    seen: set[tuple[int, str]] = set()
    for holder in node_state.holders:
        gpu = getattr(holder, 'assigned_gpu_index', None)
        model = replica_model_id(holder.model)
        if gpu is None or model is None or not is_direct_replica_holder(holder) or (gpu, model) in loaded | seen:
            continue
        seen.add((gpu, model))
        sizes = _sizes_mb(node_state, model)
        state = holder.runtime_state if isinstance(holder.runtime_state, dict) else {}
        config = state.get('instance_config') if isinstance(state.get('instance_config'), dict) else {}
        ctx = config.get('context_length') or _request_ctx(
            node_state, model, holder.parameters if isinstance(holder.parameters, dict) else {})
        slots = config.get('parallel_slots') or max_parallel_slots()
        kv = config.get('kv_cache_quantization', 'q8_0')
        cards = [i for i in config.get('gpu_indices') or [gpu] if isinstance(i, int)] or [gpu]
        if sizes and ctx:
            share = _required_mb(sizes, int(ctx), int(slots), kv if kv in ('q8_0', 'q4_0') else None) / len(cards)
            for card in cards:
                pending[card] = pending.get(card, 0.0) + share
        if config.get('context_length') and config.get('parallel_slots'):
            found.append(LiveInstance(
                model=model, gpu_indices=tuple(cards), replica=True, ctx_per_slot=int(config['context_length']),
                slots=int(config['parallel_slots']),
                load_config={k: v for k, v in config.items()
                             if k in ('context_length', 'parallel_slots', 'kv_cache_quantization', 'resize')},
                reachable=True, loading=True,
            ))
    return found, pending


def _evicting_instances(node_state: NodeState, loaded: set[tuple[int, str]]) -> set[tuple[int, str]]:
    """(card, model) of idle instances that a request still loading chose to unload to make room.

    Until that request's own instance is reported, the victim is still listed by the host, so without this a
    request for the victim's model could take it as idle warm and reload it on the same card while the first
    request loads there (trx50 GPU 1, 2026-12-16: qwen3.5-35b-a3b came back and qwen3.8-27b failed out of VRAM).
    """
    evicting: set[tuple[int, str]] = set()
    for holder in node_state.holders:
        gpu = getattr(holder, 'assigned_gpu_index', None)
        model = replica_model_id(holder.model)
        if gpu is None or model is None or not is_direct_replica_holder(holder) or (gpu, model) in loaded:
            continue
        state = holder.runtime_state if isinstance(holder.runtime_state, dict) else {}
        config = state.get('instance_config') if isinstance(state.get('instance_config'), dict) else {}
        for victim in config.get('evict') or []:
            if isinstance(victim, dict) and isinstance(victim.get('model'), str) and isinstance(victim.get('gpu_index'), int):
                evicting.add((victim['gpu_index'], f"lmstudio:{victim['model']}"))
    return evicting


def _resizing(node_state: NodeState, instances: list[LiveInstance]) -> set[tuple[int, str]]:
    """(card, model) of reported instances that a running request is replacing with a differently sized one."""
    reported = {(i.gpu, i.model): (i.ctx_per_slot, i.slots) for i in instances}
    found: set[tuple[int, str]] = set()
    for holder in node_state.holders:
        gpu = getattr(holder, 'assigned_gpu_index', None)
        state = holder.runtime_state if isinstance(holder.runtime_state, dict) else {}
        config = state.get('instance_config') if isinstance(state.get('instance_config'), dict) else {}
        key = (gpu, replica_model_id(holder.model))
        if config.get('resize') and key in reported and reported[key] != (
                config.get('context_length'), config.get('parallel_slots')):
            found.add(key)
    return found


def pending_load_mb(node_state: NodeState) -> dict[int, float]:
    """VRAM per card that instances still loading will take (not yet in the observed usage)."""
    instances = [i for i in live_instances(node_state) if i.replica]
    loaded = {(i.gpu, i.model) for i in instances} - _resizing(node_state, instances)
    return _loading_instances(node_state, loaded)[1]


def mark_instance_demand(node_states: dict[str, NodeState], queued_jobs) -> None:
    """Record how much context the queued requests of each instance model need on each instance host."""
    for st in node_states.values():
        if instance_runtime(st) is None:
            continue
        for job in queued_jobs:
            params = job.parameters or {}
            model = replica_model_id(job.model)
            if (model is None or len(st.instance_demand.get(model, ())) >= DEMAND_SAMPLE
                    or params.get('target_node_id') not in (None, st.node.id)
                    or params.get('task_type') == 'embedding'
                    or not serves_through_instances(st, job.model, params)):
                continue
            ctx = _request_ctx(st, model, params)
            if ctx is not None:
                st.instance_demand.setdefault(model, []).append(ctx)


def _smaller_config(node_state: NodeState, inst: LiveInstance, gpu: GpuSlotInfo, ctx: int,
                    pending: float, others_max_ctx: int) -> dict[str, Any] | None:
    """A smaller context with more slots for an idle, oversized instance that requests are queueing for."""
    if (not inst.replica or inst.loading or inst.ctx_per_slot <= RESIZE_ABOVE_CTX or ctx * 2 > inst.ctx_per_slot
            or gpu.used_vram_mb is None):
        return None
    demand = node_state.instance_demand.get(inst.model, [])
    small = [c for c in demand if c * 2 <= inst.ctx_per_slot]
    if len(small) < RESIZE_BACKLOG:
        return None
    target = max(small + [ctx])
    # Never take away the only context a queued larger request could use.
    if any(c > max(target, others_max_ctx) for c in demand):
        return None
    sizes = _sizes_mb(node_state, inst.model)
    if sizes is None:
        return None
    free = (gpu.total_vram_mb - gpu.used_vram_mb - pending - _headroom(gpu)
            + _footprint_mb(node_state, inst, gpu.index))
    fit = next(((s, q) for s, q, required in _profiles(sizes, target) if free >= required), None)
    if fit is None or fit[0] <= inst.slots:
        return None
    return {'context_length': target, 'parallel_slots': fit[0], 'kv_cache_quantization': fit[1], 'resize': True}


def _eligible(gpu: GpuSlotInfo, node_state: NodeState, policy: SchedulerPolicy, blocked: set[int]) -> bool:
    return (
        bool(gpu.uuid) and gpu.uuid.startswith('GPU-') and gpu.total_vram_mb is not None
        and gpu.index not in node_state.reserved_gpu_indices and gpu.index not in blocked
        and not gpu.thermal_hard_blocked and not (policy.protect_display_gpu and gpu.display_busy)
    )


def serves_through_instances(node_state: NodeState, requested: str | None, params: dict) -> bool:
    """Whether the scheduler places this request in an instance on this host."""
    if (
        not requested or ':' not in requested or instance_runtime(node_state) is None
        or any(params.get(k) for k in ('model_action', 'resource_recovery', 'storage_delete'))
    ):
        return False
    runtime = requested.split(':', 1)[0]
    if node_state.instance_host:
        # The host serves its SSD models only through instances, embeddings included.
        return runtime in ('lmstudio', 'llamacpp')
    # A local agent also runs a shared process (embeddings, single-GPU hosts, models larger than a card).
    return runtime == 'lmstudio' and params.get('task_type') != 'embedding' and len(node_state.gpu_slots) >= 2


def place_instance(node_state: NodeState, requested: str | None, params: dict, policy: SchedulerPolicy) -> Placement:
    if not serves_through_instances(node_state, requested, params):
        return Placement()
    model = replica_model_id(requested)
    must = node_state.instance_host  # No other process on this host can serve the request.
    wait = Placement(blocker='slot_occupied' if must else None)
    shared_gpus = node_state.shared_llm_gpus
    shared_holders = [h for h in node_state.holders if getattr(h, 'assigned_gpu_index', None) is None]
    confined = shared_gpus is not None and all(
        (h.model or '') in node_state.shared_llm_models or is_confined_comfyui_holder(h, node_state.comfy_gpus)
        for h in shared_holders
    )
    if not confined:
        return wait  # A request with unknown placement may be using any card.
    shared_free = False
    if model in node_state.shared_llm_models:
        # An operator-loaded instance of this model: idle, it takes the request (step 1).
        on_shared = sum(1 for h in shared_holders if replica_model_id(h.model) == model)
        if on_shared == 0:
            return Placement()
        shared_free = on_shared < node_state.warm_model_slots.get(model, 1)

    sizes = _sizes_mb(node_state, model)
    ctx = _request_ctx(node_state, model, params)
    if sizes is None or ctx is None:
        return Placement(blocker='unsupported_capability' if must else None)

    instances = [i for i in live_instances(node_state) if i.replica]
    resizing = _resizing(node_state, instances)
    loaded = {(i.gpu, i.model) for i in instances} - resizing
    loading, pending = _loading_instances(node_state, loaded)
    evicting = _evicting_instances(node_state, loaded)
    instances = [i for i in instances if (i.gpu, i.model) not in evicting | resizing] + loading
    gpus = {g.index: g for g in node_state.gpu_slots}
    inflight = node_state.instance_inflight
    blocked = {
        h.assigned_gpu_index for h in node_state.holders
        if getattr(h, 'assigned_gpu_index', None) is not None and not is_direct_replica_holder(h)
    }
    if not node_state.instance_host:
        blocked |= set(shared_gpus)  # A local shared process cannot share its cards with an instance.
    # Queued images can only run on the ComfyUI cards: let them drain instead of starting new LLM work there.
    blocked |= comfy_cards_reserved(node_state)

    # A queued request no instance can hold: keep smaller ones off the largest so it drains and can be reloaded.
    draining = None
    own_instances = [i for i in instances if i.model == model]
    if own_instances:
        largest = max(own_instances, key=lambda i: (i.ctx_per_slot, -i.gpu))
        unmet = max((c for c in node_state.instance_demand.get(model, []) if c > largest.ctx_per_slot), default=0)
        card = gpus.get(largest.gpu)
        if (unmet > ctx and card is not None and card.total_vram_mb is not None
                and _required_mb(sizes, unmet, 1, 'q4_0') <= card.total_vram_mb - _headroom(card)):
            draining = largest.gpu

    # 1. Warm.
    warm = []
    for inst in instances:
        gpu = gpus.get(inst.gpu)
        if inst.model != model or gpu is None or not inst.reachable or not _eligible(gpu, node_state, policy, blocked):
            continue
        if gpu.index == draining:
            continue
        busy = inflight.get((gpu.index, model), 0)
        if inst.ctx_per_slot >= ctx and busy < inst.slots:
            warm.append((busy / inst.slots, policy.protect_display_gpu and gpu.display_active, inst.ctx_per_slot,
                         -(gpu.free_vram_mb or 0.0), gpu.index, gpu, inst))

    def take_warm(choices: list) -> Placement:
        *_, gpu, inst = min(choices, key=lambda c: c[:5])
        config = {**inst.load_config, 'context_length': inst.ctx_per_slot, 'parallel_slots': inst.slots}
        if len(inst.gpu_indices) > 1:
            config['gpu_indices'] = list(inst.gpu_indices)
        # A loading instance takes the request, but it is not warm: the request waits for the load.
        return Placement(gpu=gpu, warm=not inst.loading, config=config)

    def take_idle(choices: list) -> Placement:
        *_, gpu, inst = min(choices, key=lambda c: c[:5])
        others = max((i.ctx_per_slot for i in own_instances if i.gpu != inst.gpu), default=0)
        # One reload of a model at a time, so its other copies keep serving meanwhile.
        rolling = any(i.loading and i.load_config.get('resize') for i in own_instances)
        smaller = None if rolling else _smaller_config(node_state, inst, gpu, ctx, pending.get(gpu.index, 0.0), others)
        return Placement(gpu=gpu, config=smaller) if smaller else take_warm(choices)

    idle_warm = [c for c in warm if c[0] == 0]
    if idle_warm:
        return take_idle(idle_warm)

    # 2/4. Cold on one card; idle instances of other models are evicted only when this one has none to wait for.
    has_usable = any(i.model == model and i.ctx_per_slot >= ctx and i.reachable for i in instances)
    profiles = _profiles(sizes, ctx)
    gpu_load = {}
    for (g, _m), n in inflight.items():
        gpu_load[g] = gpu_load.get(g, 0) + n
    cold = []
    for gpu in node_state.gpu_slots:
        if not _eligible(gpu, node_state, policy, blocked) or gpu.used_vram_mb is None:
            continue
        own = next((i for i in instances if i.gpu == gpu.index and i.model == model), None)
        freed = 0.0
        if own is not None:
            if own.ctx_per_slot >= ctx or inflight.get((gpu.index, model), 0) or len(own.gpu_indices) > 1:
                continue  # A busy or unreachable copy here: use another card.
            freed = _footprint_mb(node_state, own, gpu.index)  # Reloaded with more context per slot.
        free = gpu.total_vram_mb - gpu.used_vram_mb - pending.get(gpu.index, 0.0) - _headroom(gpu) + freed
        idle_others = sorted(
            (i for i in instances if i.gpu == gpu.index and i.model != model and len(i.gpu_indices) == 1
             and not inflight.get((gpu.index, i.model), 0)),
            key=lambda i: -_footprint_mb(node_state, i, gpu.index),
        )
        fit = next(((rank, s, q) for rank, (s, q, required) in enumerate(profiles) if free >= required), None)
        if fit is not None:
            rank, slots, quant = fit
            cold.append(((0, rank), gpu, {'context_length': ctx, 'kv_cache_quantization': quant, 'parallel_slots': slots}))
            continue
        if has_usable or not idle_others:
            continue
        for rank, (slots, quant, required) in enumerate(profiles):
            evict, gained = [], 0.0
            for victim in idle_others:
                if free + gained >= required:
                    break
                evict.append(victim)
                gained += _footprint_mb(node_state, victim, gpu.index)
            if free + gained >= required:
                cold.append(((len(evict), rank), gpu, {
                    'context_length': ctx, 'kv_cache_quantization': quant, 'parallel_slots': slots,
                    'evict': [{'model': v.model.split(':', 1)[1], 'gpu_index': gpu.index} for v in evict],
                }))
                break
    def take_cold(choices: list) -> Placement:
        _, gpu, config = min(choices, key=lambda c: (
            c[0], gpu_load.get(c[1].index, 0), policy.protect_display_gpu and c[1].display_active,
            -(c[1].free_vram_mb or 0.0), c[1].index,
        ))
        return Placement(gpu=gpu, config=config)

    spread = [c for c in cold if c[0][0] == 0]
    if spread:
        return take_cold(spread)
    # 3. Batch into a busy instance with a free slot: a loaded one, then the operator's, then one still loading.
    loaded_warm = [c for c in warm if not c[-1].loading]
    if loaded_warm:
        return take_warm(loaded_warm)
    if shared_free:
        return Placement()
    if warm:
        return take_warm(warm)
    if cold:
        return take_cold(cold)

    # 5. Span the fewest cards, only for a model that no single card could hold even when empty.
    candidates = [g for g in node_state.gpu_slots
                  if _eligible(g, node_state, policy, blocked) and g.used_vram_mb is not None]
    smallest = profiles[-1][2]
    if must and not has_usable and candidates and all(g.total_vram_mb - _headroom(g) < smallest for g in candidates):
        by_free = sorted(candidates, key=lambda g: (-(g.total_vram_mb - g.used_vram_mb - pending.get(g.index, 0.0)), g.index))
        for slots, quant, required in profiles:
            chosen, room = [], 0.0
            for gpu in by_free:
                chosen.append(gpu)
                room += gpu.total_vram_mb - gpu.used_vram_mb - pending.get(gpu.index, 0.0) - _headroom(gpu)
                # Every extra card holds its own compute buffers.
                if room >= required + 512.0 * (len(chosen) - 1):
                    config = {'context_length': ctx, 'kv_cache_quantization': quant, 'parallel_slots': slots,
                              'gpu_indices': [g.index for g in chosen]}
                    return Placement(gpu=chosen[0], config=config)

    if not must:
        return Placement()
    busy = any(n for n in inflight.values()) or any(
        getattr(h, 'assigned_gpu_index', None) is not None for h in node_state.holders
    )
    return Placement(blocker='slot_occupied' if busy or has_usable else 'vram_cold_load_guard')
