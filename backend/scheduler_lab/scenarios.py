"""Fixed experiment workloads (feature list batch 0.3).

Every scenario pins its GPU types, model, initial residency and arrival sequence. Arrivals
come from a seeded generator, so each arm of a scenario sees the identical sequence.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

MODEL = 'ollama:qwen3:14b'
MODEL_SIZE_BYTES = 9_300_000_000


@dataclass(frozen=True)
class GpuProfile:
    """Execution model for one GPU type running MODEL (simulated, not a measurement)."""
    name: str
    prefill_tps: float
    decode_tps: float
    load_s: float


GPU_PROFILES = {
    'rtx4090': GpuProfile('NVIDIA GeForce RTX 4090', prefill_tps=3200.0, decode_tps=42.0, load_s=9.0),
    'rtx3090': GpuProfile('NVIDIA GeForce RTX 3090', prefill_tps=1900.0, decode_tps=28.0, load_s=13.0),
}


@dataclass(frozen=True)
class ExternalLoad:
    """Non-scheduler GPU work on a host between start_s and end_s (scenario-relative)."""
    start_s: float
    end_s: float
    util_pct: float
    vram_mb: float
    slowdown: float  # Multiplier applied to prefill/decode of jobs started while it is active.


@dataclass(frozen=True)
class HostSpec:
    node_id: str
    gpu: str
    warm: bool
    external: tuple[ExternalLoad, ...] = ()


@dataclass(frozen=True)
class Arrival:
    request_id: str
    at_s: float
    input_tokens: int
    output_tokens: int
    target_node_id: str | None = None
    background: bool = False  # Occupies capacity but is excluded from the metrics.


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    hosts: tuple[HostSpec, ...]
    arrivals: tuple[Arrival, ...]
    slo_ttft_ms: float
    notes: tuple[str, ...] = field(default_factory=tuple)


def _poisson_arrivals(seed: int, n: int, mean_gap_s: float, start_s: float = 0.0, prefix: str = 'r') -> list[Arrival]:
    rng = random.Random(seed)
    t = start_s
    out: list[Arrival] = []
    for i in range(n):
        t += rng.expovariate(1.0 / mean_gap_s)
        out.append(Arrival(
            request_id=f'{prefix}{i:03d}',
            at_s=round(t, 2),
            input_tokens=rng.choice((300, 1200, 1200, 4000)),
            output_tokens=rng.choice((96, 192, 192, 384)),
        ))
    return out


def slow_warm_fast_cold(seed: int) -> Scenario:
    return Scenario(
        name='slow_warm_fast_cold',
        description='慢卡已載入模型（熱），快卡未載入（冷）；同一模型的穩定到達流量。',
        hosts=(
            HostSpec('sim-slow-3090', 'rtx3090', warm=True),
            HostSpec('sim-fast-4090', 'rtx4090', warm=False),
        ),
        arrivals=tuple(_poisson_arrivals(seed, 30, mean_gap_s=6.0)),
        slo_ttft_ms=6000.0,
    )


def warm_saturated_other_idle(seed: int) -> Scenario:
    background = (
        # Holds the warm host for about 12 s, comparable to a 9 s cold load on the idle host.
        Arrival('bg000', 0.0, 1200, 480, target_node_id='sim-warm-a', background=True),
    )
    burst = _poisson_arrivals(seed, 6, mean_gap_s=2.0, start_s=0.5, prefix='b')
    tail = _poisson_arrivals(seed + 1000, 14, mean_gap_s=6.0, start_s=burst[-1].at_s, prefix='t')
    return Scenario(
        name='warm_saturated_other_idle',
        description='熱副本被一筆約 12 秒的工作占住，另一台同型主機空閒但未載入模型（冷載入約 9 秒）；小突發後轉為稀疏流量。',
        hosts=(
            HostSpec('sim-warm-a', 'rtx4090', warm=True),
            HostSpec('sim-cold-b', 'rtx4090', warm=False),
        ),
        arrivals=background + tuple(burst) + tuple(tail),
        slo_ttft_ms=6000.0,
    )


def external_gpu_work(seed: int) -> Scenario:
    ext = ExternalLoad(start_s=0.0, end_s=90.0, util_pct=92.0, vram_mb=6000.0, slowdown=1.8)
    return Scenario(
        name='external_gpu_work',
        description='兩台同型主機都已載入模型；其中一台前 90 秒有排程外的 GPU 工作（使用率 92%、6 GB）。',
        hosts=(
            HostSpec('sim-ext-a', 'rtx4090', warm=True, external=(ext,)),
            HostSpec('sim-clean-b', 'rtx4090', warm=True),
        ),
        arrivals=tuple(_poisson_arrivals(seed, 30, mean_gap_s=4.5)),
        slo_ttft_ms=6000.0,
    )


SCENARIOS = {
    'slow_warm_fast_cold': slow_warm_fast_cold,
    'warm_saturated_other_idle': warm_saturated_other_idle,
    'external_gpu_work': external_gpu_work,
}


# Strategy arms. Values are SchedulerPolicy columns applied on top of the `balanced` defaults.
_ZERO_WEIGHTS = {
    'weight_priority': 0.0, 'weight_aging': 1.0, 'weight_deadline': 0.0, 'weight_fairness': 0.0,
    'weight_warm_affinity': 0.0, 'weight_cache_affinity': 0.0, 'weight_compute': 0.0, 'weight_idle': 0.0,
    'weight_node_health': 0.0, 'weight_sjf': 0.0, 'weight_host_preference': 0.0,
}

ARMS: dict[str, dict] = {
    # Oldest job goes to whichever free host asks first; no yielding.
    'fifo': {'mode': 'balanced', **_ZERO_WEIGHTS, 'route_reservation_s': 0},
    # Preset with the strongest resident-model weight.
    'warm_first': {'mode': 'throughput_warm', 'preset': 'throughput_warm'},
    # Preset that spreads to the least loaded host.
    'least_loaded': {'mode': 'idle_first', 'preset': 'idle_first'},
    # Current production default.
    'balanced': {'mode': 'balanced', 'preset': 'balanced'},
}
