"""Dynamic multi-service GPU scheduling, fair-share prioritization, and state-aware routing engine.

All queue ownership and task transitions stay inside the central API/PostgreSQL.
This module evaluates incoming inference requests together with live host/GPU/runtime
telemetry and rolling per-service consumption to decide:
  1. Admission control (per-source queue limits)
  2. Multi-service fair-share ordering + SLA/deadline urgency + aging + SJF
  3. Node health, warm-model affinity, external GPU/ComfyUI pressure, and thermal/TOU guards
  4. Multi-host smart routing (yielding to a materially better ready host within reservation window)
  5. Optional fallback-model routing when primary model hosts are unavailable/blocked

The implementation is split by concern; this package re-exports the
historical `app.scheduler` namespace so existing imports keep working.
"""
from .cache import PREFIX_CACHE_TTL_S, _extract_message_text, _short_hash, compute_cache_routing_keys  # noqa: F401
from .dispatch import (  # noqa: F401
    _cache_hit_label_zh,
    _cluster_snapshot,
    _latest_recovery,
    _record_decision,
    _schedule_resource_recovery,
    _summarize_dispatch_reason,
    _summarize_yield_factors,
    _visible_nodes,
    check_admission,
    pick_best_candidate_model,
    select_job_for_claim,
)
from .evaluation import (  # noqa: F401
    _MODEL_FIT_RANK,
    _candidate_compute_score,
    _catalog_model_size_bytes,
    _estimate_model_fit,
    _evaluate_cache_affinity,
    _job_compatible_model_for_node,
    evaluate_job_on_node,
)
from .insight import _expand_simulation_model_candidates, _rank_queued_jobs, build_scheduler_state, explain_job_scheduling, simulate_dispatch  # noqa: F401
from .node_state import (  # noqa: F401
    CandidateEval,
    NodeState,
    ServiceUsage,
    _normalize_cluster_compute_scores,
    _ratio_power_score,
    compute_service_usage,
    evaluate_node_state,
    extract_warm_models,
)
from .policy import (  # noqa: F401
    ACTIVE_STATUSES,
    POLICY_PRESETS,
    SLA_BASE_BOOST,
    SLA_CLASSES,
    _encode,
    _ensure_utc,
    _finite,
    get_job_allow_defer,
    get_job_sla_class,
    get_or_create_policy,
    serialize_policy,
)
from .throughput import (  # noqa: F401
    _GPU_TIER_PATTERNS,
    ThroughputStats,
    _evaluate_circuit_state,
    _ttft_latency_score,
    bare_request_matches,
    compute_cluster_throughput,
    equivalent_llm_candidates,
    estimate_hardware_compute_rating,
    is_runtime_pinned,
    model_family_key,
    normalize_model_key,
)

__all__ = [
    'ACTIVE_STATUSES',
    'SLA_CLASSES',
    'SLA_BASE_BOOST',
    'POLICY_PRESETS',
    '_encode',
    '_finite',
    '_ensure_utc',
    'get_or_create_policy',
    'serialize_policy',
    'get_job_sla_class',
    'get_job_allow_defer',
    'PREFIX_CACHE_TTL_S',
    '_short_hash',
    '_extract_message_text',
    'compute_cache_routing_keys',
    'ThroughputStats',
    '_GPU_TIER_PATTERNS',
    'normalize_model_key',
    'model_family_key',
    'equivalent_llm_candidates',
    'bare_request_matches',
    'is_runtime_pinned',
    'estimate_hardware_compute_rating',
    '_ttft_latency_score',
    '_evaluate_circuit_state',
    'compute_cluster_throughput',
    'NodeState',
    'ServiceUsage',
    'CandidateEval',
    'extract_warm_models',
    'evaluate_node_state',
    '_ratio_power_score',
    '_normalize_cluster_compute_scores',
    'compute_service_usage',
    '_catalog_model_size_bytes',
    '_estimate_model_fit',
    '_MODEL_FIT_RANK',
    '_job_compatible_model_for_node',
    '_evaluate_cache_affinity',
    '_candidate_compute_score',
    'evaluate_job_on_node',
    '_visible_nodes',
    '_cluster_snapshot',
    'pick_best_candidate_model',
    '_record_decision',
    'check_admission',
    '_cache_hit_label_zh',
    '_summarize_dispatch_reason',
    '_summarize_yield_factors',
    '_latest_recovery',
    '_schedule_resource_recovery',
    'select_job_for_claim',
    '_rank_queued_jobs',
    'explain_job_scheduling',
    '_expand_simulation_model_candidates',
    'simulate_dispatch',
    'build_scheduler_state',
]
