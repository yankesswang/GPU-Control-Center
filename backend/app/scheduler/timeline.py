"""Per-job scheduling timeline and baseline summary (feature list batch 0.1 / 0.3).

Built only from data the central API already keeps: job timestamps, dispatch/yield/defer
decisions and the engine fields an agent reports in `result`. Nothing new is persisted.

Clocks are kept apart on purpose:
- ``api``    wall-clock timestamps written by the central API process (submit, claim, finish);
- ``agent``  durations an agent measured with its own monotonic clock (``ttft_ms``);
- ``engine`` durations the inference engine reported itself (Ollama ``load_duration``,
             llama.cpp ``timings.prompt_ms``).
End-to-end TTFT is a composite of the API queue wait and the agent-measured TTFT; the gap
between the claim response and the agent's request start is not measured and is listed in
``unmeasured``. Prompts, answers and job names never enter a timeline.
"""
from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Iterable

from ..context_guard import estimate_prompt_tokens
from ..models import Job, SchedulerDecision
from .policy import _ensure_utc, get_job_sla_class

TERMINAL = ('completed', 'failed', 'cancelled')
TIMELINE_DECISION_ACTIONS = ('dispatch', 'yield', 'defer', 'fallback')
DURATION_FIELDS = ('queue_wait_ms', 'engine_ttft_ms', 'e2e_ttft_ms', 'model_load_ms', 'prefill_ms', 'run_ms', 'completion_ms')


def _ms(start: datetime | None, end: datetime | None) -> float | None:
    if start is None or end is None:
        return None
    return round((end - start).total_seconds() * 1000.0, 1)


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) and value >= 0 else None


def _iso(ts: datetime | None) -> str | None:
    return ts.isoformat() if ts else None


def experiment_tag(params: dict[str, Any] | None) -> dict[str, Any] | None:
    tag = (params or {}).get('experiment')
    return tag if isinstance(tag, dict) else None


def request_features(params: dict[str, Any] | None, cache_hit: str | None = None) -> dict[str, Any]:
    """Shape of a request without its content: length, output budget, cache-affinity type and IDs."""
    p = params if isinstance(params, dict) else {}
    est_tokens, _ = estimate_prompt_tokens(p)
    tag = experiment_tag(p) or {}
    max_tokens = p.get('max_tokens')
    return {
        'input_tokens_est': est_tokens,
        'input_bucket': length_bucket(est_tokens),
        'max_tokens': max_tokens if isinstance(max_tokens, int) and not isinstance(max_tokens, bool) else None,
        'sla_class': get_job_sla_class(p),
        'cache_affinity': cache_hit or 'none',
        'has_session': bool(p.get('session_id')),
        'experiment_id': tag.get('id'),
        'request_id': tag.get('request_id'),
    }


def length_bucket(tokens: int | None) -> str:
    if not tokens:
        return 'unknown'
    for limit, label in ((512, '<=512'), (2048, '<=2k'), (8192, '<=8k'), (32768, '<=32k')):
        if tokens <= limit:
            return label
    return '>32k'


def build_job_timeline(job: Job, decisions: Iterable[SchedulerDecision] = (), *, label: str = 'live') -> dict[str, Any]:
    params = job.parameters if isinstance(job.parameters, dict) else {}
    result = job.result if isinstance(job.result, dict) else {}
    submitted = _ensure_utc(job.created_at)
    claimed = _ensure_utc(job.started_at)
    finished = _ensure_utc(job.finished_at)

    events: list[dict[str, Any]] = [{'event': 'submitted', 'at': _iso(submitted), 'clock': 'api', 'source': 'central_api'}]
    dispatch: SchedulerDecision | None = None
    yields = defers = 0
    for dec in sorted(decisions, key=lambda d: (_ensure_utc(d.recorded_at), d.id or 0)):
        if dec.action not in TIMELINE_DECISION_ACTIONS:
            continue
        bd = dec.breakdown if isinstance(dec.breakdown, dict) else {}
        entry: dict[str, Any] = {'event': dec.action, 'at': _iso(_ensure_utc(dec.recorded_at)), 'clock': 'api', 'source': 'central_api'}
        if dec.action == 'yield':
            yields += 1
            entry.update(from_node_id=bd.get('claiming_node_id'), to_node_id=bd.get('preferred_node_id'), margin=bd.get('margin'))
        elif dec.action == 'defer':
            defers += 1
            entry.update(node_id=dec.selected_node_id, guard_blockers=bd.get('guard_blockers'))
        elif dec.action == 'dispatch':
            dispatch = dec
            entry.update(node_id=dec.selected_node_id, warm_hit=bd.get('warm_hit'), model_fit=bd.get('model_fit'), cache_hit=bd.get('cache_hit'))
        else:
            entry.update(node_id=dec.selected_node_id, model=dec.model)
        events.append(entry)

    if claimed:
        events.append({'event': 'claimed', 'at': _iso(claimed), 'clock': 'api', 'source': 'central_api', 'node_id': job.node_id})

    missing: list[str] = []
    ttft_measured = result.get('ttft_measured', True) is not False
    engine_ttft = _num(result.get('ttft_ms')) if ttft_measured else None
    model_load = _num(result.get('engine_load_ms'))
    prefill = _num(result.get('engine_prompt_eval_ms'))
    agent_source = f'agent:{job.node_id}' if job.node_id else 'agent'
    if model_load is not None:
        events.append({'event': 'model_load', 'duration_ms': model_load, 'clock': 'engine', 'source': agent_source})
    if engine_ttft is not None:
        events.append({'event': 'first_token', 'offset_ms': engine_ttft, 'clock': 'agent', 'source': agent_source,
                       'note': 'offset from agent request start'})
    if job.status in TERMINAL and finished:
        events.append({'event': job.status, 'at': _iso(finished), 'clock': 'api', 'source': 'central_api'})

    queue_wait = _ms(submitted, claimed)
    run_ms = _ms(claimed, finished) if job.status in TERMINAL else None
    completion = _ms(submitted, finished) if job.status == 'completed' else None
    e2e_ttft = round(queue_wait + engine_ttft, 1) if queue_wait is not None and engine_ttft is not None else None

    durations = {
        'queue_wait_ms': queue_wait,
        'engine_ttft_ms': engine_ttft,
        'e2e_ttft_ms': e2e_ttft,
        'model_load_ms': model_load,
        'prefill_ms': prefill,
        'run_ms': run_ms,
        'completion_ms': completion,
    }
    if job.status == 'completed':
        missing = [k for k, v in durations.items() if v is None]
    elif claimed is None:
        missing = ['queue_wait_ms']

    bd = dispatch.breakdown if dispatch is not None and isinstance(dispatch.breakdown, dict) else {}
    warm_hit = bd.get('warm_hit')
    cold_start: bool | None
    if model_load is not None and model_load >= 1000:
        cold_start = True  # The engine reported it.
    elif isinstance(warm_hit, bool):
        cold_start = not warm_hit
    else:
        cold_start = None
        if dispatch is not None or job.status in TERMINAL:
            missing.append('cold_start')

    return {
        'job_id': job.id,
        'label': label,
        'source': job.source,
        'model': job.model,
        'requested_model': params.get('requested_model') or params.get('original_model') or params.get('routed_from_model'),
        'status': job.status,
        'node_id': job.node_id,
        'assigned_gpu_index': job.assigned_gpu_index,
        'experiment': experiment_tag(params),
        'request': request_features(params, bd.get('cache_hit')),
        'yields': yields,
        'defers': defers,
        'cold_start': cold_start,
        'policy_mode': dispatch.policy_mode if dispatch is not None else None,
        'events': events,
        'durations_ms': durations,
        'duration_clocks': {
            'queue_wait_ms': 'api', 'engine_ttft_ms': 'agent', 'e2e_ttft_ms': 'api+agent',
            'model_load_ms': 'engine', 'prefill_ms': 'engine', 'run_ms': 'api', 'completion_ms': 'api',
        },
        'unmeasured': ['claim_response_to_agent_request_start'] if e2e_ttft is not None else [],
        'missing': missing,
    }


def percentile(values: list[float], q: float) -> float | None:
    """Linear-interpolated percentile; None when there are no samples."""
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return round(s[0], 1)
    pos = (len(s) - 1) * q / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return round(s[lo] + (s[hi] - s[lo]) * (pos - lo), 1)


def _dist(values: list[float]) -> dict[str, Any]:
    return {
        'n': len(values),
        'p50': percentile(values, 50),
        'p95': percentile(values, 95),
        'p99': percentile(values, 99),
        'mean': round(sum(values) / len(values), 1) if values else None,
    }


def summarize_timelines(items: list[dict[str, Any]], *, slo_ttft_ms: float | None = None) -> dict[str, Any]:
    """Baseline report: TTFT/completion percentiles, SLO attainment, cold loads, failures, sample counts."""
    terminal = [t for t in items if t['status'] in TERMINAL]
    completed = [t for t in terminal if t['status'] == 'completed']
    failed = [t for t in terminal if t['status'] == 'failed']
    labels: dict[str, int] = {}
    for t in items:
        labels[t['label']] = labels.get(t['label'], 0) + 1

    def collect(key: str) -> list[float]:
        return [t['durations_ms'][key] for t in completed if t['durations_ms'].get(key) is not None]

    missing_counts: dict[str, int] = {}
    for t in completed:
        for key in t['missing']:
            missing_counts[key] = missing_counts.get(key, 0) + 1

    slo: dict[str, Any] | None = None
    if slo_ttft_ms is not None:
        # Failures are SLO misses; completed jobs without a TTFT measurement are excluded and counted.
        judged = [t for t in completed if t['durations_ms'].get('e2e_ttft_ms') is not None]
        met = sum(1 for t in judged if t['durations_ms']['e2e_ttft_ms'] <= slo_ttft_ms)
        denom = len(judged) + len(failed)
        slo = {
            'target_e2e_ttft_ms': slo_ttft_ms,
            'met': met,
            'judged': denom,
            'unjudged_missing_ttft': len(completed) - len(judged),
            'attainment': round(met / denom, 4) if denom else None,
        }

    nodes: dict[str, int] = {}
    for t in completed:
        nodes[t['node_id'] or '?'] = nodes.get(t['node_id'] or '?', 0) + 1

    return {
        'labels': labels,
        'n_total': len(items),
        'n_terminal': len(terminal),
        'n_completed': len(completed),
        'n_failed': len(failed),
        'failure_rate': round(len(failed) / len(terminal), 4) if terminal else None,
        'cold_loads': sum(1 for t in completed if t['cold_start'] is True),
        'cold_start_unknown': sum(1 for t in completed if t['cold_start'] is None),
        'yields': sum(t['yields'] for t in items),
        'e2e_ttft_ms': _dist(collect('e2e_ttft_ms')),
        'engine_ttft_ms': _dist(collect('engine_ttft_ms')),
        'queue_wait_ms': _dist(collect('queue_wait_ms')),
        'completion_ms': _dist(collect('completion_ms')),
        'slo': slo,
        'jobs_per_node': nodes,
        'missing': missing_counts,
    }
