"""Unit tests for the scheduling timeline and baseline summary (no database)."""
from datetime import datetime, timedelta, timezone

from app.models import Job, SchedulerDecision
from app.scheduler.timeline import build_job_timeline, percentile, summarize_timelines

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _job(status='completed', claim_s=2.0, finish_s=10.0, result=None, **params):
    return Job(
        id='j1', name='do not leak', source='svc', model='ollama:m', status=status, node_id='n1',
        parameters={'prompt': 'secret ' * 50, 'max_tokens': 64, **params},
        created_at=T0, started_at=T0 + timedelta(seconds=claim_s) if claim_s is not None else None,
        finished_at=T0 + timedelta(seconds=finish_s) if finish_s is not None else None,
        result=result,
    )


def _dispatch(warm_hit: bool):
    return SchedulerDecision(id=1, recorded_at=T0 + timedelta(seconds=2), action='dispatch', job_id='j1',
                             selected_node_id='n1', policy_mode='balanced', reason='', breakdown={'warm_hit': warm_hit})


def test_e2e_ttft_is_queue_wait_plus_agent_ttft_and_clocks_are_labeled():
    tl = build_job_timeline(_job(result={'ttft_ms': 300.0, 'engine_load_ms': 4000.0, 'engine_prompt_eval_ms': 120.0}), [_dispatch(True)])
    d = tl['durations_ms']
    assert d['queue_wait_ms'] == 2000.0 and d['e2e_ttft_ms'] == 2300.0 and d['completion_ms'] == 10000.0
    assert tl['duration_clocks']['e2e_ttft_ms'] == 'api+agent'
    # Engine-reported load beats the scheduler's warm guess.
    assert tl['cold_start'] is True and tl['missing'] == []
    assert 'secret' not in str(tl) and 'do not leak' not in str(tl)


def test_unreported_phases_are_missing_not_zero():
    tl = build_job_timeline(_job(result={'ttft_ms': 9000.0, 'ttft_measured': False}), [])
    assert tl['durations_ms']['engine_ttft_ms'] is None and tl['durations_ms']['e2e_ttft_ms'] is None
    assert set(tl['missing']) == {'engine_ttft_ms', 'e2e_ttft_ms', 'model_load_ms', 'prefill_ms', 'cold_start'}
    queued = build_job_timeline(_job(status='queued', claim_s=None, finish_s=None), [])
    assert queued['missing'] == ['queue_wait_ms'] and queued['cold_start'] is None


def test_summary_counts_failures_as_slo_misses_and_reports_samples():
    ok = [build_job_timeline(_job(claim_s=c, result={'ttft_ms': 100.0}), [_dispatch(c < 3)]) for c in (1, 2, 3, 4)]
    failed = build_job_timeline(_job(status='failed', result=None), [])
    s = summarize_timelines(ok + [failed], slo_ttft_ms=2500.0)
    assert s['n_completed'] == 4 and s['n_failed'] == 1 and s['failure_rate'] == 0.2
    assert s['slo'] == {'target_e2e_ttft_ms': 2500.0, 'met': 2, 'judged': 5, 'unjudged_missing_ttft': 0, 'attainment': 0.4}
    assert s['cold_loads'] == 2 and s['e2e_ttft_ms']['n'] == 4 and s['e2e_ttft_ms']['p50'] == 2600.0
    assert percentile([], 95) is None and percentile([5.0], 99) == 5.0
