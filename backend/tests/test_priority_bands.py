"""Strict priority bands and drain-for-higher-priority (running jobs are never interrupted)."""
from datetime import timedelta

from app import db as app_db
from app.models import Job, now
from app.scheduler.policy import BAND_HIGH, BAND_LOW, BAND_NORMAL, priority_band
from test_scheduler import (  # noqa: F401  (fixture re-export)
    claim_job,
    client,
    complete_job,
    register_gpu_host,
    submit_llm,
    update_host_metrics,
)

BIG = 'lmstudio:qwen3.8-27b'
SMALL = 'lmstudio:qwen3.5-4b'


def _age(job_id: str, seconds: float) -> None:
    with app_db.Session.begin() as db:
        db.get(Job, job_id).created_at = now() - timedelta(seconds=seconds)


def _status(client, job_id: str) -> str:
    return client.get(f'/api/jobs/{job_id}').json()['status']


def _register_batch_host(client, node_id='batch-4090', slots=3):
    """A host serving BIG warm with parallel batch slots; SMALL needs the host slot to itself."""
    register_gpu_host(
        client,
        node_id,
        models=[BIG, SMALL],
        warm_models=[BIG],
        extra_metrics={
            'lmstudio': {
                'status': 'online',
                'backend': 'direct_llama',
                'loaded_models_status': 'online',
                'loaded_models': [{
                    'name': 'qwen3.8-27b',
                    'instance_id': 'direct:qwen3.8-27b',
                    'size_bytes': 15_000_000_000,
                    'vram_bytes': 15_500_000_000,
                    'parallel_slots': slots,
                    'load_config': {'context_length': 4096, 'parallel_slots': slots, 'prompt_cache': True},
                }],
            }
        },
    )


def _set_policy(client, **fields):
    current = client.get('/api/scheduler/policy').json()
    body = {k: v for k, v in current.items() if k not in ('id', 'updated_at', 'presets')}
    body.update(fields)
    res = client.put('/api/scheduler/policy', json=body)
    assert res.status_code == 200, res.text
    return res.json()


def test_priority_band_boundaries():
    assert [priority_band(p) for p in (0, 3, 4, 7, 8, 10)] == [
        BAND_LOW, BAND_LOW, BAND_NORMAL, BAND_NORMAL, BAND_HIGH, BAND_HIGH,
    ]


def test_high_band_beats_long_waiting_low_job(client):
    register_gpu_host(client, 'gpu-1')
    low = submit_llm(client, name='paper-atlas', source='paper_pipeline', priority=2)
    _age(low['id'], 540)  # +18 aging points: would outrank priority 8 under pure weighted scoring
    high = submit_llm(client, name='ai-digest', source='ai-digest', priority=8)

    plan = client.get('/api/scheduler/state').json()['queue_plan']
    assert [p['job_id'] for p in plan[:2]] == [high['id'], low['id']]
    explain = client.get(f"/api/jobs/{low['id']}/explain").json()
    assert explain['priority_band'] == 'low'
    assert '較高優先任務' in explain['summary']

    assert claim_job(client, 'gpu-1')['id'] == high['id']


def test_strict_bands_off_restores_weighted_ordering(client):
    register_gpu_host(client, 'gpu-1')
    _set_policy(client, strict_priority_bands=False)
    low = submit_llm(client, name='paper-atlas', source='paper_pipeline', priority=2)
    _age(low['id'], 540)
    submit_llm(client, name='ai-digest', source='ai-digest', priority=8)
    assert claim_job(client, 'gpu-1')['id'] == low['id']


def test_low_job_promotes_to_normal_but_never_above_high(client):
    register_gpu_host(client, 'gpu-1')
    low = submit_llm(client, name='old-low', source='paper_pipeline', priority=1)
    _age(low['id'], 700)
    normal = submit_llm(client, name='normal', source='svc-b', priority=5)
    high = submit_llm(client, name='high', source='ai-digest', priority=8)

    leased = claim_job(client, 'gpu-1')
    assert leased['id'] == high['id']
    assert client.get(f"/api/jobs/{low['id']}/explain").json()['effective_band'] == 'normal'
    complete_job(client, leased, duration_s=1)
    # Promoted low (priority 1 + ~23 aging points) now competes with normal on score and wins.
    assert claim_job(client, 'gpu-1')['id'] == low['id']
    assert _status(client, normal['id']) == 'queued'


def test_running_low_job_is_not_interrupted_and_high_goes_next(client):
    register_gpu_host(client, 'gpu-1')
    low_running = submit_llm(client, name='paper-1', source='paper_pipeline', priority=2)
    leased = claim_job(client, 'gpu-1')
    assert leased['id'] == low_running['id']
    low_queued = [submit_llm(client, name=f'paper-q{i}', source='paper_pipeline', priority=2) for i in range(3)]
    high = submit_llm(client, name='ai-digest', source='ai-digest', priority=8)
    _age(high['id'], 30)

    assert claim_job(client, 'gpu-1') is None
    assert _status(client, low_running['id']) == 'running'

    complete_job(client, leased, duration_s=5)
    assert claim_job(client, 'gpu-1')['id'] == high['id']
    assert all(_status(client, j['id']) == 'queued' for j in low_queued)


def test_batch_host_drains_low_work_until_high_job_takes_over(client):
    _register_batch_host(client)
    lows = [submit_llm(client, name=f'paper-{i}', source='paper_pipeline', model=BIG, priority=2, prompt=f'q{i}')
            for i in range(5)]
    running = [claim_job(client, 'batch-4090') for _ in range(2)]
    assert [r['id'] for r in running] == [j['id'] for j in lows[:2]]

    high = submit_llm(client, name='ai-digest', source='ai-digest', model=SMALL, priority=8)
    # Inside drain_after_s the host keeps filling free batch slots.
    third = claim_job(client, 'batch-4090')
    assert third['id'] == lows[2]['id']
    running.append(third)

    complete_job(client, running[0], duration_s=1)
    _age(high['id'], 20)
    # A batch slot is free but the host now stops starting low work; running jobs continue.
    assert claim_job(client, 'batch-4090') is None
    assert _status(client, running[1]['id']) == 'running'
    assert _status(client, lows[3]['id']) == 'queued'

    decisions = client.get('/api/scheduler/decisions', params={'action': 'drain'}).json()
    rows = decisions['decisions'] if isinstance(decisions, dict) else decisions
    assert rows and rows[0]['job_id'] == high['id']
    assert '執行中的任務完成後改派此任務' in client.get(f"/api/jobs/{high['id']}/explain").json()['summary']
    assert '排空' in client.get(f"/api/jobs/{lows[3]['id']}/explain").json()['summary']

    complete_job(client, running[1], duration_s=1)
    complete_job(client, running[2], duration_s=1)
    assert claim_job(client, 'batch-4090')['id'] == high['id']


def test_no_drain_when_high_job_can_run_on_another_host(client):
    _register_batch_host(client)
    register_gpu_host(client, 'spare', models=[SMALL])
    lows = [submit_llm(client, name=f'paper-{i}', source='paper_pipeline', model=BIG, priority=2, prompt=f'q{i}')
            for i in range(3)]
    claim_job(client, 'batch-4090')
    high = submit_llm(client, name='ai-digest', source='ai-digest', model=SMALL, priority=8)
    _age(high['id'], 20)
    assert claim_job(client, 'batch-4090')['id'] == lows[1]['id']
    assert claim_job(client, 'spare')['id'] == high['id']


def test_drain_waits_for_resources_held_by_low_work(client):
    """High job blocked by the VRAM cold-load guard: stop starting warm low work so memory can be freed."""
    register_gpu_host(client, 'gpu-1', models=['ollama:qwen2.5:7b', 'ollama:big:70b'],
                      warm_models=['ollama:qwen2.5:7b'], vram_used_mb=24000)
    low = submit_llm(client, name='paper', source='paper_pipeline', model='ollama:qwen2.5:7b', priority=2)
    high = submit_llm(client, name='ai-digest', source='ai-digest', model='ollama:big:70b', priority=9)
    explain = client.get(f"/api/jobs/{high['id']}/explain").json()
    assert 'vram_cold_load_guard' in explain['candidates'][0]['blockers']

    leased = claim_job(client, 'gpu-1')
    assert leased['id'] == low['id']  # before drain_after_s
    complete_job(client, leased, duration_s=1)
    low2 = submit_llm(client, name='paper-2', source='paper_pipeline', model='ollama:qwen2.5:7b', priority=2)
    _age(high['id'], 20)
    assert claim_job(client, 'gpu-1') is None
    assert _status(client, low2['id']) == 'queued'


def test_drain_is_bounded_by_drain_max_s(client):
    _register_batch_host(client)
    lows = [submit_llm(client, name=f'paper-{i}', source='paper_pipeline', model=BIG, priority=2, prompt=f'q{i}')
            for i in range(3)]
    claim_job(client, 'batch-4090')
    high = submit_llm(client, name='ai-digest', source='ai-digest', model=SMALL, priority=8)
    _age(high['id'], 10 + 900 + 5)
    assert claim_job(client, 'batch-4090')['id'] == lows[1]['id']


def test_same_band_jobs_do_not_drain_each_other(client):
    _register_batch_host(client)
    lows = [submit_llm(client, name=f'paper-{i}', source='paper_pipeline', model=BIG, priority=3, prompt=f'q{i}')
            for i in range(3)]
    claim_job(client, 'batch-4090')
    other_low = submit_llm(client, name='other-low', source='svc-b', model=SMALL, priority=1)
    _age(other_low['id'], 60)
    assert claim_job(client, 'batch-4090')['id'] == lows[1]['id']
