"""Integration tests for the dynamic multi-service GPU scheduler and smart routing engine."""
from datetime import timedelta
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app import db as app_db
from app import host_auth, main
from app.db import Base, engine
from app.models import Job, Node, now

AUTH = {'X-Agent-Token': 'scheduler-test-token'}


@pytest.fixture
def client(monkeypatch):
    host_auth.reset_rate_limit()
    schema = 'test_sched_' + uuid4().hex
    with engine.begin() as conn:
        conn.execute(text(f'CREATE SCHEMA {schema}'))
    test_engine = create_engine(engine.url, connect_args={'options': f'-csearch_path={schema}'})
    Base.metadata.create_all(test_engine)
    monkeypatch.setattr(app_db, 'Session', sessionmaker(test_engine, expire_on_commit=False))
    monkeypatch.setattr(app_db, 'engine', test_engine)
    monkeypatch.setenv('ENABLE_REMOTE_WORKERS', 'false')
    monkeypatch.setenv('AGENT_TOKEN', 'scheduler-test-token')
    monkeypatch.setenv('ENABLE_DEMO', 'true')
    with TestClient(main.app) as c:
        yield c
    test_engine.dispose()
    with engine.begin() as conn:
        conn.execute(text(f'DROP SCHEMA {schema} CASCADE'))


def register_gpu_host(
    client,
    node_id: str,
    *,
    models: list[str] | None = None,
    warm_models: list[str] | None = None,
    model_sizes: dict[str, int] | None = None,
    gpu_name: str = 'RTX 4090',
    gpu_util: float = 10.0,
    vram_used_mb: float = 4096.0,
    vram_total_mb: float = 24576.0,
    temp_c: float = 52.0,
    power_w: float = 110.0,
    cpu_percent: float = 15.0,
    external_vram_mb: float = 0.0,
    gpus_override: list[dict] | None = None,
    comfyui_running: int = 0,
    extra_metrics: dict | None = None,
):
    model_ids = models or ['ollama:qwen2.5:7b']
    warm = set(warm_models or [])
    sizes = model_sizes or {}
    catalog = []
    ollama_loaded = []
    lmstudio_loaded = []
    for mid in model_ids:
        rt, name = mid.split(':', 1)
        spec = {
            'id': mid,
            'name': name,
            'runtime': rt,
            'model_type': 'llm',
            'runtime_model': name,
            'capability': mid,
        }
        if mid in sizes:
            spec['size_bytes'] = sizes[mid]
        catalog.append(spec)
        if mid in warm:
            if rt == 'ollama':
                ollama_loaded.append({'name': name, 'size_bytes': 4_000_000_000, 'vram_bytes': 4_000_000_000})
            elif rt == 'lmstudio':
                lmstudio_loaded.append({'name': name, 'instance_id': name, 'size_bytes': None, 'vram_bytes': None})

    gpu_entry = {
        'index': 0,
        'name': gpu_name,
        'utilization': gpu_util,
        'memory_used_mb': vram_used_mb,
        'memory_total_mb': vram_total_mb,
        'temperature_c': temp_c,
        'power_w': power_w,
    }
    if external_vram_mb > 0:
        gpu_entry['other_processes'] = [{'label': 'external-app', 'memory_used_mb': external_vram_mb}]

    metrics = {
        'simulated': False,
        'cpu_percent': cpu_percent,
        'resource_metrics_sampled_at': now().isoformat(),
        'ram_percent': 30.0,
        'gpus': gpus_override if gpus_override is not None else [gpu_entry],
        'ollama': {'status': 'online', 'loaded_models_status': 'online', 'loaded_models': ollama_loaded},
        'lmstudio': {'status': 'online', 'loaded_models_status': 'online', 'loaded_models': lmstudio_loaded},
        'comfyui': {
            'status': 'online',
            'running': [{'id': f'p{i}'} for i in range(comfyui_running)],
            'pending': [],
        },
    }
    if extra_metrics:
        metrics.update(extra_metrics)
    res = client.put(
        f'/api/agent/nodes/{node_id}',
        headers=AUTH,
        json={
            'name': node_id,
            'mode': 'host',
            'capabilities': model_ids + ['ollama.model_control', 'lmstudio.model_control'],
            'model_catalog': catalog,
            'metrics': metrics,
        },
    )
    assert res.status_code == 200, res.text


def submit_llm(client, *, name='req', source='svc-a', model='ollama:qwen2.5:7b', prompt='hi', **extra):
    res = client.post('/api/jobs', json={'name': name, 'source': source, 'model': model, 'prompt': prompt, **extra})
    assert res.status_code == 201, res.text
    return res.json()


def claim_job(client, node_id: str):
    res = client.post(f'/api/agent/nodes/{node_id}/claim', headers=AUTH)
    assert res.status_code == 200, res.text
    return res.json()['job']


def complete_job(client, job, duration_s: float = 60.0):
    with app_db.Session.begin() as db:
        row = db.get(Job, job['id'])
        row.started_at = now() - timedelta(seconds=duration_s)
    res = client.post(
        f"/api/agent/jobs/{job['id']}/report",
        headers=AUTH,
        json={'node_id': job['node_id'], 'attempt_id': job['attempt_id'], 'progress': 100, 'status': 'completed', 'result': {'text': 'ok'}},
    )
    assert res.status_code == 200, res.text


def test_multi_service_fairness_prevents_starvation(client):
    register_gpu_host(client, 'gpu-1')
    # Heavy batch service consumes 120s of recent GPU time
    for i in range(2):
        j = submit_llm(client, name=f'heavy-{i}', source='heavy-batch', priority=2)
        leased = claim_job(client, 'gpu-1')
        assert leased['id'] == j['id']
        complete_job(client, leased, duration_s=90.0)

    # Now both heavy-batch and light-chat enqueue at the exact same priority=2.
    heavy_q = submit_llm(client, name='heavy-queued', source='heavy-batch', priority=2)
    light_q = submit_llm(client, name='light-queued', source='light-chat', priority=2)

    state = client.get('/api/scheduler/state').json()
    assert state['queue_plan'][0]['job_id'] == light_q['id']
    assert state['queue_plan'][1]['job_id'] == heavy_q['id']

    # Scheduler dispatches light-chat first due to fairness pressure on heavy-batch.
    picked = claim_job(client, 'gpu-1')
    assert picked['id'] == light_q['id']
    assert 'scheduler_decision' in picked
    assert picked['scheduler_decision']['breakdown']['fairness'] >= 0


def test_sla_class_and_deadline_urgency_ordering(client):
    register_gpu_host(client, 'gpu-1')
    batch_job = submit_llm(client, name='batch', source='svc-a', priority=3, sla_class='batch', max_tokens=1024)
    std_job = submit_llm(client, name='standard', source='svc-b', priority=3, sla_class='standard', max_tokens=256)
    rt_job = submit_llm(client, name='realtime', source='svc-c', priority=3, sla_class='realtime', max_tokens=64)

    explain_rt = client.get(f"/api/jobs/{rt_job['id']}/explain").json()
    assert explain_rt['queue_rank'] == 1
    assert explain_rt['sla_class'] == 'realtime'
    assert explain_rt['recommended_node_id'] == 'gpu-1'

    picked1 = claim_job(client, 'gpu-1')
    assert picked1['id'] == rt_job['id']
    complete_job(client, picked1, duration_s=2.0)

    # Give batch_job a tight imminent deadline that elevates it above standard when deadline weight is active
    deadline_job = submit_llm(client, name='urgent-deadline', source='svc-d', priority=2, sla_class='standard', deadline_seconds=15)
    with app_db.Session.begin() as db:
        db.get(Job, deadline_job['id']).created_at = now() - timedelta(seconds=14)
    picked2 = claim_job(client, 'gpu-1')
    assert picked2['id'] == deadline_job['id']
    assert batch_job['id'] != picked2['id']
    assert std_job['id'] != picked2['id']


def test_smart_routing_yields_to_warm_healthy_host_and_falls_back_after_window(client):
    # host-hot: cold model, high temp (83C), high VRAM (85%), no hard guard
    register_gpu_host(
        client,
        'host-hot',
        models=['ollama:qwen2.5:7b'],
        warm_models=[],
        gpu_util=85.0,
        vram_used_mb=20800.0,
        temp_c=83.0,
        comfyui_running=0,
    )
    # host-warm: model already resident in VRAM, cool (48C), low VRAM (25%)
    register_gpu_host(
        client,
        'host-warm',
        models=['ollama:qwen2.5:7b'],
        warm_models=['ollama:qwen2.5:7b'],
        gpu_util=5.0,
        vram_used_mb=6144.0,
        temp_c=48.0,
        comfyui_running=0,
    )

    job = submit_llm(client, name='warm-routed', source='chat-api', model='ollama:qwen2.5:7b')

    # Simulation predicts host-warm wins with warm_hit=True.
    sim = client.post('/api/scheduler/simulate', json={'model': 'ollama:qwen2.5:7b', 'source': 'chat-api'}).json()
    assert sim['decision_action'] == 'dispatch'
    assert sim['selected_node_id'] == 'host-warm'
    assert any(c['node_id'] == 'host-warm' and c['warm_hit'] for c in sim['candidates'])

    # If host-hot polls first within reservation window, it yields to host-warm!
    assert claim_job(client, 'host-hot') is None
    decisions = client.get('/api/scheduler/decisions', params={'action': 'yield'}).json()
    assert len(decisions) == 1
    assert decisions[0]['selected_node_id'] == 'host-warm'

    # host-warm polls next and claims the job immediately.
    leased = claim_job(client, 'host-warm')
    assert leased is not None
    assert leased['id'] == job['id']
    assert leased['scheduler_decision']['warm_hit'] is True

    # Verify anti-deadlock: if another job waits past route_reservation_s, host-hot CAN claim it.
    complete_job(client, leased, duration_s=1.0)
    old_job = submit_llm(client, name='aged-job', source='chat-api', model='ollama:qwen2.5:7b')
    with app_db.Session.begin() as db:
        db.get(Job, old_job['id']).created_at = now() - timedelta(seconds=20)
    leased_hot = claim_job(client, 'host-hot')
    assert leased_hot is not None
    assert leased_hot['id'] == old_job['id']


def test_thermal_guard_blocks_all_slas_but_peak_tariff_allows_realtime(client):
    # Host exceeds hard thermal guard (90C >= 88C)
    register_gpu_host(client, 'hot-node', temp_c=90.0)
    batch = submit_llm(client, name='bg-job', source='indexer', sla_class='batch', allow_defer=True)
    assert claim_job(client, 'hot-node') is None

    explain = client.get(f"/api/jobs/{batch['id']}/explain").json()
    assert explain['decision_action'] == 'deferred'
    assert 'thermal_guard' in explain['candidates'][0]['blockers']

    # Hard safety cannot be bypassed by realtime SLA or allow_defer=False.
    rt = submit_llm(client, name='rt-job', source='urgent-api', sla_class='realtime', allow_defer=False)
    assert claim_job(client, 'hot-node') is None
    register_gpu_host(client, 'hot-node', temp_c=55.0)
    leased = claim_job(client, 'hot-node')
    assert leased is not None
    assert leased['id'] == rt['id']
    complete_job(client, leased, duration_s=1.0)

    # Cool down host, enable thermal_eco preset (defer_batch_on_peak_tariff=True) and force peak tariff 24h
    register_gpu_host(client, 'hot-node', temp_c=55.0)
    tariff_res = client.put('/api/energy/tariff', json={
        'tariff_mode': 'tou_custom',
        'peak_start_hour': 0,
        'peak_end_hour': 24,
        'weekend_off_peak': False,
    })
    assert tariff_res.status_code == 200
    pol_res = client.put('/api/scheduler/policy', json={'mode': 'thermal_eco', 'apply_preset': True})
    assert pol_res.status_code == 200
    assert pol_res.json()['defer_batch_on_peak_tariff'] is True

    # Batch job is deferred during peak tariff
    assert claim_job(client, 'hot-node') is None
    explain_peak = client.get(f"/api/jobs/{batch['id']}/explain").json()
    assert 'peak_tariff_deferred' in explain_peak['candidates'][0]['blockers']

    # Turn off deferral -> batch job immediately dispatches
    pol_off = client.put('/api/scheduler/policy', json={'mode': 'balanced', 'apply_preset': True})
    assert pol_off.status_code == 200
    assert claim_job(client, 'hot-node')['id'] == batch['id']


def test_fallback_model_routing_when_primary_unavailable(client):
    register_gpu_host(client, 'node-primary', models=['ollama:big-70b'])
    register_gpu_host(client, 'node-fallback', models=['ollama:fast-7b'])

    # Occupy node-primary so primary model has no ready slot
    blocker = submit_llm(client, name='occupy', source='svc-1', model='ollama:big-70b')
    assert claim_job(client, 'node-primary')['id'] == blocker['id']

    # Submit request preferring big-70b with fallback fast-7b
    req = submit_llm(
        client,
        name='with-fallback',
        source='svc-2',
        model='ollama:big-70b',
        fallback_models=['ollama:fast-7b'],
    )
    leased = claim_job(client, 'node-fallback')
    assert leased is not None
    assert leased['id'] == req['id']
    assert leased['model'] == 'ollama:fast-7b'
    assert leased['parameters']['original_model'] == 'ollama:big-70b'

    fb_decisions = client.get('/api/scheduler/decisions', params={'action': 'fallback'}).json()
    assert len(fb_decisions) == 1
    assert fb_decisions[0]['model'] == 'ollama:fast-7b'


def test_admission_quota_and_policy_source_weights(client):
    register_gpu_host(client, 'gpu-1')
    updated = client.put(
        '/api/scheduler/policy',
        json={
            'mode': 'fair_share',
            'apply_preset': True,
            'max_queued_per_source': 2,
            'source_weights': {'vip-service': 3.0, 'bulk-crawler': 0.5},
        },
    )
    assert updated.status_code == 200, updated.text
    pol = updated.json()
    assert pol['max_queued_per_source'] == 2
    assert pol['source_weights'] == {'vip-service': 3.0, 'bulk-crawler': 0.5}

    submit_llm(client, name='b1', source='bulk-crawler')
    submit_llm(client, name='b2', source='bulk-crawler')
    # Third queued job from bulk-crawler is rejected with 429 and logged
    rejected = client.post(
        '/api/jobs',
        json={'name': 'b3', 'source': 'bulk-crawler', 'model': 'ollama:qwen2.5:7b', 'prompt': 'overflow'},
    )
    assert rejected.status_code == 429
    rej_logs = client.get('/api/scheduler/decisions', params={'action': 'reject', 'source': 'bulk-crawler'}).json()
    assert len(rej_logs) == 1

    # VIP service can still enqueue and jumps ahead of bulk-crawler due to higher source_weight
    vip = submit_llm(client, name='vip-1', source='vip-service')
    assert claim_job(client, 'gpu-1')['id'] == vip['id']



def update_host_metrics(node_id, patch):
    from app.models import Node
    with app_db.Session.begin() as db:
        node = db.get(Node, node_id)
        node.metrics = {**node.metrics, **patch}


@pytest.mark.parametrize('patch,reason', [
    ({'ram_percent': 95}, 'ram_pressure_guard'),
    ({'ram_available_gb': 2}, 'ram_headroom_guard'),
    ({'memory_psi_some_avg10': 25}, 'memory_stall_guard'),
])
def test_resource_guards_defer_realtime_and_resume_after_recovery(client, patch, reason):
    register_gpu_host(client, 'host')
    update_host_metrics('host', patch)
    job = submit_llm(client, sla_class='realtime', allow_defer=False)
    assert claim_job(client, 'host') is None
    assert client.get(f"/api/jobs/{job['id']}").json()['status'] == 'queued'
    explain = client.get(f"/api/jobs/{job['id']}/explain").json()
    assert reason in explain['candidates'][0]['blockers']
    state = client.get('/api/scheduler/state').json()
    assert reason in state['nodes'][0]['resource_guard_blockers']
    register_gpu_host(client, 'host')
    assert claim_job(client, 'host')['id'] == job['id']


def test_display_gpu_guard_not_diluted_by_idle_second_gpu(client):
    register_gpu_host(client, 'host')
    gpus = [
        {'index': 0, 'display_active': True, 'utilization': 100,
         'memory_total_mb': 24576, 'memory_used_mb': 22000},
        {'index': 1, 'display_active': False, 'utilization': 0,
         'memory_total_mb': 24576, 'memory_used_mb': 0},
    ]
    update_host_metrics('host', {'gpus': gpus})
    job = submit_llm(client)
    assert claim_job(client, 'host') is None
    explain = client.get(f"/api/jobs/{job['id']}/explain").json()
    assert 'display_gpu_guard' in explain['candidates'][0]['blockers']
    policy = client.get('/api/scheduler/policy').json()
    policy['protect_display_gpu'] = False
    assert client.put('/api/scheduler/policy', json=policy).status_code == 200
    assert claim_job(client, 'host')['id'] == job['id']


def test_per_gpu_vram_guard_blocks_cold_load_but_allows_warm_model(client):
    register_gpu_host(client, 'host', warm_models=['ollama:qwen2.5:7b'])
    update_host_metrics('host', {'gpus': [
        {'index': 0, 'memory_total_mb': 24000, 'memory_used_mb': 23000},
        {'index': 1, 'memory_total_mb': 24000, 'memory_used_mb': 0},
    ]})
    warm = submit_llm(client)
    leased = claim_job(client, 'host')
    assert leased['id'] == warm['id']
    complete_job(client, leased, duration_s=1)
    register_gpu_host(client, 'host', vram_used_mb=24000)
    cold = submit_llm(client)
    assert claim_job(client, 'host') is None
    assert 'vram_cold_load_guard' in client.get(f"/api/jobs/{cold['id']}/explain").json()['candidates'][0]['blockers']


@pytest.mark.parametrize('action,blocked', [('load', True), ('unload', False)])
def test_pressure_blocks_model_load_but_preserves_unload(client, action, blocked):
    register_gpu_host(client, 'host')
    update_host_metrics('host', {'ram_available_gb': 1})
    res = client.post('/api/nodes/host/model-actions', json={
        'model': 'ollama:qwen2.5:7b', 'action': action,
    })
    assert res.status_code in (200, 201), res.text
    picked = claim_job(client, 'host')
    assert (picked is None) == blocked
    if picked:
        assert picked['parameters']['model_action'] == 'unload'


def test_active_external_comfyui_defers_new_inference(client):
    register_gpu_host(client, 'host', comfyui_running=1)
    submit_llm(client)
    assert claim_job(client, 'host') is None
    register_gpu_host(client, 'host', comfyui_running=0)
    assert claim_job(client, 'host') is not None


def test_resource_guard_routes_to_healthy_host(client):
    register_gpu_host(client, 'pressured')
    register_gpu_host(client, 'healthy')
    update_host_metrics('pressured', {'ram_percent': 99})
    job = submit_llm(client)
    assert claim_job(client, 'pressured') is None
    assert claim_job(client, 'healthy')['id'] == job['id']


def test_available_memory_uses_reclaimable_cache_and_missing_psi_is_compatible(client):
    register_gpu_host(client, 'host')
    update_host_metrics('host', {'ram_percent': 50, 'ram_available_gb': 30,
                                 'memory_psi_some_avg10': None, 'swap_used_gb': 2})
    job = submit_llm(client)
    assert claim_job(client, 'host')['id'] == job['id']


@pytest.mark.parametrize('field,value', [('ram_guard_pct', 49), ('ram_min_available_gb', -1),
                                        ('memory_psi_guard_pct', 101)])
def test_resource_policy_validation(client, field, value):
    assert client.put('/api/scheduler/policy', json={field: value}).status_code == 422



def recovery_host(client, *, model='lmstudio:idle-cache', patch=None):
    from app.models import Node
    register_gpu_host(client, 'recover-host')
    with app_db.Session.begin() as db:
        node = db.get(Node, 'recover-host')
        node.capabilities = node.capabilities + ['resource.recovery', 'comfyui.model_control']
        node.metrics = {**node.metrics, 'ram_percent': 96,
            'resource_recovery': {'supported': True, 'managed_models': [model], 'comfyui_cache': False},
            **(patch or {})}
    waiting = submit_llm(client, source='recovery-test')
    with app_db.Session.begin() as db:
        db.get(Job, waiting['id']).created_at = now() - timedelta(seconds=45)
    return waiting


def test_automatic_recovery_leases_unload_then_requires_fresh_telemetry(client):
    waiting = recovery_host(client)
    recovered = claim_job(client, 'recover-host')
    assert recovered['source'] == 'scheduler-recovery'
    assert recovered['model'] == 'lmstudio:idle-cache'
    assert recovered['parameters']['recovery_for_job_id'] == waiting['id']
    assert recovered['parameters']['resource_recovery'] is True
    assert claim_job(client, 'recover-host') is None  # same host slot
    complete_job(client, recovered, duration_s=1)
    assert claim_job(client, 'recover-host') is None  # prior heartbeat cannot confirm recovery
    register_gpu_host(client, 'recover-host')
    assert claim_job(client, 'recover-host')['id'] == waiting['id']


@pytest.mark.parametrize('patch', [
    {'gpus': [{'index': 0, 'utilization': 100}]},
    {'comfyui': {'status': 'online', 'running': [{'id': 'external'}], 'pending': []}},
    {'comfyui': {'status': 'online', 'running': [], 'pending': [{'id': 'external'}]}},
    {'resource_recovery': {'supported': False}},
])
def test_recovery_does_not_touch_busy_or_unsupported_runtime(client, patch):
    recovery_host(client, patch=patch)
    assert claim_job(client, 'recover-host') is None


def test_recovery_does_not_override_manually_pinned_models(client):
    recovery_host(client)
    with app_db.Session.begin() as db:
        db.add(Job(name='Manual residency', model='lmstudio:idle-cache', source='model-control',
            status='completed', node_id='recover-host', priority=10,
            finished_at=now() - timedelta(minutes=10), parameters={'model_action': 'load'}))
    assert claim_job(client, 'recover-host') is None


def test_recovery_skips_password_protected_hosts(client):
    from app.models import Node
    recovery_host(client)
    with app_db.Session.begin() as db:
        db.get(Node, 'recover-host').auth_password_hash = 'protected'
    assert claim_job(client, 'recover-host') is None


def test_recovery_obeys_policy_and_quiet_interval(client):
    waiting = recovery_host(client)
    with app_db.Session.begin() as db:
        db.get(Job, waiting['id']).created_at = now()
    assert claim_job(client, 'recover-host') is None
    with app_db.Session.begin() as db:
        db.get(Job, waiting['id']).created_at = now() - timedelta(seconds=45)
    assert client.put('/api/scheduler/policy', json={'auto_resource_recovery': False}).status_code == 200
    assert claim_job(client, 'recover-host') is None


def test_recovery_has_cooldown_and_bounded_attempts(client):
    from app.models import Node
    waiting = recovery_host(client)
    for _attempt in range(3):
        leased = claim_job(client, 'recover-host')
        assert leased['parameters']['recovery_for_job_id'] == waiting['id']
        complete_job(client, leased, duration_s=1)
        assert claim_job(client, 'recover-host') is None
        with app_db.Session.begin() as db:
            node = db.get(Node, 'recover-host')
            node.last_seen = now()
            node.metrics = {**node.metrics, 'resource_metrics_sampled_at': now().isoformat()}
        assert claim_job(client, 'recover-host') is None  # cooldown, even with fresh telemetry
        with app_db.Session.begin() as db:
            db.get(Job, leased['id']).finished_at = now() - timedelta(seconds=90)
    assert claim_job(client, 'recover-host') is None  # at most 3 attempts per waiting request


def test_recovery_prefers_available_healthy_host_over_cache_eviction(client):
    waiting = recovery_host(client)
    register_gpu_host(client, 'healthy')
    assert claim_job(client, 'recover-host') is None
    assert claim_job(client, 'healthy')['id'] == waiting['id']


def test_recovery_of_idle_comfyui_cache_uses_same_control_queue(client):
    recovery_host(client, patch={
        'resource_recovery': {'supported': True, 'managed_models': [], 'comfyui_cache': True},
        'comfyui': {'status': 'online', 'queue_status': 'online', 'running': [], 'pending': []},
    })
    leased = claim_job(client, 'recover-host')
    assert leased['model'] == 'comfyui:*'
    assert leased['parameters']['model_action'] == 'unload'


def test_concurrent_recovery_claims_create_one_host_action(client):
    from concurrent.futures import ThreadPoolExecutor
    recovery_host(client)
    with ThreadPoolExecutor(max_workers=3) as pool:
        picked = list(pool.map(lambda _: claim_job(client, 'recover-host'), range(3)))
    assert sum(j is not None for j in picked) == 1


def test_delayed_pre_recovery_measurement_cannot_resume_inference(client):
    from app.models import Node
    waiting = recovery_host(client)
    leased = claim_job(client, 'recover-host')
    complete_job(client, leased, duration_s=1)
    with app_db.Session.begin() as db:
        node = db.get(Node, 'recover-host')
        node.last_seen = now()  # delivery time is new, but the measurement is old
        node.metrics = {**node.metrics, 'ram_percent': 30, 'ram_available_gb': 32}
    assert claim_job(client, 'recover-host') is None
    register_gpu_host(client, 'recover-host')
    assert claim_job(client, 'recover-host')['id'] == waiting['id']


def test_compute_power_hardware_and_observed_tps_routing(client):
    register_gpu_host(
        client,
        'gpu-3060',
        gpu_name='NVIDIA GeForce RTX 3060',
        vram_total_mb=12288.0,
        vram_used_mb=1024.0,
        gpu_util=5.0,
    )
    register_gpu_host(
        client,
        'gpu-5090',
        gpu_name='NVIDIA GeForce RTX 5090',
        vram_total_mb=32768.0,
        vram_used_mb=2048.0,
        gpu_util=5.0,
    )

    state = client.get('/api/scheduler/state').json()
    by_id = {n['node_id']: n for n in state['nodes']}
    assert by_id['gpu-5090']['compute_score'] > by_id['gpu-3060']['compute_score'] + 0.35

    # Under balanced default, weaker GPU yields to significantly stronger GPU.
    job = submit_llm(client, name='compute-routed', source='chat-api')
    assert claim_job(client, 'gpu-3060') is None
    leased = claim_job(client, 'gpu-5090')
    assert leased is not None and leased['id'] == job['id']
    complete_job(client, leased, duration_s=1.0)

    # Test empirical tokens/s learning on remote nodes without GPU telemetry.
    register_gpu_host(client, 'remote-slow', gpus_override=[])
    register_gpu_host(client, 'remote-fast', gpus_override=[])
    with app_db.Session.begin() as db:
        for i in range(3):
            db.add(Job(
                name=f'hist-fast-{i}',
                source='bench',
                model='ollama:qwen2.5:7b',
                status='completed',
                node_id='remote-fast',
                started_at=now() - timedelta(minutes=5),
                finished_at=now() - timedelta(minutes=4),
                result={'simulated': False, 'tokens_per_second': 115.0},
            ))
            db.add(Job(
                name=f'hist-slow-{i}',
                source='bench',
                model='ollama:qwen2.5:7b',
                status='completed',
                node_id='remote-slow',
                started_at=now() - timedelta(minutes=5),
                finished_at=now() - timedelta(minutes=4),
                result={'simulated': False, 'tokens_per_second': 14.0},
            ))

    # Disable local GPU hosts so only the two remote hosts compete.
    for nid in ('gpu-3060', 'gpu-5090'):
        assert client.patch(f'/api/nodes/{nid}/maintenance', json={'enabled': True}).status_code == 200

    st2 = client.get('/api/scheduler/state').json()
    rem_by_id = {n['node_id']: n for n in st2['nodes']}
    assert rem_by_id['remote-fast']['compute_source'] == 'observed'
    assert rem_by_id['remote-fast']['observed_tps'] > 100.0
    assert rem_by_id['remote-fast']['compute_score'] > rem_by_id['remote-slow']['compute_score'] + 0.3

    emp_job = submit_llm(client, name='empirical-route', source='chat-api')
    assert claim_job(client, 'remote-slow') is None
    picked = claim_job(client, 'remote-fast')
    assert picked is not None and picked['id'] == emp_job['id']
    assert picked['scheduler_decision']['observed_model_tps'] > 100.0


def test_model_vram_fit_penalizes_eviction_and_spill_risk(client):
    big_model = 'ollama:qwen2.5:32b'
    size_18g = 18 * 1024 * 1024 * 1024
    register_gpu_host(
        client,
        'host-free',
        models=[big_model],
        model_sizes={big_model: size_18g},
        gpu_name='RTX 4090',
        vram_total_mb=24576.0,
        vram_used_mb=2048.0,
        gpu_util=5.0,
    )
    register_gpu_host(
        client,
        'host-crowded',
        models=[big_model],
        model_sizes={big_model: size_18g},
        gpu_name='RTX 4090',
        vram_total_mb=24576.0,
        vram_used_mb=16384.0,
        gpu_util=5.0,
    )
    register_gpu_host(
        client,
        'host-small',
        models=[big_model],
        model_sizes={big_model: size_18g},
        gpu_name='RTX 3060',
        vram_total_mb=12288.0,
        vram_used_mb=1024.0,
        gpu_util=5.0,
    )

    sim = client.post('/api/scheduler/simulate', json={'model': big_model, 'source': 'chat-api'}).json()
    assert sim['selected_node_id'] == 'host-free'
    cands = {c['node_id']: c for c in sim['candidates']}
    assert cands['host-free']['model_fit'] == 'cold_fits'
    assert cands['host-crowded']['model_fit'] == 'cold_evict'
    assert cands['host-small']['model_fit'] == 'cold_spill'
    assert cands['host-free']['score'] > cands['host-crowded']['score'] > cands['host-small']['score']

    job = submit_llm(client, name='big-model-fit', source='chat-api', model=big_model)
    assert claim_job(client, 'host-crowded') is None
    assert claim_job(client, 'host-small') is None
    assert claim_job(client, 'host-free')['id'] == job['id']


def test_cross_runtime_dynamic_model_routing_and_auto(client):
    # node-lm has lmstudio variant cold & busy; node-ol has ollama variant warm & idle.
    register_gpu_host(
        client,
        'node-lm',
        models=['lmstudio:qwen2.5:7b'],
        warm_models=[],
        gpu_util=75.0,
        vram_used_mb=18000.0,
    )
    register_gpu_host(
        client,
        'node-ol',
        models=['ollama:qwen2.5:7b'],
        warm_models=['ollama:qwen2.5:7b'],
        gpu_util=4.0,
        vram_used_mb=5000.0,
    )

    # Simulator with bare model name & auto dynamically picks node-ol (ollama warm hit).
    sim_bare = client.post('/api/scheduler/simulate', json={'model': 'qwen2.5:7b', 'source': 'chat-api'}).json()
    assert sim_bare['selected_node_id'] == 'node-ol'
    assert sim_bare['selected_model'] == 'ollama:qwen2.5:7b'

    sim_auto = client.post('/api/scheduler/simulate', json={'model': 'auto', 'source': 'chat-api'}).json()
    assert sim_auto['selected_node_id'] == 'node-ol'
    assert sim_auto['selected_model'] == 'ollama:qwen2.5:7b'

    # Submit bare model name via /api/jobs: attaches candidate_models and routes to node-ol.
    job = submit_llm(client, name='bare-model', source='chat-api', model='qwen2.5:7b')
    assert job['model'] == 'ollama:qwen2.5:7b'
    assert set(job['parameters'].get('candidate_models') or []) == {'lmstudio:qwen2.5:7b', 'ollama:qwen2.5:7b'}
    assert claim_job(client, 'node-lm') is None
    leased = claim_job(client, 'node-ol')
    assert leased is not None and leased['id'] == job['id']
    assert leased['model'] == 'ollama:qwen2.5:7b'

    # While node-ol is occupied, another bare request dynamically routes to node-lm without fallback penalty!
    job2 = submit_llm(client, name='bare-model-overflow', source='chat-api', model='qwen2.5:7b')
    leased2 = claim_job(client, 'node-lm')
    assert leased2 is not None and leased2['id'] == job2['id']
    assert leased2['model'] == 'lmstudio:qwen2.5:7b'
    assert leased2['scheduler_decision']['used_fallback'] is False


def test_true_idle_scoring_and_idle_first_preset(client):
    register_gpu_host(
        client,
        'host-ext-busy',
        gpu_util=85.0,
        vram_used_mb=14000.0,
        external_vram_mb=12000.0,
        cpu_percent=88.0,
        temp_c=62.0,
    )
    register_gpu_host(
        client,
        'host-truly-idle',
        gpu_util=2.0,
        vram_used_mb=1024.0,
        external_vram_mb=0.0,
        cpu_percent=8.0,
        temp_c=45.0,
    )

    state = client.get('/api/scheduler/state').json()
    by_id = {n['node_id']: n for n in state['nodes']}
    assert by_id['host-truly-idle']['idle_state'] == 'idle'
    assert by_id['host-ext-busy']['idle_state'] == 'busy'
    assert by_id['host-truly-idle']['idle_score'] > by_id['host-ext-busy']['idle_score'] + 0.5

    # Idle-first preset activates cleanly and routes to truly idle host.
    pol = client.put('/api/scheduler/policy', json={'mode': 'idle_first', 'apply_preset': True})
    assert pol.status_code == 200
    assert pol.json()['weight_idle'] >= 4.0

    job = submit_llm(client, name='idle-routed', source='chat-api')
    assert claim_job(client, 'host-ext-busy') is None
    leased = claim_job(client, 'host-truly-idle')
    assert leased is not None and leased['id'] == job['id']


def test_balanced_warm_beats_faster_cold_while_compute_first_flips_winner(client):
    register_gpu_host(
        client,
        'host-warm-3060',
        gpu_name='NVIDIA GeForce RTX 3060',
        vram_total_mb=12288.0,
        vram_used_mb=4096.0,
        warm_models=['ollama:qwen2.5:7b'],
        gpu_util=5.0,
    )
    register_gpu_host(
        client,
        'host-cold-5090',
        gpu_name='NVIDIA GeForce RTX 5090',
        vram_total_mb=32768.0,
        vram_used_mb=2048.0,
        warm_models=[],
        gpu_util=5.0,
    )

    # Balanced default: Warm Hit > Idle > Compute -> warm 3060 wins!
    sim_bal = client.post('/api/scheduler/simulate', json={'model': 'ollama:qwen2.5:7b'}).json()
    assert sim_bal['selected_node_id'] == 'host-warm-3060'

    # Switch to compute_first preset -> cold 5090 wins!
    pol = client.put('/api/scheduler/policy', json={'mode': 'compute_first', 'apply_preset': True})
    assert pol.status_code == 200
    assert pol.json()['weight_compute'] >= 4.0
    sim_comp = client.post('/api/scheduler/simulate', json={'model': 'ollama:qwen2.5:7b'}).json()
    assert sim_comp['selected_node_id'] == 'host-cold-5090'


def test_circuit_breaker_opens_on_consecutive_failures_then_half_open_recovers(client):
    register_gpu_host(client, 'node-flaky', warm_models=['ollama:qwen2.5:7b'])
    register_gpu_host(client, 'node-healthy', warm_models=[])

    # 3 consecutive failures on node-flaky open its circuit breaker (default threshold=3, cooldown=60s).
    with app_db.Session.begin() as db:
        for i in range(3):
            db.add(Job(
                name=f'fail-{i}',
                source='chat-api',
                model='ollama:qwen2.5:7b',
                status='failed',
                node_id='node-flaky',
                created_at=now() - timedelta(seconds=15 - i),
                started_at=now() - timedelta(seconds=14 - i),
                finished_at=now() - timedelta(seconds=10 - i),
                error='CUDA OOM',
            ))

    st = client.get('/api/scheduler/state').json()
    by_id = {n['node_id']: n for n in st['nodes']}
    assert by_id['node-flaky']['circuit_state'] == 'open'
    assert by_id['node-flaky']['consecutive_failures'] == 3
    assert by_id['node-flaky']['circuit_cooldown_remaining_s'] > 0

    job = submit_llm(client, name='avoid-flaky', source='chat-api')
    explain = client.get(f"/api/jobs/{job['id']}/explain").json()
    flaky_cand = next(c for c in explain['candidates'] if c['node_id'] == 'node-flaky')
    assert 'circuit_breaker_open' in flaky_cand['blockers']
    assert claim_job(client, 'node-flaky') is None
    assert claim_job(client, 'node-healthy')['id'] == job['id']

    # Model unload control action is never blocked by circuit breaker.
    ctl = client.post('/api/nodes/node-flaky/model-actions', json={'model': 'ollama:qwen2.5:7b', 'action': 'unload'})
    assert ctl.status_code in (200, 201)
    picked_ctl = claim_job(client, 'node-flaky')
    assert picked_ctl is not None and picked_ctl['parameters']['model_action'] == 'unload'
    complete_job(client, picked_ctl, duration_s=1.0)

    # After cooldown expires, node-flaky transitions to half_open and can recover on a successful probe.
    with app_db.Session.begin() as db:
        for row in db.query(Job).filter(Job.node_id == 'node-flaky', Job.status == 'failed').all():
            row.finished_at = now() - timedelta(seconds=75)
    assert client.patch('/api/nodes/node-healthy/maintenance', json={'enabled': True}).status_code == 200

    st_half = client.get('/api/scheduler/state').json()
    flaky_half = next(n for n in st_half['nodes'] if n['node_id'] == 'node-flaky')
    assert flaky_half['circuit_state'] == 'half_open'

    probe = submit_llm(client, name='probe-job', source='chat-api')
    leased_probe = claim_job(client, 'node-flaky')
    assert leased_probe is not None and leased_probe['id'] == probe['id']
    assert leased_probe['scheduler_decision']['circuit_state'] == 'half_open'
    complete_job(client, leased_probe, duration_s=1.0)

    st_closed = client.get('/api/scheduler/state').json()
    flaky_closed = next(n for n in st_closed['nodes'] if n['node_id'] == 'node-flaky')
    assert flaky_closed['circuit_state'] == 'closed'
    assert flaky_closed['consecutive_failures'] == 0


def test_model_specific_circuit_breaker_isolates_only_broken_model(client):
    register_gpu_host(client, 'host-1', models=['ollama:good-model', 'ollama:broken-model'])
    with app_db.Session.begin() as db:
        for i in range(3):
            db.add(Job(
                name=f'broken-{i}',
                source='chat-api',
                model='ollama:broken-model',
                status='failed',
                node_id='host-1',
                finished_at=now() - timedelta(seconds=20 - i),
                error='bad gguf',
            ))
        # A newer success on good-model keeps the node-level circuit closed.
        db.add(Job(
            name='good-ok',
            source='chat-api',
            model='ollama:good-model',
            status='completed',
            node_id='host-1',
            finished_at=now() - timedelta(seconds=5),
            result={'simulated': False, 'tokens_per_second': 60.0},
        ))

    broken_job = submit_llm(client, name='try-broken', model='ollama:broken-model')
    assert claim_job(client, 'host-1') is None
    explain = client.get(f"/api/jobs/{broken_job['id']}/explain").json()
    assert 'model_circuit_open' in explain['candidates'][0]['blockers']

    good_job = submit_llm(client, name='try-good', model='ollama:good-model')
    assert claim_job(client, 'host-1')['id'] == good_job['id']


def test_prefix_and_session_sticky_kv_cache_routing(client):
    register_gpu_host(client, 'gpu-a', warm_models=['ollama:qwen2.5:7b'], gpu_util=5.0)
    register_gpu_host(client, 'gpu-b', warm_models=['ollama:qwen2.5:7b'], gpu_util=5.0)

    # 1. Explicit session_id sticky routing: seed Turn 1 completed on gpu-b.
    with app_db.Session.begin() as db:
        db.add(Job(
            name='turn-1',
            source='chat-api',
            model='ollama:qwen2.5:7b',
            status='completed',
            node_id='gpu-b',
            parameters={'prompt': 'hello', 'session_id': 'session-xyz-99'},
            finished_at=now() - timedelta(seconds=10),
            result={'simulated': False, 'tokens_per_second': 60.0},
        ))

    sim_sess = client.post(
        '/api/scheduler/simulate',
        json={'model': 'ollama:qwen2.5:7b', 'session_id': 'session-xyz-99'},
    ).json()
    assert sim_sess['selected_node_id'] == 'gpu-b'
    cand_b = next(c for c in sim_sess['candidates'] if c['node_id'] == 'gpu-b')
    assert cand_b['cache_hit'] == 'session'
    assert cand_b['breakdown']['cache_affinity'] > 1.0

    turn2 = submit_llm(client, name='turn-2', source='chat-api', session_id='session-xyz-99')
    assert claim_job(client, 'gpu-a') is None
    leased2 = claim_job(client, 'gpu-b')
    assert leased2 is not None and leased2['id'] == turn2['id']
    assert leased2['scheduler_decision']['cache_hit'] == 'session'
    complete_job(client, leased2, duration_s=1.0)

    # 2. Automatic KV-cache prefix routing (no session_id): shared long system_prompt + prefix on gpu-a.
    shared_sys = 'You are an expert distributed systems engineer specializing in CUDA kernels and GPU scheduling.'
    shared_prefix = 'Analyze the following multi-node inference cluster trace and summarize bottlenecks step by step: ' + ('x' * 220)
    with app_db.Session.begin() as db:
        db.add(Job(
            name='rag-turn-1',
            source='chat-api',
            model='ollama:qwen2.5:7b',
            status='completed',
            node_id='gpu-a',
            parameters={'system_prompt': shared_sys, 'prompt': shared_prefix + ' Question 1?'},
            finished_at=now() - timedelta(seconds=8),
            result={'simulated': False, 'tokens_per_second': 60.0},
        ))

    rag2 = submit_llm(
        client,
        name='rag-turn-2',
        source='chat-api',
        system_prompt=shared_sys,
        prompt=shared_prefix + ' Question 2?',
    )
    assert claim_job(client, 'gpu-b') is None
    leased_rag = claim_job(client, 'gpu-a')
    assert leased_rag is not None and leased_rag['id'] == rag2['id']
    assert (leased_rag['scheduler_decision']['cache_hit'] or '').startswith('prefix_')
    complete_job(client, leased_rag, duration_s=1.0)

    # 3. Unloading the model from gpu-a invalidates stale KV-cache affinity.
    register_gpu_host(client, 'gpu-a', warm_models=[], gpu_util=5.0)
    sim_evicted = client.post(
        '/api/scheduler/simulate',
        json={'model': 'ollama:qwen2.5:7b', 'prompt_prefix': shared_prefix + ' Question 3?'},
    ).json()
    cand_a_evicted = next(c for c in sim_evicted['candidates'] if c['node_id'] == 'gpu-a')
    assert cand_a_evicted['cache_hit'] is None


def test_peak_ewma_ttft_latency_aware_routing(client):
    register_gpu_host(client, 'node-fast-ttft', gpus_override=[])
    register_gpu_host(client, 'node-slow-ttft', gpus_override=[])

    # Same tok/s (60), but dramatically different TTFT (120ms vs 9000ms).
    with app_db.Session.begin() as db:
        for i in range(3):
            db.add(Job(
                name=f'fast-ttft-{i}',
                source='chat-api',
                model='ollama:qwen2.5:7b',
                status='completed',
                node_id='node-fast-ttft',
                finished_at=now() - timedelta(seconds=30 + i),
                result={'simulated': False, 'tokens_per_second': 60.0, 'ttft_ms': 120.0},
            ))
            db.add(Job(
                name=f'slow-ttft-{i}',
                source='chat-api',
                model='ollama:qwen2.5:7b',
                status='completed',
                node_id='node-slow-ttft',
                finished_at=now() - timedelta(seconds=30 + i),
                result={'simulated': False, 'tokens_per_second': 60.0, 'ttft_ms': 9000.0},
            ))

    assert client.put('/api/scheduler/policy', json={'mode': 'latency_first', 'apply_preset': True}).status_code == 200
    st = client.get('/api/scheduler/state').json()
    by_id = {n['node_id']: n for n in st['nodes']}
    assert by_id['node-fast-ttft']['observed_ttft_ms'] < 200.0
    assert by_id['node-slow-ttft']['observed_ttft_ms'] > 8000.0
    assert by_id['node-fast-ttft']['compute_score'] > by_id['node-slow-ttft']['compute_score'] + 0.15

    job = submit_llm(client, name='interactive-low-ttft', sla_class='interactive', max_tokens=128)
    assert claim_job(client, 'node-slow-ttft') is None
    leased = claim_job(client, 'node-fast-ttft')
    assert leased is not None and leased['id'] == job['id']
    assert leased['scheduler_decision']['observed_model_ttft_ms'] < 200.0


def test_fallback_penetrates_open_model_circuit_and_candidates_skip_broken_runtime(client):
    register_gpu_host(
        client,
        'gpu-multi-rt',
        models=['ollama:qwen3:32b', 'lmstudio:qwen3:32b', 'ollama:qwen3:8b'],
        warm_models=['ollama:qwen3:8b'],
    )
    # Trip model-level circuit breaker for ollama:qwen3:32b only (3 consecutive failures).
    with app_db.Session.begin() as db:
        for i in range(3):
            db.add(Job(
                name=f'fail-{i}',
                source='app-a',
                model='ollama:qwen3:32b',
                status='failed',
                node_id='gpu-multi-rt',
                finished_at=now() - timedelta(seconds=5 + i),
                error='OOM',
            ))
        # Reset node-level failure streak with a recent success on another model so only model circuit is open.
        db.add(Job(
            name='ok-other',
            source='app-a',
            model='ollama:qwen3:8b',
            status='completed',
            node_id='gpu-multi-rt',
            finished_at=now() - timedelta(seconds=2),
            result={'simulated': False, 'tokens_per_second': 90.0},
        ))

    # 1. Fallback penetrates model_circuit_open on the same host
    submit_llm(
        client,
        name='fallback-on-circuit',
        source='app-a',
        model='ollama:qwen3:32b',
        fallback_models=['ollama:qwen3:8b'],
    )
    leased_fb = claim_job(client, 'gpu-multi-rt')
    assert leased_fb is not None
    assert leased_fb['model'] == 'ollama:qwen3:8b'
    assert leased_fb['scheduler_decision']['used_fallback'] is True
    complete_job(client, leased_fb, duration_s=1.0)

    # 2. Cross-runtime candidate_models skips the circuit-open runtime automatically
    with app_db.Session.begin() as db:
        db.add(Job(
            name='candidate-skip-open',
            source='app-a',
            model='ollama:qwen3:32b',
            status='queued',
            parameters={'prompt': 'hi', 'candidate_models': ['ollama:qwen3:32b', 'lmstudio:qwen3:32b']},
        ))
    leased_cand = claim_job(client, 'gpu-multi-rt')
    assert leased_cand is not None
    assert leased_cand['model'] == 'lmstudio:qwen3:32b'


def test_vram_handoff_unblocks_vram_cold_load_guard_safely(client):
    def _heartbeat(handoff: bool):
        res = client.put('/api/agent/nodes/handoff-box', headers=AUTH, json={
            'name': 'handoff-box',
            'mode': 'host',
            'capabilities': ['ollama:qwen3:32b', 'comfyui:flux.safetensors', 'comfyui.txt2img'],
            'model_catalog': [
                {'id': 'ollama:qwen3:32b', 'name': 'qwen3:32b', 'runtime': 'ollama', 'model_type': 'llm', 'runtime_model': 'qwen3:32b', 'capability': 'ollama:qwen3:32b'},
                {'id': 'comfyui:flux.safetensors', 'name': 'flux.safetensors', 'runtime': 'comfyui', 'model_type': 'checkpoint', 'runtime_model': 'flux.safetensors', 'capability': 'comfyui:flux.safetensors'},
            ],
            'metrics': {
                'simulated': False,
                'ram_percent': 40.0,
                'ram_available_gb': 32.0,
                'gpus': [{'index': 0, 'name': 'RTX 4090', 'utilization': 2.0, 'memory_used_mb': 23600.0, 'memory_total_mb': 24576.0, 'temperature_c': 48.0, 'power_w': 35.0}],
                'ollama': {'status': 'online', 'loaded_models_status': 'online', 'loaded_models': [{'name': 'qwen3:32b', 'vram_bytes': 22_000_000_000}]},
                'comfyui': {'status': 'online', 'running': [], 'pending': []},
                'vram_handoff': {'enabled': handoff},
            },
        })
        assert res.status_code == 200, res.text

    _heartbeat(handoff=False)
    job = client.post('/api/jobs', json={
        'name': 'comfy-handoff-job',
        'source': 'img-app',
        'model': 'comfyui:flux.safetensors',
        'prompt': 'sunset',
    }).json()

    # Without AUTO_VRAM_HANDOFF, 96% VRAM blocks cold ComfyUI load.
    assert claim_job(client, 'handoff-box') is None

    # With AUTO_VRAM_HANDOFF=true and idle resident Ollama weights, scheduler allows ComfyUI handoff.
    _heartbeat(handoff=True)
    leased = claim_job(client, 'handoff-box')
    assert leased is not None and leased['id'] == job['id']


def test_idle_comfyui_cache_does_not_block_comfyui_jobs_but_llm_weights_do(client):
    def _heartbeat(llm_loaded: bool):
        res = client.put('/api/agent/nodes/comfy-cache-box', headers=AUTH, json={
            'name': 'comfy-cache-box',
            'mode': 'host',
            'capabilities': ['comfyui:flux.safetensors', 'comfyui.txt2img', 'ollama:qwen3:32b'],
            'model_catalog': [
                {'id': 'comfyui:flux.safetensors', 'name': 'flux.safetensors', 'runtime': 'comfyui', 'model_type': 'checkpoint', 'runtime_model': 'flux.safetensors', 'capability': 'comfyui:flux.safetensors'},
            ],
            'metrics': {
                'simulated': False,
                'ram_percent': 40.0,
                'ram_available_gb': 32.0,
                'gpus': [{'index': 0, 'name': 'RTX 4090', 'utilization': 0.0, 'memory_used_mb': 23500.0, 'memory_total_mb': 24576.0, 'temperature_c': 40.0, 'power_w': 20.0}],
                'ollama': {'status': 'online', 'loaded_models_status': 'online',
                           'loaded_models': [{'name': 'qwen3:32b', 'vram_bytes': 20_000_000_000}] if llm_loaded else []},
                # ComfyUI keeps the last workflow's weights resident (dynamic VRAM), idle.
                'comfyui': {'status': 'online', 'running': [], 'pending': [],
                            'devices': [{'index': 0, 'torch_vram_total': 100_000_000}]},
            },
        })
        assert res.status_code == 200, res.text

    _heartbeat(llm_loaded=True)
    job = client.post('/api/jobs', json={'name': 'comfy-cache-job', 'source': 'img-app',
                                         'model': 'comfyui:flux.safetensors', 'prompt': 'sunset'}).json()
    # 96% VRAM held by an LLM: a cold ComfyUI load would OOM.
    assert claim_job(client, 'comfy-cache-box') is None
    # The same 96% held only by ComfyUI's own idle cache: ComfyUI swaps it out itself.
    _heartbeat(llm_loaded=False)
    leased = claim_job(client, 'comfy-cache-box')
    assert leased is not None and leased['id'] == job['id']


def test_multi_gpu_single_card_fit_and_laptop_gpu_rating(client):
    from app.scheduler.throughput import estimate_hardware_compute_rating

    desktop_rating, _, _ = estimate_hardware_compute_rating([{'name': 'NVIDIA GeForce RTX 4090', 'memory_total_mb': 24576}])
    laptop_rating, _, _ = estimate_hardware_compute_rating([{'name': 'NVIDIA GeForce RTX 4090 Laptop GPU', 'memory_total_mb': 16384}])
    assert desktop_rating is not None and laptop_rating is not None
    assert laptop_rating < desktop_rating * 0.8

    # Dual-GPU host: each GPU has 10 GiB free (20 GiB total free, 48 GiB total).
    register_gpu_host(
        client,
        'dual-4090',
        models=['ollama:model-15g', 'ollama:model-8g'],
        model_sizes={
            'ollama:model-15g': 15 * 1024 * 1024 * 1024,
            'ollama:model-8g': 8 * 1024 * 1024 * 1024,
        },
        gpus_override=[
            {'index': 0, 'name': 'RTX 4090', 'utilization': 5, 'memory_used_mb': 14336.0, 'memory_total_mb': 24576.0, 'temperature_c': 45, 'power_w': 40},
            {'index': 1, 'name': 'RTX 4090', 'utilization': 5, 'memory_used_mb': 14336.0, 'memory_total_mb': 24576.0, 'temperature_c': 45, 'power_w': 40},
        ],
    )
    sim15 = client.post('/api/scheduler/simulate', json={'model': 'ollama:model-15g'}).json()
    sim8 = client.post('/api/scheduler/simulate', json={'model': 'ollama:model-8g'}).json()
    assert sim15['candidates'][0]['model_fit'] == 'cold_ready'
    assert sim8['candidates'][0]['model_fit'] == 'cold_fits'


def test_fair_share_ignores_failed_jobs_and_peak_tariff_respects_urgent_deadline(client):
    register_gpu_host(client, 'eco-box', models=['ollama:qwen2.5:7b'])

    # Failed jobs for app-victim must not inflate its fairness pressure.
    with app_db.Session.begin() as db:
        for i in range(4):
            db.add(Job(
                name=f'victim-fail-{i}',
                source='app-victim',
                model='ollama:qwen2.5:7b',
                status='failed',
                node_id='eco-box',
                started_at=now() - timedelta(seconds=90 + i * 10),
                finished_at=now() - timedelta(seconds=30 + i * 10),
                error='runtime crash',
            ))
    st = client.get('/api/scheduler/state').json()
    victim = next((s for s in st['services'] if s['source'] == 'app-victim'), None)
    assert victim is None or victim['recent_compute_s'] == 0.0

    # Use a clean host for peak-tariff deadline check (eco-box tripped its circuit breaker from the 4 failures above).
    register_gpu_host(client, 'eco-tariff-box', models=['ollama:qwen2.5:7b'])

    # Force peak tariff 24/7 + thermal_eco (defer_batch_on_peak_tariff=True).
    assert client.put('/api/energy/tariff', json={
        'tariff_mode': 'tou_custom',
        'peak_start_hour': 0,
        'peak_end_hour': 24,
        'weekend_off_peak': False,
        'peak_rate': 5.0,
        'off_peak_rate': 2.0,
    }).status_code == 200
    assert client.put('/api/scheduler/policy', json={'mode': 'thermal_eco', 'apply_preset': True}).status_code == 200

    # Batch without deadline -> deferred during peak tariff.
    batch_defer = submit_llm(client, name='batch-no-deadline', sla_class='batch', allow_defer=True)
    assert claim_job(client, 'eco-tariff-box') is None

    # Batch with urgent deadline (120s <= 300s urgency floor) -> allowed through despite peak tariff!
    batch_urgent = submit_llm(client, name='batch-urgent', sla_class='batch', allow_defer=True, deadline_seconds=120)
    leased = claim_job(client, 'eco-tariff-box')
    assert leased is not None and leased['id'] == batch_urgent['id']
    assert leased['id'] != batch_defer['id']


def test_dual_gpu_pinned_dkol_minimax_concurrent_slots_and_hybrid_exclusivity(client):
    from app import dkol_runtime

    dual_gpus = [
        {'index': 0, 'uuid': 'GPU-0000', 'name': 'NVIDIA GeForce RTX 4090', 'utilization': 2.0,
         'memory_used_mb': 500.0, 'memory_total_mb': 24564.0, 'temperature_c': 42.0, 'power_w': 20.0},
        {'index': 1, 'uuid': 'GPU-1111', 'name': 'NVIDIA GeForce RTX 4090', 'utilization': 0.0,
         'memory_used_mb': 100.0, 'memory_total_mb': 24564.0, 'temperature_c': 38.0, 'power_w': 18.0},
    ]
    register_gpu_host(
        client,
        'dual-4090',
        models=['dkol:minimax', 'dkol:qwen', 'ollama:qwen2.5:7b'],
        gpus_override=dual_gpus,
        extra_metrics={'ram_available_gb': 32.0, 'ram_percent': 48.0},
    )

    def submit_dkol(name: str, model: str = 'dkol:minimax') -> dict:
        r = client.post('/api/v1/dkol/images/generate', headers={'Idempotency-Key': f'dkol-{name}'}, json={
            'name': name,
            'source': 'digital_KOL',
            'model': model,
            'params': {'prompt': name, 'image_model': model.split(':')[1]},
        })
        assert r.status_code == 202, r.text
        return r.json()['job']

    j1 = submit_dkol('img-1')
    j2 = submit_dkol('img-2')
    j3 = submit_dkol('img-3')
    llm_job = submit_llm(client, name='llm-exclusive', model='ollama:qwen2.5:7b', priority=10)

    # First claim picks a high-priority exclusive job when completely idle, so hold llm_job later;
    # here llm_job has priority 10, so let's verify exclusive job blocks GPU-pinned jobs first.
    claimed_llm = claim_job(client, 'dual-4090')
    assert claimed_llm is not None and claimed_llm['id'] == llm_job['id']
    assert claimed_llm['assigned_gpu_index'] is None
    assert claim_job(client, 'dual-4090') is None  # Exclusive holder blocks both GPUs.
    complete_job(client, claimed_llm, duration_s=1.0)

    # Now claim 2 concurrent dkol:minimax jobs across GPU 1 and GPU 0.
    c1 = claim_job(client, 'dual-4090')
    c2 = claim_job(client, 'dual-4090')
    assert c1 is not None and c2 is not None
    assert {c1['id'], c2['id']} == {j1['id'], j2['id']}
    assert {c1['assigned_gpu_index'], c2['assigned_gpu_index']} == {0, 1}
    assert {c1['assigned_gpu_uuid'], c2['assigned_gpu_uuid']} == {'GPU-0000', 'GPU-1111'}
    assert dkol_runtime.gpu_device_env(c1)['CUDA_VISIBLE_DEVICES'] == c1['assigned_gpu_uuid']
    assert dkol_runtime.gpu_device_env(c2)['CUDA_VISIBLE_DEVICES'] == c2['assigned_gpu_uuid']

    # Both GPUs occupied -> 3rd claim returns None.
    assert claim_job(client, 'dual-4090') is None

    # Scheduler state exposes both active holders with their assigned GPU indices.
    st = client.get('/api/scheduler/state').json()
    node_st = next(n for n in st['nodes'] if n['node_id'] == 'dual-4090')
    assert sorted(node_st['occupied_gpu_indices']) == [0, 1]
    assert node_st['free_gpu_indices'] == []
    assert len(node_st['active_holders']) == 2

    # Submit a high-priority host-exclusive job while GPU 0 & 1 are busy, then free ONE GPU.
    llm_wait = submit_llm(client, name='llm-after', model='ollama:qwen2.5:7b', priority=10)
    qwen_wait = submit_dkol('qwen-exclusive', model='dkol:qwen')
    complete_job(client, c1, duration_s=1.0)

    # With 1 GPU still running dkol:minimax, host-exclusive llm/qwen MUST wait, while j3 takes the freed GPU.
    c3 = claim_job(client, 'dual-4090')
    assert c3 is not None and c3['id'] == j3['id']
    assert c3['assigned_gpu_index'] == c1['assigned_gpu_index']

    # Complete remaining pinned jobs -> now exclusive jobs can claim.
    complete_job(client, c2, duration_s=1.0)
    complete_job(client, c3, duration_s=1.0)
    c4 = claim_job(client, 'dual-4090')
    assert c4 is not None and c4['id'] == llm_wait['id']
    assert c4['assigned_gpu_index'] is None
    complete_job(client, c4, duration_s=1.0)
    c5 = claim_job(client, 'dual-4090')
    assert c5 is not None and c5['id'] == qwen_wait['id']
    assert c5['assigned_gpu_index'] is None


def test_dual_gpu_per_gpu_vram_guard_and_concurrent_ram_headroom(client):
    mixed_gpus = [
        {'index': 0, 'uuid': 'GPU-BUSY', 'name': 'NVIDIA GeForce RTX 4090', 'utilization': 95.0,
         'memory_used_mb': 23600.0, 'memory_total_mb': 24564.0, 'temperature_c': 72.0, 'power_w': 320.0},
        {'index': 1, 'uuid': 'GPU-FREE', 'name': 'NVIDIA GeForce RTX 4090', 'utilization': 0.0,
         'memory_used_mb': 200.0, 'memory_total_mb': 24564.0, 'temperature_c': 39.0, 'power_w': 20.0},
    ]
    register_gpu_host(
        client,
        'ram-tight-host',
        models=['dkol:minimax'],
        gpus_override=mixed_gpus,
        extra_metrics={'ram_available_gb': 14.0, 'ram_percent': 72.0},
    )

    r1 = client.post('/api/v1/dkol/images/generate', headers={'Idempotency-Key': 'ram-img-a'}, json={
        'name': 'img-a', 'source': 'digital_KOL', 'model': 'dkol:minimax',
        'params': {'prompt': 'a', 'image_model': 'minimax'},
    })
    r2 = client.post('/api/v1/dkol/images/generate', headers={'Idempotency-Key': 'ram-img-b'}, json={
        'name': 'img-b', 'source': 'digital_KOL', 'model': 'dkol:minimax',
        'params': {'prompt': 'b', 'image_model': 'minimax'},
    })
    assert r1.status_code == 202 and r2.status_code == 202

    # GPU 0 is at 96% VRAM, but GPU 1 is clean -> img-a claims GPU 1.
    c1 = claim_job(client, 'ram-tight-host')
    assert c1 is not None and c1['assigned_gpu_index'] == 1
    assert c1['assigned_gpu_uuid'] == 'GPU-FREE'

    # Now make GPU 0 clean too, but RAM is only 14 GB (< 8 unsettled + 8 incoming + 4 floor) -> 2nd job deferred!
    mixed_gpus[0]['memory_used_mb'] = 200.0
    mixed_gpus[0]['utilization'] = 0.0
    register_gpu_host(
        client,
        'ram-tight-host',
        models=['dkol:minimax'],
        gpus_override=mixed_gpus,
        extra_metrics={'ram_available_gb': 14.0, 'ram_percent': 72.0},
    )
    assert claim_job(client, 'ram-tight-host') is None
    explain = client.get(f"/api/jobs/{r2.json()['job_id']}/explain").json()
    assert 'ram_headroom_guard' in explain['candidates'][0]['blockers']


def test_qwen_backlog_uses_two_cuda_replicas_and_a_third_gpu_host(client):
    model = 'lmstudio:qwen3.8-27b'
    gpu = dict(name='RTX 4090', memory_total_mb=24576, memory_used_mb=0, temperature_c=50)
    gpus = [dict(gpu, index=i, uuid=f'GPU-test-{i}') for i in range(2)]
    direct_metrics = {
        'ram_available_gb': 48,
        'lmstudio': {'status': 'online', 'backend': 'direct_llama', 'cuda_replicas': True, 'loaded_models': []},
    }
    register_gpu_host(client, 'local-cuda', models=[model], model_sizes={model: 15_358_213_024},
                      gpus_override=gpus, extra_metrics=direct_metrics)
    register_gpu_host(client, 'other-host', models=[model])
    jobs = [submit_llm(client, name='qwen-first', model=model, max_tokens=7000, num_ctx=32768,
                       preferred_node_id='local-cuda')]
    assert claim_job(client, 'other-host') is None
    jobs.extend(
        submit_llm(client, name=f'qwen-{i}', model=model, max_tokens=7000, num_ctx=32768,
                   preferred_node_id='local-cuda')
        for i in range(4)
    )
    # Even when the preferred host has not polled, a large backlog can use the third card.
    third = claim_job(client, 'other-host')
    assert third and third['assigned_gpu_index'] is None
    local = [claim_job(client, 'local-cuda') for _ in range(2)]
    assert {c['assigned_gpu_index'] for c in local} == {0, 1}
    assert {c['assigned_gpu_uuid'] for c in local} == {'GPU-test-0', 'GPU-test-1'}
    assert all(c['scheduler_decision']['replica_load_config']['context_length'] == 32768 for c in local)
    assert len({third['id'], *(c['id'] for c in local)}) == 3
    assert claim_job(client, 'local-cuda') is None
    assert claim_job(client, 'other-host') is None
    warm_index = local[0]['assigned_gpu_index']
    direct_metrics['lmstudio']['loaded_models'] = [{
        'name': 'qwen3.8-27b',
        'replica_gpu_uuid': local[0]['assigned_gpu_uuid'],
        'load_config': local[0]['scheduler_decision']['replica_load_config'],
    }]
    gpus[warm_index]['memory_used_mb'] = 22000
    register_gpu_host(client, 'local-cuda', models=[model], model_sizes={model: 15_358_213_024},
                      gpus_override=gpus, extra_metrics=direct_metrics)
    complete_job(client, local[0], duration_s=1)
    next_job = claim_job(client, 'local-cuda')
    assert next_job['assigned_gpu_index'] == local[0]['assigned_gpu_index']
    assert next_job['scheduler_decision']['warm_hit'] is True
    assert next_job['id'] in {j['id'] for j in jobs}


def test_qwen_long_context_or_insufficient_vram_uses_existing_host_slot(client):
    model = 'lmstudio:qwen3.8-27b'
    gpu = dict(name='RTX 4090', memory_total_mb=24576, temperature_c=50)
    for index, (used_mb, max_tokens, num_ctx) in enumerate(((0, 8192, 262144), (12000, 128, None))):
        node_id = f'direct-{index}'
        register_gpu_host(
            client, node_id, models=[model], model_sizes={model: 15_358_213_024},
            gpus_override=[dict(gpu, index=i, uuid=f'GPU-test-{i}', memory_used_mb=used_mb) for i in range(2)],
            extra_metrics={'lmstudio': {'status': 'online', 'backend': 'direct_llama', 'cuda_replicas': True}},
        )
        job = submit_llm(client, model=model, max_tokens=max_tokens, num_ctx=num_ctx, preferred_node_id=node_id)
        claimed = claim_job(client, node_id)
        assert claimed['id'] == job['id']
        assert claimed['assigned_gpu_index'] is None


def test_parallel_llm_batch_slots_same_warm_model_only(client):
    register_gpu_host(
        client,
        'batch-4090',
        models=['lmstudio:qwen3.8-27b', 'lmstudio:qwen3.5-4b'],
        warm_models=['lmstudio:qwen3.8-27b'],
        extra_metrics={
            'lmstudio': {
                'status': 'online',
                'backend': 'direct_llama',
                'loaded_models_status': 'online',
                'loaded_models': [
                    {
                        'name': 'qwen3.8-27b',
                        'instance_id': 'direct:qwen3.8-27b',
                        'size_bytes': 15_000_000_000,
                        'vram_bytes': 15_500_000_000,
                        'parallel_slots': 3,
                        'load_config': {'context_length': 4096, 'parallel_slots': 3, 'prompt_cache': True},
                    }
                ],
            }
        },
    )

    jobs_27b = [
        submit_llm(client, name=f'b27-{i}', source='svc-batch', model='lmstudio:qwen3.8-27b', prompt=f'q{i}')
        for i in range(4)
    ]
    job_4b = submit_llm(client, name='other-4b', source='svc-other', model='lmstudio:qwen3.5-4b', prompt='other')

    # First 3 claims for the same warm model succeed concurrently with concurrent_llm_slots == 3.
    claimed = [claim_job(client, 'batch-4090') for _ in range(3)]
    assert all(c is not None for c in claimed)
    assert [c['id'] for c in claimed] == [j['id'] for j in jobs_27b[:3]]
    assert all(c['scheduler_decision']['concurrent_llm_slots'] == 3 for c in claimed)

    # 4th claim is blocked because 3/3 parallel slots are occupied.
    assert claim_job(client, 'batch-4090') is None

    # Complete one slot -> the 4th same-model job is immediately claimed.
    complete_job(client, claimed[0], duration_s=1.0)
    c4 = claim_job(client, 'batch-4090')
    assert c4 is not None and c4['id'] == jobs_27b[3]['id']

    # Complete two slots so only 1 slot is occupied -> different model (qwen3.5-4b) is STILL blocked!
    complete_job(client, claimed[1], duration_s=1.0)
    complete_job(client, claimed[2], duration_s=1.0)
    assert claim_job(client, 'batch-4090') is None
    explain_other = client.get(f"/api/jobs/{job_4b['id']}/explain").json()
    assert 'slot_occupied' in explain_other['candidates'][0]['blockers']

    # If an active batch holder becomes `unknown`, even same-model parallel jobs are blocked.
    job_27b_extra = submit_llm(client, name='b27-extra', source='svc-batch', model='lmstudio:qwen3.8-27b', prompt='extra')
    with app_db.Session.begin() as db:
        row = db.get(Job, c4['id'])
        row.status = 'unknown'
    assert claim_job(client, 'batch-4090') is None
    explain_extra = client.get(f"/api/jobs/{job_27b_extra['id']}/explain").json()
    assert 'unconfirmed_execution' in explain_extra['candidates'][0]['blockers']

    # Resolve unknown holder -> both remaining jobs can run cleanly.
    with app_db.Session.begin() as db:
        row = db.get(Job, c4['id'])
        row.status = 'failed'
    next_claim = claim_job(client, 'batch-4090')
    assert next_claim is not None


def test_backlog_scales_out_to_idle_gpu_beside_warm_shared_instance(client):
    """trx50 case: a shared qwen process pinned to GPU 1 must not keep GPU 0 idle under a backlog."""
    model = 'lmstudio:qwen3.8-27b'
    gpu = dict(name='RTX 4090', memory_total_mb=24576, temperature_c=50)
    gpus = [
        dict(gpu, index=0, uuid='GPU-mixed-0', memory_used_mb=500),
        dict(gpu, index=1, uuid='GPU-mixed-1', memory_used_mb=17500),
    ]
    metrics = {
        'ram_available_gb': 48,
        'lmstudio': {
            'status': 'online', 'backend': 'direct_llama', 'cuda_replicas': True, 'loaded_models_status': 'online',
            'loaded_models': [{
                'name': 'qwen3.8-27b',
                'parallel_slots': 4,
                'load_config': {'context_length': 8192, 'parallel_slots': 4},
                'configured_placement': {'mode': 'pinned', 'gpu_indices': [1]},
            }],
        },
    }
    register_gpu_host(client, 'mixed-host', models=[model], warm_models=[model],
                      model_sizes={model: 15_358_213_024}, gpus_override=gpus, extra_metrics=metrics)
    jobs = [submit_llm(client, name=f'digest-{i}', model=model, max_tokens=1024) for i in range(3)]

    # A lone request uses the warm shared process instead of cold-loading another copy.
    first = claim_job(client, 'mixed-host')
    assert first['id'] == jobs[0]['id'] and first['assigned_gpu_index'] is None

    # With concurrent demand the idle GPU 0 gets its own batching replica.
    second = claim_job(client, 'mixed-host')
    assert second['id'] == jobs[1]['id']
    assert second['assigned_gpu_index'] == 0 and second['assigned_gpu_uuid'] == 'GPU-mixed-0'
    assert second['scheduler_decision']['replica_load_config']['parallel_slots'] > 1

    # The replica on GPU 0 does not block the shared batch pinned to GPU 1.
    third = claim_job(client, 'mixed-host')
    assert third['id'] == jobs[2]['id'] and third['assigned_gpu_index'] is None


def test_replica_with_free_batch_slots_takes_more_requests(client):
    model = 'lmstudio:qwen3.8-27b'
    gpu = dict(name='RTX 4090', memory_total_mb=24576, temperature_c=50)
    gpus = [dict(gpu, index=i, uuid=f'GPU-rb-{i}', memory_used_mb=21000 if i == 0 else 23500) for i in range(2)]
    metrics = {
        'ram_available_gb': 48,
        'lmstudio': {
            'status': 'online', 'backend': 'direct_llama', 'cuda_replicas': True,
            'loaded_models': [{
                'name': 'qwen3.8-27b', 'replica_gpu_uuid': 'GPU-rb-0', 'parallel_slots': 2,
                'load_config': {'context_length': 8192, 'parallel_slots': 2, 'kv_cache_quantization': 'q8_0'},
            }],
        },
    }
    register_gpu_host(client, 'replica-host', models=[model], model_sizes={model: 15_358_213_024},
                      gpus_override=gpus, extra_metrics=metrics)
    jobs = [submit_llm(client, name=f'r-{i}', model=model, max_tokens=1024) for i in range(3)]
    claimed = [claim_job(client, 'replica-host') for _ in range(2)]
    assert [c['id'] for c in claimed] == [j['id'] for j in jobs[:2]]
    assert all(c['assigned_gpu_index'] == 0 and c['scheduler_decision']['warm_hit'] for c in claimed)
    # 2/2 replica slots busy and GPU 1 has no room for another copy.
    assert claim_job(client, 'replica-host') is None


def test_same_model_under_another_publisher_name_shares_the_load(client):
    register_gpu_host(client, 'busy-host', models=['lmstudio:qwen3.8-27b'], warm_models=['lmstudio:qwen3.8-27b'])
    register_gpu_host(client, 'fast-host', models=['lmstudio:qwen/qwen3.8-27b'],
                      warm_models=['lmstudio:qwen/qwen3.8-27b'])
    job = submit_llm(client, name='digest', model='lmstudio:qwen3.8-27b')
    with app_db.Session() as db:
        params = db.get(Job, job['id']).parameters
    assert set(params['candidate_models']) == {'lmstudio:qwen3.8-27b', 'lmstudio:qwen/qwen3.8-27b'}
    leased = claim_job(client, 'fast-host')
    assert leased is not None and leased['id'] == job['id']
    assert leased['model'] == 'lmstudio:qwen/qwen3.8-27b'


def _set_host_preference(client, mode: str, order: list[str] | None = None, strength: float = 3.0):
    policy = client.get('/api/scheduler/policy').json()
    policy.update(host_preference=mode, host_preference_order=order or [], weight_host_preference=strength)
    res = client.put('/api/scheduler/policy', json=policy)
    assert res.status_code == 200, res.text
    return res.json()


def test_host_preference_local_remote_and_custom_order(client):
    register_gpu_host(client, 'pref-local')
    register_gpu_host(client, 'pref-remote', extra_metrics={'remote': True})
    nodes = {n['node_id']: n for n in client.get('/api/scheduler/state').json()['nodes']}
    assert nodes['pref-remote']['is_remote'] is True
    assert nodes['pref-local']['is_remote'] is False

    # remote_first: the local host yields while the remote host is ready.
    _set_host_preference(client, 'remote_first')
    job = submit_llm(client, name='remote-first')
    assert claim_job(client, 'pref-local') is None
    leased = claim_job(client, 'pref-remote')
    assert leased['id'] == job['id']
    assert leased['scheduler_decision']['breakdown']['host_preference'] == 3.0
    complete_job(client, leased, duration_s=1.0)

    # local_first: the reverse.
    _set_host_preference(client, 'local_first')
    job = submit_llm(client, name='local-first')
    assert claim_job(client, 'pref-remote') is None
    leased = claim_job(client, 'pref-local')
    assert leased['id'] == job['id']
    complete_job(client, leased, duration_s=1.0)

    # custom order (duplicates and blanks are dropped): first listed host wins.
    saved = _set_host_preference(client, 'custom', ['pref-remote', ' ', 'pref-local', 'pref-remote'])
    assert saved['host_preference_order'] == ['pref-remote', 'pref-local']
    job = submit_llm(client, name='custom-order')
    assert claim_job(client, 'pref-local') is None
    leased = claim_job(client, 'pref-remote')
    assert leased['id'] == job['id']
    complete_job(client, leased, duration_s=1.0)

    # Preference is soft: the preferred host is busy, so the other host takes the work.
    busy = submit_llm(client, name='occupy-remote')
    assert claim_job(client, 'pref-remote')['id'] == busy['id']
    overflow = submit_llm(client, name='overflow')
    assert claim_job(client, 'pref-local')['id'] == overflow['id']


def test_host_preference_compute_first_ranks_fastest_host(client):
    register_gpu_host(client, 'pref-3060', gpu_name='NVIDIA GeForce RTX 3060', vram_total_mb=12288.0, vram_used_mb=1024.0)
    register_gpu_host(client, 'pref-5090', gpu_name='NVIDIA GeForce RTX 5090', vram_total_mb=32768.0, vram_used_mb=2048.0)
    _set_host_preference(client, 'compute_first')
    job = submit_llm(client, name='compute-first')
    assert claim_job(client, 'pref-3060') is None
    leased = claim_job(client, 'pref-5090')
    assert leased['id'] == job['id']
    assert leased['scheduler_decision']['breakdown']['host_preference'] == 3.0


def test_host_preference_validation(client):
    assert client.put('/api/scheduler/policy', json={'host_preference': 'cheapest'}).status_code == 422
    assert client.put('/api/scheduler/policy', json={'weight_host_preference': 11}).status_code == 422


# ------------------------------------- remote router host: one copy per card when the model fits one GPU

QWEN27 = 'lmstudio:qwen3.8-27b'
QWEN4_ROUTER = 'llamacpp:qwen3.5-4b'


@pytest.fixture
def ssh_gpus(monkeypatch):
    """A remote host's GPUs come from SSH telemetry; here the heartbeat's own GPU list stands in for it."""
    from app import ssh_telemetry as ssh_mod
    monkeypatch.setattr(ssh_mod.ssh_telemetry, 'overlay', lambda node_id, metrics, **kw: metrics)


def _register_remote_router_host(client, node_id='z890', *, used_mb=200, router_loaded=(), replicas=()):
    gpus = [dict(name='RTX 4090', index=i, uuid=f'GPU-z-{i}', memory_total_mb=24564, memory_used_mb=used_mb,
                 temperature_c=40, utilization=0) for i in range(4)]
    metrics = {
        'remote': True,
        'ram_available_gb': 170,
        'lmstudio': {'status': 'online', 'backend': 'direct_llama', 'cuda_replicas': True,
                     'loaded_models_status': 'online', 'loaded_models': [dict(r) for r in replicas]},
        'llamacpp': {'status': 'online', 'router': True, 'max_resident_models': 3, 'loaded_models_status': 'online',
                     'loaded_models': [{'name': n, 'model_id': f'llamacpp:{n}', 'runtime': 'llamacpp'}
                                       for n in router_loaded]},
    }
    # As on a real host, the router lists the 27b too, without a file size (only the SSD scan has one).
    register_gpu_host(client, node_id, models=[QWEN27, QWEN4_ROUTER, 'llamacpp:qwen3.8-27b'],
                      model_sizes={QWEN27: 15_358_213_024, QWEN4_ROUTER: 2_707_513_696},
                      gpus_override=gpus, extra_metrics=metrics)
    with app_db.Session.begin() as db:
        db.get(Node, node_id).connection_host = '10.0.0.55'


def _claim_all(client, node_id):
    claimed = []
    while (job := claim_job(client, node_id)) is not None:
        claimed.append(job)
    return claimed


def test_remote_four_gpu_host_runs_one_replica_per_card_beside_router_jobs(client, ssh_gpus):
    _register_remote_router_host(client)
    big = [submit_llm(client, name=f'summary-{i}', model=QWEN27, max_tokens=7000, num_ctx=32768) for i in range(4)]
    small = submit_llm(client, name='figure', model=QWEN4_ROUTER, max_tokens=400)
    claimed = _claim_all(client, 'z890')
    by_id = {c['id']: c for c in claimed}
    assert set(by_id) == {j['id'] for j in big} | {small['id']}
    replicas = [by_id[j['id']] for j in big]
    # Not split over four cards: each request holds a whole copy on its own GPU.
    assert {c['assigned_gpu_index'] for c in replicas} == {0, 1, 2, 3}
    assert all(c['scheduler_decision']['replica_load_config']['context_length'] == 32768 for c in replicas)
    # The small router model runs at the same time instead of waiting for the replicas.
    assert by_id[small['id']]['assigned_gpu_index'] is None


def test_idle_router_copy_is_reclaimed_for_a_replica(client, ssh_gpus):
    # The router holds the 27b split over all cards (~10 GB each): too little free for a replica without unloading.
    _register_remote_router_host(client, used_mb=10000, router_loaded=['qwen3.8-27b'])
    job = submit_llm(client, name='summary', model=QWEN27, max_tokens=7000, num_ctx=32768)
    claimed = claim_job(client, 'z890')
    assert claimed['id'] == job['id'] and claimed['assigned_gpu_index'] is not None
    assert claimed['scheduler_decision']['replica_load_config']['reclaim_router'] is True


def test_replicated_model_waits_for_a_replica_instead_of_loading_into_the_router(client, ssh_gpus):
    replicas = [{'name': 'qwen3.8-27b', 'replica_gpu_uuid': f'GPU-z-{i}', 'parallel_slots': 1,
                 'load_config': {'context_length': 32768, 'parallel_slots': 1}} for i in range(4)]
    _register_remote_router_host(client, used_mb=22000, replicas=replicas)
    for i in range(4):
        submit_llm(client, name=f'summary-{i}', model=QWEN27, max_tokens=7000, num_ctx=32768)
    first = _claim_all(client, 'z890')
    assert sorted(c['assigned_gpu_index'] for c in first) == [0, 1, 2, 3]
    assert all(c['scheduler_decision']['warm_hit'] for c in first)
    extra = submit_llm(client, name='summary-extra', model=QWEN27, max_tokens=7000, num_ctx=32768)
    small = submit_llm(client, name='figure', model=QWEN4_ROUTER, max_tokens=400)
    # All four replicas busy: the extra 27b request waits, the router's small model still runs.
    second = _claim_all(client, 'z890')
    assert [c['id'] for c in second] == [small['id']]
    complete_job(client, first[0], duration_s=30)
    third = claim_job(client, 'z890')
    assert third['id'] == extra['id'] and third['assigned_gpu_index'] == first[0]['assigned_gpu_index']
