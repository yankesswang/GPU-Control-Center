"""Integration tests use an isolated temporary schema on the configured PostgreSQL."""
from concurrent.futures import ThreadPoolExecutor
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


@pytest.fixture
def client(monkeypatch):
    host_auth.reset_rate_limit()
    schema = 'test_' + uuid4().hex
    with engine.begin() as conn:
        conn.execute(text(f'CREATE SCHEMA {schema}'))
    test_engine = create_engine(engine.url, connect_args={'options': f'-csearch_path={schema}'})
    Base.metadata.create_all(test_engine)
    monkeypatch.setattr(app_db, 'Session', sessionmaker(test_engine, expire_on_commit=False))
    monkeypatch.setattr(app_db, 'engine', test_engine)
    monkeypatch.setenv('ENABLE_REMOTE_WORKERS', 'false')
    monkeypatch.setenv('AGENT_TOKEN', 'integration-test-token')
    monkeypatch.setenv('ENABLE_DEMO', 'true')
    with TestClient(main.app) as c:
        yield c
    test_engine.dispose()
    with engine.begin() as conn:
        conn.execute(text(f'DROP SCHEMA {schema} CASCADE'))


AUTH = {'X-Agent-Token': 'integration-test-token'}


def register(client, node='test-node'):
    response = client.put(f'/api/agent/nodes/{node}', headers=AUTH, json={'name': node, 'mode':'demo', 'capabilities':['demo.progress']})
    assert response.status_code == 200


def new_job(client, **kwargs):
    response = client.post('/api/jobs', json={'name': 'Test job', **kwargs})
    assert response.status_code == 201
    return response.json()


def claim(client, node='test-node'):
    response = client.post(f'/api/agent/nodes/{node}/claim', headers=AUTH)
    assert response.status_code == 200, response.text
    return response.json()['job']


def report(client, job, **kwargs):
    return client.post(f"/api/agent/jobs/{job['id']}/report", headers=AUTH, json={'node_id':job['node_id'], 'attempt_id':job['attempt_id'], 'progress':25, **kwargs})


def test_lifecycle_and_result_persistence(client):
    register(client)
    created = new_job(client)
    job = claim(client)
    assert job['id'] == created['id']
    assert report(client, job).json()['status'] == 'running'
    assert report(client, job, status='completed', progress=100, result={'ok':True}).json()['terminal']
    saved = client.get(f"/api/jobs/{job['id']}").json()
    assert saved['result'] == {'ok':True}
    assert saved['finished_at']
    assert len(saved['events']) == 3
    assert client.get('/api/overview').json()['jobs']['completed'] == 1


def test_claim_is_exclusive_across_concurrent_agents(client):
    register(client, 'a')
    register(client, 'b')
    new_job(client)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda n: claim(client, n), ['a','b']))
    assert sum(j is not None for j in results) == 1


def test_one_active_job_per_node_and_priority(client):
    register(client)
    new_job(client, priority=0)
    high = new_job(client, priority=10)
    assert claim(client)['id'] == high['id']
    assert claim(client) is None


def test_maintenance_survives_heartbeat(client):
    register(client)
    client.patch('/api/nodes/test-node/maintenance', json={'enabled':True})
    register(client)
    new_job(client)
    assert claim(client) is None
    assert client.get('/api/nodes').json()[0]['status'] == 'maintenance'
    client.patch('/api/nodes/test-node/maintenance', json={'enabled':False})
    assert claim(client)


def test_host_rename_survives_heartbeat(client):
    register(client)
    response = client.patch('/api/nodes/test-node/name', json={'name': '  Emily 的電腦  '})
    assert response.status_code == 200
    assert response.json()['name'] == 'Emily 的電腦'
    assert response.json()['id'] == 'test-node'
    register(client)
    node = client.get('/api/nodes').json()[0]
    assert node['name'] == 'Emily 的電腦'
    new_job(client)
    assert claim(client)['node_id'] == 'test-node'


@pytest.mark.parametrize('name', ['', '   ', 'x' * 101])
def test_host_rename_rejects_invalid_names(client, name):
    register(client)
    assert client.patch('/api/nodes/test-node/name', json={'name': name}).status_code == 422
    assert client.get('/api/nodes').json()[0]['name'] == 'test-node'


def test_host_rename_missing_node(client):
    assert client.patch('/api/nodes/missing/name', json={'name': 'New name'}).status_code == 404


def test_unedited_host_name_still_follows_agent(client):
    register(client)
    response = client.put('/api/agent/nodes/test-node', headers=AUTH,
                          json={'name': 'Updated agent name', 'mode': 'demo'})
    assert response.status_code == 200
    assert client.get('/api/nodes').json()[0]['name'] == 'Updated agent name'


def test_cancel_requires_agent_ack_and_retry_creates_new_job(client):
    register(client)
    new_job(client)
    job = claim(client)
    assert client.post(f"/api/jobs/{job['id']}/cancel").json()['status'] == 'cancelling'
    assert client.post(f"/api/jobs/{job['id']}/retry").status_code == 409
    assert report(client, job).json()['status'] == 'cancelling'
    assert report(client, job, status='cancelled').json()['terminal']
    retried = client.post(f"/api/jobs/{job['id']}/retry")
    assert retried.status_code == 201
    assert retried.json()['id'] != job['id']


def test_stale_attempt_and_lease_timeout_do_not_redispatch(client):
    register(client)
    new_job(client)
    job = claim(client)
    assert report(client, job, attempt_id='stale').status_code == 409
    assert report(client, job).status_code == 200  # the agent has the job, so nobody else may run it
    with app_db.Session.begin() as db:
        db.get(Job, job['id']).lease_until = now() - timedelta(seconds=60)
    main.reconcile()
    assert client.get(f"/api/jobs/{job['id']}").json()['status'] == 'unknown'
    assert client.post(f"/api/jobs/{job['id']}/retry").status_code == 409
    new_job(client)
    assert claim(client) is None
    assert report(client, job, status='failed', message='Agent confirmed stopped').json()['terminal']
    assert claim(client)


def _lease_ran_out(job, seconds, heartbeat_after=None):
    """Move a claimed job's lease into the past; heartbeat_after: seconds from its end to the last heartbeat."""
    with app_db.Session.begin() as db:
        row = db.get(Job, job['id'])
        row.lease_until = now() - timedelta(seconds=seconds)
        if heartbeat_after is not None:
            db.get(Node, job['node_id']).last_seen = row.lease_until + timedelta(seconds=heartbeat_after)


def test_claim_whose_answer_was_lost_is_dispatched_again(client):
    register(client)
    created = new_job(client)
    lost = claim(client)  # the agent never receives this answer
    assert 'claim_unanswered' not in lost['runtime_state']
    _lease_ran_out(lost, 15, heartbeat_after=14)
    main.reconcile()
    row = client.get(f"/api/jobs/{created['id']}").json()
    assert (row['status'], row['node_id'], row['started_at'], row['progress']) == ('queued', None, None, 0)
    assert any('沒有收到這次派工' in event['message'] for event in row['events'])
    assert 'lost_claims' not in row['runtime_state']

    register(client)
    again = claim(client)
    assert again['id'] == created['id'] and again['attempt_id'] != lost['attempt_id']
    # Had the first agent held it after all, it is told to stop.
    assert report(client, lost).status_code == 409
    assert report(client, again, status='completed', progress=100, result={'ok': True}).json()['terminal']


def test_unanswered_claim_waits_for_a_heartbeat_before_it_is_judged(client):
    register(client)
    job = new_job(client)
    lost = claim(client)
    # The last heartbeat came before the pulses were overdue: the host may be cut off while running the job.
    _lease_ran_out(lost, 15, heartbeat_after=5)
    main.reconcile()
    assert client.get(f"/api/jobs/{job['id']}").json()['status'] == 'running'
    _lease_ran_out(lost, 60, heartbeat_after=5)
    main.reconcile()
    assert client.get(f"/api/jobs/{job['id']}").json()['status'] == 'unknown'
    # The host is back and still does not mention the job.
    register(client)
    main.reconcile()
    assert client.get(f"/api/jobs/{job['id']}").json()['status'] == 'queued'
    assert claim(client)['id'] == job['id']


def test_lost_claim_honours_cancel_and_stops_after_repeated_losses(client):
    register(client)
    job = new_job(client)
    lost = claim(client)
    client.post(f"/api/jobs/{job['id']}/cancel")
    _lease_ran_out(lost, 15, heartbeat_after=14)
    main.reconcile()
    row = client.get(f"/api/jobs/{job['id']}").json()
    assert row['status'] == 'cancelled' and row['finished_at']

    job = new_job(client)
    for expected in ('queued', 'queued', 'queued', 'failed'):
        register(client)
        lost = claim(client)
        assert lost['id'] == job['id']
        _lease_ran_out(lost, 15, heartbeat_after=14)
        main.reconcile()
        row = client.get(f"/api/jobs/{job['id']}").json()
        assert row['status'] == expected
    assert '連續 4 次派工都沒有送達' in row['error']


def test_one_report_resets_the_lost_claim_count(client):
    register(client)
    job = new_job(client)
    _lease_ran_out(claim(client), 15, heartbeat_after=14)
    main.reconcile()
    register(client)
    report(client, claim(client))
    with app_db.Session() as db:
        state = db.get(Job, job['id']).runtime_state
    assert 'claim_unanswered' not in state and 'lost_claims' not in state


@pytest.mark.parametrize('slow_at', ['node_lock', 'selection'])
def test_claim_slower_than_the_agent_waits_hands_out_nothing(client, monkeypatch, slow_at):
    from app.routers import agent_api

    register(client)
    job = new_job(client)
    limit = agent_api.CLAIM_ANSWER_S
    if slow_at == 'node_lock':
        monkeypatch.setattr(agent_api, 'CLAIM_ANSWER_S', -1.0)
        monkeypatch.setattr(agent_api, 'select_job_for_claim', lambda *a: pytest.fail('selected for a gone agent'))
    else:
        pick = agent_api.select_job_for_claim

        def slow_pick(db, node):
            picked = pick(db, node)
            monkeypatch.setattr(agent_api, 'CLAIM_ANSWER_S', -1.0)
            return picked

        monkeypatch.setattr(agent_api, 'select_job_for_claim', slow_pick)
    assert claim(client) is None
    row = client.get(f"/api/jobs/{job['id']}").json()
    assert row['status'] == 'queued' and row['node_id'] is None and row['attempt_id'] is None
    assert len(row['events']) == 1
    monkeypatch.undo()
    assert limit < 10  # the agent's HTTP timeout


def test_validation_and_agent_auth(client):
    assert client.get('/health').json()['database'] == 'ok'
    assert client.post('/api/jobs', json={'name':'x', 'steps':0}).status_code == 422
    assert client.post('/api/jobs', json={'name':'x', 'model':'unknown'}).status_code == 422
    assert client.post('/api/agent/nodes/x/claim').status_code == 401
    assert client.get('/api/jobs/missing').status_code == 404


def test_queued_cancel_never_runs(client):
    register(client)
    job = new_job(client)
    assert client.post(f"/api/jobs/{job['id']}/cancel").json()['status'] == 'cancelled'
    assert claim(client) is None


def test_completion_after_cancel_does_not_publish_result(client):
    register(client)
    new_job(client)
    job = claim(client)
    client.post(f"/api/jobs/{job['id']}/cancel")
    assert report(client, job, status='completed', progress=100, result={'late':True}).json()['status'] == 'cancelled'
    assert client.get(f"/api/jobs/{job['id']}").json()['result'] is None


def test_cancellation_intent_survives_lease_loss(client):
    register(client)
    new_job(client)
    job = claim(client)
    report(client, job)
    client.post(f"/api/jobs/{job['id']}/cancel")
    with app_db.Session.begin() as db:
        db.get(Job, job['id']).lease_until = now() - timedelta(seconds=60)
    main.reconcile()
    assert client.get(f"/api/jobs/{job['id']}").json()['status'] == 'unknown'
    assert report(client, job).json()['status'] == 'cancelling'
    assert report(client, job, status='cancelled').json()['terminal']


def test_explanation_reflects_maintenance_and_holder(client):
    register(client)
    first = new_job(client, priority=10)
    second = new_job(client, source='other-app')
    assert claim(client)['id'] == first['id']
    explanation = client.get(f"/api/jobs/{second['id']}/explain").json()
    assert explanation['reason'] == 'nodes_blocked'
    assert explanation['queue_rank'] == 1
    assert explanation['candidates'][0]['holders'][0]['source'] == 'console'
    assert 'slot_occupied' in explanation['candidates'][0]['blockers']
    client.patch('/api/nodes/test-node/maintenance', json={'enabled':True})
    assert 'maintenance' in client.get(f"/api/jobs/{second['id']}/explain").json()['candidates'][0]['blockers']


def test_explanation_and_scheduler_share_queue_order(client):
    register(client)
    low = new_job(client, priority=0)
    high = new_job(client, priority=10)
    assert client.get(f"/api/jobs/{high['id']}/explain").json()['queue_rank'] == 1
    assert client.get(f"/api/jobs/{low['id']}/explain").json()['queue_rank'] == 2
    assert claim(client)['id'] == high['id']


def test_explanation_without_workers_and_unknown_execution(client):
    job = new_job(client)
    assert client.get(f"/api/jobs/{job['id']}/explain").json()['reason'] == 'no_compatible_node'
    register(client)
    report(client, claim(client))
    with app_db.Session.begin() as db:
        db.get(Job, job['id']).lease_until = now() - timedelta(seconds=60)
    main.reconcile()
    assert client.get(f"/api/jobs/{job['id']}/explain").json()['reason'] == 'execution_unconfirmed'
    assert client.get('/api/jobs/missing/explain').status_code == 404


def test_real_model_catalog_input_and_partial_output(client, monkeypatch):
    monkeypatch.setenv('ENABLE_DEMO', 'false')
    model = dict(id='ollama:test-model', name='test-model', runtime='ollama', runtime_model='test-model', capability='ollama:test-model')
    response = client.put('/api/agent/nodes/real-host', headers=AUTH, json={'name':'real-host', 'mode':'host', 'capabilities':[model['id']], 'model_catalog':[model], 'metrics':{'simulated':False}})
    assert response.status_code == 200
    assert client.get('/api/models').json()[0]['available'] is True
    assert client.post('/api/jobs', json={'name':'missing prompt', 'model':model['id']}).status_code == 422
    job = new_job(client, model=model['id'], prompt='Hello', max_tokens=16, draft_num_predict=2)
    leased = claim(client, 'real-host')
    assert leased['parameters'] == {'prompt':'Hello', 'max_tokens':16, 'draft_num_predict':2}
    state = {'phase':'generating', 'text':'Actual partial output'}
    assert report(client, leased, runtime_state=state).status_code == 200
    assert client.get(f"/api/jobs/{job['id']}").json()['runtime_state'] == state
    report(client, leased, status='failed', message='Upstream explicitly rejected request')
    retried = client.post(f"/api/jobs/{job['id']}/retry").json()
    assert retried['parameters'] == leased['parameters']


def test_demo_disabled_and_unknown_report_retains_slot(client, monkeypatch):
    register(client)
    new_job(client)
    job = claim(client)
    report(client, job, status='unknown', message='Upstream disconnected; execution unconfirmed')
    assert claim(client) is None
    monkeypatch.setenv('ENABLE_DEMO', 'false')
    assert client.get('/api/nodes').json() == []
    assert client.get('/api/models').json() == []
    assert client.post('/api/jobs', json={'name':'demo'}).status_code == 422


def register_host(client, node='host', runtime='lmstudio'):
    spec = dict(id=f'{runtime}:test', name='test', runtime=runtime, runtime_model='test', capability=f'{runtime}:test')
    payload = {'name':node, 'mode':'host', 'capabilities':[spec['id'], f'{runtime}.model_control'], 'model_catalog':[spec],
               'metrics':{runtime:{'loaded_models_status':'online','loaded_models':[]}}}
    assert client.put(f'/api/agent/nodes/{node}', headers=AUTH, json=payload).status_code == 200
    return spec


def control(client, node='host', action='load', runtime='lmstudio'):
    return client.post(f'/api/nodes/{node}/model-actions', json={'model':f'{runtime}:test','action':action})


def test_runtime_preference_persists_across_heartbeat(client):
    register_host(client)
    assert client.get('/api/nodes').json()[0]['default_runtime'] == 'lmstudio'
    assert client.patch('/api/nodes/host/default-runtime', json={'runtime':'ollama'}).status_code == 200
    register_host(client)
    assert client.get('/api/nodes').json()[0]['default_runtime'] == 'ollama'
    assert client.patch('/api/nodes/host/default-runtime', json={'runtime':'comfyui'}).status_code == 422


def test_model_action_targets_only_selected_host_and_shares_slot(client):
    register_host(client, 'a')
    register_host(client, 'b')
    created = control(client, 'a')
    assert created.status_code == 201, created.text
    assert claim(client, 'b') is None
    leased = claim(client, 'a')
    assert leased['id'] == created.json()['id']
    assert claim(client, 'a') is None
    assert control(client, 'a').status_code == 409
    assert client.post(f"/api/jobs/{leased['id']}/cancel").status_code == 409
    report(client, leased, status='completed', result={'loaded':True})
    assert client.get(f"/api/jobs/{leased['id']}").json()['result']['loaded']


def test_duplicate_model_actions_are_serialized(client):
    register_host(client)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: control(client).status_code, [1,2]))
    assert sorted(results) == [201,409]


def test_manual_ollama_residency_survives_inference_claims(client):
    register_host(client, runtime='ollama')
    assert control(client, runtime='ollama').status_code == 201
    report(client, claim(client, 'host'), status='completed')
    new_job(client, model='ollama:test', prompt='Hi')
    inference = claim(client, 'host')
    assert inference['keep_model_loaded'] is True
    # A manual unload is accepted while the model serves a job, and waits for that job.
    unload = control(client, action='unload', runtime='ollama')
    assert unload.status_code == 201
    assert claim(client, 'host') is None
    report(client, inference, status='completed')
    leased = claim(client, 'host')
    assert leased['id'] == unload.json()['id']
    report(client, leased, status='completed')
    new_job(client, model='ollama:test', prompt='Hi')
    assert claim(client, 'host')['keep_model_loaded'] is False


def test_latest_model_control_is_scoped_and_reads_controls_first():
    from sqlalchemy.dialects import postgresql

    from app.routers.agent_api import last_model_control_query

    schema = 'test_' + uuid4().hex
    with engine.begin() as conn:
        conn.execute(text(f'CREATE SCHEMA {schema}'))
    test_engine = create_engine(engine.url, connect_args={'options': f'-csearch_path={schema}'})
    try:
        Base.metadata.create_all(test_engine)
        at = now()

        def job(minutes, node='a', model='lmstudio:m', status='completed', **parameters):
            finished = at + timedelta(minutes=minutes)
            return Job(name='j', source='test', model=model, status=status, node_id=node, parameters=parameters,
                       created_at=finished, finished_at=finished)

        with sessionmaker(test_engine)() as db:
            db.add_all([Node(id=n, name=n, mode='host', capabilities=[], metrics={}, last_seen=at) for n in ('a', 'b')])
            db.flush()
            query = last_model_control_query('a', 'lmstudio:m')
            assert db.scalar(query) is None
            db.add_all([
                job(1, model_action='unload'),
                job(2, model_action='load'),
                # None of these newer jobs is the latest completed control of this model on this host.
                job(3, status='failed', model_action='unload'),
                job(4, node='b', model_action='unload'),
                job(5, model='lmstudio:other', model_action='unload'),
                job(6, prompt='Hi'),
            ])
            db.flush()
            assert db.scalar(query) == 'load'
            db.add(job(7, model_action='unload'))
            db.flush()
            assert db.scalar(query) == 'unload'
    finally:
        test_engine.dispose()
        with engine.begin() as conn:
            conn.execute(text(f'DROP SCHEMA {schema} CASCADE'))
    # Without the fence PostgreSQL may walk every newer job of the host while the claim holds the node lock.
    sql = ' '.join(str(query.compile(dialect=postgresql.dialect())).split())
    assert sql.startswith('WITH controls AS MATERIALIZED (SELECT')
    assert 'ORDER BY' not in sql.split(') SELECT')[0]


def _register_two_model_host(client, node='busy-host'):
    specs = [dict(id=f'lmstudio:{m}', name=m, runtime='lmstudio', runtime_model=m, capability=f'lmstudio:{m}') for m in ('a', 'b')]
    payload = {'name': node, 'mode': 'host', 'capabilities': [s['id'] for s in specs] + ['lmstudio.model_control'],
               'model_catalog': specs,
               'metrics': {'lmstudio': {'loaded_models_status': 'online', 'loaded_models': [{'name': 'a'}, {'name': 'b'}]}}}
    assert client.put(f'/api/agent/nodes/{node}', headers=AUTH, json=payload).status_code == 200


def test_manual_unload_runs_on_a_busy_host_without_a_slot(client):
    _register_two_model_host(client)
    new_job(client, model='lmstudio:a', prompt='Hi', target_node_id='busy-host')
    running = claim(client, 'busy-host')
    assert running['model'] == 'lmstudio:a'
    # The host's slot is taken by model a; model b is idle and can be cleared right away.
    unload = client.post('/api/nodes/busy-host/model-actions', json={'model': 'lmstudio:b', 'action': 'unload'})
    assert unload.status_code == 201, unload.text
    again = client.post('/api/nodes/busy-host/model-actions', json={'model': 'lmstudio:b', 'action': 'unload'})
    assert again.json()['id'] == unload.json()['id']  # asking twice keeps one request
    leased = client.post('/api/agent/nodes/busy-host/claim', headers={**AUTH, 'X-GCC-Claim': 'manual-unload'}).json()['job']
    assert leased['id'] == unload.json()['id']
    assert leased['scheduler_decision']['manual_unload'] is True
    report(client, leased, status='completed', result={'loaded': False})
    assert client.get(f"/api/jobs/{running['id']}").json()['status'] == 'running'


def test_manual_unload_of_a_model_in_use_drains_it_first(client):
    _register_two_model_host(client)
    new_job(client, model='lmstudio:a', prompt='first', target_node_id='busy-host')
    first = claim(client, 'busy-host')
    unload = client.post('/api/nodes/busy-host/model-actions', json={'model': 'lmstudio:a', 'action': 'unload'})
    assert unload.status_code == 201
    queued = new_job(client, model='lmstudio:a', prompt='second', target_node_id='busy-host')
    assert claim(client, 'busy-host') is None  # still in use: neither the unload nor new work for it
    report(client, first, status='completed')
    leased = claim(client, 'busy-host')
    assert leased['id'] == unload.json()['id']
    report(client, leased, status='completed', result={'loaded': False})
    assert claim(client, 'busy-host')['id'] == queued['id']  # the model takes work again afterwards


def test_manual_unload_is_allowed_in_maintenance(client):
    _register_two_model_host(client)
    assert client.patch('/api/nodes/busy-host/maintenance', json={'enabled': True}).status_code == 200
    assert client.post('/api/nodes/busy-host/model-actions', json={'model': 'lmstudio:a', 'action': 'load'}).status_code == 409
    unload = client.post('/api/nodes/busy-host/model-actions', json={'model': 'lmstudio:a', 'action': 'unload'})
    assert unload.status_code == 201, unload.text
    assert claim(client, 'busy-host')['id'] == unload.json()['id']


def test_model_action_validation_and_cancel_before_claim(client):
    register_host(client)
    assert client.post('/api/nodes/missing/model-actions', json={'model':'lmstudio:test','action':'load'}).status_code == 404
    assert control(client, runtime='ollama').status_code == 409
    assert client.post('/api/nodes/host/model-actions', json={'model':'lmstudio:missing','action':'load'}).status_code == 422
    created = control(client).json()
    assert client.post(f"/api/jobs/{created['id']}/cancel").json()['status'] == 'cancelled'
    assert claim(client, 'host') is None
    assert client.post(f"/api/jobs/{created['id']}/retry").status_code == 409
    client.patch('/api/nodes/host/maintenance', json={'enabled':True})
    assert control(client).status_code == 409


def test_model_action_gpu_indices_validation_and_persistence(client):
    spec = dict(id='lmstudio:test', name='test', runtime='lmstudio', runtime_model='test', capability='lmstudio:test')
    ollama_spec = dict(id='ollama:test', name='test', runtime='ollama', runtime_model='test', capability='ollama:test')
    payload = {
        'name': 'gpu-host', 'mode': 'host',
        'capabilities': [spec['id'], ollama_spec['id'], 'lmstudio.model_control', 'ollama.model_control'],
        'model_catalog': [spec, ollama_spec],
        'metrics': {
            'gpus': [{'index': 0, 'name': 'RTX 4090'}, {'index': 1, 'name': 'RTX 4090'}],
            'lmstudio': {'loaded_models_status': 'online', 'loaded_models': [], 'gpu_placement_supported': True},
            'ollama': {'loaded_models_status': 'online', 'loaded_models': [], 'gpu_placement_supported': False},
        },
    }
    assert client.put('/api/agent/nodes/gpu-host', headers=AUTH, json=payload).status_code == 200

    # Ollama rejects per-model GPU selection.
    assert client.post('/api/nodes/gpu-host/model-actions', json={'model': 'ollama:test', 'action': 'load', 'gpu_indices': [1]}).status_code == 422
    # Unload rejects GPU selection.
    assert client.post('/api/nodes/gpu-host/model-actions', json={'model': 'lmstudio:test', 'action': 'unload', 'gpu_indices': [1]}).status_code == 422
    # Out-of-range GPU index is rejected.
    assert client.post('/api/nodes/gpu-host/model-actions', json={'model': 'lmstudio:test', 'action': 'load', 'gpu_indices': [2]}).status_code == 422
    # Duplicate or empty list is rejected.
    assert client.post('/api/nodes/gpu-host/model-actions', json={'model': 'lmstudio:test', 'action': 'load', 'gpu_indices': []}).status_code == 422
    assert client.post('/api/nodes/gpu-host/model-actions', json={'model': 'lmstudio:test', 'action': 'load', 'gpu_indices': [1, 1]}).status_code == 422

    # Valid LM Studio GPU selection succeeds and persists in job parameters.
    res = client.post('/api/nodes/gpu-host/model-actions', json={'model': 'lmstudio:test', 'action': 'load', 'gpu_indices': [1], 'replace': True})
    assert res.status_code == 201, res.text
    job = res.json()
    assert job['parameters']['gpu_indices'] == [1]
    assert job['parameters']['replace'] is True
    assert 'GPU 01' in job['name']


def test_comfyui_model_actions_validation_and_claim(client):
    spec = dict(id='comfyui:s3.safetensors', name='s3.safetensors', runtime='comfyui', model_type='diffusion', runtime_model='s3.safetensors', capability='comfyui:s3.safetensors')
    payload = {
        'name': 'comfy-host', 'mode': 'host',
        'capabilities': ['comfyui.model_control'],
        'model_catalog': [spec],
        'metrics': {
            'gpus': [{'index': 0, 'name': 'RTX 4090'}, {'index': 1, 'name': 'RTX 4090'}],
            'comfyui': {'status': 'online', 'gpu_placement_supported': True},
        },
    }
    assert client.put('/api/agent/nodes/comfy-host', headers=AUTH, json=payload).status_code == 200
    # ComfyUI only allows a single GPU index per load.
    assert client.post('/api/nodes/comfy-host/model-actions', json={'model': 'comfyui:s3.safetensors', 'action': 'load', 'gpu_indices': [0, 1]}).status_code == 422
    # Valid load with single GPU index succeeds and is claimable.
    res = client.post('/api/nodes/comfy-host/model-actions', json={'model': 'comfyui:s3.safetensors', 'action': 'load', 'gpu_indices': [1]})
    assert res.status_code == 201, res.text
    leased = claim(client, 'comfy-host')
    assert leased['model'] == 'comfyui:s3.safetensors'
    assert leased['parameters']['gpu_indices'] == [1]
    report(client, leased, status='completed', result={'loaded': True})
    # Wildcard unload frees all ComfyUI cache.
    unload = client.post('/api/nodes/comfy-host/model-actions', json={'model': 'comfyui:*', 'action': 'unload'})
    assert unload.status_code == 201, unload.text


def test_comfyui_model_action_source_and_clip_type_persistence(client):
    te_spec = dict(
        id='comfyui:qwen_3_4b.safetensors',
        name='qwen_3_4b.safetensors',
        runtime='comfyui',
        model_type='text_encoder',
        runtime_model='qwen_3_4b.safetensors',
        capability='comfyui:qwen_3_4b.safetensors',
    )
    payload = {
        'name': 'single-gpu-host', 'mode': 'host',
        'capabilities': ['comfyui.model_control'],
        'model_catalog': [te_spec],
        'metrics': {
            'gpus': [{'index': 0, 'name': 'RTX 5090'}],
            'comfyui': {'status': 'online', 'gpu_placement_supported': True},
        },
    }
    assert client.put('/api/agent/nodes/single-gpu-host', headers=AUTH, json=payload).status_code == 200

    res = client.post(
        '/api/nodes/single-gpu-host/model-actions',
        json={
            'model': 'comfyui:qwen_3_4b.safetensors',
            'action': 'load',
            'gpu_indices': [0],
            'source': 'digital_KOL',
            'clip_type': 'qwen_image',
        },
    )
    assert res.status_code == 201, res.text
    job = res.json()
    assert job['source'] == 'digital_KOL'
    assert job['parameters']['clip_type'] == 'qwen_image'
    assert job['parameters']['gpu_indices'] == [0]

    leased = claim(client, 'single-gpu-host')
    assert leased['source'] == 'digital_KOL'
    assert leased['parameters']['clip_type'] == 'qwen_image'
    report(client, leased, status='completed', result={'loaded': True})

    # Blank source falls back to 'model-control'; clip_type ignored on unload.
    unload = client.post(
        '/api/nodes/single-gpu-host/model-actions',
        json={
            'model': 'comfyui:*',
            'action': 'unload',
            'source': '   ',
            'clip_type': 'qwen_image',
        },
    )
    assert unload.status_code == 201, unload.text
    unload_job = unload.json()
    assert unload_job['source'] == 'model-control'
    assert 'clip_type' not in unload_job['parameters']
    report(client, claim(client, 'single-gpu-host'), status='completed', result={'loaded': False})

    # Maintenance mode still rejects model-actions with 409.
    assert client.patch('/api/nodes/single-gpu-host/maintenance', json={'enabled': True}).status_code == 200
    blocked = client.post(
        '/api/nodes/single-gpu-host/model-actions',
        json={'model': 'comfyui:qwen_3_4b.safetensors', 'action': 'load', 'source': 'digital_KOL'},
    )
    assert blocked.status_code == 409


def test_model_aliases_persist_across_heartbeat_and_clear(client):
    register_host(client)
    res = client.patch('/api/nodes/host/model-aliases', json={'model': 'lmstudio:test', 'alias': '我的測試模型'})
    assert res.status_code == 200
    assert res.json()['model_aliases'] == {'lmstudio:test': '我的測試模型'}
    # Survives heartbeat updates
    register_host(client)
    assert client.get('/api/nodes').json()[0]['model_aliases'] == {'lmstudio:test': '我的測試模型'}
    model_entry = next(m for m in client.get('/api/models').json() if m['id'] == 'lmstudio:test')
    assert model_entry['display_name'] == '我的測試模型'
    # Clearing alias restores default
    cleared = client.patch('/api/nodes/host/model-aliases', json={'model': 'lmstudio:test', 'alias': '   '})
    assert cleared.status_code == 200
    assert cleared.json()['model_aliases'] == {}
    # Reject invalid runtime prefix
    assert client.patch('/api/nodes/host/model-aliases', json={'model': 'invalid', 'alias': 'x'}).status_code == 422


def test_model_notes_override_and_reset(client):
    register_host(client)
    res = client.patch('/api/nodes/host/model-notes', json={'model': 'comfyui:s3.safetensors', 'summary': ' 影片生成 ', 'tags': ['W4A8', ' ', 'W4A8', 'S3']})
    assert res.status_code == 200
    assert res.json()['model_notes'] == {'comfyui:s3.safetensors': {'summary': '影片生成', 'tags': ['W4A8', 'S3']}}
    # Survives heartbeat updates
    register_host(client)
    assert client.get('/api/nodes').json()[0]['model_notes']['comfyui:s3.safetensors']['summary'] == '影片生成'
    # Partial override keeps only provided fields
    partial = client.patch('/api/nodes/host/model-notes', json={'model': 'comfyui:s3.safetensors', 'tags': []})
    assert partial.json()['model_notes'] == {'comfyui:s3.safetensors': {'tags': []}}
    # Reset restores auto-derived description
    reset = client.patch('/api/nodes/host/model-notes', json={'model': 'comfyui:s3.safetensors', 'reset': True})
    assert reset.json()['model_notes'] == {}
    assert client.patch('/api/nodes/host/model-notes', json={'model': 'invalid', 'summary': 'x'}).status_code == 422
    assert client.patch('/api/nodes/host/model-notes', json={'model': 'comfyui:a', 'tags': ['x' * 41]}).status_code == 422


def test_hidden_models_batch_update_and_persistence(client):
    register_host(client)
    res = client.patch('/api/nodes/host/hidden-models', json={'hide': ['lmstudio:test', 'comfyui:s3.safetensors']})
    assert res.status_code == 200
    assert res.json()['hidden_models'] == ['comfyui:s3.safetensors', 'lmstudio:test']
    # Survives heartbeat updates and marks /api/models entry hidden
    register_host(client)
    assert client.get('/api/nodes').json()[0]['hidden_models'] == ['comfyui:s3.safetensors', 'lmstudio:test']
    model_entry = next(m for m in client.get('/api/models').json() if m['id'] == 'lmstudio:test')
    assert model_entry['hidden'] is True
    # Batch unhide restores visibility
    restored = client.patch('/api/nodes/host/hidden-models', json={'unhide': ['lmstudio:test']})
    assert restored.status_code == 200
    assert restored.json()['hidden_models'] == ['comfyui:s3.safetensors']
    model_entry2 = next(m for m in client.get('/api/models').json() if m['id'] == 'lmstudio:test')
    assert model_entry2['hidden'] is False
    # Reject invalid model IDs
    assert client.patch('/api/nodes/host/hidden-models', json={'hide': ['bad-id']}).status_code == 422


@pytest.fixture
def remote_transport(monkeypatch):
    import httpx
    from app import connections
    calls = []
    mode = {'value': 'online'}
    def respond(request):
        calls.append(request)
        assert request.method == 'GET'
        assert 'x-agent-token' not in request.headers
        if mode['value'] == 'timeout':
            raise httpx.ReadTimeout('timeout', request=request)
        if mode['value'] == 'refused':
            raise httpx.ConnectError('refused', request=request)
        if mode['value'] == 'auth':
            return httpx.Response(401)
        if mode['value'] == 'wrong':
            return httpx.Response(200, json={'error': 'Unexpected endpoint or method'})
        if mode['value'] == 'oversized':
            return httpx.Response(200, content=b'x' * 1048577)
        if mode['value'] == 'redirect':
            return httpx.Response(302, headers={'location': 'http://other'})
        if request.url.path == '/api/v1/models':
            return httpx.Response(200, json={'models': [{'key': 'remote-model', 'type': 'llm', 'loaded_instances': []}]})
        if request.url.path == '/api/tags':
            return httpx.Response(200, json={'models': [{'name': 'remote-ollama'}]})
        if request.url.path == '/v1/models':
            if request.url.port == 8000:
                return httpx.Response(200, json={'object': 'list', 'data': [{'id': 'remote-vllm', 'owned_by': 'vllm'}]})
            if request.url.port == 8080:
                return httpx.Response(200, json={'object': 'list', 'data': [{'id': 'remote-llama', 'owned_by': 'llamacpp'}]})
            return httpx.Response(404)
        if request.url.path == '/system_stats':
            return httpx.Response(200, json={'system': {}, 'devices': []})
        return httpx.Response(404)
    original = httpx.AsyncClient
    monkeypatch.setattr(connections.httpx, 'AsyncClient', lambda **kwargs: original(transport=httpx.MockTransport(respond), **kwargs))
    return calls, mode


def test_discovery_without_port_checks_runtime_apis(client, remote_transport):
    calls, _ = remote_transport
    response = client.post('/api/connections/test', json={'url': '10.8.22.92'})
    assert response.status_code == 200
    data = response.json()
    assert data['ok'] and len(data['services']) == 5
    assert {r.url.port for r in calls} == {1234, 11434, 8188, 8000, 8080}
    assert {r.url.path for r in calls} == {'/api/v1/models', '/api/tags', '/system_stats', '/v1/models'}
    assert client.get('/api/nodes').json() == []


@pytest.mark.parametrize('address', ['http://worker.test', 'https://worker.test', 'http://[::1]'])
def test_discovery_accepts_hostnames_and_ipv6(client, remote_transport, monkeypatch, address):
    if '[::1]' in address:
        monkeypatch.setenv('GCC_ALLOW_LOOPBACK_CONNECTIONS', 'true')
    response = client.post('/api/connections/test', json={'url': address})
    assert response.json()['ok']


@pytest.mark.parametrize('url', ['http://127.0.0.1', 'http://[::1]', 'http://localhost', 'http://169.254.169.254'])
def test_discovery_rejects_loopback_when_disabled_and_cloud_metadata(client, monkeypatch, url):
    monkeypatch.setenv('GCC_ALLOW_LOOPBACK_CONNECTIONS', 'false')
    assert client.post('/api/connections/test', json={'url': url}).status_code == 422


def test_discovery_explicit_custom_port(client, remote_transport):
    calls, _ = remote_transport
    assert client.post('/api/connections/test', json={'url': 'http://worker.test:4567'}).json()['ok']
    assert {r.url.port for r in calls} == {4567}


@pytest.mark.parametrize('scenario', ['timeout', 'refused', 'auth', 'wrong', 'oversized', 'redirect'])
def test_discovery_failure_never_adds_host(client, remote_transport, scenario):
    _, mode = remote_transport
    mode['value'] = scenario
    data = client.post('/api/connections/test', json={'url': 'worker.test'}).json()
    assert data['ok'] is False and len(data['checks']) == 5
    assert all(c.get('reason') for c in data['checks'])
    assert client.post('/api/connections', json={'name': 'remote', 'url': 'worker.test'}).status_code == 422
    assert client.get('/api/nodes').json() == []


def test_ssh_setup_registers_host_without_services(client, remote_transport):
    from app.models import Node
    from app.remote_connections import worker_environment
    from app.runtime_autostart import plan_remote_starts
    _, mode = remote_transport
    mode['value'] = 'refused'
    port_given = client.post('/api/connections', json={'name': 'z890', 'url': 'worker.test:1234', 'ssh_setup': True})
    assert port_given.status_code == 422
    result = client.post('/api/connections', json={'name': 'z890', 'url': 'worker.test', 'ssh_setup': True})
    assert result.status_code == 201, result.text
    saved = result.json()
    assert saved['connection_host'] == 'worker.test'
    assert saved['connection_services'] == {}
    assert saved['status'] == 'offline'
    with app_db.Session() as db:
        node = db.get(Node, 'z890')
        assert node.default_runtime == 'lmstudio' and node.runtime_autostart
        env = worker_environment(node)
    # Without registered services the worker probes the host's default runtime ports.
    assert env['LMSTUDIO_URL'] == 'http://worker.test:1234'
    # Once SSH is paired and the worker reports in, autostart starts and registers LM Studio.
    from datetime import datetime, timedelta, timezone
    now = datetime.now(timezone.utc)
    plans = plan_remote_starts([{
        'id': 'z890', 'connection_host': 'worker.test', 'connection_services': {},
        'default_runtime': 'lmstudio', 'runtime_autostart': True, 'maintenance': False,
        'metrics': {}, 'last_seen': now, 'ssh_connected': True,
    }], now - timedelta(seconds=20))
    assert plans == [{'node_id': 'z890', 'host': 'worker.test', 'runtime': 'lmstudio', 'port': 1234, 'bind': '0.0.0.0',
                      'register_url': 'http://worker.test:1234'}]


def test_rediscover_adds_new_services_and_keeps_known_ones(client, remote_transport):
    from app.models import Node
    _, mode = remote_transport
    mode['value'] = 'refused'
    assert client.post('/api/connections', json={'name': 'z890', 'url': 'worker.test', 'ssh_setup': True}).status_code == 201
    with app_db.Session.begin() as db:
        db.get(Node, 'z890').connection_services = {'llamacpp': 'http://worker.test:8080'}
    # Nothing reachable: known services stay.
    res = client.post('/api/nodes/z890/connections/rediscover')
    assert res.status_code == 200, res.text
    assert res.json()['added'] == [] and res.json()['node']['connection_services'] == {'llamacpp': 'http://worker.test:8080'}
    # ComfyUI and the others came up later: they are added, llama.cpp keeps its URL.
    mode['value'] = 'online'
    res = client.post('/api/nodes/z890/connections/rediscover').json()
    assert res['added'] == ['comfyui', 'lmstudio', 'ollama', 'vllm']
    assert res['node']['connection_services']['comfyui'] == 'http://worker.test:8188'
    assert res['node']['connection_services']['llamacpp'] == 'http://worker.test:8080'
    assert client.post('/api/nodes/missing/connections/rediscover').status_code == 404


def test_retest_probes_registered_services_without_unlock(client, remote_transport):
    _, mode = remote_transport
    mode['value'] = 'refused'
    assert client.post('/api/connections', json={'name': 'retest', 'url': 'worker.test', 'password': 'host-pass', 'ssh_setup': True}).status_code == 201
    from app.models import Node
    with app_db.Session.begin() as db:
        db.get(Node, 'retest').connection_services = {'llamacpp': 'http://worker.test:8080'}
    # Password-protected, still locked: a retest changes nothing, so it needs no unlock.
    res = client.post('/api/nodes/retest/connections/retest')
    assert res.status_code == 200, res.text
    body = res.json()
    assert body['reachable'] is False and body['ssh'] == {'attempted': False, 'connected': False, 'code': None}
    mode['value'] = 'online'
    body = client.post('/api/nodes/retest/connections/retest').json()
    assert body['reachable'] is True and [c['provider'] for c in body['checks']] == ['llamacpp']
    assert client.post('/api/nodes/missing/connections/retest').status_code == 404


def test_rediscover_requires_unlock_on_protected_host(client, remote_transport):
    assert client.post('/api/connections', json={'name': 'locked', 'url': 'worker.test', 'password': 'host-pass'}).status_code == 201
    res = client.post('/api/nodes/locked/connections/rediscover')
    assert res.status_code == 403 and res.headers.get('X-Host-Auth-Required') == 'true'


def test_remove_host_keeps_history_and_blocks_stale_worker(client, remote_transport):
    assert client.post('/api/connections', json={'name': 'gone', 'url': '10.8.57.79'}).status_code == 201
    with app_db.Session.begin() as db:
        done = Job(name='old', source='test', status='succeeded', node_id='gone')
        db.add(done)
        db.flush()
        done_id = done.id
    res = client.delete('/api/nodes/gone')
    assert res.status_code == 200, res.text
    assert 'gone' not in {n['id'] for n in client.get('/api/nodes').json()}
    with app_db.Session() as db:
        assert db.get(Job, done_id).node_id is None
    heartbeat = {'name': 'gone', 'mode': 'host', 'capabilities': [], 'metrics': {'remote': True}}
    late = client.put('/api/agent/nodes/gone', headers={**AUTH, 'X-Remote-Host': '10.8.57.79'}, json=heartbeat)
    assert late.status_code == 410
    assert 'gone' not in {n['id'] for n in client.get('/api/nodes').json()}
    assert client.delete('/api/nodes/gone').status_code == 404


def test_remove_host_refuses_active_work_and_locked_host(client, remote_transport):
    assert client.post('/api/connections', json={'name': 'busy', 'url': '10.8.57.80'}).status_code == 201
    with app_db.Session.begin() as db:
        db.add(Job(name='live', source='test', status='running', node_id='busy'))
    assert client.delete('/api/nodes/busy').status_code == 409
    assert client.post('/api/connections', json={'name': 'locked-rm', 'url': '10.8.57.81', 'password': 'host-pass'}).status_code == 201
    res = client.delete('/api/nodes/locked-rm')
    assert res.status_code == 403 and res.headers.get('X-Host-Auth-Required') == 'true'


@pytest.mark.parametrize('url', ['file:///etc/passwd', 'ftp://host', 'http://user:secret@host', 'http://host/path', 'http://host?token=secret', 'http://host/#fragment', 'http://host:99999'])
def test_discovery_rejects_invalid_origin(client, url):
    assert client.post('/api/connections/test', json={'url': url}).status_code == 422


def test_remote_address_update_preserves_host_and_rejects_stale_worker(client, remote_transport):
    from app.models import Node

    assert client.post('/api/connections', json={
        'name': 'moving-host', 'url': '10.8.22.92',
    }).status_code == 201
    assert client.patch('/api/nodes/moving-host/name', json={'name': 'Lab GPU'}).status_code == 200
    with app_db.Session.begin() as db:
        node = db.get(Node, 'moving-host')
        node.connection_services = {'lmstudio': 'https://10.8.22.92:4321'}
        node.ssh_username, node.ssh_port, node.ssh_auto_connect = 'gpu', 2222, True

    heartbeat = {'name': 'moving-host', 'mode': 'host', 'capabilities': ['lmstudio:remote'],
                 'metrics': {'remote': True, 'lmstudio': {'status': 'online'}}}
    old_headers = {**AUTH, 'X-Remote-Host': '10.8.22.92'}
    assert client.put('/api/agent/nodes/moving-host', headers=old_headers, json=heartbeat).status_code == 200
    update = client.patch('/api/nodes/moving-host/connections/address', json={'address': '2001:db8::12'})
    assert update.status_code == 200, update.text
    saved = update.json()
    assert saved['id'] == 'moving-host'
    assert saved['name'] == 'Lab GPU'
    assert saved['connection_host'] == '2001:db8::12'
    assert saved['connection_services'] == {'lmstudio': 'https://[2001:db8::12]:4321'}
    assert saved['status'] == 'offline'
    assert saved['capabilities'] == []
    assert saved['ssh_telemetry']['port'] == 2222
    assert saved['ssh_telemetry']['auto_connect']
    assert client.put('/api/agent/nodes/moving-host', headers=old_headers, json=heartbeat).status_code == 409
    assert client.put('/api/agent/nodes/moving-host', headers=AUTH, json=heartbeat).status_code == 409
    new_headers = {**AUTH, 'X-Remote-Host': '2001:db8::12'}
    assert client.post('/api/agent/nodes/moving-host/claim', headers=new_headers).json()['job'] is None
    assert client.put('/api/agent/nodes/moving-host', headers=new_headers, json=heartbeat).status_code == 200
    assert client.post('/api/agent/nodes/moving-host/claim', headers=old_headers).json()['job'] is None
    assert client.get('/api/nodes').json()[0]['status'] == 'online'


def test_remote_address_update_checks_password_duplicates_and_active_jobs(client, remote_transport):
    from app.models import Node

    for name, address in [('protected', '10.8.22.92'), ('other', '10.8.22.93')]:
        body = {'name': name, 'url': address}
        if name == 'protected':
            body['password'] = 'test-password'
        assert client.post('/api/connections', json=body).status_code == 201

    path = '/api/nodes/protected/connections/address'
    valid_password = {'operation_password': 'test-password'}
    assert client.patch(path, json={'address': '10.8.22.94'}).status_code == 403
    assert client.patch(path, json={'address': '10.8.22.94:1234', **valid_password}).status_code == 422
    assert client.patch(path, json={'address': '10.8.22.93', **valid_password}).status_code == 409
    active = new_job(client, steps=5)
    with app_db.Session.begin() as db:
        job = db.get(Job, active['id'])
        job.node_id, job.status = 'protected', 'unknown'
    blocked = client.patch(path, json={'address': '10.8.22.94', **valid_password})
    assert blocked.status_code == 409
    assert blocked.json()['code'] == 'host_address_busy'
    with app_db.Session.begin() as db:
        assert db.get(Node, 'protected').connection_host == '10.8.22.92'
        db.get(Job, active['id']).status = 'completed'
    saved = client.patch(path, json={'address': 'gpu-lab.test', **valid_password})
    assert saved.status_code == 200, saved.text
    assert saved.json()['connection_host'] == 'gpu-lab.test'



def test_add_remote_connection_persists_and_uses_central_slot(client, remote_transport):
    from app.remote_connections import worker_environment
    from app.models import Node
    result = client.post('/api/connections', json={'name': 'emily-pc', 'url': '10.8.22.92'})
    assert result.status_code == 201, result.text
    saved = result.json()
    assert saved['connection_host'] == '10.8.22.92'
    assert saved['connection_services']['lmstudio'] == 'http://10.8.22.92:1234'
    assert saved['status'] == 'offline'  # No invented successful heartbeat.
    assert client.post('/api/connections', json={'name': 'emily-pc', 'url': 'other-host'}).status_code == 409
    assert client.post('/api/connections', json={'name': 'another-name', 'url': 'http://10.8.22.92:1234'}).status_code == 409
    with app_db.Session() as db:
        env = worker_environment(db.get(Node, 'emily-pc'))
    assert env['LMSTUDIO_URL'] == 'http://10.8.22.92:1234'
    assert 'LMSTUDIO_API_TOKEN' not in env
    assert env['NODE_ID'] == 'emily-pc'
    spec = {'id': 'lmstudio:remote', 'name': 'remote', 'runtime': 'lmstudio', 'runtime_model': 'remote', 'capability': 'lmstudio:remote'}
    heartbeat = {'name': 'emily-pc', 'mode': 'host', 'capabilities': ['lmstudio:remote', 'lmstudio.model_control'],
                 'model_catalog': [spec], 'metrics': {'remote': True, 'gpus': [], 'lmstudio': {'status': 'online', 'loaded_models_status': 'online', 'loaded_models': []}}}
    assert client.put('/api/agent/nodes/emily-pc', headers=AUTH, json=heartbeat).status_code == 200
    assert client.get('/api/nodes').json()[0]['status'] == 'online'
    first = new_job(client, model='lmstudio:remote', prompt='hello')
    new_job(client, model='lmstudio:remote', prompt='hello')
    leased = claim(client, 'emily-pc')
    assert leased['id'] == first['id']
    assert claim(client, 'emily-pc') is None
    report(client, leased, status='completed', result={'simulated': False, 'text': 'hello'})
    assert claim(client, 'emily-pc') is not None
    heartbeat['metrics']['lmstudio']['status'] = 'offline'
    heartbeat['capabilities'] = []
    client.put('/api/agent/nodes/emily-pc', headers=AUTH, json=heartbeat)
    assert client.get('/api/nodes').json()[0]['status'] == 'offline'


def test_add_remote_host_with_password_protects_model_actions(client, remote_transport):
    # Short or blank passwords are rejected when adding a host.
    assert client.post('/api/connections', json={'name': 'pw-host', 'url': '10.8.22.99', 'password': '123'}).status_code == 422
    assert client.post('/api/connections', json={'name': 'pw-host', 'url': '10.8.22.99', 'password': '    '}).status_code == 422

    created = client.post('/api/connections', json={'name': 'pw-host', 'url': '10.8.22.99', 'password': 'secret-pass'})
    assert created.status_code == 201, created.text
    saved = created.json()
    assert saved['auth_required'] is True
    assert saved['auth_unlocked'] is False
    assert 'auth_password_hash' not in saved
    assert 'auth_version' not in saved

    spec = {'id': 'lmstudio:remote', 'name': 'remote', 'runtime': 'lmstudio', 'runtime_model': 'remote', 'capability': 'lmstudio:remote'}
    heartbeat = {'name': 'pw-host', 'mode': 'host', 'capabilities': ['lmstudio:remote', 'lmstudio.model_control'],
                 'model_catalog': [spec], 'metrics': {'remote': True, 'gpus': [], 'lmstudio': {'status': 'online', 'loaded_models_status': 'online', 'loaded_models': []}}}
    assert client.put('/api/agent/nodes/pw-host', headers=AUTH, json=heartbeat).status_code == 200

    # Regular inference job does not require unlocking.
    inf = new_job(client, model='lmstudio:remote', prompt='hello')
    assert inf['status'] == 'queued'
    # Cancel queued inference so slot is free for model actions.
    assert client.post(f"/api/jobs/{inf['id']}/cancel").status_code == 200

    # Model action is blocked until unlocked.
    blocked = client.post('/api/nodes/pw-host/model-actions', json={'model': 'lmstudio:remote', 'action': 'load'})
    assert blocked.status_code == 403
    assert blocked.headers.get('x-host-auth-required') == 'true'

    # Wrong password rejected.
    assert client.post('/api/nodes/pw-host/auth/unlock', json={'password': 'wrong'}).status_code == 401

    # Correct password unlocks session via cookie and returns token.
    unlocked = client.post('/api/nodes/pw-host/auth/unlock', json={'password': 'secret-pass'})
    assert unlocked.status_code == 200, unlocked.text
    payload = unlocked.json()
    assert payload['unlocked'] is True
    assert payload['auth_required'] is True
    assert payload['expires_at']
    assert payload['token']

    node_state = client.get('/api/nodes').json()[0]
    assert node_state['auth_required'] is True
    assert node_state['auth_unlocked'] is True
    assert node_state['auth_unlock_expires_at']

    # Model action succeeds via cookie.
    ok_job = client.post('/api/nodes/pw-host/model-actions', json={'model': 'lmstudio:remote', 'action': 'load'})
    assert ok_job.status_code == 201, ok_job.text
    assert client.post(f"/api/jobs/{ok_job.json()['id']}/cancel").status_code == 200

    # Locking revokes cookie; explicit token still works until password rotates, cookie fails.
    locked = client.post('/api/nodes/pw-host/auth/lock')
    assert locked.status_code == 200
    assert locked.json()['unlocked'] is False
    assert client.get('/api/nodes').json()[0]['auth_unlocked'] is False
    assert client.post('/api/nodes/pw-host/model-actions', json={'model': 'lmstudio:remote', 'action': 'load'}).status_code == 403

    # Header token works for non-cookie callers.
    header_job = client.post(
        '/api/nodes/pw-host/model-actions',
        headers={'X-Host-Auth-Token': payload['token']},
        json={'model': 'lmstudio:remote', 'action': 'load'},
    )
    assert header_job.status_code == 201, header_job.text


def test_remember_browser_keeps_unlock_after_api_token_expires(client, remote_transport, monkeypatch):
    from types import SimpleNamespace
    import time

    monkeypatch.setenv('HOST_AUTH_TTL_SECONDS', '60')
    assert client.post('/api/connections', json={
        'name': 'remember-host', 'url': 'host', 'password': 'host-pass',
    }).status_code == 201
    path = '/api/nodes/remember-host/auth'
    response = client.post(path + '/unlock', json={'password': 'host-pass', 'remember_browser': True})
    assert response.status_code == 200
    assert response.json()['ttl_seconds'] == 60
    assert 'HttpOnly' in response.headers['set-cookie']
    assert 'Max-Age=3153' in response.headers['set-cookie']

    monkeypatch.setattr(host_auth, 'time', SimpleNamespace(time=lambda: time.time() + 120, monotonic=time.monotonic))
    assert client.get('/api/nodes').json()[0]['auth_unlocked']
    assert client.post(path + '/lock').status_code == 200
    assert not client.get('/api/nodes').json()[0]['auth_unlocked']

    assert client.post(path + '/unlock', json={'password': 'host-pass', 'remember_browser': True}).status_code == 200
    assert client.post('/api/auth/logout').status_code == 200
    assert not client.get('/api/nodes').json()[0]['auth_unlocked']


def test_local_host_password_lifecycle_heartbeat_and_rotation(client):
    register(client, 'demo-node')
    assert client.patch('/api/nodes/demo-node/auth/password', json={'new_password': 'demo-pass'}).status_code == 422

    register_host(client, 'local-host')
    # Unprotected host allows model actions directly.
    first = control(client, 'local-host')
    assert first.status_code == 201
    assert client.post(f"/api/jobs/{first.json()['id']}/cancel").status_code == 200

    # Set password on existing local host.
    set_pw = client.patch('/api/nodes/local-host/auth/password', json={'new_password': 'alpha-pass'})
    assert set_pw.status_code == 200, set_pw.text
    assert set_pw.json()['auth_required'] is True
    assert set_pw.json()['auth_unlocked'] is False

    # Password survives subsequent heartbeats.
    register_host(client, 'local-host')
    local_node = next(n for n in client.get('/api/nodes').json() if n['id'] == 'local-host')
    assert local_node['auth_required'] is True
    assert control(client, 'local-host').status_code == 403

    # Unlock and grab token.
    unlock = client.post('/api/nodes/local-host/auth/unlock', json={'password': 'alpha-pass'})
    assert unlock.status_code == 200
    old_token = unlock.json()['token']

    # Changing password requires current password.
    assert client.patch('/api/nodes/local-host/auth/password', json={'new_password': 'beta-pass'}).status_code == 401
    assert client.patch('/api/nodes/local-host/auth/password', json={'current_password': 'wrong', 'new_password': 'beta-pass'}).status_code == 401

    # Rotating password invalidates both cookie and previously issued token.
    rotated = client.patch('/api/nodes/local-host/auth/password', json={'current_password': 'alpha-pass', 'new_password': 'beta-pass'})
    assert rotated.status_code == 200
    assert rotated.json()['auth_unlocked'] is False
    assert control(client, 'local-host').status_code == 403
    assert client.post(
        '/api/nodes/local-host/model-actions',
        headers={'X-Host-Auth-Token': old_token},
        json={'model': 'lmstudio:test', 'action': 'load'},
    ).status_code == 403

    # Old password fails; new password succeeds.
    assert client.post('/api/nodes/local-host/auth/unlock', json={'password': 'alpha-pass'}).status_code == 401
    assert client.post('/api/nodes/local-host/auth/unlock', json={'password': 'beta-pass'}).status_code == 200
    loaded = control(client, 'local-host')
    assert loaded.status_code == 201
    assert client.post(f"/api/jobs/{loaded.json()['id']}/cancel").status_code == 200

    # Removing password requires current password and restores direct actions.
    assert client.patch('/api/nodes/local-host/auth/password', json={'current_password': 'wrong', 'new_password': ''}).status_code == 401
    cleared = client.patch('/api/nodes/local-host/auth/password', json={'current_password': 'beta-pass', 'new_password': ''})
    assert cleared.status_code == 200
    assert cleared.json()['auth_required'] is False
    assert control(client, 'local-host').status_code == 201


def test_per_host_unlock_isolation_and_rate_limit(client):
    register_host(client, 'host-a')
    register_host(client, 'host-b')
    assert client.patch('/api/nodes/host-a/auth/password', json={'new_password': 'pass-aaaa'}).status_code == 200
    assert client.patch('/api/nodes/host-b/auth/password', json={'new_password': 'pass-bbbb'}).status_code == 200

    assert client.post('/api/nodes/host-a/auth/unlock', json={'password': 'pass-aaaa'}).status_code == 200
    assert control(client, 'host-a').status_code == 201
    assert control(client, 'host-b').status_code == 403

    assert client.post('/api/nodes/host-b/auth/unlock', json={'password': 'pass-bbbb'}).status_code == 200
    assert client.post('/api/nodes/host-a/auth/lock').status_code == 200
    nodes_by_id = {n['id']: n for n in client.get('/api/nodes').json()}
    assert nodes_by_id['host-a']['auth_unlocked'] is False
    assert nodes_by_id['host-b']['auth_unlocked'] is True

    # 5 consecutive failures trigger rate limit on host-a only.
    for _ in range(5):
        assert client.post('/api/nodes/host-a/auth/unlock', json={'password': 'wrong-pw'}).status_code == 401
    assert client.post('/api/nodes/host-a/auth/unlock', json={'password': 'pass-aaaa'}).status_code == 429
    # Host B is unaffected.
    assert client.post('/api/nodes/host-b/auth/unlock', json={'password': 'pass-bbbb'}).status_code == 200


def test_inference_job_persists_lmstudio_sampling_parameters_and_retry(client):
    register_host(client, 'lms-host', runtime='lmstudio')
    res = client.post('/api/jobs', json={
        'name': 'Tuned LM Studio job',
        'model': 'lmstudio:test',
        'prompt': 'Write a haiku about GPUs.',
        'system_prompt': 'You are a poet.',
        'max_tokens': 4096,
        'temperature': 0.8,
        'top_p': 0.92,
        'top_k': 50,
        'min_p': 0.05,
        'repeat_penalty': 1.15,
        'presence_penalty': 0.1,
        'frequency_penalty': -0.1,
        'seed': 1337,
        'stop': ['---', 'END'],
        'num_ctx': 8192,
        'reasoning_effort': 'medium',
    })
    assert res.status_code == 201, res.text
    job = res.json()
    params = job['parameters']
    assert params['system_prompt'] == 'You are a poet.'
    assert params['max_tokens'] == 4096
    assert params['temperature'] == 0.8
    assert params['top_p'] == 0.92
    assert params['top_k'] == 50
    assert params['min_p'] == 0.05
    assert params['repeat_penalty'] == 1.15
    assert params['presence_penalty'] == 0.1
    assert params['frequency_penalty'] == -0.1
    assert params['seed'] == 1337
    assert params['stop'] == ['---', 'END']
    assert params['num_ctx'] == 8192
    assert params['reasoning_effort'] == 'medium'

    leased = claim(client, 'lms-host')
    assert leased['parameters'] == params
    report(client, leased, status='failed', message='Test failure')
    retried = client.post(f"/api/jobs/{job['id']}/retry")
    assert retried.status_code == 201
    assert retried.json()['parameters'] == params


def test_lmstudio_model_action_load_config_validation_and_persistence(client):
    register_host(client, 'lms-host', runtime='lmstudio')
    register_host(client, 'oll-host', runtime='ollama')

    # Ollama rejects LM Studio load_config.
    assert client.post('/api/nodes/oll-host/model-actions', json={
        'model': 'ollama:test',
        'action': 'load',
        'load_config': {'context_length': 8192},
    }).status_code == 422

    # Unload rejects load_config.
    assert client.post('/api/nodes/lms-host/model-actions', json={
        'model': 'lmstudio:test',
        'action': 'unload',
        'load_config': {'context_length': 8192},
    }).status_code == 422

    # Valid LM Studio load_config persists into job parameters.
    res = client.post('/api/nodes/lms-host/model-actions', json={
        'model': 'lmstudio:test',
        'action': 'load',
        'replace': True,
        'load_config': {
            'context_length': 16384,
            'gpu_offload_ratio': 0.8,
            'eval_batch_size': 512,
            'flash_attention': True,
            'offload_kv_cache_to_gpu': True,
            'kv_cache_quantization': 'q8_0',
            'keep_model_in_memory': False,
            'try_mmap': True,
            'seed': 7,
        },
    })
    assert res.status_code == 201, res.text
    job = res.json()
    assert 'ctx 16384' in job['name']
    assert job['parameters']['load_config'] == {
        'context_length': 16384,
        'gpu_offload_ratio': 0.8,
        'eval_batch_size': 512,
        'flash_attention': True,
        'offload_kv_cache_to_gpu': True,
        'kv_cache_quantization': 'q8_0',
        'keep_model_in_memory': False,
        'try_mmap': True,
        'seed': 7,
    }


def test_comfyui_inference_job_and_load_options_via_central_api(client):
    diff_spec = dict(
        id='comfyui:minimax_img.safetensors',
        name='minimax_img.safetensors',
        runtime='comfyui',
        model_type='diffusion',
        runtime_model='minimax_img.safetensors',
        capability='comfyui:minimax_img.safetensors',
    )
    te_spec = dict(
        id='comfyui:qwen3vl.safetensors',
        name='qwen3vl.safetensors',
        runtime='comfyui',
        model_type='text_encoder',
        runtime_model='qwen3vl.safetensors',
        capability='comfyui:qwen3vl.safetensors',
    )
    payload = {
        'name': 'comfy-host', 'mode': 'host',
        'capabilities': ['comfyui.model_control', 'comfyui.workflow', 'comfyui.txt2img', diff_spec['id']],
        'model_catalog': [diff_spec, te_spec],
        'metrics': {
            'gpus': [{'index': 0, 'name': 'RTX 5090'}],
            'comfyui': {'status': 'online', 'gpu_placement_supported': True},
        },
    }
    assert client.put('/api/agent/nodes/comfy-host', headers=AUTH, json=payload).status_code == 200

    # Text encoder cannot be used directly as txt2img job.
    assert client.post('/api/jobs', json={
        'name': 'Bad comfy',
        'model': te_spec['id'],
        'prompt': 'a cat',
    }).status_code == 422

    # ComfyUI diffusion image generation with full parameters works through POST /api/jobs.
    res = client.post('/api/jobs', json={
        'name': 'Comfy Diffusion Gen',
        'model': diff_spec['id'],
        'prompt': 'sunset over mountains',
        'negative_prompt': 'blurry',
        'width': 1280,
        'height': 720,
        'steps': 4,
        'cfg': 1.5,
        'sampler_name': 'euler',
        'scheduler': 'simple',
        'denoise': 0.9,
        'batch_size': 2,
        'seed': 42,
        'weight_dtype': 'fp8_e4m3fn',
        'clip_name': 'qwen3vl.safetensors',
        'clip_type': 'minimax',
        'vae_name': 'minimax_image_vae.safetensors',
        'lora_name': 'turbo.safetensors',
        'lora_strength_model': 1.0,
        'lora_strength_clip': 0.8,
        'gpu_index': 0,
    })
    assert res.status_code == 201, res.text
    job = res.json()
    p = job['parameters']
    assert p['task_type'] == 'image_generate'
    assert p['model_type'] == 'diffusion'
    assert p['width'] == 1280 and p['height'] == 720
    assert p['steps'] == 4 and p['cfg'] == 1.5
    assert p['weight_dtype'] == 'fp8_e4m3fn'
    assert p['clip_name'] == 'qwen3vl.safetensors'
    assert p['vae_name'] == 'minimax_image_vae.safetensors'
    assert p['lora_name'] == 'turbo.safetensors'

    leased = claim(client, 'comfy-host')
    assert leased['id'] == job['id']
    report(client, leased, status='completed', result={'images': []})

    # ComfyUI custom workflow job via POST /api/jobs.
    wf_res = client.post('/api/jobs', json={
        'name': 'Custom Comfy WF',
        'model': 'comfyui:workflow',
        'workflow': {'6': {'class_type': 'KSampler', 'inputs': {'seed': 1, 'steps': 10}}},
        'overrides': {'6': {'seed': 99}},
    })
    assert wf_res.status_code == 201, wf_res.text
    assert wf_res.json()['parameters']['task_type'] == 'comfy_workflow'
    wf_leased = claim(client, 'comfy-host')
    report(client, wf_leased, status='completed', result={'images': []})

    # ComfyUI model-action accepts weight_dtype and clip_device.
    load_res = client.post('/api/nodes/comfy-host/model-actions', json={
        'model': diff_spec['id'],
        'action': 'load',
        'weight_dtype': 'fp8_e4m3fn_fast',
    })
    assert load_res.status_code == 201, load_res.text
    assert load_res.json()['parameters']['weight_dtype'] == 'fp8_e4m3fn_fast'
    assert 'fp8_e4m3fn_fast' in load_res.json()['name']


def test_cancel_unknown_job_immediately_releases_slot(client):
    register(client)
    new_job(client)
    job = claim(client)
    report(client, job)
    with app_db.Session.begin() as db:
        db.get(Job, job['id']).lease_until = now() - timedelta(seconds=60)
    main.reconcile()
    assert client.get(f"/api/jobs/{job['id']}").json()['status'] == 'unknown'
    next_job = new_job(client)
    assert claim(client) is None

    cancelled = client.post(f"/api/jobs/{job['id']}/cancel")
    assert cancelled.status_code == 200
    assert cancelled.json()['status'] == 'cancelled'
    assert cancelled.json()['finished_at'] is not None

    # A subsequent reconcile must not flip it back to unknown, and the slot is free.
    main.reconcile()
    assert client.get(f"/api/jobs/{job['id']}").json()['status'] == 'cancelled'
    claimed = claim(client)
    assert claimed is not None and claimed['id'] == next_job['id']


def test_reconcile_auto_resolves_stale_unknown_job_and_frees_slot(client):
    register(client)
    new_job(client)
    job = claim(client)
    report(client, job)
    with app_db.Session.begin() as db:
        db.get(Job, job['id']).lease_until = now() - timedelta(seconds=60)
    main.reconcile()
    assert client.get(f"/api/jobs/{job['id']}").json()['status'] == 'unknown'

    # Once lease has been expired past GCC_UNKNOWN_STALE_SECONDS (default 300s) and node is online,
    # reconcile automatically closes the dead unknown job so the node is not permanently deadlocked.
    with app_db.Session.begin() as db:
        db.get(Job, job['id']).lease_until = now() - timedelta(seconds=400)
    register(client)  # keep node online
    main.reconcile()
    resolved = client.get(f"/api/jobs/{job['id']}").json()
    assert resolved['status'] == 'failed'
    assert resolved['finished_at'] is not None
    next_job = new_job(client)
    claimed = claim(client)
    assert claimed is not None and claimed['id'] == next_job['id']


def _gpu_sample(db, at, util, power, node='test-node'):
    from app.models import HardwareSample
    db.add(HardwareSample(node_id=node, node_name=node, recorded_at=at, gpu_count=1,
                          avg_gpu_util=util, max_gpu_util=util, total_power_w=power,
                          per_gpu=[{'index': 0, 'utilization': util, 'power_w': power}]))


def _timed_out_inference(client, *, phase='generating', idle_power=20.0):
    """A running LLM inference that timed out at t-20s on a GPU idling at 20W and working at 80W."""
    register(client)
    new_job(client)
    job = claim(client)
    ts = now()
    with app_db.Session.begin() as db:
        row = db.get(Job, job['id'])
        row.model = 'lmstudio:qwen'
        row.started_at = ts - timedelta(seconds=200)
        for i in range(70):  # yesterday's idle baseline
            _gpu_sample(db, ts - timedelta(hours=2, seconds=4 * i), 0.0, 20.0)
        for i in range(10):  # generating
            _gpu_sample(db, ts - timedelta(seconds=150 - 10 * i), 10.0, 82.0)
    assert report(client, job, runtime_state={'phase': phase, 'text': 'partial'}).status_code == 200
    with app_db.Session.begin() as db:
        from app.models import Event
        for event in db.query(Event).filter(Event.job_id == job['id']):
            event.created_at = ts - timedelta(seconds=40)
    assert report(client, job, status='unknown', message='LM Studio 超過執行時間，保留工作槽。').json()['status'] == 'unknown'
    with app_db.Session.begin() as db:
        from app.models import Event
        latest = db.query(Event).filter(Event.job_id == job['id']).order_by(Event.id.desc()).first()
        latest.created_at = ts - timedelta(seconds=20)
        for seconds in (14, 9, 4):
            _gpu_sample(db, ts - timedelta(seconds=seconds), 0.0, idle_power)
    return job


def test_reconcile_releases_unknown_inference_when_gpu_telemetry_is_idle(client):
    job = _timed_out_inference(client)
    main.reconcile()
    resolved = client.get(f"/api/jobs/{job['id']}").json()
    assert resolved['status'] == 'failed', resolved
    assert '遙測確認推論停止' in resolved['error'] and '82W' in resolved['error']
    assert resolved['finished_at'] is not None
    next_job = new_job(client)
    assert claim(client)['id'] == next_job['id']


@pytest.mark.parametrize('case', ['still_drawing_power', 'loading_phase', 'disabled'])
def test_reconcile_keeps_unknown_inference_without_idle_proof(client, monkeypatch, case):
    if case == 'disabled':
        monkeypatch.setenv('GCC_UNKNOWN_IDLE_RELEASE', 'false')
    job = _timed_out_inference(
        client,
        phase='loading' if case == 'loading_phase' else 'generating',
        idle_power=62.0 if case == 'still_drawing_power' else 20.0,
    )
    main.reconcile()
    assert client.get(f"/api/jobs/{job['id']}").json()['status'] == 'unknown'


def test_list_jobs_orders_running_before_queued_and_history(client):
    register(client)
    running_job = new_job(client, name='Running older')
    claimed = claim(client)
    assert claimed is not None and claimed['id'] == running_job['id']

    queued_low = new_job(client, name='Queued low', priority=0)
    queued_high = new_job(client, name='Queued high', priority=5)
    cancelled_newest = new_job(client, name='Cancelled newest')
    assert client.post(f"/api/jobs/{cancelled_newest['id']}/cancel").status_code == 200

    rows = client.get('/api/jobs').json()
    ids = [r['id'] for r in rows]
    assert ids[:4] == [
        running_job['id'],
        queued_high['id'],
        queued_low['id'],
        cancelled_newest['id'],
    ]


def test_remote_scan_without_agent_and_no_heartbeat_duplicates(client, monkeypatch):
    import json
    from app import db, ssh_setup
    from app.models import HardwareSample, Node, PowerSample
    from unittest.mock import MagicMock

    transport = MagicMock()
    monkeypatch.setattr(ssh_setup.ssh_runtime, 'active_transport', lambda host: transport)
    with app_db.Session.begin() as session:
        for host in ('one', 'two'):
            session.add(Node(id=host, name=host, mode='host', connection_host=host,
                             metrics={'remote': True, 'gpus': []}))
    hardware = {'cpu': 'CPU', 'cpu_percent': 23, 'disk_percent': 43,
                'gpus': [{'name': 'GPU', 'index': 0, 'power_w': 45, 'fan_speed_pct': 35}]}
    for host in ('one', 'two'):
        ssh_setup.update_inventory(host, dict(hardware=hardware, units=[], other_models={}), None)
    monkeypatch.setattr(ssh_setup, 'run', lambda *a, **kw: [json.dumps(hardware)])
    ssh_setup.refresh_hardware('one')
    for _ in range(2):
        response = client.put('/api/agent/nodes/one', headers=AUTH, json={
            'name': 'one', 'mode': 'host', 'metrics': {'remote': True, 'gpus': []}})
        assert response.status_code == 200
    nodes = client.get('/api/nodes').json()
    assert all(n['metrics']['gpus'][0]['fan_speed_pct'] == 35 for n in nodes)
    analytics = client.get('/api/hardware/analytics').json()
    assert {h['node_id'] for h in analytics['host_profiles']} == {'one', 'two'}
    ssh_setup.record_hardware_error('one', 'unreachable')
    failed = client.get('/api/nodes').json()[0]['metrics']
    assert failed['gpus'] == [] and failed['ssh_inventory']['hardware']['gpus'] == []
    with app_db.Session() as session:
        for model in (HardwareSample, PowerSample):
            assert session.query(model).filter_by(node_id='one').count() == 2
            assert session.query(model).filter_by(node_id='two').count() == 1



def test_lmstudio_off_translated_only_for_worker(client):
    register_host(client)
    job = new_job(client, model='lmstudio:test', prompt='Hi', reasoning_effort='off')
    assert claim(client, 'host')['parameters']['reasoning_effort'] == 'none'
    with app_db.Session() as db:
        assert db.get(Job, job['id']).parameters['reasoning_effort'] == 'off'
