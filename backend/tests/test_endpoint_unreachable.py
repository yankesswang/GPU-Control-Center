"""Unreachable inference endpoints: fail fast, do not trip the host breaker, never dispatch to them."""
import socket
from datetime import timedelta

from app import db as app_db
from app.agent import port_reachable
from app.models import Job, now
from test_scheduler import (  # noqa: F401  (fixture re-export)
    AUTH,
    QWEN27,
    _claim_all,
    _register_instance_host,
    claim_job,
    client,
    register_gpu_host,
    ssh_gpus,
    submit_llm,
)


def test_port_reachable_open_and_closed_ports():
    with socket.socket() as server:
        server.bind(('127.0.0.1', 0))
        server.listen(1)
        assert port_reachable('127.0.0.1', server.getsockname()[1]) is True
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        free_port = probe.getsockname()[1]
    assert port_reachable('127.0.0.1', free_port, timeout=0.5) is False


def test_unreachable_failures_do_not_open_the_circuit_breaker(client):
    register_gpu_host(client, 'host-a', warm_models=['ollama:qwen2.5:7b'])
    for i in range(4):
        submit_llm(client, name=f'req-{i}')
        leased = claim_job(client, 'host-a')
        res = client.post(f"/api/agent/jobs/{leased['id']}/report", headers=AUTH, json={
            'node_id': 'host-a', 'attempt_id': leased['attempt_id'], 'status': 'failed', 'progress': 0,
            'message': 'llama.cpp 無法連線，請求未送出。',
            'runtime_state': {'phase': 'failed', 'error_code': 'endpoint_unreachable'},
        })
        assert res.status_code == 200, res.text
        assert client.get(f"/api/jobs/{leased['id']}").json()['status'] == 'failed'

    node = next(n for n in client.get('/api/scheduler/state').json()['nodes'] if n['node_id'] == 'host-a')
    assert node['circuit_state'] == 'closed' and node['consecutive_failures'] == 0
    nxt = submit_llm(client, name='after')
    assert claim_job(client, 'host-a')['id'] == nxt['id']


def test_ordinary_failures_still_open_the_circuit_breaker(client):
    register_gpu_host(client, 'host-b', warm_models=['ollama:qwen2.5:7b'])
    with app_db.Session.begin() as db:
        for i in range(3):
            db.add(Job(name=f'fail-{i}', source='svc', model='ollama:qwen2.5:7b', status='failed', node_id='host-b',
                       created_at=now() - timedelta(seconds=15 - i), started_at=now() - timedelta(seconds=14 - i),
                       finished_at=now() - timedelta(seconds=10 - i), error='CUDA OOM'))
    node = next(n for n in client.get('/api/scheduler/state').json()['nodes'] if n['node_id'] == 'host-b')
    assert node['circuit_state'] == 'open'


def test_unreachable_replica_receives_no_work(client, ssh_gpus):
    replicas = [{'name': 'qwen3.8-27b', 'replica_gpu_uuid': f'GPU-z-{i}', 'parallel_slots': 1,
                 'load_config': {'context_length': 32768, 'parallel_slots': 1}} for i in range(4)]
    replicas[1]['reachable'] = False
    _register_instance_host(client, used_mb=22000, instances=replicas)
    for i in range(4):
        submit_llm(client, name=f'summary-{i}', model=QWEN27, max_tokens=7000, num_ctx=32768)
    claimed = _claim_all(client, 'z890')
    assert sorted(c['assigned_gpu_index'] for c in claimed) == [0, 2, 3]
    assert all(c['scheduler_decision']['warm_hit'] for c in claimed)
