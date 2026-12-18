import io
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app import dkol_runtime as runner
from test_scheduler import client, AUTH, claim_job, register_gpu_host


def register(client, node_id, caps):
    spec = {'id': 'dkol:minimax', 'name': 'MiniMax', 'runtime': 'dkol', 'runtime_model': 'minimax',
            'model_type': 'image', 'capability': 'dkol:minimax'}
    r = client.put(f'/api/agent/nodes/{node_id}', headers=AUTH, json={
        'name': node_id, 'mode': 'host', 'capabilities': caps, 'model_catalog': [spec],
        'metrics': {'gpus': [{'name': 'RTX 4090', 'memory_used_mb': 0, 'memory_total_mb': 24576,
                            'utilization': 0, 'temperature_c': 35, 'power_w': 20}], 'cpu_percent': 0}})
    assert r.status_code == 200, r.text


def submit(client, **params):
    return client.post('/api/v1/dkol/images/generate', headers={'Idempotency-Key': 'dkol-test-1'}, json={
        'model': 'dkol:minimax', 'params': {'prompt': 'portrait', 'image_model': 'minimax', **params},
        'name': 'Digital KOL 生圖 #1', 'source': 'digital_KOL'})


def test_dkol_image_priority_defaults_to_zero_and_is_accepted(client):
    register(client, 'matching-host', ['dkol:minimax'])
    default = submit(client)
    assert default.status_code == 202, default.text
    assert default.json()['job']['priority'] == 0
    high = client.post('/api/v1/dkol/images/generate', headers={'Idempotency-Key': 'dkol-test-high'}, json={
        'model': 'dkol:minimax', 'params': {'prompt': 'portrait', 'image_model': 'minimax'},
        'name': 'Digital KOL 生圖 #2', 'source': 'digital_KOL', 'priority': 8})
    assert high.status_code == 202, high.text
    assert high.json()['job']['priority'] == 8
    job = client.post('/api/agent/nodes/matching-host/claim', headers=AUTH).json()['job']
    assert job['id'] == high.json()['job_id']


def test_real_queue_respects_lora_capabilities_idempotency_and_one_host_slot(client):
    register(client, 'wrong-host', ['dkol:minimax'])
    register(client, 'matching-host', ['dkol:minimax', 'dkol.lora:character'])
    created = submit(client, lora_id='character')
    assert created.status_code == 202, created.text
    job_id = created.json()['job_id']
    assert submit(client, lora_id='character').json()['job_id'] == job_id
    assert client.post('/api/agent/nodes/wrong-host/claim', headers=AUTH).json()['job'] is None
    job = client.post('/api/agent/nodes/matching-host/claim', headers=AUTH).json()['job']
    assert job['id'] == job_id and job['parameters']['task_type'] == 'dkol_image'
    assert client.post('/api/agent/nodes/matching-host/claim', headers=AUTH).json()['job'] is None
    report = {'node_id': 'matching-host', 'attempt_id': job['attempt_id'], 'status': 'running',
              'progress': 42, 'runtime_state': {'phase': 'generating', 'message': '生成第 1/2 張'}}
    assert client.post(f'/api/agent/jobs/{job_id}/report', headers=AUTH, json=report).status_code == 200
    visible = client.get(f'/api/v1/jobs/{job_id}').json()
    assert visible['progress'] == 42 and visible['runtime_state']['message'] == '生成第 1/2 張'
    client.post(f'/api/v1/jobs/{job_id}/cancel')
    assert client.post('/api/agent/nodes/matching-host/claim', headers=AUTH).json()['job'] is None
    report['status'] = 'cancelled'
    client.post(f'/api/agent/jobs/{job_id}/report', headers=AUTH, json=report)
    assert client.get(f'/api/v1/jobs/{job_id}').json()['status'] == 'cancelled'


def test_idempotent_replay_reuses_job_after_host_capability_disappears(client):
    register(client, 'matching-host', ['dkol:minimax', 'dkol.lora:character'])
    created = submit(client, lora_id='character')
    assert created.status_code == 202, created.text

    register(client, 'matching-host', ['dkol:minimax'])
    replay = submit(client, lora_id='character')
    assert replay.status_code == 202, replay.text
    assert replay.json()['reused'] is True
    assert replay.json()['job_id'] == created.json()['job_id']
    assert len(client.get('/api/jobs').json()) == 1


def test_minimax_waits_for_vram_and_requeues_the_same_job_on_another_gpu(client):
    gpus = [
        {'index': 0, 'uuid': 'GPU-first', 'name': 'RTX 4090', 'memory_used_mb': 19000,
         'memory_total_mb': 24576, 'utilization': 0, 'temperature_c': 40},
        {'index': 1, 'uuid': 'GPU-second', 'name': 'RTX 4090', 'memory_used_mb': 19000,
         'memory_total_mb': 24576, 'utilization': 0, 'temperature_c': 40},
    ]

    def heartbeat():
        register_gpu_host(client, 'dual', models=['dkol:minimax'], gpus_override=gpus,
                          extra_metrics={'ram_available_gb': 32.0})

    heartbeat()
    job_id = submit(client).json()['job_id']
    assert claim_job(client, 'dual') is None
    assert client.get(f'/api/v1/jobs/{job_id}').json()['status'] == 'queued'
    gpus[0]['memory_used_mb'] = 2000
    heartbeat()
    first = claim_job(client, 'dual')
    assert first['id'] == job_id and first['assigned_gpu_index'] == 0
    report = {'node_id': 'dual', 'attempt_id': first['attempt_id'], 'status': 'resource_wait',
              'progress': 8, 'message': '等待生圖顯存'}
    response = client.post(f'/api/agent/jobs/{job_id}/report', headers=AUTH, json=report)
    assert response.json() == {'status': 'queued', 'terminal': False}
    saved = client.get(f'/api/v1/jobs/{job_id}').json()
    assert saved['progress'] == 0 and saved['node_id'] is None and saved['error'] is None
    assert saved['runtime_state']['phase'] == 'waiting_resources'
    assert claim_job(client, 'dual') is None
    gpus[1]['memory_used_mb'] = 2500
    heartbeat()
    second = claim_job(client, 'dual')
    assert second['id'] == job_id and second['assigned_gpu_index'] == 1
    assert second['attempt_id'] != first['attempt_id']
    assert client.post(f'/api/agent/jobs/{job_id}/report', headers=AUTH, json=report).status_code == 409
    client.post(f'/api/v1/jobs/{job_id}/cancel')
    report['attempt_id'] = second['attempt_id']
    cancelled = client.post(f'/api/agent/jobs/{job_id}/report', headers=AUTH, json=report)
    assert cancelled.json() == {'status': 'cancelled', 'terminal': True}


def test_missing_runner_is_explicit_and_does_not_create_an_unexecutable_job(client):
    response = submit(client)
    assert response.status_code == 503
    assert response.json()['code'] == 'dkol_capability_unavailable'
    assert client.get('/api/jobs').json() == []


def test_submission_obeys_external_api_auth(client, monkeypatch):
    monkeypatch.setenv('EXTERNAL_API_REQUIRE_AUTH', 'true')
    assert submit(client).status_code == 401


def test_adapter_artifact_paths_cannot_escape_data_root(tmp_path):
    outside = tmp_path.parent / f'{uuid4()}.png'
    outside.write_bytes(b'png')
    try:
        with pytest.raises(RuntimeError, match='不合法'):
            runner.output_files({'images': [{'path': '../' + outside.name}]}, tmp_path)
    finally:
        outside.unlink()


def test_adapter_uploads_results_and_reports_real_generation(tmp_path, monkeypatch):
    image = tmp_path / 'image.png'
    image.write_bytes(b'png-content')
    generation = {'images': [{'path': 'image.png'}], 'seconds': 2}
    stream = io.StringIO(json.dumps({'type': 'progress', 'progress': .5, 'message': '生成第 1/1 張'}) + '\n'
                         + json.dumps({'type': 'result', 'result': generation}) + '\n')
    proc = SimpleNamespace(stdout=stream, returncode=0, poll=lambda: 0)
    monkeypatch.setattr(runner, 'inventory', lambda: {'capabilities': ['dkol:minimax'], 'data_root': str(tmp_path)})
    monkeypatch.setattr(runner.subprocess, 'Popen', lambda *a, **kw: proc)
    stopped, reports, uploads = [], [], []
    monkeypatch.setattr(runner, 'stop_execution', lambda p, u: stopped.append(u))
    def report(**kw):
        reports.append(kw)
        return {'status': kw['status']}
    def upload(data, name, mime):
        uploads.append((data, mime))
        return {'artifact_id': 'artifact', 'filename': name}
    job_id = str(uuid4())
    runner.execute({'id': job_id, 'model': 'dkol:minimax', 'parameters': {'dkol_params': {'prompt': 'portrait'}}}, report, upload)
    assert stopped == [f'dkol-gcc-{job_id}']
    assert uploads == [(b'png-content', 'image/png')]
    assert reports[-1]['status'] == 'completed'
    assert reports[-1]['result']['simulated'] is False
    assert reports[-1]['result']['images'][0]['artifact_id'] == 'artifact'


def test_unconfirmed_stop_cannot_report_cancelled(monkeypatch):
    monkeypatch.setattr(runner.subprocess, 'run', lambda *a, **kw: SimpleNamespace(stdout='active\n'))
    proc = SimpleNamespace(poll=lambda: 0)
    with pytest.raises(runner.ExecutionUncertain):
        runner.stop_execution(proc, 'dkol-gcc-test')
