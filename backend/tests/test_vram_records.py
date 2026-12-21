"""Measured per-model VRAM: recorded by the central API from runtime telemetry or a load's delta."""
from datetime import timedelta

from app import vram_records
from tests.test_control import AUTH, claim, client, report  # noqa: F401  (client is a fixture)

SPEC = dict(id='lmstudio:test', name='test', runtime='lmstudio', runtime_model='test', capability='lmstudio:test')
OLLAMA = dict(id='ollama:tiny', name='tiny', runtime='ollama', runtime_model='tiny', capability='ollama:tiny')


def heartbeat(client, *, used_mb, lmstudio_loaded=(), ollama_loaded=()):
    payload = {
        'name': 'vram-host', 'mode': 'host',
        'capabilities': [SPEC['id'], OLLAMA['id'], 'lmstudio.model_control', 'ollama.model_control'],
        'model_catalog': [SPEC, OLLAMA],
        'metrics': {
            'gpus': [{'index': 0, 'name': 'RTX 4090', 'memory_used_mb': used_mb, 'memory_total_mb': 16384}],
            'lmstudio': {'status': 'online', 'loaded_models_status': 'online', 'loaded_models': list(lmstudio_loaded)},
            'ollama': {'status': 'online', 'loaded_models_status': 'online', 'loaded_models': list(ollama_loaded)},
        },
    }
    response = client.put('/api/agent/nodes/vram-host', headers=AUTH, json=payload)
    assert response.status_code == 200, response.text


def records(client):
    node = next(n for n in client.get('/api/nodes').json() if n['id'] == 'vram-host')
    return node['vram_records']


def load(client, model='lmstudio:test'):
    response = client.post('/api/nodes/vram-host/model-actions', json={'model': model, 'action': 'load'})
    assert response.status_code == 201, response.text


def test_load_without_runtime_numbers_is_measured_by_its_delta(client, monkeypatch):
    monkeypatch.setattr(vram_records, 'SETTLE', timedelta(0))
    heartbeat(client, used_mb=2048)
    load(client)
    job = claim(client, 'vram-host')
    assert report(client, job, status='completed').status_code == 200
    assert 'lmstudio:test' not in records(client)

    heartbeat(client, used_mb=2048 + 9000, lmstudio_loaded=[{'name': 'test'}])
    measured = records(client)['lmstudio:test']
    assert measured['method'] == 'delta'
    assert measured['mb'] == 9000

    # The record outlives the load: after unloading, the estimate is still the real number.
    heartbeat(client, used_mb=2048)
    assert records(client)['lmstudio:test']['mb'] == 9000


def test_runtime_reported_memory_is_recorded_and_outranks_a_delta(client, monkeypatch):
    monkeypatch.setattr(vram_records, 'SETTLE', timedelta(0))
    heartbeat(client, used_mb=1000, ollama_loaded=[{'name': 'tiny', 'vram_bytes': 1500 * 1024**2}])
    tiny = records(client)['ollama:tiny']
    assert (tiny['method'], tiny['mb']) == ('runtime', 1500.0)
    heartbeat(client, used_mb=1000)
    assert records(client)['ollama:tiny']['mb'] == 1500.0


def test_a_model_already_resident_at_claim_gets_no_delta(client, monkeypatch):
    monkeypatch.setattr(vram_records, 'SETTLE', timedelta(0))
    heartbeat(client, used_mb=6000, lmstudio_loaded=[{'name': 'test'}])
    load(client)
    job = claim(client, 'vram-host')
    report(client, job, status='completed')
    heartbeat(client, used_mb=12000, lmstudio_loaded=[{'name': 'test'}])
    assert 'lmstudio:test' not in records(client)


def test_a_lagging_loaded_list_does_not_lose_the_measurement(client, monkeypatch):
    # The GPU reading can arrive before the runtime lists the model; the completed load is enough.
    monkeypatch.setattr(vram_records, 'SETTLE', timedelta(0))
    heartbeat(client, used_mb=1000)
    load(client)
    job = claim(client, 'vram-host')
    report(client, job, status='completed')
    heartbeat(client, used_mb=1000 + 12000)
    assert records(client)['lmstudio:test']['mb'] == 12000


def test_unloading_right_after_a_load_still_measures_it(client, monkeypatch):
    monkeypatch.setattr(vram_records, 'SETTLE', timedelta(0))
    heartbeat(client, used_mb=500)
    load(client)
    loaded = claim(client, 'vram-host')
    report(client, loaded, status='completed')
    # One reading arrives but is not settled at the heartbeat; the unload's claim settles it before unloading.
    observe = vram_records.observe
    monkeypatch.setattr(vram_records, 'observe', lambda db, node: None)
    heartbeat(client, used_mb=500 + 7000, lmstudio_loaded=[{'name': 'test'}])
    monkeypatch.setattr(vram_records, 'observe', observe)
    response = client.post('/api/nodes/vram-host/model-actions', json={'model': 'lmstudio:test', 'action': 'unload'})
    assert response.status_code == 201, response.text
    unload = claim(client, 'vram-host')
    report(client, unload, status='completed')
    heartbeat(client, used_mb=500)
    assert records(client)['lmstudio:test']['mb'] == 7000


def test_no_reading_before_the_next_control_records_nothing(client, monkeypatch):
    monkeypatch.setattr(vram_records, 'SETTLE', timedelta(hours=1))
    heartbeat(client, used_mb=500)
    load(client)
    loaded = claim(client, 'vram-host')
    report(client, loaded, status='completed')
    heartbeat(client, used_mb=500 + 7000, lmstudio_loaded=[{'name': 'test'}])
    response = client.post('/api/nodes/vram-host/model-actions', json={'model': 'lmstudio:test', 'action': 'unload'})
    assert response.status_code == 201, response.text
    report(client, claim(client, 'vram-host'), status='completed')
    heartbeat(client, used_mb=500)
    assert 'lmstudio:test' not in records(client)
