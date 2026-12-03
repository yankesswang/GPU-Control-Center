"""Storage deletion safety and central queue integration; no real models touched."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from app import db as app_db
from app import ssh_telemetry as app_ssh
from app import model_storage, main
from test_control import client, AUTH, claim, report


def test_scan_and_delete_bind_confirmation_to_file_version(tmp_path):
    root = tmp_path / 'models'
    root.mkdir()
    path = root / 'small.gguf'
    path.write_bytes(b'original')
    (root / 'ignore.txt').write_text('keep')
    roots = [('lmstudio', root)]
    entry = model_storage.inventory(roots)['entries'][0]
    assert entry['size_bytes'] == 8
    path.write_bytes(b'replaced model')
    with pytest.raises(RuntimeError, match='changed'):
        model_storage.delete_file(entry['id'], roots)
    entry = model_storage.inventory(roots)['entries'][0]
    result = model_storage.delete_file(entry['id'], roots)
    assert result['size_bytes'] == 14
    assert not path.exists()
    assert (root / 'ignore.txt').exists()


def test_scan_never_offers_symlinks_or_shared_hardlinks(tmp_path):
    root = tmp_path / 'models'
    root.mkdir()
    outside = tmp_path / 'outside.gguf'
    outside.write_bytes(b'keep')
    (root / 'link.gguf').symlink_to(outside)
    (root / 'linked-dir').symlink_to(tmp_path, target_is_directory=True)
    os.link(outside, root / 'hard.gguf')
    assert not model_storage.inventory([('lmstudio', root)])['entries']
    with pytest.raises(RuntimeError):
        model_storage.delete_file('../outside.gguf', [('lmstudio', root)])
    assert outside.read_bytes() == b'keep'


def test_standalone_ssh_program_accepts_only_inventory_ids(tmp_path):
    root = tmp_path / 'models'
    root.mkdir()
    path = root / 'remote.gguf'
    path.write_bytes(b'model')
    env = {**os.environ, 'LMSTUDIO_MODELS_DIR': str(root), 'COMFYUI_MODELS_DIR': str(tmp_path / 'absent')}
    program = Path(model_storage.__file__).read_text()
    result = subprocess.run([sys.executable, '-c', program], input='{}', text=True, capture_output=True, env=env, check=True)
    snapshot = json.loads(result.stdout)
    assert snapshot['disk']['disk_total_bytes'] > 0
    entry = snapshot['entries'][0]
    result = subprocess.run([sys.executable, '-c', program], input=json.dumps({'delete_id': entry['id']}), text=True, capture_output=True, env=env, check=True)
    assert json.loads(result.stdout)['deleted'] == 'remote.gguf'
    assert not path.exists()


@pytest.mark.parametrize('metrics', [{}, {'lmstudio': {'loaded_models_status': 'unavailable'}},
    {'lmstudio': {'loaded_models_status': 'online'}},
    {'lmstudio': {'loaded_models_status': 'online', 'loaded_models': [{'name': 'busy'}]}}])
def test_unknown_or_loaded_runtime_rejects_file_deletion(metrics):
    with pytest.raises(RuntimeError):
        model_storage.require_idle('lmstudio', metrics)


def register_storage(client, entry, loaded=None, capabilities=None):
    payload = {'name': 'storage-host', 'mode': 'host',
        'capabilities': capabilities if capabilities is not None else ['storage.delete'],
        'model_catalog': [], 'metrics': {'model_storage': {'entries': [entry], 'warnings': []},
        'lmstudio': {'status': 'online', 'loaded_models_status': 'online', 'loaded_models': loaded or []},
        'ram_percent': 99, 'ram_total_gb': 64}}
    res = client.put('/api/agent/nodes/storage-host', headers=AUTH, json=payload)
    assert res.status_code == 200, res.text


def test_storage_deletion_uses_central_slot_and_cannot_retry_as_inference(client):
    entry = dict(id='a'*64, name='test.gguf', provider='lmstudio', kind='file', size_bytes=10, on_system_disk=True)
    register_storage(client, entry)
    snapshot = client.get('/api/nodes/storage-host/storage').json()
    assert snapshot['entries'][0]['deletable']
    res = client.post('/api/nodes/storage-host/storage/deletions', json={'entry_id': entry['id']})
    assert res.status_code == 201, res.text
    created = res.json()
    duplicate = client.post('/api/nodes/storage-host/storage/deletions', json={'entry_id': entry['id']})
    assert duplicate.status_code == 409
    job = claim(client, 'storage-host')
    assert job['id'] == created['id']
    assert job['parameters']['model_action'] == 'delete'
    assert claim(client, 'storage-host') is None
    assert report(client, job, status='completed', result={'deleted': 'test.gguf'}).status_code == 200
    assert client.post(f"/api/jobs/{job['id']}/retry").status_code in (400,409,422)


def test_storage_rejects_loaded_missing_or_unsupported_entries(client):
    entry = dict(id='b'*64, name='test.gguf', provider='lmstudio', kind='file', size_bytes=10)
    register_storage(client, entry, loaded=[{'name': 'loaded'}])
    assert not client.get('/api/nodes/storage-host/storage').json()['entries'][0]['deletable']
    assert client.post('/api/nodes/storage-host/storage/deletions', json={'entry_id': entry['id']}).status_code == 409
    register_storage(client, entry, capabilities=[])
    assert client.post('/api/nodes/storage-host/storage/deletions', json={'entry_id': entry['id']}).status_code == 409
    assert client.post('/api/nodes/storage-host/storage/deletions', json={'entry_id': 'missing'}).status_code == 409


def test_storage_rejects_locked_host_and_stale_remote_attempt(client):
    entry = dict(id='c'*64, name='test.gguf', provider='lmstudio', kind='file', size_bytes=10)
    register_storage(client, entry)
    from app.models import Node
    with app_db.Session.begin() as db:
        db.get(Node, 'storage-host').auth_password_hash = 'protected'
    response = client.post('/api/nodes/storage-host/storage/deletions', json={'entry_id': entry['id']})
    assert response.status_code == 403
    assert response.headers['X-Host-Auth-Required'] == 'true'
    assert client.post('/api/agent/jobs/missing/storage-delete', headers=AUTH,
        json={'node_id': 'storage-host', 'attempt_id': 'old', 'progress': 0}).status_code == 409


def test_comfy_deletion_requires_known_empty_queue_and_residency():
    valid = dict(queue_status='online', running=[], pending=[], loaded_models_telemetry='online', loaded_models=[])
    model_storage.require_idle('comfyui', {'comfyui': valid})
    for field, value in [('running', None), ('pending', [{'id': 'queued'}]), ('loaded_models', None),
                         ('loaded_models_telemetry', 'unavailable'), ('loaded_models', [{'name': 'resident'}])]:
        with pytest.raises(RuntimeError):
            model_storage.require_idle('comfyui', {'comfyui': {**valid, field: value}})


def test_ssh_storage_dispatches_platform_script_and_keeps_id_out_of_command(monkeypatch):
    import threading
    from types import SimpleNamespace
    from app import ssh_telemetry as ssh
    manager = ssh.SSHTelemetry()
    calls = []
    def read(client, command, timeout, **kwargs):
        calls.append((command, kwargs))
        return b'{"entries":[],"warnings":[]}'
    monkeypatch.setattr(ssh, 'read_command', read)
    import time
    for platform in ('windows', 'linux', 'darwin'):
        manager.sessions['remote'] = SimpleNamespace(platform=platform, client=object(),
            expires=time.monotonic()+60, sampled=time.monotonic(), lock=threading.Lock())
        manager.model_storage('remote', 'd'*64)
        command, kwargs = calls[-1]
        assert ('powershell.exe' in command) == (platform == 'windows')
        assert json.loads(kwargs['stdin_data']) == {'delete_id': 'd'*64}
        assert 'd'*64 not in command
        assert kwargs['max_output_bytes'] > 65536


def test_remote_delete_requires_live_attempt_and_reuses_saved_receipt(client, monkeypatch):
    entry = dict(id='e'*64, name='remote.gguf', provider='lmstudio', kind='file', size_bytes=10)
    register_storage(client, entry)
    from app.models import Node
    with app_db.Session.begin() as db:
        db.get(Node, 'storage-host').connection_host = 'remote.test'
    monkeypatch.setattr(app_ssh.ssh_telemetry, 'overlay', lambda node_id, metrics, **kwargs: metrics)
    calls = []
    def remote_storage(node_id, delete_id=None):
        if delete_id:
            calls.append(delete_id)
            return {'deleted': 'remote.gguf', 'size_bytes': 10}
        return {'entries': [entry], 'warnings': []}
    monkeypatch.setattr(app_ssh.ssh_telemetry, 'model_storage', remote_storage)
    created = client.post('/api/nodes/storage-host/storage/deletions', json={'entry_id': entry['id']})
    assert created.status_code == 201, created.text
    job = claim(client, 'storage-host')
    path = f"/api/agent/jobs/{job['id']}/storage-delete"
    payload = dict(node_id='storage-host', attempt_id=job['attempt_id'], progress=0)
    assert client.post(path, headers=AUTH, json={**payload, 'attempt_id': 'old'}).status_code == 409
    assert not calls
    first = client.post(path, headers=AUTH, json=payload)
    assert first.status_code == 200, first.text
    assert client.post(path, headers=AUTH, json=payload).json() == first.json()
    assert calls == [entry['id']]
    assert report(client, job, status='completed', result=first.json()).status_code == 200
    assert client.post(path, headers=AUTH, json=payload).status_code == 409
