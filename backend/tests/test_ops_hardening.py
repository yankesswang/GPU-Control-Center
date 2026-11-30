"""Operational hardening: idle claim fast path, artifact guards, lock-free remote deletion, retention."""
import base64
import time
from datetime import timedelta

import pytest

from app import db as app_db
from app import ssh_telemetry as app_ssh
from app import artifacts
from app import main, retention, scheduler
from app.models import HardwareSample, PowerSample, SchedulerDecision, now
from test_control import AUTH, claim, client, new_job, register, report  # noqa: F401 (fixture)
from test_model_storage import register_storage


def test_idle_claim_skips_cluster_snapshot(client, monkeypatch):
    register(client)
    calls = []
    real = scheduler._cluster_snapshot

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)
    monkeypatch.setattr(scheduler.dispatch, '_cluster_snapshot', spy)
    assert claim(client) is None
    assert calls == []  # nothing queued: no cluster snapshot
    created = new_job(client)
    job = claim(client)
    assert job['id'] == created['id']
    assert calls  # queued work still goes through the full scheduler


def _upload(client, job, data: bytes, **extra):
    return client.post(f"/api/agent/jobs/{job['id']}/artifacts", headers=AUTH, json={
        'node_id': job['node_id'], 'attempt_id': job['attempt_id'], 'filename': 'out.png',
        'mime_type': 'image/png', 'data_base64': base64.b64encode(data).decode(), **extra})


def test_artifact_upload_requires_active_attempt_and_bounds_size(client, monkeypatch):
    register(client)
    new_job(client)
    job = claim(client)
    monkeypatch.setattr(artifacts, 'MAX_ARTIFACT_BYTES', 1024)
    too_big = _upload(client, job, b'x' * 4096)
    assert too_big.status_code == 413
    assert too_big.json()['code'] == 'artifact_too_large'
    assert report(client, job, status='completed', progress=100).status_code == 200
    late = _upload(client, job, b'\x89PNG')
    assert late.status_code == 409
    assert late.json()['code'] == 'attempt_not_active'


def test_remote_delete_runs_ssh_outside_lock_and_recovers_from_failure(client, monkeypatch):
    entry = dict(id='f' * 64, name='remote.gguf', provider='lmstudio', kind='file', size_bytes=10)
    register_storage(client, entry)
    from app.models import Job, Node
    with app_db.Session.begin() as db:
        db.get(Node, 'storage-host').connection_host = 'remote.test'
    monkeypatch.setattr(app_ssh.ssh_telemetry, 'overlay', lambda node_id, metrics, **kwargs: metrics)
    state = {'fail': True}

    def remote_storage(node_id, delete_id=None):
        if delete_id:
            # The job row must not be locked while SSH runs: another session can update it.
            with app_db.Session.begin() as db:
                job = db.get(Job, created['id'], with_for_update={'nowait': True})
                assert job.runtime_state['storage_delete_started_at']
            if state['fail']:
                raise OSError('ssh dropped')
            return {'deleted': 'remote.gguf', 'size_bytes': 10}
        return {'entries': [entry], 'warnings': []}
    monkeypatch.setattr(app_ssh.ssh_telemetry, 'model_storage', remote_storage)
    created = client.post('/api/nodes/storage-host/storage/deletions', json={'entry_id': entry['id']}).json()
    job = claim(client, 'storage-host')
    path = f"/api/agent/jobs/{job['id']}/storage-delete"
    payload = dict(node_id='storage-host', attempt_id=job['attempt_id'], progress=0)

    failed = client.post(path, headers=AUTH, json=payload)
    assert failed.status_code == 502 and failed.json()['code'] == 'storage_delete_unconfirmed'
    # The in-progress claim is released, so a retry on the same attempt can proceed.
    state['fail'] = False
    ok = client.post(path, headers=AUTH, json=payload)
    assert ok.status_code == 200, ok.text
    assert ok.json() == {'deleted': 'remote.gguf', 'size_bytes': 10}


def test_remote_delete_rejects_concurrent_claim(client, monkeypatch):
    entry = dict(id='c' * 64, name='remote.gguf', provider='lmstudio', kind='file', size_bytes=10)
    register_storage(client, entry)
    from app.models import Job, Node
    with app_db.Session.begin() as db:
        db.get(Node, 'storage-host').connection_host = 'remote.test'
    monkeypatch.setattr(app_ssh.ssh_telemetry, 'overlay', lambda node_id, metrics, **kwargs: metrics)
    monkeypatch.setattr(app_ssh.ssh_telemetry, 'model_storage', lambda node_id, delete_id=None: {'entries': [entry], 'warnings': []})
    client.post('/api/nodes/storage-host/storage/deletions', json={'entry_id': entry['id']})
    job = claim(client, 'storage-host')
    with app_db.Session.begin() as db:
        db.get(Job, job['id']).runtime_state = {'storage_delete_started_at': time.time()}
    busy = client.post(f"/api/agent/jobs/{job['id']}/storage-delete", headers=AUTH,
                       json=dict(node_id='storage-host', attempt_id=job['attempt_id'], progress=0))
    assert busy.status_code == 409 and busy.json()['code'] == 'storage_delete_in_progress'


def _sample_rows(ts):
    return [
        HardwareSample(node_id='n1', node_name='n1', recorded_at=ts),
        PowerSample(node_id='n1', node_name='n1', recorded_at=ts, interval_s=4, gpu_power_w=100, gpu_count=1, per_gpu=[]),
        SchedulerDecision(recorded_at=ts, action='dispatch', reason='test'),
    ]


def test_retention_is_off_by_default_and_prunes_only_old_rows(client, monkeypatch):
    for env in ('GCC_RETENTION_HARDWARE_DAYS', 'GCC_RETENTION_POWER_DAYS', 'GCC_RETENTION_DECISIONS_DAYS'):
        monkeypatch.delenv(env, raising=False)
    old, fresh = now() - timedelta(days=40), now() - timedelta(days=1)
    with app_db.Session.begin() as db:
        db.add_all(_sample_rows(old) + _sample_rows(fresh))
    assert retention.prune_history(app_db.Session) == {}

    def counts():
        with app_db.Session() as db:
            return {m.__tablename__: db.query(m).count() for m in (HardwareSample, PowerSample, SchedulerDecision)}
    assert counts() == {'hardware_samples': 2, 'power_samples': 2, 'scheduler_decisions': 2}

    monkeypatch.setenv('GCC_RETENTION_HARDWARE_DAYS', '30')
    monkeypatch.setenv('GCC_RETENTION_DECISIONS_DAYS', '30')
    monkeypatch.setenv('GCC_RETENTION_POWER_DAYS', 'not-a-number')  # invalid -> keep
    monkeypatch.setattr(retention, 'BATCH_SIZE', 1)  # exercise batching
    assert retention.prune_history(app_db.Session) == {'hardware_samples': 1, 'scheduler_decisions': 1}
    assert counts() == {'hardware_samples': 1, 'power_samples': 2, 'scheduler_decisions': 1}


@pytest.mark.parametrize('value,expected', [('0', 0), ('', 0), ('-5', 0), ('14', 14), ('x', 0)])
def test_retention_days_parsing(monkeypatch, value, expected):
    monkeypatch.setenv('GCC_RETENTION_HARDWARE_DAYS', value)
    assert retention.retention_days('GCC_RETENTION_HARDWARE_DAYS') == expected


def test_demo_flag_defaults_off(monkeypatch):
    from app.config import demo_enabled
    monkeypatch.delenv('ENABLE_DEMO', raising=False)
    assert demo_enabled() is False
    monkeypatch.setenv('ENABLE_DEMO', 'TRUE')
    assert demo_enabled() is True
