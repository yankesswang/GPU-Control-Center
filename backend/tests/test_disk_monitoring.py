"""Integration & unit tests for host disk telemetry, alerts, analytics, scheduler disk guards, Prometheus metrics, and MCP."""
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app import db as app_db
from app import main, mcp_server, platform_telemetry, ssh_telemetry
from app.db import Base, engine

AUTH = {'X-Agent-Token': 'integration-test-token'}
GIB = 1024**3


@pytest.fixture
def client(monkeypatch):
    schema = 'test_' + uuid4().hex
    with engine.begin() as conn:
        conn.execute(text(f'CREATE SCHEMA {schema}'))
    test_engine = create_engine(engine.url, connect_args={'options': f'-csearch_path={schema}'})
    Base.metadata.create_all(test_engine)
    monkeypatch.setattr(app_db, 'Session', sessionmaker(test_engine, expire_on_commit=False))
    monkeypatch.setattr(app_db, 'engine', test_engine)
    monkeypatch.setenv('ENABLE_REMOTE_WORKERS', 'false')
    monkeypatch.setenv('AGENT_TOKEN', 'integration-test-token')
    monkeypatch.setenv('ENABLE_DEMO', 'false')
    monkeypatch.delenv('METRICS_API_KEY', raising=False)
    monkeypatch.delenv('WEB_AUTH_PASSWORD', raising=False)
    with TestClient(main.app) as c:
        yield c
    test_engine.dispose()
    with engine.begin() as conn:
        conn.execute(text(f'DROP SCHEMA {schema} CASCADE'))


def test_collect_host_metrics_includes_disk_volumes():
    m = platform_telemetry.collect_host_metrics()
    assert isinstance(m['disk_percent'], float)
    assert isinstance(m['disk_total_bytes'], int) and m['disk_total_bytes'] > 0
    assert isinstance(m['disk_free_bytes'], int) and m['disk_free_bytes'] >= 0
    assert isinstance(m['disk_volumes'], list) and len(m['disk_volumes']) >= 1
    assert m['disk_volumes'][0]['is_system'] is True


def test_ssh_read_metrics_validates_disk_volumes_and_inodes(monkeypatch):
    payload = (
        '{"platform_os":"linux","platform_arch":"x86_64","cpu_percent":12.5,'
        '"ram_total_gb":64.0,"ram_used_gb":16.0,"ram_available_gb":48.0,"ram_percent":25.0,'
        '"disk_percent":93.4,"disk_total_bytes":1000000000000,"disk_used_bytes":934000000000,'
        '"disk_free_bytes":66000000000,"disk_inode_percent":42.5,'
        '"disk_volumes":[{"mount":"/","device":"/dev/nvme0n1p2","fstype":"ext4",'
        '"total_bytes":1000000000000,"used_bytes":934000000000,"free_bytes":66000000000,'
        '"percent":93.4,"inode_percent":42.5,"is_system":true}],'
        '"gpus":[]}'
    ).encode('utf-8')
    monkeypatch.setattr(ssh_telemetry, 'read_command', lambda *_a, **_kw: payload)
    metrics = ssh_telemetry.read_metrics(object(), 'linux')
    assert metrics['disk_percent'] == 93.4
    assert metrics['disk_inode_percent'] == 42.5
    assert len(metrics['disk_volumes']) == 1
    assert metrics['disk_volumes'][0]['mount'] == '/'

    bad = (
        '{"platform_os":"linux","ram_total_gb":64.0,"gpus":[],"disk_volumes":[{"mount":"/","percent":-5}]}'
    ).encode('utf-8')
    monkeypatch.setattr(ssh_telemetry, 'read_command', lambda *_a, **_kw: bad)
    with pytest.raises(ssh_telemetry.TelemetryError):
        ssh_telemetry.read_metrics(object(), 'linux')


def test_disk_alerts_escalation_analytics_metrics_and_mcp(client):
    # 1. Warning level heartbeat (87% used, 40 GiB free)
    warn_metrics = {
        'simulated': False,
        'cpu_percent': 15.0,
        'ram_percent': 35.0,
        'ram_available_gb': 40.0,
        'ram_total_gb': 64.0,
        'disk_percent': 87.0,
        'disk_total_bytes': int(500 * GIB),
        'disk_used_bytes': int(435 * GIB),
        'disk_free_bytes': int(40 * GIB),
        'disk_inode_percent': 25.0,
        'disk_volumes': [
            {'mount': '/', 'total_bytes': int(500 * GIB), 'used_bytes': int(435 * GIB), 'free_bytes': int(40 * GIB), 'percent': 87.0, 'is_system': True},
            {'mount': '/mnt/models', 'total_bytes': int(1000 * GIB), 'used_bytes': int(950 * GIB), 'free_bytes': int(50 * GIB), 'percent': 95.0, 'is_system': False},
        ],
        'gpus': [{'index': 0, 'name': 'RTX 4090', 'utilization': 10.0, 'memory_used_mb': 1024.0, 'memory_total_mb': 24576.0, 'temperature_c': 42.0, 'power_w': 35.0}],
    }
    assert client.put('/api/agent/nodes/disk-rig', headers=AUTH, json={
        'name': 'Disk Rig', 'mode': 'host', 'capabilities': ['ollama:llama3'], 'metrics': warn_metrics,
    }).status_code == 200

    # 2. Immediate escalation to critical (97% used, 6 GiB free, inode 96%) must NOT be silenced by prior warning
    crit_metrics = {
        **warn_metrics,
        'disk_percent': 97.2,
        'disk_used_bytes': int(486 * GIB),
        'disk_free_bytes': int(6 * GIB),
        'disk_inode_percent': 96.0,
    }
    assert client.put('/api/agent/nodes/disk-rig', headers=AUTH, json={
        'name': 'Disk Rig', 'mode': 'host', 'capabilities': ['ollama:llama3'], 'metrics': crit_metrics,
    }).status_code == 200
    # 3. Duplicate critical heartbeat must be debounced
    assert client.put('/api/agent/nodes/disk-rig', headers=AUTH, json={
        'name': 'Disk Rig', 'mode': 'host', 'capabilities': ['ollama:llama3'], 'metrics': crit_metrics,
    }).status_code == 200

    analytics = client.get('/api/hardware/analytics?range=24h').json()
    events = analytics['events']
    disk_events = [e for e in events if e['event_type'] == 'disk_pressure']
    assert {(e['severity']) for e in disk_events} == {'warning', 'critical'}
    assert len(disk_events) == 2  # warning + escalated critical (duplicate critical debounced)
    assert any(e['event_type'] == 'disk_inode_pressure' and e['severity'] == 'critical' for e in events)
    assert any(e['event_type'] == 'disk_volume_pressure' and e['severity'] == 'critical' for e in events)

    assert analytics['summary']['host']['disk_max_pct'] == 97.2
    assert analytics['summary']['host']['disk_min_free_gb'] == 6.0
    assert analytics['thresholds']['host_disk_warn_pct'] == 85.0
    assert analytics['thresholds']['host_disk_crit_pct'] == 92.0
    assert analytics['summary']['health_score'] < 80
    assert any(ins['id'] == 'hw_disk_critical' for ins in analytics['insights'])
    assert analytics['timeseries'][0]['avg_disk_pct'] is not None
    assert analytics['timeseries'][0]['min_disk_free_gb'] == 6.0

    # CSV export includes disk columns
    csv_res = client.get('/api/hardware/export?target=timeseries&range=24h')
    assert csv_res.status_code == 200
    assert 'Avg Disk (%)' in csv_res.text
    assert 'Min Disk Free (GiB)' in csv_res.text

    # Prometheus /metrics exposes host disk gauges
    prom = client.get('/metrics').text
    assert 'gcc_host_disk_usage_percent{node_id="disk-rig",node_name="Disk Rig"} 97.2' in prom
    assert 'gcc_host_disk_free_bytes{node_id="disk-rig",node_name="Disk Rig"}' in prom
    assert 'gcc_host_disk_inode_usage_percent{node_id="disk-rig",node_name="Disk Rig"} 96' in prom

    # MCP compact node includes disk status
    node_payload = client.get('/api/nodes').json()[0]
    compact = mcp_server._compact_node(node_payload, {})
    assert compact['disk_percent'] == 97.2
    assert compact['disk_free_gb'] == 6.0
    assert compact['disk_inode_percent'] == 96.0
    assert len(compact['disk_volumes']) == 2


def test_scheduler_disk_guards_defer_inference_but_allow_storage_delete(client):
    # Register host with critically low free disk (96% used, 5 GiB free)
    assert client.put('/api/agent/nodes/full-disk', headers=AUTH, json={
        'name': 'Full Disk Host',
        'mode': 'host',
        'capabilities': ['ollama:qwen3', 'storage.delete'],
        'model_catalog': [{
            'id': 'ollama:qwen3',
            'name': 'qwen3',
            'runtime': 'ollama',
            'runtime_model': 'qwen3',
            'capability': 'ollama:qwen3',
        }],
        'metrics': {
            'simulated': False,
            'cpu_percent': 10.0,
            'ram_percent': 30.0,
            'ram_available_gb': 48.0,
            'ram_total_gb': 64.0,
            'disk_percent': 96.0,
            'disk_total_bytes': int(500 * GIB),
            'disk_used_bytes': int(480 * GIB),
            'disk_free_bytes': int(5 * GIB),
            'ollama': {'status': 'online', 'loaded_models_status': 'online', 'loaded_models': []},
            'gpus': [{'index': 0, 'name': 'RTX 4090', 'utilization': 5.0, 'memory_used_mb': 1024.0, 'memory_total_mb': 24576.0, 'temperature_c': 40.0}],
        },
    }).status_code == 200

    # Check scheduler state surfaces disk metrics and blockers
    sched_state = client.get('/api/scheduler/state').json()
    node_st = next(n for n in sched_state['nodes'] if n['node_id'] == 'full-disk')
    assert node_st['disk_used_pct'] == 96.0
    assert node_st['disk_free_gb'] == 5.0
    assert 'disk_pressure_guard' in node_st['resource_guard_blockers']
    assert 'disk_headroom_guard' in node_st['resource_guard_blockers']

    # Inference job is blocked from claiming by disk guard
    job_res = client.post('/api/jobs', json={
        'name': 'Blocked inference', 'source': 'console', 'model': 'ollama:qwen3', 'prompt': 'hello',
    })
    assert job_res.status_code == 201
    job_id = job_res.json()['id']

    claim_res = client.post('/api/agent/nodes/full-disk/claim', headers=AUTH).json()
    assert claim_res['job'] is None

    explain = client.get(f'/api/jobs/{job_id}/explain').json()
    assert explain['decision_action'] == 'deferred'
    cand = next(c for c in explain['candidates'] if c['node_id'] == 'full-disk')
    assert 'disk_pressure_guard' in cand['blockers']
    assert 'disk_headroom_guard' in cand['blockers']

    # Cancel inference job so host queue is clear, then verify storage deletion is NOT blocked by disk guard!
    assert client.post(f'/api/jobs/{job_id}/cancel').status_code == 200
    del_res = client.post('/api/nodes/full-disk/storage/deletions', json={'entry_id': 'ollama:qwen3'})
    assert del_res.status_code == 201
    del_claim = client.post('/api/agent/nodes/full-disk/claim', headers=AUTH).json()
    assert del_claim['job'] is not None
    assert del_claim['job']['parameters']['model_action'] == 'delete'

    # Updating disk guard thresholds via policy API works
    policy = client.get('/api/scheduler/policy').json()
    policy.pop('presets', None)
    policy.pop('updated_at', None)
    policy.pop('id', None)
    policy['disk_guard_pct'] = 98.0
    policy['disk_min_free_gb'] = 2.0
    updated = client.put('/api/scheduler/policy', json=policy)
    assert updated.status_code == 200
    assert updated.json()['disk_guard_pct'] == 98.0
    assert updated.json()['disk_min_free_gb'] == 2.0
