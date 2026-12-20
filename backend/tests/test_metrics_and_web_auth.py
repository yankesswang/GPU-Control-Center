"""Integration and unit tests for Prometheus /metrics and optional Web Console authentication."""
from datetime import timedelta
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app import host_auth, main, metrics, web_auth
from app.db import Base, engine
from app.models import Node, now

AUTH = {'X-Agent-Token': 'integration-test-token'}


@pytest.fixture
def client(monkeypatch):
    host_auth.reset_rate_limit()
    web_auth.reset_rate_limit()
    schema = 'test_' + uuid4().hex
    with engine.begin() as conn:
        conn.execute(text(f'CREATE SCHEMA {schema}'))
    test_engine = create_engine(engine.url, connect_args={'options': f'-csearch_path={schema}'})
    Base.metadata.create_all(test_engine)
    monkeypatch.setattr(main, 'Session', sessionmaker(test_engine, expire_on_commit=False))
    monkeypatch.setattr(main, 'engine', test_engine)
    monkeypatch.setenv('ENABLE_REMOTE_WORKERS', 'false')
    monkeypatch.setenv('AGENT_TOKEN', 'integration-test-token')
    monkeypatch.setenv('ENABLE_DEMO', 'true')
    monkeypatch.delenv('METRICS_API_KEY', raising=False)
    monkeypatch.delenv('WEB_AUTH_PASSWORD', raising=False)
    monkeypatch.delenv('WEB_AUTH_USERNAME', raising=False)
    monkeypatch.delenv('WEB_AUTH_TTL_SECONDS', raising=False)
    monkeypatch.delenv('WEB_AUTH_SECRET', raising=False)
    monkeypatch.delenv('TRUSTED_PROXIES', raising=False)
    with TestClient(main.app) as c:
        yield c
    test_engine.dispose()
    with engine.begin() as conn:
        conn.execute(text(f'DROP SCHEMA {schema} CASCADE'))


def test_prometheus_label_escaping():
    escaped = metrics.escape_label_value('RTX "4090"\\lab\nline2')
    assert escaped == 'RTX \\"4090\\"\\\\lab\\nline2'


def test_metrics_endpoint_exposes_nodes_gpus_jobs_and_models(client):
    # Online real host with 2 GPUs and loaded models across runtimes
    r1 = client.put('/api/agent/nodes/gpu-box', headers=AUTH, json={
        'name': 'Lab "GPU" Box',
        'mode': 'host',
        'capabilities': ['ollama:llama3'],
        'model_catalog': [{
            'id': 'ollama:llama3',
            'name': 'Llama 3',
            'runtime': 'ollama',
            'runtime_model': 'llama3',
            'capability': 'ollama:llama3',
        }],
        'metrics': {
            'simulated': False,
            'gpus': [
                {
                    'index': 0,
                    'name': 'RTX 4090',
                    'utilization': 82.5,
                    'memory_used_mb': 12288,
                    'memory_total_mb': 24576,
                    'temperature_c': 69,
                    'power_w': 315.5,
                },
                {
                    'index': 1,
                    'name': 'RTX 3090',
                    'utilization': 4,
                    'memory_used_mb': 1024,
                    'memory_total_mb': 24576,
                    'temperature_c': 38,
                    'power_w': 22,
                },
            ],
            'ollama': {
                'status': 'online',
                'loaded_models': [{'name': 'llama3'}],
            },
            'lmstudio': {
                'status': 'online',
                'loaded_models': [{'name': 'qwen2.5'}, {'name': 'gemma2'}],
            },
            'comfyui': {
                'status': 'online',
                'loaded_models': [{'name': 'flux.safetensors'}],
            },
        },
    })
    assert r1.status_code == 200

    # Demo node (explicitly simulated)
    r2 = client.put('/api/agent/nodes/demo-01', headers=AUTH, json={
        'name': 'Demo Node',
        'mode': 'demo',
        'capabilities': ['demo.progress'],
        'metrics': {
            'simulated': True,
            'gpus': [{'index': 0, 'name': 'Demo GPU (simulated)', 'utilization': 35, 'memory_used_mb': 4096, 'memory_total_mb': 24576, 'temperature_c': 48, 'power_w': 90}],
        },
    })
    assert r2.status_code == 200

    # Maintenance node
    r3 = client.put('/api/agent/nodes/maint-node', headers=AUTH, json={
        'name': 'Maint Node',
        'mode': 'host',
        'capabilities': [],
        'metrics': {'simulated': False, 'gpus': []},
    })
    assert r3.status_code == 200
    assert client.patch('/api/nodes/maint-node/maintenance', json={'enabled': True}).status_code == 200

    # Offline node (stale last_seen)
    r4 = client.put('/api/agent/nodes/offline-node', headers=AUTH, json={
        'name': 'Offline Node',
        'mode': 'host',
        'capabilities': [],
        'metrics': {'simulated': False, 'gpus': [{'index': 0, 'name': 'Stale GPU', 'utilization': 99}]},
    })
    assert r4.status_code == 200
    with main.Session.begin() as db:
        off = db.get(Node, 'offline-node')
        off.last_seen = now() - timedelta(seconds=120)

    # Create two jobs: one claimed/running on gpu-box, one queued
    j1 = client.post('/api/jobs', json={
        'name': 'Realtime Prompt',
        'source': 'web-chat',
        'model': 'ollama:llama3',
        'prompt': 'Hello GPU',
        'sla_class': 'realtime',
    })
    assert j1.status_code == 201
    claimed = client.post('/api/agent/nodes/gpu-box/claim', headers=AUTH)
    assert claimed.status_code == 200
    assert claimed.json()['job']['id'] == j1.json()['id']

    j2 = client.post('/api/jobs', json={
        'name': 'Batch Demo Job',
        'source': 'batch-worker',
        'model': 'demo.progress',
        'sla_class': 'batch',
    })
    assert j2.status_code == 201

    res = client.get('/metrics')
    assert res.status_code == 200
    assert res.headers['content-type'] == 'text/plain; version=0.0.4; charset=utf-8'
    body = res.text

    assert 'gcc_up 1' in body
    assert 'gcc_nodes_total{status="online",simulated="false"} 1' in body
    assert 'gcc_nodes_total{status="online",simulated="true"} 1' in body
    assert 'gcc_nodes_total{status="maintenance",simulated="false"} 1' in body
    assert 'gcc_nodes_total{status="offline",simulated="false"} 1' in body

    assert 'gcc_node_up{node_id="gpu-box",node_name="Lab \\"GPU\\" Box",simulated="false"} 1' in body
    assert 'gcc_node_up{node_id="demo-01",node_name="Demo Node",simulated="true"} 1' in body
    assert 'gcc_node_up{node_id="maint-node",node_name="Maint Node",simulated="false"} 0' in body
    assert 'gcc_node_up{node_id="offline-node",node_name="Offline Node",simulated="false"} 0' in body

    assert 'gcc_node_active_slot{node_id="gpu-box",node_name="Lab \\"GPU\\" Box",simulated="false"} 1' in body
    assert 'gcc_node_active_slot{node_id="demo-01",node_name="Demo Node",simulated="true"} 0' in body

    assert 'gcc_gpu_utilization_percent{node_id="gpu-box",gpu_index="0",gpu_name="RTX 4090",simulated="false"} 82.5' in body
    assert f'gcc_gpu_memory_used_bytes{{node_id="gpu-box",gpu_index="0",gpu_name="RTX 4090",simulated="false"}} {12288 * 1024 * 1024}' in body
    assert f'gcc_gpu_memory_total_bytes{{node_id="gpu-box",gpu_index="0",gpu_name="RTX 4090",simulated="false"}} {24576 * 1024 * 1024}' in body
    assert 'gcc_gpu_temperature_celsius{node_id="gpu-box",gpu_index="0",gpu_name="RTX 4090",simulated="false"} 69' in body
    assert 'gcc_gpu_power_draw_watts{node_id="gpu-box",gpu_index="0",gpu_name="RTX 4090",simulated="false"} 315.5' in body
    # Offline node stale GPU telemetry should not be emitted
    assert 'Stale GPU' not in body

    assert 'gcc_jobs_total{status="running"} 1' in body
    assert 'gcc_jobs_total{status="queued"} 1' in body
    assert 'gcc_jobs_total{status="completed"} 0' in body
    assert 'gcc_jobs_by_source_total{source="web-chat",status="running"} 1' in body
    assert 'gcc_jobs_by_source_total{source="batch-worker",status="queued"} 1' in body
    assert 'gcc_jobs_by_sla_total{sla_class="realtime",status="running"} 1' in body
    assert 'gcc_jobs_by_sla_total{sla_class="batch",status="queued"} 1' in body

    assert 'gcc_models_loaded_total{node_id="gpu-box",runtime="ollama"} 1' in body
    assert 'gcc_models_loaded_total{node_id="gpu-box",runtime="lmstudio"} 2' in body
    assert 'gcc_models_loaded_total{node_id="gpu-box",runtime="comfyui"} 1' in body


def test_metrics_api_key_enforcement(client, monkeypatch):
    monkeypatch.setenv('METRICS_API_KEY', 'prom-secret-123')

    assert client.get('/metrics').status_code == 401
    assert client.get('/metrics', headers={'Authorization': 'Bearer wrong'}).status_code == 401
    assert client.get('/metrics', headers={'X-API-Key': 'wrong'}).status_code == 401

    ok_bearer = client.get('/metrics', headers={'Authorization': 'Bearer prom-secret-123'})
    assert ok_bearer.status_code == 200
    assert 'gcc_up 1' in ok_bearer.text

    ok_key = client.get('/metrics', headers={'X-API-Key': 'prom-secret-123'})
    assert ok_key.status_code == 200
    assert 'gcc_up 1' in ok_key.text


def test_web_auth_disabled_by_default(client):
    status = client.get('/api/auth/status')
    assert status.status_code == 200
    assert status.json() == {'enabled': False, 'authenticated': True, 'username': None}

    overview = client.get('/api/overview')
    assert overview.status_code == 200

    login = client.post('/api/auth/login', json={'username': 'any', 'password': 'any'})
    assert login.status_code == 200
    assert login.json() == {'enabled': False, 'authenticated': True, 'username': None}

    logout = client.post('/api/auth/logout')
    assert logout.status_code == 200
    assert logout.json() == {'enabled': False, 'authenticated': True, 'username': None}


def test_web_auth_lifecycle_exemptions_and_agent_bypass(client, monkeypatch):
    monkeypatch.setenv('WEB_AUTH_PASSWORD', 'super-secret-pass')

    # Unauthenticated management API is blocked with required header and JSON payload
    blocked = client.get('/api/overview')
    assert blocked.status_code == 401
    assert blocked.headers.get('X-GCC-Web-Auth-Required') == '1'
    assert blocked.json() == {
        'detail': 'Web console authentication required.',
        'code': 'web_auth_required',
    }

    # Exempt health endpoint remains accessible; /metrics, /v1/*, and /api/v1/* enforce auth when Web Auth is enabled
    assert client.get('/health').status_code == 200
    assert client.get('/metrics').status_code == 401
    assert client.get('/v1/models').status_code == 401
    assert client.get('/api/v1/models').status_code == 401

    # Agent endpoints remain unaffected by Web Auth (guarded by agent_auth)
    agent_ok = client.put('/api/agent/nodes/n1', headers=AUTH, json={'name': 'N1', 'mode': 'host'})
    assert agent_ok.status_code == 200

    # AGENT_TOKEN is strictly scoped to /api/agent/* and MUST be rejected on management, external, and metrics routes
    assert client.get('/api/overview', headers=AUTH).status_code == 401
    assert client.get('/v1/models', headers=AUTH).status_code == 401
    assert client.get('/api/v1/models', headers=AUTH).status_code == 401
    assert client.get('/metrics', headers=AUTH).status_code == 401
    assert client.get('/api/overview', headers={'X-Agent-Token': 'wrong-token'}).status_code == 401

    # Auth status reports enabled & unauthenticated
    status_before = client.get('/api/auth/status')
    assert status_before.status_code == 200
    assert status_before.json() == {'enabled': True, 'authenticated': False, 'username': None}

    # Wrong credentials fail with 401
    bad_pw = client.post('/api/auth/login', json={'username': 'admin', 'password': 'wrong'})
    assert bad_pw.status_code == 401
    assert bad_pw.json() == {'detail': 'Invalid username or password.'}

    bad_user = client.post('/api/auth/login', json={'username': 'root', 'password': 'super-secret-pass'})
    assert bad_user.status_code == 401

    # Untrusted X-Forwarded-Proto: https is ignored when TRUSTED_PROXIES is not configured
    untrusted_https_login = client.post(
        '/api/auth/login',
        json={'username': 'admin', 'password': 'super-secret-pass'},
        headers={'X-Forwarded-Proto': 'https'},
    )
    assert untrusted_https_login.status_code == 200
    assert 'Secure' not in untrusted_https_login.headers.get('set-cookie', '')

    # Valid login with X-Forwarded-Proto: https behind TRUSTED_PROXIES sets Secure attribute on cookie
    monkeypatch.setenv('TRUSTED_PROXIES', 'testclient')
    https_login = client.post(
        '/api/auth/login',
        json={'username': 'admin', 'password': 'super-secret-pass'},
        headers={'X-Forwarded-Proto': 'https'},
    )
    assert https_login.status_code == 200
    assert 'Secure' in https_login.headers.get('set-cookie', '')
    monkeypatch.delenv('TRUSTED_PROXIES', raising=False)

    # Valid login over HTTP sets HttpOnly cookie and unlocks /api/overview
    login = client.post(
        '/api/auth/login',
        json={'username': 'admin', 'password': 'super-secret-pass'},
    )
    assert login.status_code == 200
    assert login.json() == {'enabled': True, 'authenticated': True, 'username': 'admin'}
    set_cookie = login.headers.get('set-cookie', '')
    assert 'gcc_web_session=' in set_cookie
    assert 'HttpOnly' in set_cookie
    assert 'Path=/' in set_cookie
    assert 'SameSite=lax' in set_cookie.lower().replace('samesite=', 'SameSite=')
    assert 'Secure' not in set_cookie

    assert client.get('/api/auth/status').json() == {
        'enabled': True,
        'authenticated': True,
        'username': 'admin',
    }
    assert client.get('/api/overview').status_code == 200

    # Logout clears cookie and re-locks management API
    logout = client.post('/api/auth/logout')
    assert logout.status_code == 200
    assert logout.json() == {'enabled': True, 'authenticated': False, 'username': None}
    assert client.get('/api/overview').status_code == 401
    assert client.get('/api/auth/status').json() == {
        'enabled': True,
        'authenticated': False,
        'username': None,
    }


def test_web_auth_rate_limiting(client, monkeypatch):
    monkeypatch.setenv('WEB_AUTH_PASSWORD', 'rate-limit-secret')

    # Without TRUSTED_PROXIES, spoofed X-Forwarded-For is ignored and cannot bypass rate limit
    for i in range(web_auth.RATE_LIMIT_MAX_FAILURES):
        res = client.post(
            '/api/auth/login',
            json={'username': 'admin', 'password': 'wrong'},
            headers={'X-Forwarded-For': f'10.0.1.{i + 1}'},
        )
        assert res.status_code == 401
    assert client.post(
        '/api/auth/login',
        json={'username': 'admin', 'password': 'rate-limit-secret'},
        headers={'X-Forwarded-For': '10.0.1.250'},
    ).status_code == 429

    web_auth.reset_rate_limit()
    monkeypatch.setenv('TRUSTED_PROXIES', 'testclient')

    for _ in range(web_auth.RATE_LIMIT_MAX_FAILURES):
        res = client.post(
            '/api/auth/login',
            json={'username': 'admin', 'password': 'wrong'},
            headers={'X-Forwarded-For': '10.0.0.42'},
        )
        assert res.status_code == 401

    throttled = client.post(
        '/api/auth/login',
        json={'username': 'admin', 'password': 'rate-limit-secret'},
        headers={'X-Forwarded-For': '10.0.0.42'},
    )
    assert throttled.status_code == 429
    assert throttled.json() == {'detail': 'Too many failed login attempts. Try again later.'}

    # Different IP is unaffected behind trusted proxy
    other_ip = client.post(
        '/api/auth/login',
        json={'username': 'admin', 'password': 'rate-limit-secret'},
        headers={'X-Forwarded-For': '10.0.0.99'},
    )
    assert other_ip.status_code == 200


def test_web_auth_scrypt_hash_and_custom_username(client, monkeypatch):
    hashed = host_auth.hash_password('homelab-scrypt-pw')
    assert hashed.startswith('scrypt$')
    monkeypatch.setenv('WEB_AUTH_USERNAME', 'operator')
    monkeypatch.setenv('WEB_AUTH_PASSWORD', hashed)
    monkeypatch.setenv('WEB_AUTH_TTL_SECONDS', '10')  # clamped to 300

    assert web_auth.ttl_seconds() == 300

    assert client.post('/api/auth/login', json={'username': 'operator', 'password': 'wrong'}).status_code == 401
    ok = client.post('/api/auth/login', json={'username': 'operator', 'password': 'homelab-scrypt-pw'})
    assert ok.status_code == 200
    assert ok.json() == {'enabled': True, 'authenticated': True, 'username': 'operator'}
    assert client.get('/api/overview').status_code == 200
