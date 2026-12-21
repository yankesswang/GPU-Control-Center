"""Integration and unit tests for Prometheus /metrics and optional Web Console authentication."""
from datetime import timedelta
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app import db as app_db
from app import host_auth, main, metrics, web_auth
from app.db import Base, engine
from app.models import Node, now

AUTH = {'X-Agent-Token': 'integration-test-token'}
INTERNAL = {'X-Internal-Token': 'integration-internal-token'}
NGINX_PEER = ('172.18.0.5', 41000)  # bundled nginx container on the Docker bridge (trusted proxy)
LAN_PEER = ('192.168.1.50', 42000)  # client reaching the API port directly (untrusted)


@pytest.fixture
def client(monkeypatch):
    host_auth.reset_rate_limit()
    web_auth.reset_rate_limit()
    schema = 'test_' + uuid4().hex
    with engine.begin() as conn:
        conn.execute(text(f'CREATE SCHEMA {schema}'))
    test_engine = create_engine(engine.url, connect_args={'options': f'-csearch_path={schema}'})
    Base.metadata.create_all(test_engine)
    monkeypatch.setattr(app_db, 'Session', sessionmaker(test_engine, expire_on_commit=False))
    monkeypatch.setattr(app_db, 'engine', test_engine)
    monkeypatch.setenv('ENABLE_REMOTE_WORKERS', 'false')
    monkeypatch.setenv('AGENT_TOKEN', 'integration-test-token')
    monkeypatch.setenv('INTERNAL_API_TOKEN', 'integration-internal-token')
    monkeypatch.delenv('TRUSTED_PROXIES', raising=False)
    monkeypatch.delenv('EXTERNAL_API_KEY', raising=False)
    monkeypatch.delenv('MCP_API_KEY', raising=False)
    monkeypatch.setenv('EXTERNAL_API_REQUIRE_AUTH', 'false')
    monkeypatch.setenv('MCP_REQUIRE_AUTH', 'false')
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
    with app_db.Session.begin() as db:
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
    assert client.get('/metrics').status_code == 200

    # External / OpenAI-compatible APIs never fall back to anonymous admin once the console is password protected
    assert client.get('/v1/models').status_code == 401
    assert client.get('/api/v1/models').status_code == 401
    assert client.post('/api/v1/nodes/n1/model-actions', json={'model': 'ollama:x', 'action': 'load'}).status_code == 401

    # Agent endpoints remain unaffected by Web Auth (guarded by agent_auth)
    agent_ok = client.put('/api/agent/nodes/n1', headers=AUTH, json={'name': 'N1', 'mode': 'host'})
    assert agent_ok.status_code == 200

    # Only the server-to-server internal token bypasses Web Auth; the GPU-host agent token does not
    assert client.get('/api/overview', headers=INTERNAL).status_code == 200
    assert client.get('/api/overview', headers={'X-Internal-Token': 'wrong-token'}).status_code == 401
    assert client.get('/api/overview', headers=AUTH).status_code == 401

    # Auth status reports enabled & unauthenticated
    status_before = client.get('/api/auth/status')
    assert status_before.status_code == 200
    assert status_before.json() == {'enabled': True, 'authenticated': False, 'username': None}

    # Wrong credentials fail with 401
    bad_pw = client.post('/api/auth/login', json={'username': 'admin', 'password': 'wrong'})
    assert bad_pw.status_code == 401
    assert bad_pw.json() == {'detail': 'Invalid username or password.', 'code': 'invalid_credentials'}

    bad_user = client.post('/api/auth/login', json={'username': 'root', 'password': 'super-secret-pass'})
    assert bad_user.status_code == 401

    # X-Forwarded-Proto: https from the trusted nginx peer sets the Secure attribute on the cookie
    https_login = TestClient(main.app, client=NGINX_PEER).post(
        '/api/auth/login',
        json={'username': 'admin', 'password': 'super-secret-pass'},
        headers={'X-Forwarded-Proto': 'https'},
    )
    assert https_login.status_code == 200
    assert 'Secure' in https_login.headers.get('set-cookie', '')
    monkeypatch.delenv('TRUSTED_PROXIES', raising=False)

    # ...but the same header from an untrusted direct client is ignored
    spoofed_proto = TestClient(main.app, client=LAN_PEER).post(
        '/api/auth/login',
        json={'username': 'admin', 'password': 'super-secret-pass'},
        headers={'X-Forwarded-Proto': 'https'},
    )
    assert spoofed_proto.status_code == 200
    assert 'Secure' not in spoofed_proto.headers.get('set-cookie', '')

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
    via_nginx = TestClient(main.app, client=NGINX_PEER)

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

    for _ in range(web_auth.RATE_LIMIT_MAX_FAILURES):
        res = via_nginx.post(
            '/api/auth/login',
            json={'username': 'admin', 'password': 'wrong'},
            headers={'X-Forwarded-For': '10.0.0.42'},
        )
        assert res.status_code == 401

    throttled = via_nginx.post(
        '/api/auth/login',
        json={'username': 'admin', 'password': 'rate-limit-secret'},
        headers={'X-Forwarded-For': '10.0.0.42'},
    )
    assert throttled.status_code == 429
    assert throttled.json() == {'detail': 'Too many failed login attempts. Try again later.', 'code': 'login_rate_limited'}

    # A different client address forwarded by the trusted proxy is unaffected
    other_ip = via_nginx.post(
        '/api/auth/login',
        json={'username': 'admin', 'password': 'rate-limit-secret'},
        headers={'X-Forwarded-For': '10.0.0.99'},
    )
    assert other_ip.status_code == 200


def test_web_auth_rate_limit_ignores_spoofed_forwarded_for(client, monkeypatch):
    """A direct (untrusted) client cannot reset its bucket by rotating X-Forwarded-For."""
    monkeypatch.setenv('WEB_AUTH_PASSWORD', 'rate-limit-secret')
    attacker = TestClient(main.app, client=LAN_PEER)

    for i in range(web_auth.RATE_LIMIT_MAX_FAILURES):
        res = attacker.post(
            '/api/auth/login',
            json={'username': 'admin', 'password': 'wrong'},
            headers={'X-Forwarded-For': f'203.0.113.{i}'},
        )
        assert res.status_code == 401

    still_blocked = attacker.post(
        '/api/auth/login',
        json={'username': 'admin', 'password': 'rate-limit-secret'},
        headers={'X-Forwarded-For': '198.51.100.77'},
    )
    assert still_blocked.status_code == 429

    # Host operation-password rate limiting uses the same trusted-proxy resolution
    assert host_auth._rate_key(_fake_request(LAN_PEER[0], '203.0.113.9'), 'n1') == ('192.168.1.50', 'n1')


def _fake_request(peer: str, xff: str | None = None, proto: str | None = None):
    from types import SimpleNamespace
    headers = {}
    if xff is not None:
        headers['x-forwarded-for'] = xff
    if proto is not None:
        headers['x-forwarded-proto'] = proto
    return SimpleNamespace(client=SimpleNamespace(host=peer), headers=headers, url=SimpleNamespace(scheme='http'))


def test_client_ip_walks_only_trusted_hops(monkeypatch):
    from app import net_trust
    monkeypatch.delenv('TRUSTED_PROXIES', raising=False)
    # Untrusted peer: header ignored entirely
    assert net_trust.client_ip(_fake_request('192.168.1.50', '1.2.3.4')) == '192.168.1.50'
    # Trusted nginx peer: single overwritten hop is the client
    assert net_trust.client_ip(_fake_request('172.18.0.5', '192.168.1.50')) == '192.168.1.50'
    # Appending proxies (vite xfwd): rightmost untrusted hop wins over a spoofed leftmost value
    assert net_trust.client_ip(_fake_request('127.0.0.1', '6.6.6.6, 192.168.1.50')) == '192.168.1.50'
    # Malformed chain falls back to the peer
    assert net_trust.client_ip(_fake_request('127.0.0.1', 'not-an-ip')) == '127.0.0.1'
    # No header: peer
    assert net_trust.client_ip(_fake_request('172.18.0.5')) == '172.18.0.5'
    # Operators can add their own proxy
    monkeypatch.setenv('TRUSTED_PROXIES', '10.9.0.0/16')
    assert net_trust.client_ip(_fake_request('10.9.1.1', '8.8.8.8')) == '8.8.8.8'
    assert net_trust.client_ip(_fake_request('172.18.0.5', '8.8.8.8')) == '172.18.0.5'
    assert net_trust.is_secure_request(_fake_request('10.9.1.1', proto='https')) is True
    assert net_trust.is_secure_request(_fake_request('192.168.1.50', proto='https')) is False


def test_session_and_unlock_signing_keys_are_independent_of_agent_token(client, monkeypatch):
    """A leaked AGENT_TOKEN (present on every GPU host) must not be able to forge console sessions or unlocks."""
    import hashlib
    import hmac as _hmac
    import json as _json
    import time as _time
    monkeypatch.setenv('WEB_AUTH_PASSWORD', 'forge-test-pass')
    monkeypatch.setenv('WEB_AUTH_SECRET', 'web-secret-only-on-central')
    monkeypatch.setenv('HOST_AUTH_SECRET', 'host-secret-only-on-central')

    def forge(prefix: bytes, secret: str, payload: dict) -> str:
        key = _hmac.new(prefix, secret.encode(), hashlib.sha256).digest()
        body = web_auth._b64url_encode(_json.dumps(payload, separators=(',', ':'), sort_keys=True).encode())
        sig = web_auth._b64url_encode(_hmac.new(key, body.encode(), hashlib.sha256).digest())
        return f'{body}.{sig}'

    # Old behaviour derived the key from AGENT_TOKEN when WEB_AUTH_SECRET was unset; it must not verify now.
    material = b'admin:forge-test-pass'
    agent_key = _hmac.new(b'gcc-web-auth-v1', b'integration-test-token', hashlib.sha256).digest()
    fp = _hmac.new(agent_key, material, hashlib.sha256).hexdigest()[:16]
    forged = forge(b'gcc-web-auth-v1', 'integration-test-token', {'u': 'admin', 'e': int(_time.time()) + 3600, 'f': fp})
    client.cookies.set(web_auth.COOKIE_NAME, forged)
    assert client.get('/api/overview').status_code == 401
    client.cookies.clear()

    # Without any secret configured, AGENT_TOKEN still is not used as the key.
    monkeypatch.delenv('WEB_AUTH_SECRET', raising=False)
    monkeypatch.delenv('HOST_AUTH_SECRET', raising=False)
    assert web_auth._signing_key() != agent_key
    host_agent_key = _hmac.new(b'gcc-host-auth-v1', b'integration-test-token', hashlib.sha256).digest()
    assert host_auth._signing_key() != host_agent_key


def test_web_auth_enforces_mcp_and_external_api_tokens(client, monkeypatch):
    monkeypatch.setenv('WEB_AUTH_PASSWORD', 'console-pass')
    # MCP server asks the API whether anonymous access is allowed: not when the console is protected.
    verify = client.post('/api/mcp/tokens/verify', headers=INTERNAL, json={'token': ''})
    assert verify.status_code == 200
    assert verify.json()['auth_required'] is True
    # The agent token cannot reach the internal verification endpoint.
    assert client.post('/api/mcp/tokens/verify', headers=AUTH, json={'token': ''}).status_code == 401

    # A properly scoped token still works on the External API.
    client.post('/api/auth/login', json={'username': 'admin', 'password': 'console-pass'})
    created = client.post('/api/mcp/tokens', json={'name': 'ci-reader', 'role': 'read'})
    assert created.status_code == 201, created.text
    raw = created.json()['token']
    client.cookies.clear()
    ok = client.get('/api/v1/models', headers={'Authorization': f'Bearer {raw}'})
    assert ok.status_code == 200
    info = client.get('/api/v1/info', headers={'Authorization': f'Bearer {raw}'}).json()
    assert info['auth_enabled'] is True
    # Request counting uses an atomic increment
    client.post('/api/auth/login', json={'username': 'admin', 'password': 'console-pass'})
    listed = client.get('/api/mcp/tokens').json()
    assert listed[0]['request_count'] == 2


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


def test_maintenance_toggle_requires_host_unlock(client):
    assert client.put('/api/agent/nodes/locked-box', headers=AUTH,
                      json={'name': 'Locked', 'mode': 'host'}).status_code == 200
    assert client.patch('/api/nodes/locked-box/auth/password',
                        json={'new_password': 'host-op-pass'}).status_code == 200
    fresh = TestClient(main.app)  # new browser without the unlock cookie
    blocked = fresh.patch('/api/nodes/locked-box/maintenance', json={'enabled': True})
    assert blocked.status_code == 403
    assert blocked.headers.get('X-Host-Auth-Required') == 'true'
    unlock = fresh.post('/api/nodes/locked-box/auth/unlock', json={'password': 'host-op-pass'})
    assert unlock.status_code == 200
    ok = fresh.patch('/api/nodes/locked-box/maintenance', json={'enabled': True})
    assert ok.status_code == 200
    assert ok.json()['maintenance'] is True


def test_error_responses_carry_stable_codes(client):
    # Explicit codes from ApiError
    missing = client.post('/api/nodes/ghost/model-actions', json={'model': 'ollama:x', 'action': 'load'})
    assert missing.status_code == 404
    assert missing.json() == {'detail': 'Node not found', 'code': 'node_not_found'}
    # Plain HTTPException gets a status-derived code
    no_job = client.get('/api/jobs/00000000-0000-0000-0000-000000000000')
    assert no_job.status_code == 404 and no_job.json()['code'] == 'not_found'
    # Request validation keeps pydantic's error list and adds a code
    invalid = client.post('/api/nodes/ghost/model-actions', json={'model': 'ollama:x', 'action': 'explode'})
    assert invalid.status_code == 422
    assert invalid.json()['code'] == 'validation_error' and isinstance(invalid.json()['detail'], list)
    # Host-lock errors keep the header the console relies on
    client.put('/api/agent/nodes/locked-2', headers=AUTH, json={'name': 'L2', 'mode': 'host'})
    client.patch('/api/nodes/locked-2/auth/password', json={'new_password': 'pw-1234'})
    locked = TestClient(main.app).patch('/api/nodes/locked-2/maintenance', json={'enabled': True})
    assert locked.json()['code'] == 'host_locked'
    assert locked.headers['X-Host-Auth-Required'] == 'true'


def test_external_model_action_inline_host_password(client):
    """External API verifies the inline password itself; no unlock cookie is minted as a side effect."""
    hb = {'name': 'Ext', 'mode': 'host', 'capabilities': ['ollama:llama3', 'ollama.model_control'],
          'model_catalog': [{'id': 'ollama:llama3', 'name': 'llama3', 'runtime': 'ollama',
                             'runtime_model': 'llama3', 'capability': 'ollama:llama3'}],
          'metrics': {'ollama': {'status': 'online', 'loaded_models_status': 'online', 'loaded_models': []}}}
    assert client.put('/api/agent/nodes/ext-host', headers=AUTH, json=hb).status_code == 200
    assert client.patch('/api/nodes/ext-host/auth/password', json={'new_password': 'ext-pass'}).status_code == 200
    api = TestClient(main.app)
    body = {'model': 'ollama:llama3', 'action': 'load'}
    locked = api.post('/api/v1/nodes/ext-host/model-actions', json=body)
    assert locked.status_code == 403 and locked.json()['code'] == 'host_locked'
    wrong = api.post('/api/v1/nodes/ext-host/model-actions', json={**body, 'host_password': 'nope'})
    assert wrong.status_code == 401 and wrong.json()['code'] == 'host_password_invalid'
    ok = api.post('/api/v1/nodes/ext-host/model-actions', json={**body, 'host_password': 'ext-pass'})
    assert ok.status_code == 201, ok.text
    assert ok.json()['parameters']['model_action'] == 'load'
    assert 'gcc_host_auth' not in ok.headers.get('set-cookie', '')
