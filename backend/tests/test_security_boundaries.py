"""Offline SQLite, ASGI/TestClient, and static regression tests for R2/R3/R4/R5,
C1-C7, H1-H19, and M3-M6 security and correctness boundaries.
"""
from __future__ import annotations

import asyncio
import base64
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import socket
import struct
import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock
import zlib

from fastapi.testclient import TestClient
import httpx
import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Mapper, sessionmaker
from sqlalchemy.pool import StaticPool
from starlette.requests import Request

from app import main  # import main first before external_api
from app import (
    artifacts,
    connections,
    external_api,
    host_auth,
    mcp_server,
    metrics,
    ssh_setup,
    web_auth,
    webhooks,
)
from app.db import Base
from app.models import Event, HardwareEvent, Job, JobArtifact, McpToken, Node, now

REPO_ROOT = Path(__file__).resolve().parents[2]
AGENT_TOKEN = 'sec-test-agent-token'
AGENT_HEADERS = {'X-Agent-Token': AGENT_TOKEN}
INTERNAL_SECRET = 'sec-test-internal-mcp-secret'


def _make_png(width: int = 8, height: int = 8) -> bytes:
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', crc)

    ihdr = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    raw_scanlines = b''.join(b'\x00' + b'\x20\x60\xa0' * width for _ in range(height))
    return b'\x89PNG\r\n\x1a\n' + _chunk(b'IHDR', ihdr) + _chunk(b'IDAT', zlib.compress(raw_scanlines)) + _chunk(b'IEND', b'')


def _make_asgi_request(
    *,
    path: str = '/api/connections/ssh/key',
    scheme: str = 'http',
    host_header: str = 'localhost',
    client: tuple[str, int] | None = ('127.0.0.1', 12345),
    headers: dict[str, str] | None = None,
) -> Request:
    raw_headers = [(b'host', host_header.encode('latin-1'))]
    for k, v in (headers or {}).items():
        raw_headers.append((k.lower().encode('latin-1'), v.encode('latin-1')))
    scope = {
        'type': 'http',
        'http_version': '1.1',
        'method': 'POST',
        'scheme': scheme,
        'path': path,
        'raw_path': path.encode('ascii'),
        'query_string': b'',
        'headers': raw_headers,
        'client': client,
        'server': ('localhost', 8088),
    }
    return Request(scope)


@pytest.fixture
def sqlite_env(monkeypatch, tmp_path):
    """Isolated in-memory SQLite environment for main.app + external_api + mcp_server."""
    host_auth.reset_rate_limit()
    web_auth.reset_rate_limit()
    eng = create_engine(
        'sqlite://',
        connect_args={'check_same_thread': False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(eng)
    SessionLocal = sessionmaker(eng, expire_on_commit=False)

    monkeypatch.setattr(main, 'Session', SessionLocal)
    monkeypatch.setattr(main, 'engine', eng)
    monkeypatch.setattr(main, 'insert', sqlite_insert)

    # SQLite returns naive datetimes from DateTime(timezone=True) columns; attach UTC on ORM load.
    def _attach_utc_on_load(target, _context):
        for col in target.__table__.columns:
            val = getattr(target, col.key, None)
            if isinstance(val, datetime) and val.tzinfo is None:
                setattr(target, col.key, val.replace(tzinfo=timezone.utc))

    event.listen(Mapper, 'load', _attach_utc_on_load)

    monkeypatch.setenv('GCC_ARTIFACTS_DIR', str(tmp_path))
    monkeypatch.setenv('ENABLE_REMOTE_WORKERS', 'false')
    monkeypatch.setenv('AGENT_TOKEN', AGENT_TOKEN)
    monkeypatch.setenv('MCP_INTERNAL_SECRET', INTERNAL_SECRET)
    monkeypatch.setenv('ENABLE_DEMO', 'true')
    monkeypatch.delenv('WEB_AUTH_PASSWORD', raising=False)
    monkeypatch.delenv('WEB_AUTH_USERNAME', raising=False)
    monkeypatch.delenv('WEB_AUTH_SECRET', raising=False)
    monkeypatch.delenv('HOST_AUTH_SECRET', raising=False)
    monkeypatch.delenv('METRICS_API_KEY', raising=False)
    monkeypatch.delenv('EXTERNAL_API_KEY', raising=False)
    monkeypatch.delenv('MCP_API_KEY', raising=False)
    monkeypatch.delenv('EXTERNAL_API_REQUIRE_AUTH', raising=False)
    monkeypatch.delenv('MCP_REQUIRE_AUTH', raising=False)
    monkeypatch.delenv('EXTERNAL_API_DEFAULT_ROLE', raising=False)
    monkeypatch.delenv('MCP_DEFAULT_ROLE', raising=False)
    monkeypatch.delenv('TRUSTED_PROXIES', raising=False)
    monkeypatch.delenv('GCC_WEBHOOK_BLOCK_PRIVATE', raising=False)
    monkeypatch.delenv('GCC_ALLOW_LOOPBACK_CONNECTIONS', raising=False)

    original_async_client = httpx.AsyncClient

    def patched_async_client(*args, **kwargs):
        kwargs['transport'] = httpx.ASGITransport(app=main.app)
        kwargs.setdefault('base_url', 'http://test-api')
        return original_async_client(*args, **kwargs)

    monkeypatch.setattr(mcp_server.httpx, 'AsyncClient', patched_async_client)

    try:
        with TestClient(main.app) as client:
            yield client, SessionLocal, tmp_path
    finally:
        event.remove(Mapper, 'load', _attach_utc_on_load)
        eng.dispose()


def _seed_host(client: TestClient, node_id: str = 'host-1', *, mode: str = 'host', simulated: bool = False) -> None:
    res = client.put(
        f'/api/agent/nodes/{node_id}',
        headers=AGENT_HEADERS,
        json={
            'name': node_id,
            'mode': mode,
            'capabilities': ['ollama:llama3'],
            'model_catalog': [{
                'id': 'ollama:llama3',
                'name': 'llama3',
                'runtime': 'ollama',
                'runtime_model': 'llama3',
                'capability': 'ollama:llama3',
                'model_type': 'llm',
            }],
            'metrics': {
                'simulated': simulated,
                'gpus': [{
                    'index': 0,
                    'name': 'RTX 4090',
                    'utilization': 25,
                    'memory_used_mb': 2048,
                    'memory_total_mb': 24576,
                    'temperature_c': 50,
                    'power_w': 110,
                }],
                'ollama': {'status': 'online', 'loaded_models': [{'name': 'llama3'}]},
            },
        },
    )
    assert res.status_code == 200, res.text


# ---------------------------------------------------------------------------
# 1. Auth & Secret Boundaries (R2 / C1 / C2 / M4 / H3 / H4 / H5 / H6 / H14)
# ---------------------------------------------------------------------------

def test_signing_keys_never_derive_from_agent_token(monkeypatch):
    monkeypatch.delenv('WEB_AUTH_SECRET', raising=False)
    monkeypatch.delenv('HOST_AUTH_SECRET', raising=False)
    monkeypatch.setenv('AGENT_TOKEN', 'agent-secret-alpha')
    w1 = web_auth._signing_key()
    h1 = host_auth._signing_key()

    monkeypatch.setenv('AGENT_TOKEN', 'agent-secret-beta')
    w2 = web_auth._signing_key()
    h2 = host_auth._signing_key()

    assert w1 == w2
    assert h1 == h2
    assert w1 != h1


def test_host_auth_password_fingerprint_and_legacy_cookie_rejected(sqlite_env):
    client, SessionLocal, _ = sqlite_env
    _seed_host(client, 'node-fp')

    # Set initial host password
    assert client.patch('/api/nodes/node-fp/auth/password', json={'new_password': 'pass-one'}).status_code == 200
    unlock = client.post('/api/nodes/node-fp/auth/unlock', json={'password': 'pass-one'})
    assert unlock.status_code == 200
    token_v1 = unlock.json()['token']

    # Valid token allows protected operation
    assert client.patch(
        '/api/nodes/node-fp/maintenance',
        headers={host_auth.HEADER_NAME: token_v1},
        json={'enabled': True},
    ).status_code == 200

    # Simulate DB password hash replacement while auth_version remains unchanged
    with SessionLocal.begin() as db:
        node = db.get(Node, 'node-fp')
        assert node is not None
        node.auth_password_hash = host_auth.hash_password('pass-two')

    # Token bound to old password_hash fingerprint MUST be rejected even with same auth_version
    blocked = client.patch(
        '/api/nodes/node-fp/maintenance',
        headers={host_auth.HEADER_NAME: token_v1},
        json={'enabled': False},
    )
    assert blocked.status_code == 403
    assert blocked.headers.get('X-Host-Auth-Required') == 'true'

    # Legacy 2-element cookie `[auth_version, exp]` without password fingerprint MUST be rejected
    with SessionLocal() as db:
        node = db.get(Node, 'node-fp')
        assert node is not None
        legacy_cookie = host_auth._sign_payload({'u': {'node-fp': [node.auth_version, 9999999999]}})
        req = _make_asgi_request(headers={'cookie': f'{host_auth.COOKIE_NAME}={legacy_cookie}'})
        assert host_auth.get_node_unlock_expiry(req, node) is None


def test_web_auth_enabled_closes_external_mcp_metrics_and_blocks_agent_token(sqlite_env, monkeypatch):
    client, _, _ = sqlite_env
    _seed_host(client, 'node-sec')
    monkeypatch.setenv('WEB_AUTH_PASSWORD', 'console-secret-123')

    # Default roles MUST be 'read' (never 'admin')
    assert external_api._default_api_role() == 'read'
    assert mcp_server._default_role() == 'read'

    # Unauthenticated requests rejected on /api/*, /v1/*, /api/v1/*, /metrics, /mcp
    for path in ('/api/overview', '/v1/models', '/api/v1/models', '/api/v1/jobs', '/metrics'):
        assert client.get(path).status_code == 401

    # AGENT_TOKEN MUST work on /api/agent/* and MUST be rejected (401) everywhere else
    assert client.put('/api/agent/nodes/node-sec', headers=AGENT_HEADERS, json={'name': 'node-sec', 'mode': 'host'}).status_code == 200
    for path in ('/api/overview', '/v1/models', '/api/v1/models', '/metrics'):
        assert client.get(path, headers=AGENT_HEADERS).status_code == 401

    # /api/mcp/tokens/verify rejects AGENT_TOKEN (401) and accepts X-GCC-Internal-Token
    assert client.post('/api/mcp/tokens/verify', headers=AGENT_HEADERS, json={'token': ''}).status_code == 401
    v_res = client.post(
        '/api/mcp/tokens/verify',
        headers={web_auth.INTERNAL_MCP_HEADER: INTERNAL_SECRET},
        json={'token': ''},
    )
    assert v_res.status_code == 200
    assert v_res.json()['auth_required'] is True
    assert v_res.json()['web_auth_enabled'] is True

    # MCP authenticate_http_token rejects anonymous caller (401) when WEB_AUTH_PASSWORD is enabled
    caller, status, _ = asyncio.run(mcp_server.authenticate_http_token(''))
    assert caller is None
    assert status == 401

    asgi_mcp = mcp_server.McpAuthMiddleware(mcp_server.mcp.streamable_http_app())
    with TestClient(asgi_mcp) as mcp_client:
        assert mcp_client.post('/mcp', json={'jsonrpc': '2.0', 'id': 1, 'method': 'tools/list'}).status_code == 401
        assert mcp_client.post('/mcp', headers=AGENT_HEADERS, json={'jsonrpc': '2.0', 'id': 1, 'method': 'tools/list'}).status_code == 401

    # Valid Web Auth cookie unlocks /api/*, /v1/*, /api/v1/*, and /metrics...
    login = client.post('/api/auth/login', json={'username': 'admin', 'password': 'console-secret-123'})
    assert login.status_code == 200
    assert client.get('/api/v1/models').status_code == 200
    assert client.get('/metrics').status_code == 200

    # ...BUT an explicit invalid Bearer/X-API-Key header MUST still fail 401 rather than falling back to Web Auth cookie
    assert client.get('/v1/models', headers={'Authorization': 'Bearer bad-token'}).status_code == 401
    assert client.get('/api/v1/models', headers={'X-API-Key': 'bad-token'}).status_code == 401


def test_non_ascii_token_headers_return_401_not_500(sqlite_env, monkeypatch):
    client, _, _ = sqlite_env
    monkeypatch.setenv('WEB_AUTH_PASSWORD', 'secret-pw')
    monkeypatch.setenv('METRICS_API_KEY', 'metrics-pw')
    monkeypatch.setenv('EXTERNAL_API_KEY', 'ext-pw')
    non_ascii = '密碼-token-🔑'

    non_ascii_bytes = 'tökén-éñü'.encode('utf-8')
    assert client.put('/api/agent/nodes/n1', headers=[(b'x-agent-token', non_ascii_bytes)], json={'name': 'n1', 'mode': 'host'}).status_code == 401
    assert client.post('/api/mcp/tokens/verify', headers=[(b'x-gcc-internal-token', non_ascii_bytes)], json={'token': ''}).status_code == 401
    assert client.get('/api/v1/models', headers=[(b'authorization', b'Bearer ' + non_ascii_bytes)]).status_code == 401
    assert client.get('/metrics', headers=[(b'x-api-key', non_ascii_bytes)]).status_code == 401

    # Also verify direct ASGI call with arbitrary UTF-8 header bytes returns 401, not 500
    from fastapi import HTTPException
    with pytest.raises(HTTPException) as exc1:
        main.agent_auth(x_agent_token=non_ascii)
    assert exc1.value.status_code == 401
    req_non_ascii = _make_asgi_request(headers={web_auth.INTERNAL_MCP_HEADER: 'abc\xe9'})
    assert web_auth.has_valid_internal_mcp_token(req_non_ascii) is False


def test_proxy_ip_extraction_rate_limit_and_bounded_failed_attempts(sqlite_env, monkeypatch):
    client, _, _ = sqlite_env
    monkeypatch.setenv('WEB_AUTH_PASSWORD', 'rate-secret')

    # Without TRUSTED_PROXIES, spoofed X-Forwarded-For from testclient MUST NOT bypass rate limit
    for i in range(web_auth.RATE_LIMIT_MAX_FAILURES):
        res = client.post(
            '/api/auth/login',
            json={'username': 'admin', 'password': 'wrong'},
            headers={'X-Forwarded-For': f'203.0.113.{i + 1}'},
        )
        assert res.status_code == 401
    throttled = client.post(
        '/api/auth/login',
        json={'username': 'admin', 'password': 'rate-secret'},
        headers={'X-Forwarded-For': '203.0.113.250'},
    )
    assert throttled.status_code == 429

    # Right-to-left extraction behind TRUSTED_PROXIES (including IPv4-mapped IPv6 ::ffff:...)
    monkeypatch.setenv('TRUSTED_PROXIES', '127.0.0.1, 172.16.0.0/12')
    req_rtl = _make_asgi_request(
        client=('::ffff:172.18.0.5', 1234),
        headers={'x-forwarded-for': '198.51.100.7, 203.0.113.9, ::ffff:172.18.0.2'},
    )
    assert web_auth.extract_client_ip(req_rtl) == '203.0.113.9'

    # Bound _failed_attempts <= MAX_FAILED_ATTEMPT_KEYS (4096) in both web_auth and host_auth
    web_auth.reset_rate_limit()
    host_auth.reset_rate_limit()
    for i in range(web_auth.MAX_FAILED_ATTEMPT_KEYS + 50):
        web_auth.record_auth_failure(_make_asgi_request(client=(f'10.1.{i // 250}.{i % 250}', 1000)))
        host_auth.record_auth_failure(_make_asgi_request(client=(f'10.2.{i // 250}.{i % 250}', 1000)), 'node-1')
    assert len(web_auth._failed_attempts) <= web_auth.MAX_FAILED_ATTEMPT_KEYS
    assert len(host_auth._failed_attempts) <= host_auth.MAX_FAILED_ATTEMPT_KEYS


def test_mcp_resolve_source_and_external_api_tenant_isolation_and_allowed_hosts(sqlite_env, monkeypatch):
    client, SessionLocal, _ = sqlite_env
    _seed_host(client, 'host-iso')

    # MCP resolve_source MUST lock authenticated caller to caller.source_tag
    tok = mcp_server._caller_var.set(
        mcp_server.McpCaller(authenticated=True, role='infer', source_tag='tenant-a', client_name='a')
    )
    try:
        assert mcp_server.resolve_source('spoofed-tenant') == 'tenant-a'
    finally:
        mcp_server._caller_var.reset(tok)

    # Default MCP transport security must NOT include 'mcp:*'
    monkeypatch.delenv('MCP_ALLOWED_HOSTS', raising=False)
    monkeypatch.delenv('MCP_ALLOWED_ORIGINS', raising=False)
    ts_settings = mcp_server._build_transport_security()
    assert 'mcp:*' not in ts_settings.allowed_hosts

    # External API tenant isolation for non-admin tokens
    tok_a = client.post('/api/mcp/tokens', json={'name': 'Tenant A', 'role': 'infer', 'source_tag': 'tenant-a'}).json()['token']
    tok_b = client.post('/api/mcp/tokens', json={'name': 'Tenant B', 'role': 'infer', 'source_tag': 'tenant-b'}).json()['token']

    job_a = client.post(
        '/api/v1/jobs',
        headers={'Authorization': f'Bearer {tok_a}'},
        json={'name': 'A Job', 'source': 'spoof-attempt', 'model': 'ollama:llama3', 'prompt': 'hello'},
    )
    assert job_a.status_code == 201
    job_a_id = job_a.json()['id']
    assert job_a.json()['source'] == 'tenant-a'

    # Attach an artifact to job A directly in DB + disk so tenant B isolation can be tested on /api/v1/artifacts/{id}
    art_meta = artifacts.store_artifact_file('art-tenant-a', _make_png(), 'out.png', 'image/png')
    with SessionLocal.begin() as db:
        db.add(JobArtifact(
            id='art-tenant-a',
            job_id=job_a_id,
            filename=art_meta['filename'],
            mime_type=art_meta['mime_type'],
            size_bytes=art_meta['size_bytes'],
            width=art_meta['width'],
            height=art_meta['height'],
            sha256=art_meta['sha256'],
            storage_path=art_meta['storage_path'],
        ))

    headers_b = {'Authorization': f'Bearer {tok_b}'}
    assert client.get('/api/v1/jobs', headers=headers_b).json() == []
    assert client.get(f'/api/v1/jobs/{job_a_id}', headers=headers_b).status_code == 403
    assert client.get(f'/api/v1/jobs/{job_a_id}/explain', headers=headers_b).status_code == 403
    assert client.post(f'/api/v1/jobs/{job_a_id}/cancel', headers=headers_b).status_code == 403
    assert client.post(f'/api/v1/jobs/{job_a_id}/retry', headers=headers_b).status_code == 403
    assert client.get('/api/v1/artifacts/art-tenant-a', headers=headers_b).status_code == 403
    assert client.get('/api/v1/artifacts/art-tenant-a', headers={'Authorization': f'Bearer {tok_a}'}).status_code == 200


# ---------------------------------------------------------------------------
# 2. Onboarding & Proxy Guards (R3 / C7)
# ---------------------------------------------------------------------------

def test_ssh_guard_and_local_only_proxy_anti_spoofing(sqlite_env, monkeypatch):
    client, _, _ = sqlite_env

    # 1. request.client is None -> 403 (never AttributeError / 500)
    from fastapi import HTTPException
    req_no_client = _make_asgi_request(client=None)
    with pytest.raises(HTTPException) as exc_guard:
        ssh_setup.guard(req_no_client)
    assert exc_guard.value.status_code == 403
    with pytest.raises(HTTPException) as exc_local:
        ssh_setup.local_only(req_no_client)
    assert exc_local.value.status_code == 403

    # 2. Direct loopback + Host: localhost passes guard() & local_only()
    req_direct = _make_asgi_request(client=('127.0.0.1', 50000), host_header='localhost')
    ssh_setup.guard(req_direct)
    ssh_setup.local_only(req_direct)

    # 3. Untrusted Host: localhost with X-Forwarded-For from 127.0.0.1 (e.g. cloudflared/proxy) -> 403
    monkeypatch.setenv('TRUSTED_PROXIES', '127.0.0.1')
    req_spoof = _make_asgi_request(
        client=('127.0.0.1', 50000),
        host_header='localhost',
        headers={'x-forwarded-for': '203.0.113.5'},
    )
    with pytest.raises(HTTPException) as exc_spoof:
        ssh_setup.guard(req_spoof)
    assert exc_spoof.value.status_code == 403
    with pytest.raises(HTTPException) as exc_spoof_local:
        ssh_setup.local_only(req_spoof)
    assert exc_spoof_local.value.status_code == 403

    # HTTP TestClient against /api/connections/ssh/key behind TRUSTED_PROXIES + HTTPS + Web Auth
    monkeypatch.setenv('WEB_AUTH_PASSWORD', 'ssh-console-pw')
    monkeypatch.setenv('TRUSTED_PROXIES', '127.0.0.1, testclient')
    # Log in over trusted X-Forwarded-Proto: https so Secure cookie is issued
    login = client.post(
        '/api/auth/login',
        json={'username': 'admin', 'password': 'ssh-console-pw'},
        headers={'X-Forwarded-Proto': 'https'},
    )
    assert login.status_code == 200

    # Mock paramiko so guard() passing reaches SSH connect without real TCP
    fake_transport = MagicMock()
    fake_transport.get_remote_server_key.return_value.asbytes.return_value = b'ssh-test-key'
    monkeypatch.setattr(ssh_setup.socket, 'create_connection', MagicMock())
    monkeypatch.setattr(ssh_setup.paramiko, 'Transport', MagicMock())
    ssh_setup.paramiko.Transport.return_value.__enter__.return_value = fake_transport

    # Without TRUSTED_PROXIES matching testclient -> rejected (403)
    monkeypatch.setenv('TRUSTED_PROXIES', '10.99.99.99')
    assert client.post(
        '/api/connections/ssh/key',
        json={'ip': '192.168.1.10'},
        headers={'X-Forwarded-Proto': 'https'},
    ).status_code == 403

    # With TRUSTED_PROXIES allowing 127.0.0.1 (or testclient via direct check)
    # Note: TestClient uses peer='testclient', so test guard() directly with peer='172.18.0.2'
    monkeypatch.setenv('TRUSTED_PROXIES', '172.16.0.0/12')
    cookie_val = client.cookies.get(web_auth.COOKIE_NAME)
    assert cookie_val
    proxied_req = _make_asgi_request(
        client=('172.18.0.2', 443),
        host_header='gpu.example.com',
        headers={
            'x-forwarded-for': '203.0.113.5, 172.18.0.2',
            'x-forwarded-proto': 'https',
            'cookie': f'{web_auth.COOKIE_NAME}={cookie_val}',
        },
    )
    ssh_setup.guard(proxied_req)


# ---------------------------------------------------------------------------
# 3. unknown Job Slot Recovery & host_auth on Node Config (R4 / C3 / H11 / M3 / M7)
# ---------------------------------------------------------------------------

def test_unknown_job_recovery_cancel_report_resolve_and_reconcile(sqlite_env, monkeypatch):
    client, SessionLocal, _ = sqlite_env
    _seed_host(client, 'node-rec')
    assert client.patch('/api/nodes/node-rec/auth/password', json={'new_password': 'ops-secret'}).status_code == 200

    scheduled_hooks: list[tuple[dict, str, str | None]] = []
    monkeypatch.setattr(main, 'schedule_webhook_delivery', lambda j, u, s=None: scheduled_hooks.append((j, u, s)))
    monkeypatch.setenv('GCC_WEBHOOK_BLOCK_PRIVATE', 'false')

    monkeypatch.setenv('EXTERNAL_API_KEY', 'ext-resolve-key')
    # Submit job with webhook (via /api/v1/jobs) and claim it
    j1 = client.post(
        '/api/v1/jobs',
        headers={'Authorization': 'Bearer ext-resolve-key'},
        json={
            'name': 'Lease Loss Job',
            'source': 'web',
            'model': 'ollama:llama3',
            'prompt': 'hi',
            'webhook_url': 'https://hooks.example.com/j1',
            'webhook_secret': 'sec1',
        },
    )
    assert j1.status_code == 201
    job_id = j1.json()['id']

    claim1 = client.post('/api/agent/nodes/node-rec/claim', headers=AGENT_HEADERS).json()['job']
    assert claim1['id'] == job_id
    attempt_id = claim1['attempt_id']

    # Expire lease and run reconcile() -> transitions to unknown AND schedules webhook (M7)
    with SessionLocal.begin() as db:
        job = db.get(Job, job_id)
        assert job is not None
        job.lease_until = now() - timedelta(seconds=10)
    main.reconcile()

    assert client.get(f'/api/jobs/{job_id}').json()['status'] == 'unknown'
    assert len(scheduled_hooks) == 1
    assert scheduled_hooks[0][0]['status'] == 'unknown'
    assert scheduled_hooks[0][1] == 'https://hooks.example.com/j1'

    # cancel() on unknown MUST return 409 (never loop unknown <-> cancelling)
    cancel_res = client.post(f'/api/jobs/{job_id}/cancel')
    assert cancel_res.status_code == 409

    # Late running report on unknown (without cancel_requested) MUST NOT revert to running or clear error (H11)
    late_rep = client.post(
        f'/api/agent/jobs/{job_id}/report',
        headers=AGENT_HEADERS,
        json={'node_id': 'node-rec', 'attempt_id': attempt_id, 'status': 'running', 'progress': 50},
    )
    assert late_rep.status_code == 200
    assert late_rep.json()['status'] == 'unknown'
    saved = client.get(f'/api/jobs/{job_id}').json()
    assert saved['status'] == 'unknown'
    assert saved['error']

    # Slot remains blocked while unknown -> /claim returns None
    j2 = client.post('/api/jobs', json={'name': 'Waiting Job', 'source': 'web', 'model': 'ollama:llama3', 'prompt': 'next'})
    assert j2.status_code == 201
    assert client.post('/api/agent/nodes/node-rec/claim', headers=AGENT_HEADERS).json()['job'] is None

    # resolve() enforces Web Auth (when enabled) + host_auth (403 X-Host-Auth-Required: true)
    monkeypatch.setenv('WEB_AUTH_PASSWORD', 'resolve-web-pw')
    assert client.post(f'/api/jobs/{job_id}/resolve', json={'resolution': 'failed'}).status_code == 401
    assert client.post('/api/auth/login', json={'username': 'admin', 'password': 'resolve-web-pw'}).status_code == 200

    locked_res = client.post(f'/api/jobs/{job_id}/resolve', json={'resolution': 'failed', 'reason': 'killed on host'})
    assert locked_res.status_code == 403
    assert locked_res.headers.get('X-Host-Auth-Required') == 'true'

    # Unlock host and resolve via /api/jobs/{id}/resolve
    assert client.post('/api/nodes/node-rec/auth/unlock', json={'password': 'ops-secret'}).status_code == 200
    resolved = client.post(f'/api/jobs/{job_id}/resolve', json={'resolution': 'cancelled', 'reason': 'Process killed manually'})
    assert resolved.status_code == 200, resolved.text
    r_data = resolved.json()
    assert r_data['status'] == 'cancelled'
    assert r_data['cancel_requested'] is True
    assert r_data['error'] == 'Process killed manually'

    # Audit Event + HardwareEvent recorded + webhook scheduled
    with SessionLocal() as db:
        events = db.scalars(select(Event).where(Event.job_id == job_id)).all()
        assert any('強制結案' in e.message for e in events)
        hw_events = db.scalars(select(HardwareEvent).where(HardwareEvent.node_id == 'node-rec', HardwareEvent.event_type == 'job_resolved')).all()
        assert len(hw_events) == 1
    assert any(h[0]['status'] == 'cancelled' and h[0]['id'] == job_id for h in scheduled_hooks)

    # Slot is now free -> /claim picks up j2
    claim2 = client.post('/api/agent/nodes/node-rec/claim', headers=AGENT_HEADERS).json()['job']
    assert claim2 is not None and claim2['id'] == j2.json()['id']

    # Also verify /api/v1/jobs/{id}/resolve works with host_password overlay
    monkeypatch.delenv('WEB_AUTH_PASSWORD', raising=False)
    with SessionLocal.begin() as db:
        j3 = Job(id='j-ext-unknown', name='Ext Unknown', source='api', model='ollama:llama3', status='unknown', node_id='node-rec')
        db.add(j3)
    ext_res = client.post(
        '/api/v1/jobs/j-ext-unknown/resolve',
        headers={'Authorization': 'Bearer ext-resolve-key'},
        json={'resolution': 'failed', 'reason': 'resolved via v1', 'host_password': 'ops-secret'},
    )
    assert ext_res.status_code == 200
    assert ext_res.json()['status'] == 'failed'


def test_host_auth_enforced_on_node_config_endpoints(sqlite_env):
    client, _, _ = sqlite_env
    _seed_host(client, 'node-cfg')
    assert client.patch('/api/nodes/node-cfg/auth/password', json={'new_password': 'cfg-secret'}).status_code == 200

    endpoints = [
        ('/api/nodes/node-cfg/maintenance', {'enabled': True}),
        ('/api/nodes/node-cfg/default-runtime', {'runtime': 'ollama'}),
        ('/api/nodes/node-cfg/model-aliases', {'model': 'ollama:llama3', 'alias': 'my-llama'}),
        ('/api/nodes/node-cfg/hidden-models', {'hide': ['ollama:llama3'], 'unhide': []}),
    ]
    for path, body in endpoints:
        res = client.patch(path, json=body)
        assert res.status_code == 403, f'{path} was not guarded by host_auth'
        assert res.headers.get('X-Host-Auth-Required') == 'true'

    assert client.post('/api/nodes/node-cfg/auth/unlock', json={'password': 'cfg-secret'}).status_code == 200
    for path, body in endpoints:
        assert client.patch(path, json=body).status_code == 200


# ---------------------------------------------------------------------------
# 4. SSRF, Artifacts & Prometheus Metrics (H1 / H2 / H19 / M5)
# ---------------------------------------------------------------------------

def test_webhook_and_connection_ssrf_protections(sqlite_env, monkeypatch):
    client, _, _ = sqlite_env
    monkeypatch.setenv('GCC_WEBHOOK_BLOCK_PRIVATE', 'true')

    for bad_url in (
        'http://127.0.0.1:8080/hook',
        'http://10.0.0.5/hook',
        'http://100.64.0.1/hook',
        'http://[::ffff:127.0.0.1]/hook',
        'http://169.254.169.254/latest/meta-data',
    ):
        with pytest.raises(ValueError):
            webhooks.validate_webhook_url(bad_url)

    # DNS OSError fails closed when GCC_WEBHOOK_BLOCK_PRIVATE=true
    monkeypatch.setattr(webhooks.socket, 'getaddrinfo', MagicMock(side_effect=OSError('dns error')))
    with pytest.raises(ValueError):
        webhooks.validate_webhook_url('https://unresolvable.example.invalid/hook')

    # /api/connections/test rejects cloud metadata & loopback by default
    assert client.post('/api/connections/test', json={'url': 'http://169.254.169.254'}).status_code == 422
    assert client.post('/api/connections/test', json={'url': 'http://127.0.0.1'}).status_code == 422
    assert client.post('/api/connections/test', json={'url': 'http://[::1]'}).status_code == 422
    assert client.post('/api/connections/test', json={'url': 'http://localhost'}).status_code == 422

    monkeypatch.setenv('GCC_ALLOW_LOOPBACK_CONNECTIONS', 'true')
    assert connections.validate_connection_origin('http://[::1]') == 'http://[::1]'


def test_artifact_mime_validation_headers_and_terminal_job_rejection(sqlite_env):
    client, SessionLocal, _ = sqlite_env
    _seed_host(client, 'node-art')

    # Spoofed HTML/SVG labeled as image/png MUST raise ValueError
    with pytest.raises(ValueError):
        artifacts.store_artifact_file('bad-html', b'<html><script>alert(1)</script></html>', 'x.png', 'image/png')
    with pytest.raises(ValueError):
        artifacts.store_artifact_file('bad-svg', b'<svg onload=alert(1)></svg>', 'x.png', 'image/png')

    # Valid job upload + response security headers
    j_res = client.post('/api/jobs', json={'name': 'Img Job', 'source': 'web', 'model': 'ollama:llama3', 'prompt': 'draw a cat'})
    assert j_res.status_code == 201, j_res.text
    j = j_res.json()
    claimed = client.post('/api/agent/nodes/node-art/claim', headers=AGENT_HEADERS).json()['job']
    png_b64 = base64.b64encode(_make_png()).decode('ascii')

    up = client.post(
        f"/api/agent/jobs/{j['id']}/artifacts",
        headers=AGENT_HEADERS,
        json={
            'node_id': 'node-art',
            'attempt_id': claimed['attempt_id'],
            'filename': 'gen"evil\n.png',
            'mime_type': 'image/png',
            'data_base64': png_b64,
        },
    )
    assert up.status_code == 201, up.text
    art_id = up.json()['artifact_id']

    dl = client.get(f'/api/artifacts/{art_id}')
    assert dl.status_code == 200
    assert dl.headers.get('X-Content-Type-Options') == 'nosniff'
    assert dl.headers.get('Content-Security-Policy') == "sandbox; default-src 'none'"

    # Complete the job, then upload to terminal job MUST fail with 409
    assert client.post(
        f"/api/agent/jobs/{j['id']}/report",
        headers=AGENT_HEADERS,
        json={'node_id': 'node-art', 'attempt_id': claimed['attempt_id'], 'status': 'completed', 'progress': 100},
    ).status_code == 200
    up_term = client.post(
        f"/api/agent/jobs/{j['id']}/artifacts",
        headers=AGENT_HEADERS,
        json={
            'node_id': 'node-art',
            'attempt_id': claimed['attempt_id'],
            'filename': 'late.png',
            'mime_type': 'image/png',
            'data_base64': png_b64,
        },
    )
    assert up_term.status_code == 409


def test_prometheus_metrics_simulated_labels_and_source_deduplication(sqlite_env):
    client, SessionLocal, _ = sqlite_env
    _seed_host(client, 'real-1', mode='host', simulated=False)
    _seed_host(client, 'demo-1', mode='demo', simulated=True)

    # Seed jobs with '', '   ', and 'unknown' sources -> must aggregate into ONE source="unknown" series
    with SessionLocal.begin() as db:
        for i, src in enumerate(('', '   ', 'unknown')):
            db.add(Job(id=f'src-unk-{i}', name=f'u{i}', source=src, model='demo.progress', status='queued'))

    res = client.get('/metrics')
    assert res.status_code == 200
    body = res.text

    assert 'gcc_nodes_total{status="online",simulated="false"} 1' in body
    assert 'gcc_nodes_total{status="online",simulated="true"} 1' in body
    assert 'gcc_node_active_slot{node_id="real-1",node_name="real-1",simulated="false"} 0' in body
    assert 'gcc_node_active_slot{node_id="demo-1",node_name="demo-1",simulated="true"} 0' in body
    assert 'gcc_gpu_utilization_percent{node_id="real-1",gpu_index="0",gpu_name="RTX 4090",simulated="false"} 25' in body
    assert 'gcc_gpu_utilization_percent{node_id="demo-1",gpu_index="0",gpu_name="RTX 4090",simulated="true"} 25' in body

    unknown_lines = [line for line in body.splitlines() if line.startswith('gcc_jobs_by_source_total{source="unknown",status="queued"}')]
    assert unknown_lines == ['gcc_jobs_by_source_total{source="unknown",status="queued"} 3']


# ---------------------------------------------------------------------------
# 5. Scripts & Static Checks (H6 / H8 / H9 / M6 / C5 / C6 / C7)
# ---------------------------------------------------------------------------

def test_scripts_infra_and_frontend_static_invariants():
    # 1. bash -n syntax check on all scripts/*.sh
    for script in sorted((REPO_ROOT / 'scripts').glob('*.sh')):
        proc = subprocess.run(['bash', '-n', str(script)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f'{script.name} failed bash -n: {proc.stderr}'

    # 2. nginx.conf preserves $http_host on /mcp
    nginx_text = (REPO_ROOT / 'frontend' / 'nginx.conf').read_text(encoding='utf-8')
    mcp_block = re.search(r'location\s*=\s*/mcp\s*\{[^}]+\}', nginx_text)
    assert mcp_block is not None
    assert 'proxy_set_header Host $http_host;' in mcp_block.group(0)
    assert 'Host mcp:8001' not in mcp_block.group(0)

    # 3. backend/Dockerfile prepares /app/data/artifacts owned by appuser
    dockerfile_text = (REPO_ROOT / 'backend' / 'Dockerfile').read_text(encoding='utf-8')
    assert '/app/data/artifacts' in dockerfile_text
    assert 'chown -R appuser:appuser /app/data' in dockerfile_text

    # 4. AddHost.tsx exposes both HTTP connection and SSH setup tabs
    add_host_text = (REPO_ROOT / 'frontend' / 'src' / 'components' / 'AddHost.tsx').read_text(encoding='utf-8')
    assert "id:'http'" in add_host_text or "id: 'http'" in add_host_text
    assert "id:'ssh'" in add_host_text or "id: 'ssh'" in add_host_text
    assert '<SshSetup' in add_host_text

    # 5. modelDrag.tsx HostVramDropCard calls all hooks before early `return null`
    model_drag_text = (REPO_ROOT / 'frontend' / 'src' / 'components' / 'modelDrag.tsx').read_text(encoding='utf-8')
    start_idx = model_drag_text.find('export function HostVramDropCard(')
    assert start_idx != -1
    next_export = model_drag_text.find('\nexport ', start_idx + 1)
    fn_body = model_drag_text[start_idx:next_export] if next_export != -1 else model_drag_text[start_idx:]
    ret_idx = fn_body.find('return null')
    assert ret_idx != -1
    after_return = fn_body[ret_idx:]
    assert not re.search(r'\buse(?:Memo|State|Effect|Callback|Ref|Context)\s*\(', after_return)

    # 6. api.ts LLM_RUNTIMES includes vllm, llamacpp, mlx
    api_ts_text = (REPO_ROOT / 'frontend' / 'src' / 'api.ts').read_text(encoding='utf-8')
    rt_match = re.search(r'LLM_RUNTIMES\s*=\s*\[([^\]]+)\]', api_ts_text)
    assert rt_match is not None
    for rt in ('ollama', 'lmstudio', 'vllm', 'llamacpp', 'mlx'):
        assert f"'{rt}'" in rt_match.group(1)
