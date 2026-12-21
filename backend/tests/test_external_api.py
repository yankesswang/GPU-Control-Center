"""Comprehensive tests for External API (OpenAI-compatible + Native REST), Unified Auth/RBAC,
ComfyUI image generation & artifacts, SSE streaming, Idempotency-Key, Webhooks, and runtime unit tests.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import struct
import threading
import time
import zlib
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app import db as app_db
from app import host_auth, main, runtimes, services, webhooks
from app.db import Base, engine


AGENT_TOKEN = 'ext-api-test-agent-token'
AGENT_HEADERS = {'X-Agent-Token': AGENT_TOKEN}
INTERNAL_TOKEN = 'ext-api-internal-token'
INTERNAL_HEADERS = {'X-Internal-Token': INTERNAL_TOKEN}


def _make_png(width: int = 16, height: int = 12) -> bytes:
    """Create a valid minimal RGB PNG with exact dimensions for header sniffing."""
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', crc)

    ihdr = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    raw_scanlines = b''.join(b'\x00' + b'\x40\x80\xc0' * width for _ in range(height))
    idat = zlib.compress(raw_scanlines)
    return b'\x89PNG\r\n\x1a\n' + _chunk(b'IHDR', ihdr) + _chunk(b'IDAT', idat) + _chunk(b'IEND', b'')


@pytest.fixture
def env(monkeypatch, tmp_path):
    host_auth.reset_rate_limit()
    schema = 'test_' + uuid4().hex
    with engine.begin() as conn:
        conn.execute(text(f'CREATE SCHEMA {schema}'))
    test_engine = create_engine(engine.url, connect_args={'options': f'-csearch_path={schema}'})
    Base.metadata.create_all(test_engine)

    monkeypatch.setattr(app_db, 'Session', sessionmaker(test_engine, expire_on_commit=False))
    monkeypatch.setattr(app_db, 'engine', test_engine)
    monkeypatch.setenv('GCC_ARTIFACTS_DIR', str(tmp_path))
    monkeypatch.setenv('ENABLE_REMOTE_WORKERS', 'false')
    monkeypatch.setenv('AGENT_TOKEN', AGENT_TOKEN)
    monkeypatch.setenv('INTERNAL_API_TOKEN', INTERNAL_TOKEN)
    monkeypatch.delenv('WEB_AUTH_PASSWORD', raising=False)
    monkeypatch.setenv('ENABLE_DEMO', 'true')
    monkeypatch.delenv('MCP_API_KEY', raising=False)
    monkeypatch.delenv('EXTERNAL_API_KEY', raising=False)
    monkeypatch.setenv('MCP_REQUIRE_AUTH', 'false')
    monkeypatch.setenv('EXTERNAL_API_REQUIRE_AUTH', 'false')
    monkeypatch.setenv('MCP_DEFAULT_ROLE', 'admin')
    monkeypatch.setenv('EXTERNAL_API_DEFAULT_ROLE', 'admin')
    monkeypatch.setenv('GCC_WEBHOOK_BLOCK_PRIVATE', 'false')

    with TestClient(main.app) as client:
        yield client, tmp_path

    test_engine.dispose()
    with engine.begin() as conn:
        conn.execute(text(f'DROP SCHEMA {schema} CASCADE'))


def _register_llm_host(client: TestClient, node_id: str = 'gpu-node-01'):
    llm = {
        'id': 'lmstudio:qwen3-8b',
        'name': 'qwen3-8b',
        'runtime': 'lmstudio',
        'model_type': 'llm',
        'runtime_model': 'qwen3-8b',
        'capability': 'lmstudio:qwen3-8b',
        'description': 'Test LLM',
    }
    embed = {
        'id': 'lmstudio:bge-m3',
        'name': 'bge-m3',
        'runtime': 'lmstudio',
        'model_type': 'embedding',
        'runtime_model': 'bge-m3',
        'capability': 'lmstudio:bge-m3',
        'description': 'Test embedding',
    }
    payload = {
        'name': node_id,
        'mode': 'host',
        'capabilities': [llm['id'], embed['id'], 'lmstudio.model_control'],
        'model_catalog': [llm, embed],
        'metrics': {
            'simulated': False,
            'cpu_percent': 10.0,
            'ram_percent': 30.0,
            'ram_total_gb': 64.0,
            'gpus': [
                {
                    'index': 0,
                    'name': 'RTX 4090',
                    'utilization': 12,
                    'memory_used_mb': 2048,
                    'memory_total_mb': 24576,
                    'temperature_c': 42,
                    'power_w': 60.0,
                }
            ],
            'lmstudio': {
                'status': 'online',
                'models': 2,
                'loaded_models_status': 'online',
                'loaded_models': [{'name': 'qwen3-8b', 'vram_bytes': 4_000_000_000}],
                'gpu_placement_supported': True,
            },
        },
    }
    res = client.put(f'/api/agent/nodes/{node_id}', headers=AGENT_HEADERS, json=payload)
    assert res.status_code == 200, res.text
    return llm


def _register_comfyui_host(client: TestClient, node_id: str = 'comfy-node-01', extra_caps: tuple[str, ...] = ()):
    ckpt = {
        'id': 'comfyui:sdxl.safetensors',
        'name': 'sdxl.safetensors',
        'runtime': 'comfyui',
        'model_type': 'checkpoint',
        'runtime_model': 'sdxl.safetensors',
        'capability': 'comfyui:sdxl.safetensors',
        'description': 'ComfyUI · checkpoints · sdxl.safetensors',
    }
    payload = {
        'name': node_id,
        'mode': 'host',
        'capabilities': [
            'comfyui.model_control',
            'comfyui.txt2img',
            'comfyui.workflow',
            'comfyui:sdxl.safetensors',
            *extra_caps,
        ],
        'model_catalog': [ckpt],
        'metrics': {
            'simulated': False,
            'cpu_percent': 14.0,
            'ram_percent': 40.0,
            'ram_total_gb': 64.0,
            'gpus': [
                {
                    'index': 0,
                    'name': 'RTX 4090',
                    'utilization': 10,
                    'memory_used_mb': 3072,
                    'memory_total_mb': 24576,
                    'temperature_c': 45,
                    'power_w': 70.0,
                }
            ],
            'comfyui': {
                'status': 'online',
                'queue_status': 'online',
                'models_status': 'online',
                'running': [],
                'pending': [],
                'gpu_placement_supported': True,
            },
        },
    }
    res = client.put(f'/api/agent/nodes/{node_id}', headers=AGENT_HEADERS, json=payload)
    assert res.status_code == 200, res.text
    return ckpt


def _claim_until_found(client: TestClient, node_id: str, timeout_s: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = client.post(f'/api/agent/nodes/{node_id}/claim', headers=AGENT_HEADERS)
        assert res.status_code == 200, res.text
        job = res.json().get('job')
        if job is not None:
            return job
        time.sleep(0.05)
    raise AssertionError(f'Timed out waiting for node {node_id} to claim a job')


# ---------------------------------------------------------------------------
# 1. Unified Auth, Protocol Scopes & RBAC
# ---------------------------------------------------------------------------


def test_unified_auth_scopes_rbac_and_source_locking(env):
    client, _ = env
    _register_llm_host(client)
    _register_comfyui_host(client)

    # Open local mode when no tokens exist
    info0 = client.get('/api/v1/info')
    assert info0.status_code == 200
    assert info0.json()['auth_enabled'] is False
    assert info0.json()['caller']['authenticated'] is False
    assert client.get('/v1/models').status_code == 200
    assert client.get('/api/v1/models').status_code == 200

    # Issue API-only token -> gcc_api_ prefix, api: default source_tag, rejected on MCP verify
    api_only_res = client.post('/api/mcp/tokens', json={
        'name': 'Web App',
        'role': 'infer',
        'allowed_apis': ['api'],
    })
    assert api_only_res.status_code == 201, api_only_res.text
    api_only = api_only_res.json()
    assert api_only['token'].startswith('gcc_api_')
    assert api_only['source_tag'] == 'api:web-app'
    assert api_only['allowed_apis'] == ['api']

    # Passes External API via Bearer and X-API-Key
    assert client.get('/api/v1/models', headers={'Authorization': f"Bearer {api_only['token']}"}).status_code == 200
    assert client.get('/v1/models', headers={'X-API-Key': api_only['token']}).status_code == 200

    # AGENT_TOKEN is strictly rejected on /api/mcp/tokens/verify (401)
    assert client.post('/api/mcp/tokens/verify', headers=AGENT_HEADERS, json={'token': api_only['token']}).status_code == 401

    # Rejected by MCP verify with reason == 'protocol_not_allowed'
    mcp_v = client.post('/api/mcp/tokens/verify', headers=INTERNAL_HEADERS, json={'token': api_only['token']})
    assert mcp_v.status_code == 200
    assert mcp_v.json()['valid'] is False
    assert mcp_v.json()['reason'] == 'protocol_not_allowed'

    # Issue MCP-only token -> passes MCP verify, rejected with 403 on External API
    mcp_only = client.post('/api/mcp/tokens', json={
        'name': 'Claude Desktop',
        'role': 'admin',
        'allowed_apis': ['mcp'],
    }).json()
    assert mcp_only['token'].startswith('gcc_mcp_')
    assert mcp_only['source_tag'] == 'mcp:claude-desktop'
    mcp_v_ok = client.post('/api/mcp/tokens/verify', headers=INTERNAL_HEADERS, json={'token': mcp_only['token']}).json()
    assert mcp_v_ok['valid'] is True
    assert mcp_v_ok['allowed_apis'] == ['mcp']
    assert client.get('/v1/models', headers={'Authorization': f"Bearer {mcp_only['token']}"}).status_code == 403
    assert client.get('/api/v1/jobs', headers={'Authorization': f"Bearer {mcp_only['token']}"}).status_code == 403

    # Issue dual-protocol token ['mcp', 'api'] -> works on both
    dual = client.post('/api/mcp/tokens', json={
        'name': 'Dual Agent',
        'role': 'read',
        'allowed_apis': ['mcp', 'api'],
    }).json()
    assert client.post('/api/mcp/tokens/verify', headers=INTERNAL_HEADERS, json={'token': dual['token']}).json()['valid'] is True
    assert client.get('/v1/models', headers={'Authorization': f"Bearer {dual['token']}"}).status_code == 200
    assert client.get('/api/v1/models', headers={'Authorization': f"Bearer {dual['token']}"}).status_code == 200

    # Missing & invalid token -> 401
    r_missing = client.get('/v1/models')
    assert r_missing.status_code == 401
    assert r_missing.headers.get('www-authenticate') == 'Bearer'
    assert client.get('/api/v1/jobs', headers={'Authorization': 'Bearer gcc_api_invalid_bogus'}).status_code == 401

    # RBAC: read token
    read_tok = client.post('/api/mcp/tokens', json={
        'name': 'Read Only',
        'role': 'read',
        'allowed_apis': ['api'],
    }).json()
    read_h = {'Authorization': f"Bearer {read_tok['token']}"}
    assert client.get('/v1/models', headers=read_h).status_code == 200
    assert client.get('/api/v1/nodes', headers=read_h).status_code == 200
    assert client.get('/api/v1/jobs', headers=read_h).status_code == 200
    assert client.post('/v1/chat/completions', headers=read_h, json={
        'model': 'auto',
        'messages': [{'role': 'user', 'content': 'hi'}],
    }).status_code == 403
    assert client.post('/api/v1/text/generate', headers=read_h, json={
        'prompt': 'hi',
        'wait': False,
    }).status_code == 403
    assert client.post('/api/v1/images/generate', headers=read_h, json={
        'prompt': 'a cat',
        'wait': False,
    }).status_code == 403
    assert client.post('/api/v1/nodes/gpu-node-01/model-actions', headers=read_h, json={
        'model': 'lmstudio:qwen3-8b',
        'action': 'unload',
    }).status_code == 403

    # RBAC: infer token + source locking
    infer_tok = client.post('/api/mcp/tokens', json={
        'name': 'Infer Service',
        'role': 'infer',
        'source_tag': 'svc:locked-infer',
        'allowed_apis': ['api'],
    }).json()
    infer_h = {'Authorization': f"Bearer {infer_tok['token']}"}

    # Source locking: spoofed body source and header source are overridden by token's source_tag
    txt_res = client.post(
        '/api/v1/text/generate',
        headers={**infer_h, 'X-GCC-Source': 'spoofed-header'},
        json={'prompt': 'hello', 'source': 'spoofed-body', 'wait': False},
    )
    assert txt_res.status_code == 202, txt_res.text
    txt_job = txt_res.json()['job']
    assert txt_job['source'] == 'svc:locked-infer'

    img_res = client.post(
        '/api/v1/images/generate',
        headers=infer_h,
        json={'prompt': 'sunset over mountains', 'source': 'spoofed-img', 'wait': False},
    )
    assert img_res.status_code == 202, img_res.text
    img_job = img_res.json()['job']
    assert img_job['source'] == 'svc:locked-infer'

    # Infer token can cancel & retry
    cancel_res = client.post(f"/api/v1/jobs/{txt_job['id']}/cancel", headers=infer_h)
    assert cancel_res.status_code == 200
    assert cancel_res.json()['status'] == 'cancelled'
    retry_res = client.post(f"/api/v1/jobs/{txt_job['id']}/retry", headers=infer_h)
    assert retry_res.status_code == 201
    assert retry_res.json()['id'] != txt_job['id']
    assert retry_res.json()['source'] == 'svc:locked-infer'

    # Infer token cannot call model-actions
    assert client.post('/api/v1/nodes/gpu-node-01/model-actions', headers=infer_h, json={
        'model': 'lmstudio:qwen3-8b',
        'action': 'unload',
    }).status_code == 403

    # Cancel remaining queued jobs on gpu-node-01 so admin model-action isn't blocked by pending jobs
    client.post(f"/api/v1/jobs/{retry_res.json()['id']}/cancel", headers=infer_h)
    client.post(f"/api/v1/jobs/{img_job['id']}/cancel", headers=infer_h)

    # RBAC: admin token can call model-actions (and source is locked)
    admin_tok = client.post('/api/mcp/tokens', json={
        'name': 'Ops Admin',
        'role': 'admin',
        'source_tag': 'svc:ops-admin',
        'allowed_apis': ['api'],
    }).json()
    admin_h = {'Authorization': f"Bearer {admin_tok['token']}"}
    ma_res = client.post('/api/v1/nodes/gpu-node-01/model-actions', headers=admin_h, json={
        'model': 'lmstudio:qwen3-8b',
        'action': 'unload',
        'source': 'attempted-spoof',
    })
    assert ma_res.status_code == 201, ma_res.text
    assert ma_res.json()['source'] == 'svc:ops-admin'
    assert ma_res.json()['parameters']['model_action'] == 'unload'

    # Revoking token immediately causes 401
    assert client.post(f"/api/mcp/tokens/{api_only['id']}/revoke").status_code == 200
    assert client.get('/v1/models', headers={'Authorization': f"Bearer {api_only['token']}"}).status_code == 401


# ---------------------------------------------------------------------------
# 2. OpenAI-Compatible Text & Vision (/v1/models, /v1/chat/completions)
# ---------------------------------------------------------------------------


def test_openai_models_and_chat_completions_sync_vision(env):
    client, _ = env
    _register_llm_host(client)
    _register_comfyui_host(client)

    # GET /v1/models includes LLM, ComfyUI checkpoint, synthetic auto & comfyui:auto, excludes demo.progress
    m_res = client.get('/v1/models')
    assert m_res.status_code == 200
    body = m_res.json()
    assert body['object'] == 'list'
    ids = [item['id'] for item in body['data']]
    assert ids[0] == 'auto'
    assert 'lmstudio:qwen3-8b' in ids
    assert 'comfyui:sdxl.safetensors' in ids
    assert 'comfyui:auto' in ids
    assert 'demo.progress' not in ids

    png_b64 = base64.b64encode(_make_png(8, 8)).decode('ascii')
    data_url = f'data:image/png;base64,{png_b64}'

    for requested_model in ('auto', 'qwen3-8b'):
        claimed_holder: dict = {}

        def worker():
            claimed = _claim_until_found(client, 'gpu-node-01')
            claimed_holder['job'] = claimed  # noqa: B023 - thread is joined within this iteration
            rep = client.post(
                f"/api/agent/jobs/{claimed['id']}/report",
                headers=AGENT_HEADERS,
                json={
                    'node_id': 'gpu-node-01',
                    'attempt_id': claimed['attempt_id'],
                    'progress': 100,
                    'status': 'completed',
                    'result': {
                        'text': f'Vision reply for {requested_model}',  # noqa: B023
                        'thinking': 'Inspecting image',
                        'tokens_generated': 27,
                        'tokens_per_second': 62.5,
                        'total_duration_ms': 430,
                        'simulated': False,
                    },
                },
            )
            assert rep.status_code == 200, rep.text

        t = threading.Thread(target=worker, daemon=True)
        t.start()

        chat_res = client.post(
            '/v1/chat/completions',
            headers={
                'X-GCC-SLA': 'realtime',
                'X-GCC-Priority': '7',
            },
            json={
                'model': requested_model,
                'stream': False,
                'max_tokens': 128,
                'temperature': 0.3,
                'messages': [
                    {'role': 'system', 'content': 'You are a concise vision assistant.'},
                    {
                        'role': 'user',
                        'content': [
                            {'type': 'text', 'text': 'What is in this image?'},
                            {'type': 'image_url', 'image_url': {'url': data_url}},
                        ],
                    },
                ],
            },
        )
        t.join(timeout=5)
        assert chat_res.status_code == 200, chat_res.text
        data = chat_res.json()
        claimed = claimed_holder['job']

        assert data['object'] == 'chat.completion'
        assert data['id'] == f"chatcmpl-{claimed['id']}"
        assert data['model'] == 'lmstudio:qwen3-8b'
        assert data['choices'][0]['index'] == 0
        assert data['choices'][0]['finish_reason'] == 'stop'
        assert data['choices'][0]['message']['role'] == 'assistant'
        assert data['choices'][0]['message']['content'] == f'Vision reply for {requested_model}'
        assert data['choices'][0]['message']['reasoning_content'] == 'Inspecting image'
        assert data['usage'] == {'prompt_tokens': 0, 'completion_tokens': 27, 'total_tokens': 27}
        assert data['gcc']['job_id'] == claimed['id']
        assert data['gcc']['node_id'] == 'gpu-node-01'
        assert data['gcc']['tokens_per_second'] == 62.5

        # Verify claimed job carried messages (system + vision image_url), sla_class, priority
        assert claimed['priority'] == 7
        assert claimed['parameters']['sla_class'] == 'realtime'
        assert claimed['parameters']['messages'][0] == {
            'role': 'system',
            'content': 'You are a concise vision assistant.',
        }
        user_content = claimed['parameters']['messages'][1]['content']
        assert user_content[1]['type'] == 'image_url'
        assert user_content[1]['image_url']['url'] == data_url


def test_openai_chat_completions_streaming_sse(env):
    client, _ = env
    _register_llm_host(client)

    def worker():
        claimed = _claim_until_found(client, 'gpu-node-01')
        job_id = claimed['id']
        attempt_id = claimed['attempt_id']

        client.post(
            f'/api/agent/jobs/{job_id}/report',
            headers=AGENT_HEADERS,
            json={
                'node_id': 'gpu-node-01',
                'attempt_id': attempt_id,
                'progress': 30,
                'status': 'running',
                'runtime_state': {'phase': 'generating', 'text': 'Hello ', 'thinking': 'Plan '},
            },
        )
        time.sleep(0.3)
        client.post(
            f'/api/agent/jobs/{job_id}/report',
            headers=AGENT_HEADERS,
            json={
                'node_id': 'gpu-node-01',
                'attempt_id': attempt_id,
                'progress': 70,
                'status': 'running',
                'runtime_state': {'phase': 'generating', 'text': 'Hello local GPU!', 'thinking': 'Plan ok'},
            },
        )
        time.sleep(0.3)
        client.post(
            f'/api/agent/jobs/{job_id}/report',
            headers=AGENT_HEADERS,
            json={
                'node_id': 'gpu-node-01',
                'attempt_id': attempt_id,
                'progress': 100,
                'status': 'completed',
                'runtime_state': {'phase': 'completed', 'text': 'Hello local GPU!', 'thinking': 'Plan ok'},
                'result': {
                    'text': 'Hello local GPU!',
                    'thinking': 'Plan ok',
                    'tokens_generated': 11,
                    'simulated': False,
                },
            },
        )

    t = threading.Thread(target=worker, daemon=True)
    t.start()

    chunks: list[dict] = []
    saw_done = False
    with client.stream(
        'POST',
        '/v1/chat/completions',
        json={
            'model': 'auto',
            'stream': True,
            'messages': [{'role': 'user', 'content': 'Say hello'}],
        },
    ) as resp:
        assert resp.status_code == 200
        assert 'text/event-stream' in resp.headers.get('content-type', '')
        assert resp.headers.get('x-gcc-job-id')
        for line in resp.iter_lines():
            if not line or not line.startswith('data:'):
                continue
            payload_str = line[5:].strip()
            if payload_str == '[DONE]':
                saw_done = True
                break
            chunks.append(json.loads(payload_str))

    t.join(timeout=5)
    assert saw_done is True
    assert len(chunks) >= 3
    assert all(c['object'] == 'chat.completion.chunk' for c in chunks)
    reconstructed = ''.join(c['choices'][0]['delta'].get('content', '') for c in chunks)
    reconstructed_thinking = ''.join(c['choices'][0]['delta'].get('reasoning_content', '') for c in chunks)
    assert reconstructed == 'Hello local GPU!'
    assert reconstructed_thinking == 'Plan ok'
    assert chunks[-1]['choices'][0]['finish_reason'] == 'stop'
    assert chunks[-1]['usage']['completion_tokens'] == 11


# ---------------------------------------------------------------------------
# 3. OpenAI-Compatible Image Generation (/v1/images/generations) & Artifacts
# ---------------------------------------------------------------------------


def test_openai_images_generations_503_and_b64_and_url_artifacts(env):
    client, tmp_path = env

    # 503 when no online ComfyUI host exists
    no_host = client.post('/v1/images/generations', json={
        'prompt': 'a glowing neon owl',
        'model': 'comfyui:auto',
        'size': '512x512',
    })
    assert no_host.status_code == 503

    # Register ComfyUI host
    _register_comfyui_host(client)
    png_bytes = _make_png(24, 16)
    png_b64 = base64.b64encode(png_bytes).decode('ascii')

    # Case 1: response_format='b64_json'
    art_holder: dict = {}

    def worker_image(seed_val: int):
        claimed = _claim_until_found(client, 'comfy-node-01')
        up_res = client.post(
            f"/api/agent/jobs/{claimed['id']}/artifacts",
            headers=AGENT_HEADERS,
            json={
                'node_id': 'comfy-node-01',
                'attempt_id': claimed['attempt_id'],
                'filename': 'owl_0001.png',
                'mime_type': 'image/png',
                'data_base64': png_b64,
            },
        )
        assert up_res.status_code == 201, up_res.text
        art_meta = up_res.json()
        art_holder['meta'] = art_meta
        rep = client.post(
            f"/api/agent/jobs/{claimed['id']}/report",
            headers=AGENT_HEADERS,
            json={
                'node_id': 'comfy-node-01',
                'attempt_id': claimed['attempt_id'],
                'progress': 100,
                'status': 'completed',
                'result': {
                    'simulated': False,
                    'runtime': 'comfyui',
                    'model': 'sdxl.safetensors',
                    'seed': seed_val,
                    'images': [art_meta],
                    'total_duration_ms': 950,
                },
            },
        )
        assert rep.status_code == 200, rep.text

    t1 = threading.Thread(target=worker_image, args=(1337,), daemon=True)
    t1.start()
    res_b64 = client.post('/v1/images/generations', json={
        'prompt': 'a glowing neon owl',
        'model': 'comfyui:sdxl.safetensors',
        'size': '512x512',
        'response_format': 'b64_json',
    })
    t1.join(timeout=5)
    assert res_b64.status_code == 200, res_b64.text
    body_b64 = res_b64.json()
    assert len(body_b64['data']) == 1
    item1 = body_b64['data'][0]
    assert base64.b64decode(item1['b64_json']) == png_bytes
    assert item1['width'] == 24
    assert item1['height'] == 16
    assert body_b64['gcc']['seed'] == 1337
    # Ensure artifact was stored inside tmp_path
    art_id_1 = item1['artifact_id']
    assert (tmp_path / f'{art_id_1}.png').is_file()

    # Issue a token to verify authenticated /api/v1/artifacts/{id} AND /api/artifacts/{id}
    tok = client.post('/api/mcp/tokens', json={
        'name': 'Image Client',
        'role': 'infer',
        'allowed_apis': ['api'],
    }).json()['token']
    auth_h = {'Authorization': f'Bearer {tok}'}

    # Case 2: response_format='url'
    t2 = threading.Thread(target=worker_image, args=(2026,), daemon=True)
    t2.start()
    res_url = client.post('/v1/images/generations', headers=auth_h, json={
        'prompt': 'crystal lake at sunrise',
        'model': 'comfyui:auto',
        'size': '512x512',
        'response_format': 'url',
    })
    t2.join(timeout=5)
    assert res_url.status_code == 200, res_url.text
    body_url = res_url.json()
    item2 = body_url['data'][0]
    art_id_2 = item2['artifact_id']
    assert 'b64_json' not in item2
    assert item2['url'] == f'/api/v1/artifacts/{art_id_2}'
    assert item2['width'] == 24
    assert item2['height'] == 16

    # GET /api/v1/artifacts/{id} requires token and returns exact PNG
    assert client.get(f'/api/v1/artifacts/{art_id_2}').status_code == 401
    v1_art = client.get(f'/api/v1/artifacts/{art_id_2}', headers=auth_h)
    assert v1_art.status_code == 200
    assert v1_art.headers['content-type'].startswith('image/png')
    assert v1_art.content == png_bytes

    # GET /api/artifacts/{id} returns exact PNG
    pub_art = client.get(f'/api/artifacts/{art_id_2}')
    assert pub_art.status_code == 200
    assert pub_art.headers['content-type'].startswith('image/png')
    assert pub_art.content == png_bytes

    # Job detail exposes sniffed artifact metadata
    job_detail = client.get(f"/api/v1/jobs/{body_url['gcc']['job_id']}", headers=auth_h).json()
    assert len(job_detail['artifacts']) == 1
    assert job_detail['artifacts'][0]['width'] == 24
    assert job_detail['artifacts'][0]['height'] == 16
    assert job_detail['artifacts'][0]['mime_type'] == 'image/png'


# ---------------------------------------------------------------------------
# 4. Native REST API: ComfyUI workflow, Idempotency-Key, SSE, Webhooks
# ---------------------------------------------------------------------------


def test_native_comfy_workflow_routing_and_idempotency_key(env):
    client, _ = env
    _register_llm_host(client, 'llm-only-node')
    _register_comfyui_host(client, 'comfy-node-01')

    png_b64 = base64.b64encode(_make_png(8, 8)).decode('ascii')
    custom_wf = {
        '1': {'class_type': 'CheckpointLoaderSimple', 'inputs': {'ckpt_name': 'sdxl.safetensors'}},
        '6': {'class_type': 'KSampler', 'inputs': {'seed': 1, 'steps': 20}},
    }

    wf_res = client.post(
        '/api/v1/images/generate',
        headers={'Idempotency-Key': 'wf-idem-001'},
        json={
            'wait': False,
            'workflow': custom_wf,
            'overrides': {'6': {'seed': 777}},
            'input_images': {'ref.png': f'data:image/png;base64,{png_b64}'},
        },
    )
    assert wf_res.status_code == 202, wf_res.text
    wf_body = wf_res.json()
    assert wf_body['idempotent_reused'] is False
    wf_job = wf_body['job']
    assert wf_job['model'] == 'comfyui:workflow'
    assert wf_job['parameters']['task_type'] == 'comfy_workflow'
    assert wf_job['parameters']['overrides'] == {'6': {'seed': 777}}
    assert 'ref.png' in wf_job['parameters']['input_images']

    # Repeat same Idempotency-Key -> returns same job_id without creating a second job
    wf_dup = client.post(
        '/api/v1/images/generate',
        headers={'Idempotency-Key': 'wf-idem-001'},
        json={
            'wait': False,
            'workflow': custom_wf,
            'overrides': {'6': {'seed': 777}},
        },
    )
    assert wf_dup.status_code == 202
    assert wf_dup.json()['idempotent_reused'] is True
    assert wf_dup.json()['job_id'] == wf_body['job_id']
    assert len(client.get('/api/v1/jobs').json()) == 1

    # Different Idempotency-Key -> creates a new job
    wf_new = client.post(
        '/api/v1/images/generate',
        headers={'Idempotency-Key': 'wf-idem-002'},
        json={'wait': False, 'workflow': custom_wf},
    )
    assert wf_new.status_code == 202
    assert wf_new.json()['idempotent_reused'] is False
    assert wf_new.json()['job_id'] != wf_body['job_id']
    assert len(client.get('/api/v1/jobs').json()) == 2

    # Scheduler routing: LLM-only node cannot claim comfyui:workflow, ComfyUI node claims it
    llm_claim = client.post('/api/agent/nodes/llm-only-node/claim', headers=AGENT_HEADERS).json()
    assert llm_claim['job'] is None
    comfy_claim = client.post('/api/agent/nodes/comfy-node-01/claim', headers=AGENT_HEADERS).json()
    assert comfy_claim['job'] is not None
    assert comfy_claim['job']['id'] == wf_body['job_id']
    assert comfy_claim['job']['model'] == 'comfyui:workflow'


def test_native_job_stream_sse(env):
    client, _ = env
    _register_llm_host(client)

    sub = client.post('/api/v1/text/generate', json={'prompt': 'Count to three', 'wait': False})
    assert sub.status_code == 202
    job_id = sub.json()['job_id']

    def worker():
        claimed = _claim_until_found(client, 'gpu-node-01')
        assert claimed['id'] == job_id
        attempt_id = claimed['attempt_id']
        time.sleep(0.15)
        client.post(
            f'/api/agent/jobs/{job_id}/report',
            headers=AGENT_HEADERS,
            json={
                'node_id': 'gpu-node-01',
                'attempt_id': attempt_id,
                'progress': 40,
                'status': 'running',
                'runtime_state': {'phase': 'generating', 'text': 'One, '},
            },
        )
        time.sleep(0.3)
        client.post(
            f'/api/agent/jobs/{job_id}/report',
            headers=AGENT_HEADERS,
            json={
                'node_id': 'gpu-node-01',
                'attempt_id': attempt_id,
                'progress': 80,
                'status': 'running',
                'runtime_state': {'phase': 'generating', 'text': 'One, two, three.'},
            },
        )
        time.sleep(0.3)
        client.post(
            f'/api/agent/jobs/{job_id}/report',
            headers=AGENT_HEADERS,
            json={
                'node_id': 'gpu-node-01',
                'attempt_id': attempt_id,
                'progress': 100,
                'status': 'completed',
                'runtime_state': {'phase': 'completed', 'text': 'One, two, three.'},
                'result': {'text': 'One, two, three.', 'tokens_generated': 5, 'simulated': False},
            },
        )

    t = threading.Thread(target=worker, daemon=True)
    t.start()

    events: list[tuple[str, dict]] = []
    current_event = ''
    with client.stream('GET', f'/api/v1/jobs/{job_id}/stream') as resp:
        assert resp.status_code == 200
        assert 'text/event-stream' in resp.headers.get('content-type', '')
        for line in resp.iter_lines():
            if line.startswith('event:'):
                current_event = line[6:].strip()
            elif line.startswith('data:'):
                events.append((current_event, json.loads(line[5:].strip())))

    t.join(timeout=5)
    event_names = [name for name, _ in events]
    assert 'status' in event_names
    assert 'delta' in event_names
    assert event_names[-1] == 'completed'
    delta_text = ''.join(payload.get('text', '') for name, payload in events if name == 'delta')
    assert delta_text == 'One, two, three.'
    assert events[-1][1]['status'] == 'completed'


def test_webhook_secret_redaction_and_delivery_hooks(env, monkeypatch):
    client, _ = env
    _register_llm_host(client)

    recorded_hooks: list[tuple[dict, str | None, str | None]] = []

    def fake_schedule(job_dict, webhook_url, webhook_secret=None):
        recorded_hooks.append((job_dict, webhook_url, webhook_secret))

    monkeypatch.setattr(webhooks, 'schedule_webhook_delivery', fake_schedule)

    # Submit job with webhook_url + webhook_secret
    sub = client.post('/api/v1/jobs', json={
        'task_type': 'text_generate',
        'prompt': 'Webhook test 1',
        'webhook_url': 'https://hooks.example.com/gcc',
        'webhook_secret': 'whsec_top_secret_123',
    })
    assert sub.status_code == 201, sub.text
    job1 = sub.json()
    job1_id = job1['id']

    # Verify webhook_secret is NEVER exposed in any job endpoint
    assert 'webhook_secret' not in job1.get('parameters', {})
    assert job1['parameters']['webhook_url'] == 'https://hooks.example.com/gcc'

    for url in ('/api/jobs', f'/api/jobs/{job1_id}', '/api/v1/jobs', f'/api/v1/jobs/{job1_id}'):
        resp = client.get(url)
        assert resp.status_code == 200
        assert 'whsec_top_secret_123' not in resp.text
        assert 'webhook_secret' not in resp.text

    # Complete job1 -> triggers schedule_webhook_delivery
    claimed = _claim_until_found(client, 'gpu-node-01')
    assert claimed['id'] == job1_id
    assert 'webhook_secret' not in claimed.get('parameters', {})
    rep = client.post(
        f'/api/agent/jobs/{job1_id}/report',
        headers=AGENT_HEADERS,
        json={
            'node_id': 'gpu-node-01',
            'attempt_id': claimed['attempt_id'],
            'progress': 100,
            'status': 'completed',
            'result': {'text': 'Done!', 'simulated': False},
        },
    )
    assert rep.status_code == 200
    assert len(recorded_hooks) == 1
    snap1, url1, sec1 = recorded_hooks[0]
    assert snap1['id'] == job1_id
    assert snap1['status'] == 'completed'
    assert 'webhook_secret' not in snap1.get('parameters', {})
    assert url1 == 'https://hooks.example.com/gcc'
    assert sec1 == 'whsec_top_secret_123'

    # Queued job cancelled -> triggers schedule_webhook_delivery
    sub2 = client.post('/api/v1/jobs', json={
        'task_type': 'text_generate',
        'prompt': 'Webhook cancel test',
        'webhook_url': 'https://hooks.example.com/cancel',
        'webhook_secret': 'whsec_cancel_456',
    })
    assert sub2.status_code == 201
    job2_id = sub2.json()['id']
    can = client.post(f'/api/v1/jobs/{job2_id}/cancel')
    assert can.status_code == 200
    assert len(recorded_hooks) == 2
    snap2, url2, sec2 = recorded_hooks[1]
    assert snap2['id'] == job2_id
    assert snap2['status'] == 'cancelled'
    assert url2 == 'https://hooks.example.com/cancel'
    assert sec2 == 'whsec_cancel_456'

    # Unit test deliver_webhook + sign_webhook_payload signature header
    captured_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(200, json={'ok': True})

    with httpx.Client(transport=httpx.MockTransport(handler)) as mock_client:
        ok = webhooks.deliver_webhook(
            snap1,
            'https://hooks.example.com/gcc',
            'whsec_top_secret_123',
            client=mock_client,
        )
    assert ok is True
    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req.headers['x-gcc-event'] == 'job.completed'
    assert req.headers['x-gcc-job-id'] == job1_id
    expected_sig = webhooks.sign_webhook_payload(req.content, 'whsec_top_secret_123')
    raw_hmac = 'sha256=' + hmac.new(b'whsec_top_secret_123', req.content, hashlib.sha256).hexdigest()
    assert expected_sig == raw_hmac
    assert req.headers['x-gcc-signature'] == expected_sig
    sent_json = json.loads(req.content.decode('utf-8'))
    assert sent_json['event'] == 'job.completed'
    assert sent_json['job_id'] == job1_id
    assert 'webhook_secret' not in req.content.decode('utf-8')


def test_webhook_ssrf_blocks_private_loopback_and_dns_errors(monkeypatch):
    monkeypatch.setenv('GCC_WEBHOOK_BLOCK_PRIVATE', 'true')
    for bad in ('http://127.0.0.1/hook', 'http://10.0.0.5/hook', 'http://100.64.0.1/hook', 'http://[::ffff:127.0.0.1]/hook'):
        with pytest.raises(ValueError):
            webhooks.validate_webhook_url(bad)
    monkeypatch.setattr(webhooks.socket, 'getaddrinfo', lambda *a, **kw: (_ for _ in ()).throw(OSError('dns fail')))
    with pytest.raises(ValueError):
        webhooks.validate_webhook_url('https://hooks.example.invalid/hook')


# ---------------------------------------------------------------------------
# 5. Unit Tests: generate_comfyui & generate_ollama (Multimodal / JSON)
# ---------------------------------------------------------------------------


def test_unit_generate_comfyui_image_generate_and_img2img(monkeypatch):
    monkeypatch.setattr(services.time, 'sleep', lambda _: None)
    png_bytes = _make_png(32, 24)
    in_b64 = base64.b64encode(png_bytes).decode('ascii')

    calls: list[tuple[str, str]] = []
    submitted_prompt: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.method == 'POST' and request.url.path == '/upload/image':
            return httpx.Response(200, json={'name': 'uploaded_ref.png', 'subfolder': ''})
        if request.method == 'POST' and request.url.path == '/prompt':
            body = json.loads(request.content.decode('utf-8'))
            submitted_prompt.update(body['prompt'])
            return httpx.Response(200, json={'prompt_id': 'pid-txt2img'})
        if request.method == 'GET' and request.url.path == '/history/pid-txt2img':
            return httpx.Response(200, json={
                'pid-txt2img': {
                    'status': {'status_str': 'success', 'completed': True},
                    'outputs': {
                        '8': {
                            'images': [{'filename': 'gcc_api_0001.png', 'subfolder': 'sub', 'type': 'output'}],
                        }
                    },
                }
            })
        if request.method == 'GET' and request.url.path == '/view':
            assert request.url.params['filename'] == 'gcc_api_0001.png'
            assert request.url.params['subfolder'] == 'sub'
            assert request.url.params['type'] == 'output'
            return httpx.Response(200, content=png_bytes, headers={'Content-Type': 'image/png'})
        raise AssertionError(f'Unexpected request: {request.method} {request.url}')

    reports: list[dict] = []

    def report(**kwargs):
        reports.append(kwargs)
        return {'status': 'running'}

    uploaded_artifacts: list[tuple[bytes, str, str]] = []

    def upload_artifact(raw: bytes, filename: str, mime_type: str) -> dict:
        uploaded_artifacts.append((raw, filename, mime_type))
        return {
            'artifact_id': 'art-1',
            'filename': filename,
            'mime_type': mime_type,
            'size_bytes': len(raw),
            'url': '/api/artifacts/art-1',
            'api_url': '/api/v1/artifacts/art-1',
        }

    job = {
        'id': 'job-img-1',
        'model': 'comfyui:sdxl.safetensors',
        'parameters': {
            'task_type': 'image_generate',
            'prompt': 'cyberpunk rooftop garden',
            'negative_prompt': 'blurry',
            'width': 512,
            'height': 512,
            'steps': 18,
            'cfg': 6.5,
            'seed': 4242,
            'input_image': f'data:image/png;base64,{in_b64}',
            'denoise': 0.65,
            'lora_name': 'detail.safetensors',
            'lora_strength_model': 0.7,
            'lora_strength_clip': 0.6,
        },
    }

    with httpx.Client(base_url='http://comfy.local', transport=httpx.MockTransport(handler)) as client:
        services.generate_comfyui(client, job, report, upload_artifact=upload_artifact)

    assert ('POST', '/upload/image') in calls
    assert ('POST', '/prompt') in calls
    assert ('GET', '/history/pid-txt2img') in calls
    assert ('GET', '/view') in calls

    # Verify img2img + LoRA + KSampler nodes in constructed ComfyUI prompt graph
    assert submitted_prompt['1']['inputs']['ckpt_name'] == 'sdxl.safetensors'
    assert submitted_prompt['10']['class_type'] == 'LoraLoader'
    assert submitted_prompt['10']['inputs']['lora_name'] == 'detail.safetensors'
    assert submitted_prompt['4']['class_type'] == 'LoadImage'
    assert submitted_prompt['4']['inputs']['image'] == 'uploaded_ref.png'
    assert submitted_prompt['5']['class_type'] == 'VAEEncode'
    assert submitted_prompt['6']['inputs']['seed'] == 4242
    assert submitted_prompt['6']['inputs']['steps'] == 18
    assert submitted_prompt['6']['inputs']['denoise'] == 0.65

    assert len(uploaded_artifacts) == 1
    assert uploaded_artifacts[0] == (png_bytes, 'gcc_api_0001.png', 'image/png')
    final = reports[-1]
    assert final['status'] == 'completed'
    assert final['progress'] == 100
    assert final['result']['seed'] == 4242
    assert final['result']['images'][0]['artifact_id'] == 'art-1'


def test_unit_generate_comfyui_workflow_overrides_and_cancel_interrupt(monkeypatch):
    monkeypatch.setattr(services.time, 'sleep', lambda _: None)
    png_bytes = _make_png(16, 16)
    in_b64 = base64.b64encode(png_bytes).decode('ascii')

    # Part A: comfy_workflow with overrides + input_images
    base_workflow = {
        '1': {'class_type': 'LoadImage', 'inputs': {'image': 'ref.png'}},
        '6': {'class_type': 'KSampler', 'inputs': {'seed': 1, 'steps': 25}},
    }
    captured_wf: dict = {}
    uploaded_names: list[str] = []

    def ok_handler(request: httpx.Request) -> httpx.Response:
        if request.method == 'POST' and request.url.path == '/upload/image':
            uploaded_names.append('uploaded')
            return httpx.Response(200, json={'name': 'ref.png', 'subfolder': ''})
        if request.method == 'POST' and request.url.path == '/prompt':
            captured_wf.update(json.loads(request.content.decode('utf-8'))['prompt'])
            return httpx.Response(200, json={'prompt_id': 'pid-wf-1'})
        if request.method == 'GET' and request.url.path == '/history/pid-wf-1':
            return httpx.Response(200, json={
                'pid-wf-1': {
                    'status': {'status_str': 'success', 'completed': True},
                    'outputs': {'8': {'images': [{'filename': 'out.png', 'subfolder': '', 'type': 'output'}]}},
                }
            })
        if request.method == 'GET' and request.url.path == '/view':
            return httpx.Response(200, content=png_bytes)
        raise AssertionError(f'Unexpected {request.method} {request.url}')

    reports_ok: list[dict] = []
    job_wf = {
        'id': 'job-wf-1',
        'model': 'comfyui:workflow',
        'parameters': {
            'task_type': 'comfy_workflow',
            'workflow': base_workflow,
            'overrides': {'6': {'seed': 999, 'steps': 12}},
            'input_images': {'ref.png': f'data:image/png;base64,{in_b64}'},
        },
    }
    with httpx.Client(base_url='http://comfy.local', transport=httpx.MockTransport(ok_handler)) as client:
        services.generate_comfyui(
            client,
            job_wf,
            lambda **kw: (reports_ok.append(kw), {'status': 'running'})[1],
            upload_artifact=lambda raw, fn, mt: {'artifact_id': 'art-wf', 'filename': fn, 'mime_type': mt},
        )
    assert len(uploaded_names) == 1
    assert captured_wf['6']['inputs']['seed'] == 999
    assert captured_wf['6']['inputs']['steps'] == 12
    assert base_workflow['6']['inputs']['seed'] == 1  # Original not mutated
    assert reports_ok[-1]['status'] == 'completed'
    assert reports_ok[-1]['result']['task_type'] == 'comfy_workflow'

    # Part B: cancellation via /interrupt
    interrupt_called = False

    def cancel_handler(request: httpx.Request) -> httpx.Response:
        nonlocal interrupt_called
        if request.method == 'POST' and request.url.path == '/prompt':
            return httpx.Response(200, json={'prompt_id': 'pid-cancel'})
        if request.method == 'POST' and request.url.path == '/interrupt':
            interrupt_called = True
            return httpx.Response(200, json={})
        if request.method == 'GET' and request.url.path == '/history/pid-cancel':
            return httpx.Response(200, json={})
        if request.method == 'GET' and request.url.path == '/queue':
            return httpx.Response(200, json={'queue_running': [], 'queue_pending': []})
        raise AssertionError(f'Unexpected {request.method} {request.url}')

    reports_cancel: list[dict] = []

    def cancel_report(**kwargs):
        reports_cancel.append(kwargs)
        # First report (preparing) -> running; second report (after /prompt) -> cancelling
        if len(reports_cancel) >= 2 and kwargs.get('status') == 'running':
            return {'status': 'cancelling'}
        return {'status': kwargs.get('status', 'running')}

    job_cancel = {
        'id': 'job-wf-cancel',
        'model': 'comfyui:workflow',
        'parameters': {
            'task_type': 'comfy_workflow',
            'workflow': base_workflow,
        },
    }
    with httpx.Client(base_url='http://comfy.local', transport=httpx.MockTransport(cancel_handler)) as client:
        services.generate_comfyui(client, job_cancel, cancel_report)

    assert interrupt_called is True
    assert reports_cancel[-1]['status'] == 'cancelled'


def test_unit_generate_ollama_multimodal_vision_and_json_format(monkeypatch):
    monkeypatch.setattr(runtimes.time, 'sleep', lambda _: None)
    png_b64 = base64.b64encode(_make_png(8, 8)).decode('ascii')

    captured_payload: dict = {}
    ps_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal ps_calls
        if request.method == 'POST' and request.url.path == '/api/chat':
            captured_payload.update(json.loads(request.content.decode('utf-8')))
            lines = [
                json.dumps({'message': {'content': '{"label":'}, 'done': False}),
                json.dumps({
                    'message': {'content': '"cat"}'},
                    'done': True,
                    'eval_count': 6,
                    'eval_duration': 120_000_000,
                    'total_duration': 250_000_000,
                }),
            ]
            return httpx.Response(200, content=('\n'.join(lines) + '\n').encode('utf-8'))
        if request.method == 'GET' and request.url.path == '/api/ps':
            ps_calls += 1
            if ps_calls == 1:
                return httpx.Response(200, json={'models': [{'name': 'qwen3-vl:8b', 'size_vram': 6_000_000_000}]})
            return httpx.Response(200, json={'models': []})
        raise AssertionError(f'Unexpected {request.method} {request.url}')

    reports: list[dict] = []
    job = {
        'id': 'job-ollama-vl',
        'model': 'ollama:qwen3-vl:8b',
        'keep_model_loaded': False,
        'parameters': {
            'messages': [
                {'role': 'system', 'content': 'Always return strict JSON.'},
                {
                    'role': 'user',
                    'content': [
                        {'type': 'text', 'text': 'Classify this image.'},
                        {'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{png_b64}'}},
                    ],
                },
            ],
            'response_format': {'type': 'json_object'},
            'temperature': 0.1,
            'top_p': 0.9,
            'stop': 'END',
            'max_tokens': 64,
        },
    }

    with httpx.Client(base_url='http://ollama.local', transport=httpx.MockTransport(handler)) as client:
        runtimes.generate_ollama(client, job, lambda **kw: (reports.append(kw), {'status': 'running'})[1])

    assert captured_payload['model'] == 'qwen3-vl:8b'
    assert captured_payload['format'] == 'json'
    assert captured_payload['options']['temperature'] == 0.1
    assert captured_payload['options']['top_p'] == 0.9
    assert captured_payload['options']['stop'] == ['END']
    assert captured_payload['options']['num_predict'] == 64
    assert captured_payload['messages'][0] == {'role': 'system', 'content': 'Always return strict JSON.'}
    assert captured_payload['messages'][1] == {
        'role': 'user',
        'content': 'Classify this image.',
        'images': [png_b64],
    }

    final = reports[-1]
    assert final['status'] == 'completed'
    assert final['progress'] == 100
    assert final['result']['text'] == '{"label":"cat"}'
    assert final['result']['tokens_generated'] == 6
    assert final['result']['gpu_memory_bytes'] == 6_000_000_000
    assert final['result']['model_released'] is True


# ---------------------------------------------------------------------------
# 6. OpenAI Tool Calling, /v1/embeddings, and Anthropic /v1/messages
# ---------------------------------------------------------------------------


def test_openai_tool_calling_sync_and_stream(env):
    client, _ = env
    _register_llm_host(client)

    tools = [{
        'type': 'function',
        'function': {
            'name': 'get_weather',
            'description': 'Fetch weather for a city',
            'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']},
        },
    }]
    returned_calls = [{
        'id': 'call_weather_1',
        'type': 'function',
        'function': {'name': 'get_weather', 'arguments': '{"city": "Taipei"}'},
    }]

    def worker(expected_runs: int):
        for _ in range(expected_runs):
            claimed = _claim_until_found(client, 'gpu-node-01')
            assert claimed['parameters']['tools'] == tools
            assert claimed['parameters']['tool_choice'] == 'auto'
            client.post(
                f"/api/agent/jobs/{claimed['id']}/report",
                headers=AGENT_HEADERS,
                json={
                    'node_id': 'gpu-node-01',
                    'attempt_id': claimed['attempt_id'],
                    'progress': 100,
                    'status': 'completed',
                    'runtime_state': {'phase': 'completed', 'text': '', 'tool_calls': returned_calls},
                    'result': {
                        'text': '',
                        'tool_calls': returned_calls,
                        'finish_reason': 'tool_calls',
                        'prompt_tokens': 24,
                        'completion_tokens': 14,
                        'simulated': False,
                    },
                },
            )

    t = threading.Thread(target=worker, args=(2,), daemon=True)
    t.start()

    res = client.post('/v1/chat/completions', json={
        'model': 'auto',
        'messages': [{'role': 'user', 'content': 'What is the weather in Taipei?'}],
        'tools': tools,
        'tool_choice': 'auto',
    })
    assert res.status_code == 200, res.text
    body = res.json()
    choice = body['choices'][0]
    assert choice['finish_reason'] == 'tool_calls'
    assert choice['message']['content'] is None
    assert choice['message']['tool_calls'] == returned_calls

    chunks: list[dict] = []
    with client.stream('POST', '/v1/chat/completions', json={
        'model': 'auto',
        'stream': True,
        'messages': [{'role': 'user', 'content': 'Weather in Taipei?'}],
        'tools': tools,
        'tool_choice': 'auto',
    }) as stream_res:
        assert stream_res.status_code == 200
        for line in stream_res.iter_lines():
            if line.startswith('data:') and line[5:].strip() != '[DONE]':
                chunks.append(json.loads(line[5:].strip()))
    t.join(timeout=5)

    tool_deltas = [c['choices'][0]['delta']['tool_calls'] for c in chunks if c['choices'][0]['delta'].get('tool_calls')]
    assert len(tool_deltas) == 1
    assert tool_deltas[0][0]['function']['name'] == 'get_weather'
    assert chunks[-1]['choices'][0]['finish_reason'] == 'tool_calls'


def test_openai_embeddings_float_and_base64(env):
    client, _ = env
    embed_spec = {
        'id': 'ollama:nomic-embed-text',
        'runtime': 'ollama',
        'name': 'nomic-embed-text',
        'display_name': 'nomic-embed-text',
        'runtime_model': 'nomic-embed-text',
        'capability': 'ollama:nomic-embed-text',
        'model_type': 'embedding',
        'description': 'Ollama embedding model',
    }
    res_node = client.put(
        '/api/agent/nodes/embed-node-01',
        headers=AGENT_HEADERS,
        json={
            'name': 'Embed Host',
            'mode': 'host',
            'capabilities': ['ollama:nomic-embed-text'],
            'model_catalog': [embed_spec],
            'metrics': {'simulated': False, 'gpus': [{'index': 0, 'name': 'RTX 4090', 'utilization': 5, 'memory_used_mb': 1024, 'memory_total_mb': 24576, 'temperature_c': 40, 'power_w': 30}]},
        },
    )
    assert res_node.status_code == 200

    def worker(runs: int):
        for _ in range(runs):
            claimed = _claim_until_found(client, 'embed-node-01')
            assert claimed['parameters']['task_type'] == 'embedding'
            inputs = claimed['parameters']['input']
            vectors = [[0.25, -0.5, 1.0] for _ in inputs]
            client.post(
                f"/api/agent/jobs/{claimed['id']}/report",
                headers=AGENT_HEADERS,
                json={
                    'node_id': 'embed-node-01',
                    'attempt_id': claimed['attempt_id'],
                    'progress': 100,
                    'status': 'completed',
                    'result': {
                        'task_type': 'embedding',
                        'embeddings': vectors,
                        'dimensions': 3,
                        'prompt_tokens': 12,
                        'total_tokens': 12,
                        'simulated': False,
                    },
                },
            )

    t = threading.Thread(target=worker, args=(2,), daemon=True)
    t.start()

    res_f = client.post('/v1/embeddings', json={'model': 'auto', 'input': ['hello', 'world']})
    assert res_f.status_code == 200, res_f.text
    bf = res_f.json()
    assert bf['object'] == 'list'
    assert len(bf['data']) == 2
    assert bf['data'][0]['embedding'] == [0.25, -0.5, 1.0]
    assert bf['usage']['total_tokens'] == 12

    res_b = client.post('/v1/embeddings', json={'model': 'nomic-embed-text', 'input': 'hello', 'encoding_format': 'base64'})
    assert res_b.status_code == 200, res_b.text
    bb = res_b.json()
    decoded = struct.unpack('<3f', base64.b64decode(bb['data'][0]['embedding']))
    assert decoded == pytest.approx((0.25, -0.5, 1.0))
    t.join(timeout=5)


def test_anthropic_messages_sync_stream_and_claude_alias(env):
    client, _ = env
    _register_llm_host(client)

    def worker():
        # Run 1: non-streaming tool_use with claude-sonnet alias fallback to local auto
        claimed1 = _claim_until_found(client, 'gpu-node-01')
        assert claimed1['parameters']['api_protocol'] == 'anthropic'
        assert claimed1['parameters']['messages'][0] == {'role': 'system', 'content': 'Be terse.'}
        assert claimed1['parameters']['tools'][0]['function']['name'] == 'read_file'
        client.post(
            f"/api/agent/jobs/{claimed1['id']}/report",
            headers=AGENT_HEADERS,
            json={
                'node_id': 'gpu-node-01',
                'attempt_id': claimed1['attempt_id'],
                'progress': 100,
                'status': 'completed',
                'result': {
                    'text': 'Reading README now.',
                    'thinking': 'Need to inspect README.',
                    'tool_calls': [{
                        'id': 'toolu_01',
                        'type': 'function',
                        'function': {'name': 'read_file', 'arguments': '{"path":"README.md"}'},
                    }],
                    'finish_reason': 'tool_calls',
                    'prompt_tokens': 30,
                    'completion_tokens': 18,
                    'simulated': False,
                },
            },
        )
        # Run 2: streaming text response
        claimed2 = _claim_until_found(client, 'gpu-node-01')
        client.post(
            f"/api/agent/jobs/{claimed2['id']}/report",
            headers=AGENT_HEADERS,
            json={
                'node_id': 'gpu-node-01',
                'attempt_id': claimed2['attempt_id'],
                'progress': 100,
                'status': 'completed',
                'runtime_state': {'phase': 'completed', 'text': 'All green.'},
                'result': {
                    'text': 'All green.',
                    'prompt_tokens': 10,
                    'completion_tokens': 4,
                    'simulated': False,
                },
            },
        )

    t = threading.Thread(target=worker, daemon=True)
    t.start()

    res = client.post('/v1/messages', json={
        'model': 'claude-sonnet-4-5-20250929',
        'max_tokens': 256,
        'system': 'Be terse.',
        'messages': [{'role': 'user', 'content': 'Check README.md'}],
        'tools': [{
            'name': 'read_file',
            'description': 'Read a file',
            'input_schema': {'type': 'object', 'properties': {'path': {'type': 'string'}}, 'required': ['path']},
        }],
    })
    assert res.status_code == 200, res.text
    msg = res.json()
    assert msg['type'] == 'message'
    assert msg['stop_reason'] == 'tool_use'
    assert [b['type'] for b in msg['content']] == ['thinking', 'text', 'tool_use']
    assert msg['content'][2]['name'] == 'read_file'
    assert msg['content'][2]['input'] == {'path': 'README.md'}
    assert msg['usage'] == {'input_tokens': 30, 'output_tokens': 18}

    sse_events: list[tuple[str, dict]] = []
    cur_ev = ''
    with client.stream('POST', '/v1/messages', json={
        'model': 'claude-haiku-4-5',
        'max_tokens': 128,
        'stream': True,
        'messages': [{'role': 'user', 'content': 'Status?'}],
    }) as sresp:
        assert sresp.status_code == 200
        for line in sresp.iter_lines():
            if line.startswith('event:'):
                cur_ev = line[6:].strip()
            elif line.startswith('data:'):
                sse_events.append((cur_ev, json.loads(line[5:].strip())))
    t.join(timeout=5)

    ev_names = [e for e, _ in sse_events]
    assert ev_names[0] == 'message_start'
    assert 'content_block_delta' in ev_names
    assert 'message_delta' in ev_names
    assert ev_names[-1] == 'message_stop'

    cnt = client.post('/v1/messages/count_tokens', json={
        'model': 'claude-sonnet-4-5',
        'messages': [{'role': 'user', 'content': 'Hello local GPU cluster!'}],
    })
    assert cnt.status_code == 200
    assert cnt.json()['input_tokens'] >= 1


def test_capability_alias_routing(env):
    client, _ = env
    models = [
        {'id': 'ollama:qwen2.5-coder:32b', 'runtime': 'ollama', 'name': 'qwen2.5-coder:32b', 'display_name': 'qwen2.5-coder:32b', 'runtime_model': 'qwen2.5-coder:32b', 'capability': 'ollama:qwen2.5-coder:32b', 'model_type': 'llm', 'description': 'Coding LLM'},
        {'id': 'ollama:qwen3-vl:8b', 'runtime': 'ollama', 'name': 'qwen3-vl:8b', 'display_name': 'qwen3-vl:8b', 'runtime_model': 'qwen3-vl:8b', 'capability': 'ollama:qwen3-vl:8b', 'model_type': 'llm', 'description': 'Vision LLM'},
        {'id': 'ollama:deepseek-r1:14b', 'runtime': 'ollama', 'name': 'deepseek-r1:14b', 'display_name': 'deepseek-r1:14b', 'runtime_model': 'deepseek-r1:14b', 'capability': 'ollama:deepseek-r1:14b', 'model_type': 'llm', 'description': 'Reasoning LLM'},
    ]
    assert client.put('/api/agent/nodes/cap-node', headers=AGENT_HEADERS, json={
        'name': 'Cap Host',
        'mode': 'host',
        'capabilities': [m['id'] for m in models],
        'model_catalog': models,
        'metrics': {'simulated': False, 'gpus': [{'index': 0, 'name': 'RTX 4090', 'utilization': 5, 'memory_used_mb': 1024, 'memory_total_mb': 24576, 'temperature_c': 40, 'power_w': 30}]},
    }).status_code == 200

    from app.external_api.resolution import _resolve_llm_candidates
    coding_primary, _ = _resolve_llm_candidates('auto:coding')
    assert coding_primary == 'ollama:qwen2.5-coder:32b'
    vision_primary, _ = _resolve_llm_candidates('auto:vision')
    assert vision_primary == 'ollama:qwen3-vl:8b'
    reasoning_primary, _ = _resolve_llm_candidates('auto:reasoning')
    assert reasoning_primary == 'ollama:deepseek-r1:14b'
    fast_primary, _ = _resolve_llm_candidates('auto:fast')
    assert fast_primary == 'ollama:qwen3-vl:8b'


def test_comfy_workflow_is_placed_only_on_hosts_with_its_diffusion_model(env):
    from app.services import comfyui_workflow_required_models

    client, _ = env
    _register_comfyui_host(client, 'comfy-sdxl-only')
    video_wf = {
        'unet': {'class_type': 'UNETLoader', 'inputs': {'unet_name': 'h3_fl2va.safetensors', 'weight_dtype': 'default'}},
        'clip': {'class_type': 'CLIPLoader', 'inputs': {'clip_name': 'te.safetensors', 'type': 'minimax'}},
        'img': {'class_type': 'LoadImage', 'inputs': {'image': 'key.png'}},
    }
    assert comfyui_workflow_required_models(video_wf) == ['comfyui:h3_fl2va.safetensors']

    res = client.post('/api/v1/jobs', json={'task_type': 'comfy_workflow', 'workflow': video_wf, 'timeout_seconds': 1800})
    assert res.status_code == 201, res.text
    job = res.json()
    assert job['parameters']['required_capabilities'] == ['comfyui:h3_fl2va.safetensors']
    assert job['parameters']['timeout_seconds'] == 1800

    # A ComfyUI host without the video weights must never claim it.
    for _ in range(5):
        claimed = client.post('/api/agent/nodes/comfy-sdxl-only/claim', headers=AGENT_HEADERS).json().get('job')
        assert claimed is None or claimed['id'] != job['id']

    _register_comfyui_host(client, 'comfy-h3', extra_caps=('comfyui:h3_fl2va.safetensors',))
    assert _claim_until_found(client, 'comfy-h3')['id'] == job['id']
