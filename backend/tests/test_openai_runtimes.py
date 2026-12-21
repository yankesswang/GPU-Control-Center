"""Unit and PostgreSQL integration tests for OpenAI-compatible runtimes (vLLM & llama.cpp)."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import URL, create_engine, text
from sqlalchemy.orm import sessionmaker

from app import db as app_db
from app import connections, host_auth, main, openai_runtimes, web_auth
from app.db import Base, engine as default_engine
from app.openai_runtimes import generate_openai_compat, llamacpp_inventory, vllm_inventory
from app.remote_connections import worker_environment
from app.runtimes import ExecutionUncertain

AUTH = {'X-Agent-Token': 'openai-rt-test-token'}


def _client_for(handler):
    return httpx.Client(base_url='http://runtime.test', transport=httpx.MockTransport(handler))


def _resolve_pg_engine():
    """Use configured DB engine, falling back to local compose .env port when run on host."""
    try:
        with default_engine.connect() as conn:
            conn.execute(text('SELECT 1'))
        return default_engine, False
    except Exception:
        if os.getenv('DATABASE_URL') or os.getenv('DB_PASSWORD'):
            raise
        env_path = Path(__file__).resolve().parents[2] / '.env'
        if not env_path.is_file():
            raise
        parsed: dict[str, str] = {}
        for line in env_path.read_text(encoding='utf-8').splitlines():
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            k, v = line.split('=', 1)
            parsed[k.strip()] = v.strip().strip('"').strip("'")
        pw = parsed.get('POSTGRES_PASSWORD') or parsed.get('DB_PASSWORD') or ''
        if not pw:
            raise
        url = URL.create(
            'postgresql+psycopg',
            username=parsed.get('POSTGRES_USER', 'inference'),
            password=pw,
            host='127.0.0.1',
            port=int(parsed.get('DB_PORT', '5440')),
            database=parsed.get('POSTGRES_DB', 'inference'),
        )
        return create_engine(url, pool_pre_ping=True), True


@pytest.fixture
def pg_client(monkeypatch):
    host_auth.reset_rate_limit()
    web_auth.reset_rate_limit()
    base_engine, owns_base = _resolve_pg_engine()
    schema = 'test_oai_' + uuid4().hex
    with base_engine.begin() as conn:
        conn.execute(text(f'CREATE SCHEMA {schema}'))
    test_engine = create_engine(base_engine.url, connect_args={'options': f'-csearch_path={schema}'})
    Base.metadata.create_all(test_engine)
    monkeypatch.setattr(app_db, 'Session', sessionmaker(test_engine, expire_on_commit=False))
    monkeypatch.setattr(app_db, 'engine', test_engine)
    monkeypatch.setenv('ENABLE_REMOTE_WORKERS', 'false')
    monkeypatch.setenv('AGENT_TOKEN', 'openai-rt-test-token')
    monkeypatch.setenv('ENABLE_DEMO', 'true')
    monkeypatch.delenv('EXTERNAL_API_KEY', raising=False)
    monkeypatch.delenv('MCP_API_KEY', raising=False)
    monkeypatch.delenv('EXTERNAL_API_REQUIRE_AUTH', raising=False)
    monkeypatch.delenv('MCP_REQUIRE_AUTH', raising=False)
    monkeypatch.delenv('METRICS_API_KEY', raising=False)
    monkeypatch.delenv('WEB_AUTH_PASSWORD', raising=False)
    with TestClient(main.app) as c:
        yield c
    test_engine.dispose()
    with base_engine.begin() as conn:
        conn.execute(text(f'DROP SCHEMA {schema} CASCADE'))
    if owns_base:
        base_engine.dispose()


# ---------------------------------------------------------------------------
# 1. vllm_inventory & llamacpp_inventory unit tests
# ---------------------------------------------------------------------------


def test_vllm_inventory_catalog_classification_and_telemetry():
    def handler(request: httpx.Request):
        assert request.url.path == '/v1/models'
        return httpx.Response(200, json={
            'object': 'list',
            'data': [
                {
                    'id': 'meta-llama/Llama-3.1-8B',
                    'object': 'model',
                    'owned_by': 'vllm',
                    'max_model_len': 32768,
                },
                {
                    'id': 'BAAI/bge-large-en-embed',
                    'object': 'model',
                    'owned_by': 'vllm',
                    'max_model_len': 512,
                },
            ],
        })

    with _client_for(handler) as client:
        specs, info = vllm_inventory(client)

    assert len(specs) == 2
    llm, emb = specs
    assert llm['id'] == 'vllm:meta-llama/Llama-3.1-8B'
    assert llm['runtime'] == 'vllm'
    assert llm['name'] == 'meta-llama/Llama-3.1-8B'
    assert llm['display_name'] == 'meta-llama/Llama-3.1-8B'
    assert llm['runtime_model'] == 'meta-llama/Llama-3.1-8B'
    assert llm['capability'] == 'vllm:meta-llama/Llama-3.1-8B'
    assert llm['model_type'] == 'llm'
    assert llm['loaded'] is True
    assert llm['max_context_length'] == 32768

    assert emb['id'] == 'vllm:BAAI/bge-large-en-embed'
    assert emb['model_type'] == 'embedding'
    assert emb['loaded'] is True
    assert emb['max_context_length'] == 512

    assert info == {
        'status': 'online',
        'models': 2,
        'gpu_placement_supported': False,
        'loaded_models_status': 'online',
        'loaded_models': [
            {'name': 'meta-llama/Llama-3.1-8B', 'model_id': 'vllm:meta-llama/Llama-3.1-8B', 'runtime': 'vllm'},
            {'name': 'BAAI/bge-large-en-embed', 'model_id': 'vllm:BAAI/bge-large-en-embed', 'runtime': 'vllm'},
        ],
    }


def test_vllm_inventory_verify_signature_modes():
    def custom_proxy(request: httpx.Request):
        if request.url.path == '/v1/models':
            return httpx.Response(200, json={'object': 'list', 'data': [{'id': 'custom-model', 'owned_by': 'custom'}]})
        return httpx.Response(404)

    # Explicit VLLM_URL mode (verify_signature=False) accepts custom forks/proxies
    with _client_for(custom_proxy) as client:
        specs, info = vllm_inventory(client)
    assert len(specs) == 1
    assert specs[0]['id'] == 'vllm:custom-model'
    assert info['status'] == 'online'

    # Strict LAN discovery mode (verify_signature=True) rejects non-vLLM servers
    with _client_for(custom_proxy) as client:
        with pytest.raises(ValueError, match='Not a vLLM endpoint'):
            vllm_inventory(client, verify_signature=True)

    # Strict mode accepts when /version returns {"version": "..."}
    def with_version(request: httpx.Request):
        if request.url.path == '/v1/models':
            return httpx.Response(200, json={'object': 'list', 'data': [{'id': 'fork-model', 'owned_by': 'org'}]})
        if request.url.path == '/version':
            return httpx.Response(200, json={'version': '0.6.4'})
        return httpx.Response(404)

    with _client_for(with_version) as client:
        specs, _ = vllm_inventory(client, verify_signature=True)
    assert [s['id'] for s in specs] == ['vllm:fork-model']

    # Rejects GPU Control Center's own /v1/models even in default mode
    def gcc_self(request: httpx.Request):
        return httpx.Response(200, json={'object': 'list', 'data': [{'id': 'auto', 'owned_by': 'gpu-control-center'}]})

    with _client_for(gcc_self) as client:
        with pytest.raises(ValueError, match='Not a vLLM endpoint'):
            vllm_inventory(client)


def test_llamacpp_inventory_props_enrichment_and_fallback():
    def handler(request: httpx.Request):
        if request.url.path == '/v1/models':
            return httpx.Response(200, json={
                'object': 'list',
                'data': [
                    {'id': 'qwen3-8b', 'object': 'model', 'owned_by': 'llamacpp'},
                    {'id': 'nomic-embed-text-v1.5', 'object': 'model', 'owned_by': 'llamacpp'},
                ],
            })
        if request.url.path == '/props':
            return httpx.Response(200, json={
                'default_generation_settings': {'n_ctx': 16384},
                'total_slots': 4,
            })
        return httpx.Response(404)

    with _client_for(handler) as client:
        specs, info = llamacpp_inventory(client)

    assert len(specs) == 2
    assert specs[0]['id'] == 'llamacpp:qwen3-8b'
    assert specs[0]['runtime'] == 'llamacpp'
    assert specs[0]['model_type'] == 'llm'
    assert specs[0]['loaded'] is True
    assert specs[0]['max_context_length'] == 16384
    assert specs[1]['id'] == 'llamacpp:nomic-embed-text-v1.5'
    assert specs[1]['model_type'] == 'embedding'
    assert info == {
        'status': 'online',
        'models': 2,
        'gpu_placement_supported': False,
        'loaded_models_status': 'online',
        'parallel_slots': 4,
        'loaded_models': [
            {'name': 'qwen3-8b', 'model_id': 'llamacpp:qwen3-8b', 'runtime': 'llamacpp', 'parallel_slots': 4},
            {'name': 'nomic-embed-text-v1.5', 'model_id': 'llamacpp:nomic-embed-text-v1.5', 'runtime': 'llamacpp'},
        ],
    }

    # Fallback to /props when /v1/models returns 404
    def props_only(request: httpx.Request):
        if request.url.path == '/v1/models':
            return httpx.Response(404)
        if request.url.path == '/props':
            return httpx.Response(200, json={
                'model_alias': 'gemma-3-12b.gguf',
                'default_generation_settings': {'n_ctx': 8192},
                'total_slots': 2,
            })
        return httpx.Response(404)

    with _client_for(props_only) as client:
        specs, info = llamacpp_inventory(client)
    assert len(specs) == 1
    assert specs[0]['id'] == 'llamacpp:gemma-3-12b.gguf'
    assert specs[0]['max_context_length'] == 8192
    assert info['models'] == 1


# ---------------------------------------------------------------------------
# 2. generate_openai_compat unit tests
# ---------------------------------------------------------------------------


def test_generate_openai_compat_extracts_kv_cached_tokens():
    captured: list[dict] = []

    def handler(request: httpx.Request):
        captured.append(json.loads(request.content))
        sse = (
            'data: {"choices":[{"delta":{"content":"Cached answer"}}]}\n\n'
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}],'
            '"usage":{"prompt_tokens":1000,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":950}},'
            '"timings":{"cache_n":960}}\n\n'
            'data: [DONE]\n\n'
        )
        return httpx.Response(200, text=sse, headers={'content-type': 'text/event-stream'})

    reports = []
    with _client_for(handler) as client:
        generate_openai_compat(
            client,
            {'model': 'llamacpp:qwen3-8b', 'parameters': {'prompt': 'hello', 'max_tokens': 32}},
            lambda **kw: reports.append(kw) or {'status': 'running'},
            runtime_name='llamacpp',
        )
    assert captured[0]['cache_prompt'] is True
    final = reports[-1]['result']
    assert final['cached_tokens'] == 960
    assert final['cache_hit_ratio'] == 0.96


def test_generate_openai_compat_sse_streaming_and_usage():
    captured_payloads: list[dict] = []

    def handler(request: httpx.Request):
        assert request.url.path == '/v1/chat/completions'
        captured_payloads.append(json.loads(request.content))
        sse = (
            'data: {"id":"cmpl-1","choices":[{"delta":{"reasoning_content":"Think..."}}]}\n\n'
            'data: {"id":"cmpl-1","choices":[{"delta":{"content":"Hello"}}]}\n\n'
            'data: {"id":"cmpl-1","choices":[{"delta":{"content":" world!"}}]}\n\n'
            'data: {"id":"cmpl-1","choices":[],"usage":{"prompt_tokens":14,"completion_tokens":6}}\n\n'
            'data: [DONE]\n\n'
        )
        return httpx.Response(200, headers={'content-type': 'text/event-stream'}, text=sse)

    reports: list[dict] = []
    job = {
        'model': 'vllm:meta-llama/Llama-3.1-8B',
        'parameters': {
            'system_prompt': 'Be concise.',
            'prompt': 'Say hello',
            'temperature': 0.2,
            'top_p': 0.9,
            'max_tokens': 64,
            'seed': 42,
            'stop': ['\n\n'],
        },
    }

    with _client_for(handler) as client:
        generate_openai_compat(client, job, lambda **p: reports.append(p) or {'status': 'running'}, runtime_name='vllm')

    assert len(captured_payloads) == 1
    req = captured_payloads[0]
    assert req['model'] == 'meta-llama/Llama-3.1-8B'
    assert req['stream'] is True
    assert req['stream_options'] == {'include_usage': True}
    assert req['messages'] == [
        {'role': 'system', 'content': 'Be concise.'},
        {'role': 'user', 'content': 'Say hello'},
    ]
    assert req['temperature'] == 0.2
    assert req['top_p'] == 0.9
    assert req['seed'] == 42
    assert req['stop'] == ['\n\n']

    final = reports[-1]
    assert final['status'] == 'completed'
    assert final['progress'] == 100
    result = final['result']
    assert result['simulated'] is False
    assert result['runtime'] == 'vllm'
    assert result['model'] == 'meta-llama/Llama-3.1-8B'
    assert result['text'] == 'Hello world!'
    assert result['thinking'] == 'Think...'
    assert result['prompt_tokens'] == 14
    assert result['completion_tokens'] == 6
    assert result['tokens_generated'] == 6
    assert result['total_duration_ms'] >= 1
    assert result['tokens_per_second'] > 0


def test_generate_openai_compat_keeps_unicode_line_separators_inside_sse_json():
    # LM Studio's llama-server echoes the prompt in the final chunk (`__lmstudio`) without escaping U+2028, which
    # PDF-extracted paper text contains (z890, 2026-12-16). httpx iter_lines() split that data line in two, so a
    # finished generation was reported as an interrupted stream and held its slot for 300 s.
    final = json.dumps({'choices': [], 'usage': {'prompt_tokens': 9, 'completion_tokens': 3},
                        '__lmstudio': {'prompt': 'page one page two\x85end '}}, ensure_ascii=False)
    sse = ('data: {"choices":[{"delta":{"content":"A B"}}]}\r\n\r\n'
           'data: {"choices":[{"delta":{"content":"C"},"finish_reason":"length"}]}\n\n'
           f'data: {final}\n\ndata: [DONE]\n\n').encode()

    def handler(request: httpx.Request):
        # Small chunks split a \r\n and the separators across reads.
        chunks = [sse[i:i + 7] for i in range(0, len(sse), 7)]
        return httpx.Response(200, headers={'content-type': 'text/event-stream'}, content=iter(chunks))

    reports: list[dict] = []
    with _client_for(handler) as client:
        generate_openai_compat(client, {'model': 'llamacpp:test', 'parameters': {'prompt': 'x', 'max_tokens': 3}},
                               lambda **p: reports.append(p) or {'status': 'running'}, runtime_name='llamacpp')
    assert reports[-1]['status'] == 'completed'
    assert reports[-1]['result']['text'] == 'A BC'
    assert reports[-1]['result']['completion_tokens'] == 3


def test_generate_openai_compat_stream_options_fallback_and_non_stream_json():
    attempts: list[dict] = []

    def handler(request: httpx.Request):
        body = json.loads(request.content)
        attempts.append(body)
        if 'stream_options' in body:
            return httpx.Response(400, json={'error': 'unknown field stream_options'})
        return httpx.Response(200, json={
            'choices': [{'message': {'role': 'assistant', 'content': 'Fallback OK'}}],
            'usage': {'prompt_tokens': 5, 'completion_tokens': 3},
        })

    reports: list[dict] = []
    job = {'model': 'llamacpp:qwen3-8b', 'parameters': {'prompt': 'Hi'}}
    with _client_for(handler) as client:
        generate_openai_compat(client, job, lambda **p: reports.append(p) or {'status': 'running'}, runtime_name='llamacpp')

    assert len(attempts) == 2
    assert 'stream_options' in attempts[0]
    assert 'stream_options' not in attempts[1]
    assert reports[-1]['status'] == 'completed'
    assert reports[-1]['result']['text'] == 'Fallback OK'
    assert reports[-1]['result']['prompt_tokens'] == 5
    assert reports[-1]['result']['completion_tokens'] == 3


def test_generate_openai_compat_cancellation_pre_and_mid_stream(monkeypatch):
    # Pre-dispatch cancellation must not contact upstream
    def must_not_call(_request: httpx.Request):
        raise AssertionError('Cancelled job must not reach upstream')

    reports_pre: list[dict] = []
    with _client_for(must_not_call) as client:
        generate_openai_compat(
            client,
            {'model': 'vllm:test', 'parameters': {'prompt': 'Hi'}},
            lambda **p: reports_pre.append(p) or {'status': 'cancelling'},
            runtime_name='vllm',
        )
    assert reports_pre[-1]['status'] == 'cancelled'

    # Mid-stream cancellation drains to [DONE] and reports cancelled
    ticks = iter([0.0, 0.0, 0.1, 0.7, 0.8, 0.9, 1.0])
    monkeypatch.setattr(openai_runtimes.time, 'monotonic', lambda: next(ticks, 1.2))

    def sse_handler(_request: httpx.Request):
        sse = (
            'data: {"choices":[{"delta":{"content":"part1"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"part2"}}]}\n\n'
            'data: [DONE]\n\n'
        )
        return httpx.Response(200, headers={'content-type': 'text/event-stream'}, text=sse)

    reports_mid: list[dict] = []
    call_idx = 0

    def report_mid(**payload):
        nonlocal call_idx
        reports_mid.append(payload)
        call_idx += 1
        # Initial report returns running; mid-stream report returns cancelling
        return {'status': 'cancelling' if call_idx == 2 else 'running'}

    with _client_for(sse_handler) as client:
        generate_openai_compat(
            client,
            {'model': 'llamacpp:qwen3-8b', 'parameters': {'prompt': 'Hi'}},
            report_mid,
            runtime_name='llamacpp',
        )

    assert reports_mid[-1]['status'] == 'cancelled'
    assert reports_mid[-1]['runtime_state']['phase'] == 'cancelled'


def test_generate_openai_compat_execution_uncertain_on_disconnect_and_missing_done():
    # Timeout mid-stream -> ExecutionUncertain
    def timeout_handler(request: httpx.Request):
        raise httpx.ReadTimeout('stream timed out', request=request)

    with _client_for(timeout_handler) as client:
        with pytest.raises(ExecutionUncertain):
            generate_openai_compat(
                client,
                {'model': 'vllm:test', 'parameters': {'prompt': 'Hi'}},
                lambda **p: {'status': 'running'},
                runtime_name='vllm',
            )

    # Stream ends without [DONE] -> ExecutionUncertain
    def truncated_sse(_request: httpx.Request):
        return httpx.Response(
            200,
            headers={'content-type': 'text/event-stream'},
            text='data: {"choices":[{"delta":{"content":"halfway"}}]}\n\n',
        )

    reports: list[dict] = []
    with _client_for(truncated_sse) as client:
        with pytest.raises(ExecutionUncertain):
            generate_openai_compat(
                client,
                {'model': 'llamacpp:qwen3-8b', 'parameters': {'prompt': 'Hi'}},
                lambda **p: reports.append(p) or {'status': 'running'},
                runtime_name='llamacpp',
            )
    assert not any(r.get('status') == 'completed' for r in reports)


# ---------------------------------------------------------------------------
# 3. connections.probe_service & remote_connections.worker_environment tests
# ---------------------------------------------------------------------------


def test_probe_service_vllm_accepts_signature_and_rejects_generic_8000(monkeypatch):
    original = httpx.AsyncClient

    def patch_async_client(handler):
        monkeypatch.setattr(
            connections.httpx,
            'AsyncClient',
            lambda **kwargs: original(transport=httpx.MockTransport(handler), **kwargs),
        )

    # Real vLLM with owned_by: 'vllm'
    patch_async_client(lambda req: httpx.Response(200, json={
        'object': 'list',
        'data': [{'id': 'meta-llama/Llama-3.1-8B', 'owned_by': 'vllm'}],
    }))
    res = asyncio.run(connections.probe_service('vllm', 'http://10.0.0.5:8000'))
    assert res['ok'] is True
    assert res['model_count'] == 1
    assert res['url'] == 'http://10.0.0.5:8000'

    # Generic non-vLLM OpenAI server on :8000 (no owned_by=='vllm' and /version 404) -> REJECTED
    def generic_8000(req: httpx.Request):
        if req.url.path == '/v1/models':
            return httpx.Response(200, json={'object': 'list', 'data': [{'id': 'gpt-fake', 'owned_by': 'some-app'}]})
        return httpx.Response(404)

    patch_async_client(generic_8000)
    res_generic = asyncio.run(connections.probe_service('vllm', 'http://10.0.0.5:8000'))
    assert res_generic['ok'] is False

    # GPU Control Center's own API on :8000 -> REJECTED even if it proxies a vllm model
    def gcc_api(req: httpx.Request):
        if req.url.path == '/v1/models':
            return httpx.Response(200, json={
                'object': 'list',
                'data': [
                    {'id': 'auto', 'owned_by': 'gpu-control-center'},
                    {'id': 'vllm:meta-llama/Llama-3.1-8B', 'owned_by': 'vllm'},
                ],
            })
        return httpx.Response(404)

    patch_async_client(gcc_api)
    res_gcc = asyncio.run(connections.probe_service('vllm', 'http://127.0.0.1:8000'))
    assert res_gcc['ok'] is False


def test_probe_service_llamacpp_accepts_signature_and_rejects_generic_8080(monkeypatch):
    original = httpx.AsyncClient

    def patch_async_client(handler):
        monkeypatch.setattr(
            connections.httpx,
            'AsyncClient',
            lambda **kwargs: original(transport=httpx.MockTransport(handler), **kwargs),
        )

    # Real llama-server with owned_by: 'llamacpp'
    patch_async_client(lambda req: httpx.Response(200, json={
        'object': 'list',
        'data': [{'id': 'qwen3-8b', 'owned_by': 'llamacpp'}],
    }))
    res = asyncio.run(connections.probe_service('llamacpp', 'http://10.0.0.5:8080'))
    assert res['ok'] is True
    assert res['model_count'] == 1

    # Real llama-server identified via /props
    def via_props(req: httpx.Request):
        if req.url.path == '/v1/models':
            return httpx.Response(200, json={'object': 'list', 'data': [{'id': 'qwen3-8b', 'owned_by': 'local'}]})
        if req.url.path == '/props':
            return httpx.Response(200, json={'default_generation_settings': {'n_ctx': 8192}, 'total_slots': 2})
        return httpx.Response(404)

    patch_async_client(via_props)
    res_props = asyncio.run(connections.probe_service('llamacpp', 'http://10.0.0.5:8080'))
    assert res_props['ok'] is True
    assert res_props['model_count'] == 1

    # Generic server on :8080 -> REJECTED
    def generic_8080(req: httpx.Request):
        if req.url.path == '/v1/models':
            return httpx.Response(200, json={'object': 'list', 'data': [{'id': 'other', 'owned_by': 'nginx'}]})
        return httpx.Response(404)

    patch_async_client(generic_8080)
    res_generic = asyncio.run(connections.probe_service('llamacpp', 'http://10.0.0.5:8080'))
    assert res_generic['ok'] is False


def test_remote_worker_environment_strips_secrets_and_forwards_vllm_llamacpp(monkeypatch):
    monkeypatch.setenv('VLLM_API_KEY', 'secret-vllm')
    monkeypatch.setenv('LLAMACPP_API_KEY', 'secret-llama')
    monkeypatch.setenv('VLLM_URL', 'http://127.0.0.1:8000')
    monkeypatch.setenv('LLAMACPP_URL', 'http://127.0.0.1:8080')
    node = SimpleNamespace(
        id='remote-a',
        name='remote-a',
        connection_services={'vllm': 'http://10.0.0.9:8000', 'llamacpp': 'http://10.0.0.9:8080'},
    )
    env = worker_environment(node)
    assert 'VLLM_API_KEY' not in env
    # Only the per-host key of a GCC-started router, never the central one.
    from app.runtime_autostart import llamacpp_router_key
    assert env.get('LLAMACPP_API_KEY') == llamacpp_router_key('remote-a') != 'secret-llama'
    assert env['VLLM_URL'] == 'http://10.0.0.9:8000'
    assert env['LLAMACPP_URL'] == 'http://10.0.0.9:8080'
    assert env['OLLAMA_URL'] == 'http://127.0.0.1:1'


# ---------------------------------------------------------------------------
# 4. PostgreSQL-backed integration tests
# ---------------------------------------------------------------------------


def test_postgres_integration_vllm_and_llamacpp_end_to_end(pg_client):
    # Produce actual inventory dicts from vllm_inventory & llamacpp_inventory to verify ModelSpec schema
    with _client_for(lambda r: httpx.Response(200, json={
        'object': 'list',
        'data': [{'id': 'meta-llama/Llama-3.1-8B', 'owned_by': 'vllm', 'max_model_len': 32768}],
    })) as c_vllm:
        vllm_specs, vllm_info = vllm_inventory(c_vllm)

    with _client_for(lambda r: (
        httpx.Response(200, json={'object': 'list', 'data': [{'id': 'qwen3-8b', 'owned_by': 'llamacpp'}]})
        if r.url.path == '/v1/models'
        else httpx.Response(200, json={'default_generation_settings': {'n_ctx': 16384}, 'total_slots': 2})
    )) as c_llama:
        llama_specs, llama_info = llamacpp_inventory(c_llama)

    # Register Node A (hosts both vllm & llamacpp warm)
    hb_a = pg_client.put('/api/agent/nodes/node-oai-a', headers=AUTH, json={
        'name': 'OpenAI Runtimes Node A',
        'mode': 'host',
        'capabilities': ['vllm:meta-llama/Llama-3.1-8B', 'llamacpp:qwen3-8b'],
        'model_catalog': vllm_specs + llama_specs,
        'metrics': {
            'simulated': False,
            'gpus': [{'index': 0, 'name': 'RTX 4090', 'utilization': 20, 'memory_used_mb': 10240, 'memory_total_mb': 24576, 'temperature_c': 55, 'power_w': 140}],
            'vllm': vllm_info,
            'llamacpp': llama_info,
        },
    })
    assert hb_a.status_code == 200, hb_a.text

    # Register Node B (advertises vllm capability in catalog, but model NOT warm in metrics)
    hb_b = pg_client.put('/api/agent/nodes/node-oai-b', headers=AUTH, json={
        'name': 'OpenAI Runtimes Node B',
        'mode': 'host',
        'capabilities': ['vllm:meta-llama/Llama-3.1-8B'],
        'model_catalog': vllm_specs,
        'metrics': {
            'simulated': False,
            'gpus': [{'index': 0, 'name': 'RTX 4090', 'utilization': 20, 'memory_used_mb': 10240, 'memory_total_mb': 24576, 'temperature_c': 55, 'power_w': 140}],
            'vllm': {'status': 'online', 'models': 0, 'loaded_models_status': 'online', 'loaded_models': []},
        },
    })
    assert hb_b.status_code == 200, hb_b.text

    # /v1/models lists both vllm and llamacpp plus auto
    v1_models = pg_client.get('/v1/models')
    assert v1_models.status_code == 200, v1_models.text
    v1_ids = [m['id'] for m in v1_models.json()['data']]
    assert v1_ids[0] == 'auto'
    assert 'vllm:meta-llama/Llama-3.1-8B' in v1_ids
    assert 'llamacpp:qwen3-8b' in v1_ids

    # /api/v1/models?runtime=vllm and ?runtime=llamacpp filter cleanly
    vllm_list = pg_client.get('/api/v1/models', params={'runtime': 'vllm'})
    assert vllm_list.status_code == 200, vllm_list.text
    assert [m['id'] for m in vllm_list.json()] == ['vllm:meta-llama/Llama-3.1-8B']

    llama_list = pg_client.get('/api/v1/models', params={'runtime': 'llamacpp'})
    assert llama_list.status_code == 200, llama_list.text
    assert [m['id'] for m in llama_list.json()] == ['llamacpp:qwen3-8b']

    # PATCH /api/nodes/{id}/default-runtime accepts vllm and llamacpp
    dr_vllm = pg_client.patch('/api/nodes/node-oai-a/default-runtime', json={'runtime': 'vllm'})
    assert dr_vllm.status_code == 200, dr_vllm.text
    assert dr_vllm.json()['default_runtime'] == 'vllm'

    dr_llama = pg_client.patch('/api/nodes/node-oai-a/default-runtime', json={'runtime': 'llamacpp'})
    assert dr_llama.status_code == 200, dr_llama.text
    assert dr_llama.json()['default_runtime'] == 'llamacpp'

    # Model alias & hidden-models accept vllm: and llamacpp:
    alias_res = pg_client.patch('/api/nodes/node-oai-a/model-aliases', json={
        'model': 'vllm:meta-llama/Llama-3.1-8B',
        'alias': 'Llama 3.1 8B (vLLM)',
    })
    assert alias_res.status_code == 200, alias_res.text
    assert alias_res.json()['model_aliases']['vllm:meta-llama/Llama-3.1-8B'] == 'Llama 3.1 8B (vLLM)'

    hide_res = pg_client.patch('/api/nodes/node-oai-a/hidden-models', json={
        'hide': ['llamacpp:qwen3-8b'],
        'unhide': [],
    })
    assert hide_res.status_code == 200, hide_res.text
    assert 'llamacpp:qwen3-8b' in hide_res.json()['hidden_models']
    unhide_res = pg_client.patch('/api/nodes/node-oai-a/hidden-models', json={
        'hide': [],
        'unhide': ['llamacpp:qwen3-8b'],
    })
    assert unhide_res.status_code == 200

    # POST /api/nodes/{id}/model-actions rejects vllm/llamacpp with 400 and helpful message
    for mid in ('vllm:meta-llama/Llama-3.1-8B', 'llamacpp:qwen3-8b'):
        act_res = pg_client.post('/api/nodes/node-oai-a/model-actions', json={'model': mid, 'action': 'load'})
        assert act_res.status_code == 400, act_res.text
        detail = act_res.json()['detail'].lower()
        assert 'vllm' in detail and 'llama-server' in detail and 'startup' in detail

    # POST /api/jobs succeeds for vllm and llamacpp
    vllm_job_res = pg_client.post('/api/jobs', json={
        'name': 'vLLM inference test',
        'model': 'vllm:meta-llama/Llama-3.1-8B',
        'prompt': 'Explain paged attention.',
    })
    assert vllm_job_res.status_code == 201, vllm_job_res.text
    vllm_job = vllm_job_res.json()

    llama_job_res = pg_client.post('/api/jobs', json={
        'name': 'llama.cpp inference test',
        'model': 'llamacpp:qwen3-8b',
        'prompt': 'Hello GGUF.',
    })
    assert llama_job_res.status_code == 201, llama_job_res.text

    # Scheduler warm affinity: Node A has warm vllm:meta-llama/Llama-3.1-8B, Node B does not
    explain = pg_client.get(f"/api/jobs/{vllm_job['id']}/explain")
    assert explain.status_code == 200, explain.text
    explain_data = explain.json()
    assert explain_data['recommended_node_id'] == 'node-oai-a'
    by_node = {c['node_id']: c for c in explain_data['candidates']}
    assert by_node['node-oai-a']['warm_hit'] is True
    assert by_node['node-oai-b']['warm_hit'] is False
    assert by_node['node-oai-a']['score'] > by_node['node-oai-b']['score']

    # Scheduler state exposes warm_models for both vllm and llamacpp
    sched_state = pg_client.get('/api/scheduler/state').json()
    node_a_state = next(n for n in sched_state['nodes'] if n['node_id'] == 'node-oai-a')
    assert 'vllm:meta-llama/Llama-3.1-8B' in node_a_state['warm_models']
    assert 'llamacpp:qwen3-8b' in node_a_state['warm_models']

    # Prometheus /metrics exposes gcc_models_loaded_total for vllm & llamacpp
    metrics_res = pg_client.get('/metrics')
    assert metrics_res.status_code == 200, metrics_res.text
    body = metrics_res.text
    assert 'gcc_models_loaded_total{node_id="node-oai-a",runtime="vllm"} 1' in body
    assert 'gcc_models_loaded_total{node_id="node-oai-a",runtime="llamacpp"} 1' in body
    assert 'gcc_models_loaded_total{node_id="node-oai-b",runtime="vllm"} 0' in body


def test_llamacpp_router_marks_only_loaded_models():
    def handler(request: httpx.Request):
        if request.url.path == '/v1/models':
            return httpx.Response(200, json={'object': 'list', 'data': [
                {'id': 'qwen3.8-27b', 'owned_by': 'llamacpp', 'context_length': 262144, 'status': {'value': 'unloaded'}},
                {'id': 'qwen3-4b-instruct-2507', 'owned_by': 'llamacpp', 'context_length': 262144, 'status': {'value': 'loaded'}},
            ]})
        if request.url.path == '/props':
            return httpx.Response(200, json={'role': 'router', 'max_instances': 1,
                                             'default_generation_settings': {'params': None, 'n_ctx': 0}})
        return httpx.Response(404)

    with _client_for(handler) as client:
        specs, info = llamacpp_inventory(client)
    assert [(s['name'], s['loaded'], s['max_context_length']) for s in specs] == [
        ('qwen3.8-27b', False, 262144), ('qwen3-4b-instruct-2507', True, 262144)]
    assert info['router'] is True and info['models'] == 2
    assert info['max_resident_models'] == 1
    assert info['loaded_models'] == [
        {'name': 'qwen3-4b-instruct-2507', 'model_id': 'llamacpp:qwen3-4b-instruct-2507', 'runtime': 'llamacpp'}]


def test_generate_openai_compat_connect_failure_is_definite_not_uncertain():
    """No connection means the request never left: fail at once instead of holding the slot as unknown."""
    from app.runtimes import EndpointUnreachable

    for exc_type in (httpx.ConnectError, httpx.ConnectTimeout):
        def refuse(request: httpx.Request, exc_type=exc_type):
            raise exc_type('connection failed', request=request)

        with _client_for(refuse) as client:
            with pytest.raises(EndpointUnreachable) as info:
                generate_openai_compat(
                    client,
                    {'model': 'llamacpp:qwen3-8b', 'parameters': {'prompt': 'Hi'}},
                    lambda **p: {'status': 'running'},
                    runtime_name='llamacpp',
                )
        assert not isinstance(info.value, ExecutionUncertain)
        assert '請求未送出' in str(info.value) and 'runtime.test' in str(info.value)


def test_mlx_inventory_isolated_from_vllm_and_incomplete_cache():
    data = {'data': [{'id': 'cached-only'}, {'id': 'local-qwen'}]}
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=data))
    with httpx.Client(base_url='http://localhost', transport=transport) as client:
        specs, info = openai_runtimes.mlx_inventory(client, 'local-qwen')
        assert [s['id'] for s in specs] == ['mlx:local-qwen']
        assert info['loaded_models'][0]['runtime'] == 'mlx'
        with pytest.raises(ValueError):
            openai_runtimes.mlx_inventory(client, 'missing')
        other, _ = vllm_inventory(client)
        assert all(s['runtime'] == 'vllm' for s in other)
