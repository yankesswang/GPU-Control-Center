"""Unit and PostgreSQL integration tests for multi-layer context window overflow protection."""
from __future__ import annotations

import json
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app import db as app_db
from app import host_auth, main, web_auth
from app.agent import _format_agent_error, _is_context_overflow_exception
from app.context_guard import (
    ContextLengthExceededError,
    clamp_max_tokens,
    estimate_needed_context_tokens,
    estimate_prompt_tokens,
    estimate_text_tokens,
    is_context_overflow_error,
    plan_adaptive_context_candidates,
    plan_adaptive_context_load,
    truncate_params_to_context,
)
from app.db import Base, engine
from app.local_runtime import LocalLlamaManager, control_direct_llama, generate_direct_llama
from app.models import now
from app.runtimes import generate_ollama
from app.services import generate_lmstudio

AUTH = {'X-Agent-Token': 'ctx-guard-test-token'}


@pytest.fixture
def pg_client(monkeypatch):
    host_auth.reset_rate_limit()
    web_auth.reset_rate_limit()
    schema = 'test_ctx_' + uuid4().hex
    with engine.begin() as conn:
        conn.execute(text(f'CREATE SCHEMA {schema}'))
    test_engine = create_engine(engine.url, connect_args={'options': f'-csearch_path={schema}'})
    Base.metadata.create_all(test_engine)
    monkeypatch.setattr(app_db, 'Session', sessionmaker(test_engine, expire_on_commit=False))
    monkeypatch.setattr(app_db, 'engine', test_engine)
    monkeypatch.setenv('ENABLE_REMOTE_WORKERS', 'false')
    monkeypatch.setenv('AGENT_TOKEN', 'ctx-guard-test-token')
    monkeypatch.setenv('ENABLE_DEMO', 'true')
    monkeypatch.delenv('EXTERNAL_API_KEY', raising=False)
    monkeypatch.delenv('EXTERNAL_API_REQUIRE_AUTH', raising=False)
    monkeypatch.delenv('WEB_AUTH_PASSWORD', raising=False)
    with TestClient(main.app) as c:
        yield c
    test_engine.dispose()
    with engine.begin() as conn:
        conn.execute(text(f'DROP SCHEMA {schema} CASCADE'))


def _register_node(
    client,
    node_id: str,
    *,
    ctx_len: int,
    parallel_slots: int = 4,
    model_name: str = 'qwen3.8-27b',
    backend: str = 'lmstudio_app',
    max_ctx: int | None = None,
    size_bytes: int = 15_000_000_000,
):
    model_id = f'lmstudio:{model_name}'
    inst_id = f'direct:{model_name}' if backend == 'direct_llama' else model_name
    res = client.put(
        f'/api/agent/nodes/{node_id}',
        headers=AUTH,
        json={
            'name': node_id,
            'mode': 'host',
            'capabilities': [model_id, 'lmstudio.model_control'],
            'model_catalog': [{
                'id': model_id,
                'name': model_name,
                'runtime': 'lmstudio',
                'model_type': 'llm',
                'runtime_model': model_name,
                'capability': model_id,
                'size_bytes': size_bytes,
                'max_context_length': max_ctx if max_ctx is not None else max(ctx_len, 32768),
            }],
            'metrics': {
                'simulated': False,
                'cpu_percent': 10.0,
                'ram_percent': 30.0,
                'ram_available_gb': 48.0,
                'resource_metrics_sampled_at': now().isoformat(),
                'gpus': [{
                    'index': 0,
                    'name': 'RTX 4090',
                    'utilization': 5.0,
                    'memory_used_mb': 15000.0,
                    'memory_total_mb': 24576.0,
                    'temperature_c': 48.0,
                    'power_w': 80.0,
                }],
                'lmstudio': {
                    'status': 'online',
                    'backend': backend,
                    'loaded_models_status': 'online',
                    'loaded_models': [{
                        'name': model_name,
                        'instance_id': inst_id,
                        'parallel_slots': parallel_slots,
                        'load_config': {'context_length': ctx_len, 'parallel_slots': parallel_slots},
                    }],
                },
                'ollama': {'status': 'offline', 'loaded_models_status': 'unavailable', 'loaded_models': None},
                'comfyui': {'status': 'offline', 'running': [], 'pending': []},
            },
        },
    )
    assert res.status_code == 200, res.text


# ---------------------------------------------------------------------------
# 1. Pure unit tests: estimation, clamping, truncation, error detection
# ---------------------------------------------------------------------------


def test_cjk_aware_token_estimation_and_clamping():
    cjk_est, cjk_min = estimate_text_tokens('繁體中文測試文字' * 200)  # 1,600 CJK chars
    en_est, en_min = estimate_text_tokens('hello world test ' * 100)  # 1,700 ASCII chars, 300 Qwen tokens
    assert cjk_est > 1400 and cjk_min >= 800
    assert 300 <= en_est <= 550 and en_min >= 250

    # Prompt fits (3,500 tok), max_tokens=2048 -> clamped to 4096 - 3500 - 32 = 564
    eff, orig = clamp_max_tokens(2048, 3500, 4096)
    assert eff == 564 and orig == 2048

    # Prompt + max_tokens fits -> unchanged
    eff2, orig2 = clamp_max_tokens(256, 1000, 4096)
    assert eff2 == 256 and orig2 is None


def test_token_estimate_counts_math_symbols_and_digits():
    # Math-heavy HTML extraction from a paper (paper-atlas-notes chunk, 2026-12-16). Qwen3.8 tokenizes this x10
    # to 1,571 tokens; chars/3.8 gave 655, so a replica sized from the old estimate overflowed.
    excerpt = ('Define 𝐏 := 𝟏𝟏 ⊤ / K \\mathbf{P}:=\\mathbf{1}\\mathbf{1}^{\\top}/K . Since 𝐏 2 = 𝐏 '
               '( a ​ 𝐈 + ( 1 − a ) ​ 𝐏 ) ​ ( b ​ 𝐈 + ( 1 − b ) ​ 𝐏 ) = a ​ b '
               'π θ ​ ( o s , i n | ℐ s , 𝒬 s ) \\pi_{\\theta}\\!\\;\\big(o_{s,i}^{n}\\big) , 2026-12-16 '
               'run 1234567 / 89 . \n \n \n ')
    est, min_bound = estimate_text_tokens(excerpt * 10)
    flat = round(len(excerpt * 10) / 3.8)
    assert est >= flat * 1.6
    assert min_bound <= est
    # Plain English prose is not inflated (Qwen3.8: 341 tokens).
    prose = 'The scheduler places each request on a replica whose context fits the prompt and its answer. ' * 20
    prose_est, _ = estimate_text_tokens(prose)
    assert 16 * 20 <= prose_est <= 24 * 20


def test_truncate_params_preserves_system_and_latest_user():
    msgs = [
        {'role': 'system', 'content': 'Always answer concisely in Traditional Chinese.'},
        *[{'role': 'user', 'content': f'Old turn {i}: ' + ('context filler word ' * 80)} for i in range(10)],
        {'role': 'user', 'content': 'Final important question about KV cache.'},
    ]
    trimmed, meta = truncate_params_to_context({'messages': msgs, 'max_tokens': 256}, 1024, reserve_output_tokens=128)
    assert meta['truncated'] is True
    assert meta['dropped_messages'] >= 6
    assert trimmed['messages'][0]['role'] == 'system'
    assert trimmed['messages'][-1]['content'] == 'Final important question about KV cache.'
    new_est, _ = estimate_prompt_tokens(trimmed)
    assert new_est <= 1024 - 128


def test_context_overflow_error_classification_and_formatting():
    req = httpx.Request('POST', 'http://127.0.0.1:8080/v1/chat/completions')
    resp = httpx.Response(
        400,
        request=req,
        json={
            'error': {
                'code': 400,
                'message': 'request (5200 tokens) exceeds the available context size (4096 tokens), try increasing it',
                'type': 'exceed_context_size_error',
            }
        },
    )
    exc = httpx.HTTPStatusError('400', request=req, response=resp)
    assert _is_context_overflow_exception(exc) is True
    formatted = _format_agent_error(exc)
    assert '超過模型上下文上限' in formatted
    assert is_context_overflow_error("This model's maximum context length is 4096 tokens") is True
    assert is_context_overflow_error('Connection refused') is False


def test_ollama_auto_ctx_and_overflow_protection():
    captured: list[dict] = []

    def handler(request: httpx.Request):
        if request.url.path == '/api/chat':
            captured.append(json.loads(request.content))
            return httpx.Response(200, text=json.dumps({
                'message': {'content': 'ok'},
                'done': True,
                'eval_count': 4,
                'eval_duration': 100_000_000,
                'total_duration': 150_000_000,
            }) + '\n')
        if request.url.path == '/api/ps':
            return httpx.Response(200, json={'models': []})
        return httpx.Response(404)

    medium_prompt = 'GPU scheduling architecture note. ' * 420  # ~2,900 tokens (> default 2048)
    reports = []
    with httpx.Client(base_url='http://ollama.test', transport=httpx.MockTransport(handler)) as c:
        generate_ollama(
            c,
            {'model': 'ollama:qwen3:8b', 'parameters': {'prompt': medium_prompt, 'max_tokens': 256}},
            lambda **kw: reports.append(kw) or {'status': 'running'},
        )
    # Auto-sized num_ctx bumped up to at least 4096 instead of silently truncating at 2048!
    assert captured[0]['options']['num_ctx'] >= 4096

    # Explicit small num_ctx with huge prompt -> raises ContextLengthExceededError instead of silent truncation
    huge_prompt = '超過上下文長度的中文提示詞測試內容' * 500  # ~8,000+ CJK chars
    with httpx.Client(base_url='http://ollama.test', transport=httpx.MockTransport(handler)) as c:
        with pytest.raises(ContextLengthExceededError):
            generate_ollama(
                c,
                {'model': 'ollama:qwen3:8b', 'parameters': {'prompt': huge_prompt, 'num_ctx': 2048, 'max_tokens': 128}},
                lambda **kw: {'status': 'running'},
            )


def test_generate_lmstudio_clamps_max_tokens_when_prompt_fits():
    captured: list[dict] = []

    def handler(request: httpx.Request):
        captured.append(json.loads(request.content))
        sse = (
            'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":3400,"completion_tokens":10}}\n\n'
            'data: [DONE]\n\n'
        )
        return httpx.Response(200, text=sse, headers={'content-type': 'text/event-stream'})

    reports = []
    prompt = '中文字元測試內容' * 400  # ~3,200 tokens
    with httpx.Client(base_url='http://llama.test', transport=httpx.MockTransport(handler)) as c:
        generate_lmstudio(
            c,
            {'model': 'lmstudio:qwen3.8-27b', 'parameters': {'prompt': prompt, 'max_tokens': 2048}},
            lambda **kw: reports.append(kw) or {'status': 'running'},
            context_length=4096,
        )
    assert captured[0]['max_tokens'] < 2048
    assert captured[0]['max_tokens'] >= 16
    assert reports[-1]['result']['max_tokens_clamped_from'] == 2048


def test_local_llama_manager_passes_kv_unified_per_slot_when_supported(tmp_path):
    args_file = tmp_path / 'argv.json'
    fake_bin = tmp_path / 'llama-server'
    fake_bin.write_text(
        '#!/usr/bin/env python3\n'
        'import sys, json\n'
        'from pathlib import Path\n'
        'from http.server import BaseHTTPRequestHandler, HTTPServer\n'
        'if "--help" in sys.argv:\n'
        '    print("--kv-unified-per-slot N  context limit per parallel slot")\n'
        '    raise SystemExit(0)\n'
        f'Path({str(args_file)!r}).write_text(json.dumps(sys.argv[1:]))\n'
        'port = int(sys.argv[sys.argv.index("--port") + 1])\n'
        'class H(BaseHTTPRequestHandler):\n'
        '    def do_GET(self):\n'
        '        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")\n'
        '    def log_message(self, *a): pass\n'
        'HTTPServer(("127.0.0.1", port), H).serve_forever()\n',
        encoding='utf-8',
    )
    fake_bin.chmod(0o755)
    gguf = tmp_path / 'Qwen3.8-27B-Q4_K_S.gguf'
    gguf.write_bytes(b'fake-gguf')
    mgr = LocalLlamaManager(binary_resolver=lambda: (fake_bin, tmp_path))
    try:
        reports = []
        control_direct_llama(
            mgr,
            {'qwen3.8-27b': {'key': 'qwen3.8-27b', 'path': gguf, 'size_bytes': 10, 'model_type': 'llm'}},
            {
                'model': 'lmstudio:qwen3.8-27b',
                'parameters': {
                    'model_action': 'load',
                    'load_config': {'context_length': 4096, 'parallel_slots': 4},
                },
            },
            lambda **p: reports.append(p) or {'status': 'running'},
            available_gpu_indices=[0],
        )
        assert reports[-1]['status'] == 'completed'
        argv = json.loads(args_file.read_text())
        assert argv[argv.index('--kv-unified-per-slot') + 1] == '4096'
        assert argv[argv.index('--ctx-size') + 1] == '16384'
    finally:
        mgr.shutdown_all()


# ---------------------------------------------------------------------------
# 2. PostgreSQL integration tests: admission 400, multi-node routing, circuit immunity
# ---------------------------------------------------------------------------


def test_preflight_rejects_oversized_prompt_with_http_400_and_supports_truncate(pg_client):
    _register_node(pg_client, 'node-4k', ctx_len=4096)
    huge_text = '超過四千上下文上限的中文測試內容' * 600  # ~9,600 CJK chars (conservative min > 5,000 > 4,096)

    # 1. Console /api/jobs -> HTTP 400 context_length_exceeded (NOT queued!)
    r_console = pg_client.post('/api/jobs', json={
        'name': 'too-big', 'model': 'lmstudio:qwen3.8-27b', 'prompt': huge_text, 'max_tokens': 256,
    })
    assert r_console.status_code == 400, r_console.text
    assert r_console.json()['code'] == 'context_length_exceeded'

    # 2. OpenAI /v1/chat/completions -> HTTP 400 invalid_request_error / context_length_exceeded
    r_oai = pg_client.post('/v1/chat/completions', json={
        'model': 'lmstudio:qwen3.8-27b',
        'messages': [{'role': 'user', 'content': huge_text}],
        'max_tokens': 256,
    })
    assert r_oai.status_code == 400, r_oai.text
    assert r_oai.json()['detail']['error']['code'] == 'context_length_exceeded'

    # 3. Anthropic /v1/messages -> HTTP 400 invalid_request_error
    r_ant = pg_client.post('/v1/messages', json={
        'model': 'lmstudio:qwen3.8-27b',
        'messages': [{'role': 'user', 'content': huge_text}],
        'max_tokens': 256,
    })
    assert r_ant.status_code == 400, r_ant.text
    assert r_ant.json()['detail']['error']['type'] == 'invalid_request_error'

    # 4. Opt-in context_overflow='truncate' -> accepted (201) and trimmed cleanly
    r_trunc = pg_client.post('/api/jobs', json={
        'name': 'auto-trim',
        'model': 'lmstudio:qwen3.8-27b',
        'prompt': huge_text,
        'max_tokens': 256,
        'context_overflow': 'truncate',
    })
    assert r_trunc.status_code == 201, r_trunc.text
    created = r_trunc.json()
    assert created['parameters']['_context_truncated']['truncated'] is True
    assert len(created['parameters']['prompt']) < len(huge_text)


def test_multinode_scheduler_routes_long_prompt_away_from_small_ctx_node(pg_client):
    _register_node(pg_client, 'node-4k', ctx_len=4096)
    _register_node(pg_client, 'node-32k', ctx_len=32768)

    medium_long = '多節點上下文路由測試中文內容' * 700  # ~9,800 CJK chars -> > 4K, < 32K
    r = pg_client.post('/api/jobs', json={
        'name': 'long-ctx-job', 'model': 'lmstudio:qwen3.8-27b', 'prompt': medium_long, 'max_tokens': 256,
    })
    assert r.status_code == 201, r.text

    # Small 4K node cannot claim it (blocked by context_length_exceeded)
    c_small = pg_client.post('/api/agent/nodes/node-4k/claim', headers=AUTH).json()['job']
    assert c_small is None

    # Explain shows context_length_exceeded on node-4k and ready on node-32k
    explain = pg_client.get(f"/api/jobs/{r.json()['id']}/explain").json()
    by_node = {c['node_id']: c for c in explain['candidates']}
    assert 'context_length_exceeded' in by_node['node-4k']['blockers']
    assert by_node['node-32k']['ready'] is True

    # 32K node claims it immediately!
    c_large = pg_client.post('/api/agent/nodes/node-32k/claim', headers=AUTH).json()['job']
    assert c_large is not None and c_large['id'] == r.json()['id']


def test_context_overflow_failures_do_not_trip_circuit_breaker(pg_client):
    _register_node(pg_client, 'healthy-4090', ctx_len=4096)

    # Simulate 5 consecutive client context-overflow failures on healthy-4090.
    for i in range(5):
        j = pg_client.post('/api/jobs', json={
            'name': f'bad-ctx-{i}', 'model': 'lmstudio:qwen3.8-27b', 'prompt': 'hi', 'max_tokens': 64,
        }).json()
        leased = pg_client.post('/api/agent/nodes/healthy-4090/claim', headers=AUTH).json()['job']
        assert leased is not None and leased['id'] == j['id']
        rep = pg_client.post(
            f"/api/agent/jobs/{leased['id']}/report",
            headers=AUTH,
            json={
                'node_id': 'healthy-4090',
                'attempt_id': leased['attempt_id'],
                'progress': 0,
                'status': 'failed',
                'message': '請求超過模型上下文上限（Context Length）',
                'runtime_state': {'phase': 'failed', 'error_code': 'context_length_exceeded', 'client_error': True},
            },
        )
        assert rep.status_code == 200

    # Circuit breaker MUST remain closed (0 failures counted against node/model health!)
    state = pg_client.get('/api/scheduler/state').json()
    node_st = next(n for n in state['nodes'] if n['node_id'] == 'healthy-4090')
    assert node_st['circuit_state'] == 'closed'
    assert node_st['consecutive_failures'] == 0

    # A valid job immediately claims with no circuit_breaker_open blocker!
    ok_job = pg_client.post('/api/jobs', json={
        'name': 'valid-after-bad', 'model': 'lmstudio:qwen3.8-27b', 'prompt': 'hello', 'max_tokens': 32,
    }).json()
    claimed = pg_client.post('/api/agent/nodes/healthy-4090/claim', headers=AUTH).json()['job']
    assert claimed is not None and claimed['id'] == ok_job['id']


# ---------------------------------------------------------------------------
# 3. Hardware-aware adaptive context ladder & live concurrency isolation
# ---------------------------------------------------------------------------


def test_adaptive_context_planner_ladder_across_hardware_tiers():
    dual_4090 = [
        {'index': 0, 'memory_total_mb': 24564.0, 'memory_used_mb': 500.0, 'temperature_c': 45.0},
        {'index': 1, 'memory_total_mb': 24564.0, 'memory_used_mb': 15600.0, 'temperature_c': 52.0},
    ]
    single_4090 = [dual_4090[1]]

    # Tier 1: Small 4B model on 24GB 4090 expanding to 16K keeps all 4 parallel slots!
    p1 = plan_adaptive_context_load(
        needed_tokens=10000,
        model_size_bytes=2_600_000_000,
        model_max_ctx=262144,
        gpus=[{'index': 1, 'memory_total_mb': 24564.0, 'memory_used_mb': 3700.0, 'temperature_c': 46.0}],
        current_target_gpus=[1],
        current_parallel_slots=4,
        reclaim_vram_mb=3500.0,
    )
    assert p1 is not None and p1.tier == 'keep_parallel' and p1.context_length == 16384 and p1.parallel_slots == 4

    # Tier 2/3: 15GB 27B model on single 24GB 4090 needing 16K uses KV quant or reduces parallel slots to fit safely!
    p2 = plan_adaptive_context_load(
        needed_tokens=12000,
        model_size_bytes=15_000_000_000,
        model_max_ctx=262144,
        gpus=single_4090,
        current_target_gpus=[1],
        current_parallel_slots=4,
        reclaim_vram_mb=15500.0,
    )
    assert p2 is not None and p2.context_length == 16384 and p2.tier in ('kv_quant', 'reduce_parallel')
    assert p2.flash_attention is True

    # Tier 4: 15GB 27B model pinned to GPU 1 needing 65K expands across GPU 0 + GPU 1 (48GB)!
    p4 = plan_adaptive_context_load(
        needed_tokens=60000,
        model_size_bytes=15_000_000_000,
        model_max_ctx=262144,
        gpus=dual_4090,
        ram_available_gb=64.0,
        current_target_gpus=[1],
        current_parallel_slots=4,
        reclaim_vram_mb=15500.0,
    )
    assert p4 is not None and p4.context_length == 65536
    assert p4.tier in ('reduce_parallel', 'expand_gpus')

    # Tier 5: Tight single GPU (only weights fit) + 64GB free RAM -> offloads KV cache to host RAM!
    p5 = plan_adaptive_context_load(
        needed_tokens=120000,
        model_size_bytes=18_000_000_000,
        model_max_ctx=262144,
        gpus=[{'index': 0, 'memory_total_mb': 24564.0, 'memory_used_mb': 19500.0, 'temperature_c': 55.0}],
        ram_available_gb=64.0,
        current_target_gpus=[0],
        current_parallel_slots=4,
        reclaim_vram_mb=19200.0,
    )
    assert p5 is not None and p5.tier == 'kv_ram_offload' and p5.offload_kv_cache_to_gpu is False and p5.parallel_slots == 1

    # Exceeds model architectural max_context_length -> returns None
    p_none = plan_adaptive_context_load(
        needed_tokens=50000,
        model_size_bytes=2_600_000_000,
        model_max_ctx=32768,
        gpus=dual_4090,
        ram_available_gb=64.0,
    )
    assert p_none is None


def test_adaptive_direct_llama_waits_for_active_batch_then_reloads_exclusively(pg_client):
    _register_node(
        pg_client,
        'adaptive-4090',
        ctx_len=4096,
        parallel_slots=4,
        backend='direct_llama',
        max_ctx=65536,
        size_bytes=2_600_000_000,
    )

    # 1. Start a normal short request on the warm 4K x 4 instance.
    pg_client.post('/api/jobs', json={
        'name': 'short-1', 'model': 'lmstudio:qwen3.8-27b', 'prompt': 'hello', 'max_tokens': 32,
    })
    c_short = pg_client.post('/api/agent/nodes/adaptive-4090/claim', headers=AUTH).json()['job']
    assert c_short is not None and c_short['scheduler_decision']['concurrent_llm_slots'] == 4

    # 2. Submit a 9,600-token request -> ACCEPTED (201) because direct_llama on RTX 4090 can adapt!
    long_text = '需要動態擴展上下文的長文本內容測試。' * 550
    r_long = pg_client.post('/api/jobs', json={
        'name': 'long-adaptive', 'model': 'lmstudio:qwen3.8-27b', 'prompt': long_text, 'max_tokens': 128,
    })
    assert r_long.status_code == 201, r_long.text
    long_j = r_long.json()

    # 3. While short-1 is still running, long-adaptive MUST wait (cannot reload mid-batch and kill short-1!).
    assert pg_client.post('/api/agent/nodes/adaptive-4090/claim', headers=AUTH).json()['job'] is None

    # 4. Once short-1 completes, long-adaptive claims EXCLUSIVELY (concurrent_llm_slots == 1)!
    pg_client.post(
        f"/api/agent/jobs/{c_short['id']}/report",
        headers=AUTH,
        json={'node_id': 'adaptive-4090', 'attempt_id': c_short['attempt_id'], 'progress': 100, 'status': 'completed', 'result': {'text': 'ok'}},
    )
    c_long = pg_client.post('/api/agent/nodes/adaptive-4090/claim', headers=AUTH).json()['job']
    assert c_long is not None and c_long['id'] == long_j['id']
    assert c_long['scheduler_decision']['concurrent_llm_slots'] == 1


def test_generate_direct_llama_auto_reloads_warm_instance_on_larger_prompt(tmp_path):
    argvs_log = tmp_path / 'argvs.jsonl'
    fake_bin = tmp_path / 'llama-server'
    fake_bin.write_text(
        '#!/usr/bin/env python3\n'
        'import sys, json\n'
        'from pathlib import Path\n'
        'from http.server import BaseHTTPRequestHandler, HTTPServer\n'
        'if "--help" in sys.argv:\n'
        '    print("--kv-unified-per-slot N")\n'
        '    raise SystemExit(0)\n'
        f'with open({str(argvs_log)!r}, "a") as f: f.write(json.dumps(sys.argv[1:]) + "\\n")\n'
        'port = int(sys.argv[sys.argv.index("--port") + 1])\n'
        'class H(BaseHTTPRequestHandler):\n'
        '    def do_GET(self):\n'
        '        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")\n'
        '    def do_POST(self):\n'
        '        length = int(self.headers.get("Content-Length", "0"))\n'
        '        _ = self.rfile.read(length)\n'
        '        self.send_response(200)\n'
        '        self.send_header("Content-Type", "text/event-stream")\n'
        '        self.end_headers()\n'
        '        body = (\n'
        '            \'data: {"choices":[{"delta":{"content":"adapted ok"}}]}\\n\\n\'\n'
        '            \'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":6200,"completion_tokens":4}}\\n\\n\'\n'
        '            \'data: [DONE]\\n\\n\'\n'
        '        )\n'
        '        self.wfile.write(body.encode())\n'
        '    def log_message(self, *a): pass\n'
        'HTTPServer(("127.0.0.1", port), H).serve_forever()\n',
        encoding='utf-8',
    )
    fake_bin.chmod(0o755)
    gguf = tmp_path / 'Qwen3.5-4B-Q4_K_S.gguf'
    gguf.write_bytes(b'fake-gguf')

    mgr = LocalLlamaManager(binary_resolver=lambda: (fake_bin, tmp_path))
    disk_index = {
        'qwen3.5-4b': {
            'key': 'qwen3.5-4b',
            'path': gguf,
            'size_bytes': 2_600_000_000,
            'model_type': 'llm',
            'max_context_length': 262144,
        }
    }
    reloaded_cb_called = []
    try:
        # Initially loaded at ctx=4096, parallel_slots=4
        mgr.load(
            'qwen3.5-4b',
            disk_index['qwen3.5-4b'],
            target_gpus=[1],
            available_gpu_indices=[0, 1],
            load_config={'context_length': 4096, 'parallel_slots': 4, 'prompt_cache': True},
        )
        reports = []
        long_prompt = '自動擴展上下文實機流程測試文字。' * 420  # ~6,700 CJK chars > 4096
        generate_direct_llama(
            mgr,
            disk_index,
            {'model': 'lmstudio:qwen3.5-4b', 'parameters': {'prompt': long_prompt, 'max_tokens': 128}},
            lambda **kw: reports.append(kw) or {'status': 'running'},
            available_gpu_indices=[0, 1],
            host_metrics_snapshot={
                'ram_available_gb': 48.0,
                'gpus': [
                    {'index': 0, 'memory_total_mb': 24564.0, 'memory_used_mb': 500.0, 'temperature_c': 44.0},
                    {'index': 1, 'memory_total_mb': 24564.0, 'memory_used_mb': 3700.0, 'temperature_c': 48.0},
                ],
            },
            on_model_reloaded=lambda: reloaded_cb_called.append(True),
        )
        assert reports[-1]['status'] == 'completed'
        res = reports[-1]['result']
        assert res['adaptive_context']['adapted'] is True
        assert res['adaptive_context']['mode'] == 'warm_reload'
        assert res['adaptive_context']['previous_context_length'] == 4096
        assert res['adaptive_context']['context_length'] == 8192
        assert reloaded_cb_called == [True]
        # Verify the reloaded llama-server process actually received the expanded --kv-unified-per-slot 8192!
        launches = [json.loads(line) for line in argvs_log.read_text().splitlines() if line.strip()]
        assert len(launches) == 2
        assert launches[1][launches[1].index('--kv-unified-per-slot') + 1] == '8192'

        # Verify anti-sticky-bloat idle auto-revert restores baseline (ctx=4096, parallel_slots=4)
        import time
        time.sleep(0.05)
        reverted = mgr.revert_idle_adapted(idle_after_s=0.01)
        assert reverted == ['qwen3.5-4b']
        restored = mgr.get_instance('qwen3.5-4b')
        assert restored is not None
        assert restored.load_config['context_length'] == 4096
        assert restored.load_config['parallel_slots'] == 4
        assert restored.baseline_load_config is None
    finally:
        mgr.shutdown_all()


# ---------------------------------------------------------------------------
# 4. Multi-hardware topologies, OOM retry, thinking/vision, reload penalty & lookahead
# ---------------------------------------------------------------------------


def test_multi_hardware_heterogeneous_unified_display_thermal_and_partial_offload():
    # A. Heterogeneous multi-GPU (RTX 4090 24G + RTX 3060 12G) -> emits proportional tensor_split
    hetero_gpus = [
        {'index': 0, 'memory_total_mb': 24564.0, 'memory_used_mb': 15600.0, 'temperature_c': 52.0, 'display_active': False},
        {'index': 1, 'memory_total_mb': 12288.0, 'memory_used_mb': 400.0, 'temperature_c': 44.0, 'display_active': False},
    ]
    p_het = plan_adaptive_context_load(
        needed_tokens=60000,
        model_size_bytes=18_000_000_000,
        model_max_ctx=262144,
        gpus=hetero_gpus,
        ram_available_gb=64.0,
        current_target_gpus=[0],
        current_parallel_slots=4,
        reclaim_vram_mb=15500.0,
    )
    assert p_het is not None and p_het.tier == 'expand_gpus'
    assert p_het.target_gpus == [0, 1]
    assert p_het.tensor_split is not None and len(p_het.tensor_split) == 2
    assert p_het.tensor_split[0] > p_het.tensor_split[1]  # 4090 gets larger share than 3060

    # B. Apple Silicon unified memory (32 GB): reserves >= 25% for OS, never picks kv_ram_offload or partial_offload
    apple_gpu = [
        {'index': 0, 'name': 'Apple M3 Max', 'vendor': 'apple', 'unified_memory': True,
         'memory_total_mb': 32768.0, 'memory_used_mb': 10240.0, 'temperature_c': None}
    ]
    cands_apple = plan_adaptive_context_candidates(
        needed_tokens=60000,
        model_size_bytes=18_000_000_000,
        model_max_ctx=131072,
        gpus=apple_gpu,
        ram_available_gb=22.0,
        current_parallel_slots=1,
    )
    assert all(c.tier not in ('kv_ram_offload', 'partial_offload') for c in cands_apple)

    # C. Hot display GPU 0 (81C, display_active=True) + cool headless GPU 1 (44C) -> migrates to GPU 1!
    thermal_gpus = [
        {'index': 0, 'memory_total_mb': 24564.0, 'memory_used_mb': 3800.0, 'temperature_c': 81.0, 'display_active': True},
        {'index': 1, 'memory_total_mb': 24564.0, 'memory_used_mb': 100.0, 'temperature_c': 44.0, 'display_active': False},
    ]
    p_therm = plan_adaptive_context_load(
        needed_tokens=10000,
        model_size_bytes=2_600_000_000,
        model_max_ctx=262144,
        gpus=thermal_gpus,
        current_target_gpus=[0],
        current_parallel_slots=4,
        reclaim_vram_mb=3500.0,
    )
    assert p_therm is not None and p_therm.target_gpus == [1]

    # D. Low-VRAM 8 GB GPU with 9 GB model + 32 GB RAM -> Tier 6 partial_offload!
    laptop_gpu = [
        {'index': 0, 'name': 'RTX 4060 Laptop', 'memory_total_mb': 8192.0, 'memory_used_mb': 500.0, 'temperature_c': 58.0}
    ]
    p_low = plan_adaptive_context_load(
        needed_tokens=8192,
        model_size_bytes=9_000_000_000,
        model_max_ctx=32768,
        gpus=laptop_gpu,
        ram_available_gb=32.0,
        current_parallel_slots=1,
    )
    assert p_low is not None and p_low.tier == 'partial_offload'
    assert 0.25 <= p_low.gpu_offload_ratio <= 0.85
    assert p_low.offload_kv_cache_to_gpu is False


def test_thinking_budget_and_vision_token_estimation():
    # Thinking enabled reserves extra chain-of-thought output tokens
    base_need, _, _ = estimate_needed_context_tokens({'prompt': 'short question', 'max_tokens': 256, 'think': False})
    think_need, _, _ = estimate_needed_context_tokens({'prompt': 'short question', 'max_tokens': 256, 'think': True, 'reasoning_effort': 'high'})
    assert think_need >= base_need + 2500

    # High-res image base64 reserves 1536 tokens
    big_b64 = 'data:image/png;base64,' + ('A' * 450_000)
    est_img, min_img = estimate_prompt_tokens({
        'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': 'describe'}, {'type': 'image_url', 'image_url': {'url': big_b64}}]}]
    })
    assert est_img >= 1536 and min_img >= 256


def test_oom_auto_downgrade_retry_and_tensor_split_flags(tmp_path, monkeypatch):
    monkeypatch.setenv('LLAMA_DIRECT_PARALLEL', '4')
    attempt_file = tmp_path / 'attempts.jsonl'
    fake_bin = tmp_path / 'llama-server'
    # Fails the 1st load (when --parallel 4 is passed) with CUDA OOM, succeeds on the downgraded retry!
    fake_bin.write_text(
        '#!/usr/bin/env python3\n'
        'import sys, json\n'
        'from http.server import BaseHTTPRequestHandler, HTTPServer\n'
        'if "--help" in sys.argv:\n'
        '    print("--kv-unified-per-slot N")\n'
        '    raise SystemExit(0)\n'
        f'with open({str(attempt_file)!r}, "a") as f: f.write(json.dumps(sys.argv[1:]) + "\\n")\n'
        'if "--parallel" in sys.argv and sys.argv[sys.argv.index("--parallel") + 1] == "4" and "--cache-type-k" not in sys.argv:\n'
        '    sys.stderr.write("error loading model: unable to allocate CUDA0 buffer\\n")\n'
        '    raise SystemExit(1)\n'
        'port = int(sys.argv[sys.argv.index("--port") + 1])\n'
        'class H(BaseHTTPRequestHandler):\n'
        '    def do_GET(self):\n'
        '        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")\n'
        '    def do_POST(self):\n'
        '        _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))\n'
        '        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()\n'
        '        self.wfile.write(b\'data: {"choices":[{"delta":{"content":"recovered"}}]}\\n\\ndata: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":6000,"completion_tokens":3}}\\n\\ndata: [DONE]\\n\\n\')\n'
        '    def log_message(self, *a): pass\n'
        'HTTPServer(("127.0.0.1", port), H).serve_forever()\n',
        encoding='utf-8',
    )
    fake_bin.chmod(0o755)
    gguf = tmp_path / 'Qwen3.5-4B-Q4_K_S.gguf'
    gguf.write_bytes(b'fake-gguf')

    mgr = LocalLlamaManager(binary_resolver=lambda: (fake_bin, tmp_path))
    disk_index = {
        'qwen3.5-4b': {
            'key': 'qwen3.5-4b', 'path': gguf, 'size_bytes': 2_600_000_000,
            'model_type': 'llm', 'max_context_length': 262144, 'block_count': 36,
        }
    }
    try:
        reports = []
        long_prompt = '顯存不足自動降階重試測試內容。' * 450
        generate_direct_llama(
            mgr,
            disk_index,
            {'model': 'lmstudio:qwen3.5-4b', 'parameters': {'prompt': long_prompt, 'max_tokens': 128}},
            lambda **kw: reports.append(kw) or {'status': 'running'},
            available_gpu_indices=[0, 1],
            host_metrics_snapshot={
                'ram_available_gb': 48.0,
                'gpus': [
                    {'index': 0, 'memory_total_mb': 24564.0, 'memory_used_mb': 500.0, 'temperature_c': 45.0},
                    {'index': 1, 'memory_total_mb': 24564.0, 'memory_used_mb': 500.0, 'temperature_c': 44.0},
                ],
            },
        )
        assert reports[-1]['status'] == 'completed'
        attempts = [json.loads(line) for line in attempt_file.read_text().splitlines() if line.strip()]
        # Attempt 1 failed OOM (f16, 4 slots); Attempt 2 downgraded to q8_0 and succeeded!
        assert len(attempts) >= 2
        assert '--cache-type-k' in attempts[1]
    finally:
        mgr.shutdown_all()


def test_multinode_reload_penalty_prefers_warm_large_ctx_and_queue_lookahead(pg_client):
    _register_node(pg_client, 'node-4k-adaptive', ctx_len=4096, parallel_slots=4, backend='direct_llama', max_ctx=65536, size_bytes=2_600_000_000)
    _register_node(pg_client, 'node-32k-warm', ctx_len=32768, parallel_slots=2, backend='direct_llama', max_ctx=65536, size_bytes=2_600_000_000)

    # 1. Long 10K prompt: BOTH nodes can run it, but node-32k-warm needs NO reload -> scores materially higher!
    long_10k = '多機重載成本扣分測試內容。' * 700
    r1 = pg_client.post('/api/jobs', json={
        'name': 'prefer-no-reload', 'model': 'lmstudio:qwen3.8-27b', 'prompt': long_10k, 'max_tokens': 128,
    })
    assert r1.status_code == 201
    explain = pg_client.get(f"/api/jobs/{r1.json()['id']}/explain").json()
    by_node = {c['node_id']: c for c in explain['candidates']}
    assert by_node['node-32k-warm']['score'] > by_node['node-4k-adaptive']['score'] + 2.0

    # Claim prefer-no-reload on node-32k-warm first (and also fill its 2nd slot so node-4k-adaptive does not yield).
    c_warm = pg_client.post('/api/agent/nodes/node-32k-warm/claim', headers=AUTH).json()['job']
    assert c_warm is not None and c_warm['id'] == r1.json()['id']

    # 2. Queue Lookahead: enqueue an 8K job + a 22K job targeting node-4k-adaptive -> first claim reports lookahead >= 20K!
    j_8k = pg_client.post('/api/jobs', json={
        'name': 'burst-8k', 'model': 'lmstudio:qwen3.8-27b', 'preferred_node_id': 'node-4k-adaptive',
        'prompt': '前瞻八千字測試。' * 650, 'max_tokens': 128, 'priority': 5,
    }).json()
    pg_client.post('/api/jobs', json={
        'name': 'burst-22k', 'model': 'lmstudio:qwen3.8-27b', 'preferred_node_id': 'node-4k-adaptive',
        'prompt': '前瞻兩萬兩千字大文件測試內容。' * 1500, 'max_tokens': 128, 'priority': 1,
    })
    # Fill node-32k-warm's remaining slot with a dummy job or put it in maintenance so node-4k-adaptive claims directly.
    pg_client.patch('/api/nodes/node-32k-warm', json={'maintenance': True})
    claimed_8k = pg_client.post('/api/agent/nodes/node-4k-adaptive/claim', headers=AUTH).json()['job']
    assert claimed_8k is not None and claimed_8k['id'] == j_8k['id']
    assert claimed_8k['scheduler_decision']['lookahead_needed_tokens'] >= 20000




def test_full_output_context_counts_the_whole_requested_output():
    from app.context_guard import estimate_full_output_context_tokens
    params = {'prompt': 'x' * 40000, 'max_tokens': 16000}
    needed, est_prompt, _ = estimate_needed_context_tokens(params)
    full = estimate_full_output_context_tokens(params)
    assert full == est_prompt + 16000 + 64
    assert full > needed  # the routing estimate only reserves a capped slice for output
    assert estimate_full_output_context_tokens({'prompt': 'hi'}) == 0  # no explicit max_tokens: nothing extra


def test_multinode_routes_borderline_8k_prompt_away_from_fixed_8k_node(pg_client):
    """When est_toks > 8192 (even if conservative min_toks <= 8192), a fixed 8K node yields to a larger peer."""
    _register_node(pg_client, 'node-8k', ctx_len=8192, backend='lmstudio_app')
    _register_node(pg_client, 'node-32k', ctx_len=32768, backend='lmstudio_app')

    # ~8,600 CJK chars -> est ~9,000 (> 8192), conservative min ~4,730 (<= 8192)
    borderline = '臨界上下文路由測試文字' * 860
    r = pg_client.post('/api/jobs', json={
        'name': 'borderline-8k', 'model': 'lmstudio:qwen3.8-27b', 'prompt': borderline, 'max_tokens': 256,
    })
    assert r.status_code == 201, r.text

    # Small fixed 8K node must NOT claim it when a 32K peer is online.
    assert pg_client.post('/api/agent/nodes/node-8k/claim', headers=AUTH).json()['job'] is None
    claimed = pg_client.post('/api/agent/nodes/node-32k/claim', headers=AUTH).json()['job']
    assert claimed is not None and claimed['id'] == r.json()['id']


def test_extract_node_context_takes_max_across_replicas_and_marks_remote_replica_host_adaptive():
    from types import SimpleNamespace
    from app.context_guard import extract_node_model_context_limits, is_adaptive_context_node_model

    metrics = {
        'remote': True,
        'lmstudio': {
            'status': 'online',
            'backend': 'direct_llama',
            'cuda_replicas': True,
            'loaded_models': [
                {'name': 'qwen3.8-27b', 'load_config': {'context_length': 32768}},
                {'name': 'qwen3.8-27b', 'load_config': {'context_length': 16384}},
            ],
        },
    }
    warm, _ = extract_node_model_context_limits(metrics, [])
    assert warm['lmstudio:qwen3.8-27b'] == 32768

    remote_replica_node = SimpleNamespace(connection_host='10.8.22.55', metrics=metrics)
    assert is_adaptive_context_node_model(remote_replica_node, 'lmstudio:qwen3.8-27b') is True

    remote_app_node = SimpleNamespace(
        connection_host='10.8.22.92',
        metrics={'remote': True, 'lmstudio': {'status': 'online', 'backend': 'lmstudio_app', 'loaded_models': []}},
    )
    assert is_adaptive_context_node_model(remote_app_node, 'lmstudio:qwen3.8-27b') is False


def test_evaluate_job_on_node_blocks_small_fixed_8k_node_when_larger_peer_exists():
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from app.models import SchedulerPolicy
    from app.scheduler.evaluation import evaluate_job_on_node
    from app.scheduler.node_state import evaluate_node_state

    now_ts = datetime.now(timezone.utc)
    policy = SchedulerPolicy(**{
        c.name: c.default.arg
        for c in SchedulerPolicy.__table__.columns
        if c.default is not None and not callable(c.default.arg)
    })

    def _mk_node(nid: str, ctx: int, *, remote: bool = False, backend: str = 'lmstudio_app', cuda_replicas: bool = False):
        lms = {
            'status': 'online',
            'backend': backend,
            'loaded_models': [{'name': 'qwen3.8-27b', 'load_config': {'context_length': ctx}, 'parallel_slots': 4}],
        }
        if cuda_replicas:
            lms['cuda_replicas'] = True
        return SimpleNamespace(
            id=nid,
            name=nid,
            status='online',
            maintenance=False,
            last_seen=now_ts,
            connection_host='10.8.22.55' if remote else None,
            capabilities=['lmstudio:qwen3.8-27b'],
            model_catalog=[{'id': 'lmstudio:qwen3.8-27b', 'max_context_length': 131072, 'size_bytes': 15_000_000_000}],
            metrics={
                'remote': remote,
                'lmstudio': lms,
                'gpus': [{'index': 0, 'uuid': 'GPU-0000', 'memory_total_mb': 24564.0, 'memory_used_mb': 18000.0, 'utilization': 10.0}],
            },
            default_runtime='lmstudio',
            reserved_gpus=[],
            power_limit_watts=None,
            base_power_watts=None,
            power_efficiency_score=None,
        )

    n8 = _mk_node('trx50', 8192, remote=False, backend='lmstudio_app')
    n32 = _mk_node('z890', 32768, remote=True, backend='direct_llama', cuda_replicas=True)
    st8 = evaluate_node_state(n8, [], policy, now_ts)
    st32 = evaluate_node_state(n32, [], policy, now_ts)
    all_states = {'trx50': st8, 'z890': st32}

    # Borderline 8K prompt: est ~9,000 (> 8192), conservative min ~4,730 (<= 8192)
    job = SimpleNamespace(
        id='job-borderline',
        model='lmstudio:qwen3.8-27b',
        source='paper-atlas',
        priority=5,
        created_at=now_ts,
        parameters={'prompt': '臨界上下文路由測試文字' * 860, 'max_tokens': 256},
        runtime_state={},
    )

    # With larger peer z890 online -> trx50 (fixed 8K) MUST be blocked!
    ev_multi = evaluate_job_on_node(job, st8, {}, policy, 'off_peak', now_ts, all_node_states=all_states)
    assert 'context_length_exceeded' in ev_multi.blockers

    # When trx50 is the ONLY node -> do NOT falsely reject when conservative min still fits!
    ev_solo = evaluate_job_on_node(job, st8, {}, policy, 'off_peak', now_ts, all_node_states={'trx50': st8})
    assert 'context_length_exceeded' not in ev_solo.blockers
