"""Black-box regression tests for M2: agent, runtimes, local_runtime, mlx_manager,
vram_handoff, platform_telemetry, and ComfyUI telemetry integration.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import struct
import sys
import threading
from types import SimpleNamespace
import types
from unittest.mock import MagicMock

import httpx
import pytest

from app import agent, local_runtime, mlx_manager, openai_runtimes, platform_telemetry, runtimes, vram_handoff


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_minimal_gguf(path: Path, *, arch: str = 'llama', block_count: int | None = 32) -> None:
    """Write a minimal valid GGUF v3 file with optional `<arch>.block_count` UINT32 KV."""
    kvs: list[tuple[str, int, bytes]] = []
    if block_count is not None:
        kvs.append((f'{arch}.block_count', 4, struct.pack('<I', block_count)))  # 4 = UINT32

    chunks = [
        b'GGUF',
        struct.pack('<I', 3),            # version 3
        struct.pack('<Q', 0),            # tensor_count
        struct.pack('<Q', len(kvs)),     # kv_count
    ]
    for key, vtype, raw_val in kvs:
        key_bytes = key.encode('utf-8')
        chunks.append(struct.pack('<Q', len(key_bytes)))
        chunks.append(key_bytes)
        chunks.append(struct.pack('<I', vtype))
        chunks.append(raw_val)
    path.write_bytes(b''.join(chunks))


def _load_comfyui_telemetry_module(monkeypatch):
    """Import ComfyUI telemetry custom node hermetically without requiring aiohttp."""
    repo_root = Path(__file__).resolve().parents[2]
    mod_path = repo_root / 'integrations' / 'comfyui' / 'gpu_control_center_telemetry' / '__init__.py'

    fake_web = types.SimpleNamespace(json_response=lambda data: data)
    fake_aiohttp = types.ModuleType('aiohttp')
    fake_aiohttp.web = fake_web
    monkeypatch.setitem(sys.modules, 'aiohttp', fake_aiohttp)

    spec = importlib.util.spec_from_file_location('gcc_comfy_telemetry_test', mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. agent.py (C4, H17, H20)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('status_code', [400, 422])
def test_agent_send_job_report_fails_fast_on_400_and_422(status_code):
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(status_code, json={'detail': 'bad payload'})

    stop = threading.Event()
    with httpx.Client(base_url='http://api.test', transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            agent._send_job_report(client, 'node-1', 'job-1', 'att-1', stop, status='running')
    assert exc_info.value.response.status_code == status_code
    assert attempts == 1


def test_agent_send_job_report_retries_429_and_truncates_message(monkeypatch):
    monkeypatch.setattr(threading.Event, 'wait', lambda self, timeout=None: False)
    seen_messages: list[str] = []
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        body = json.loads(request.content.decode('utf-8'))
        seen_messages.append(body['message'])
        if attempts == 1:
            return httpx.Response(429, json={'detail': 'slow down'})
        return httpx.Response(200, json={'status': 'running'})

    stop = threading.Event()
    long_msg = 'x' * 2500
    with httpx.Client(base_url='http://api.test', transport=httpx.MockTransport(handler)) as client:
        res = agent._send_job_report(
            client, 'node-1', 'job-1', 'att-1', stop, status='running', message=long_msg,
        )
    assert res == {'status': 'running'}
    assert attempts == 2
    assert len(seen_messages[0]) == 1900

    # _safe_report also enforces <= 1900 character truncation
    captured: list[str] = []
    agent._safe_report(lambda **kw: captured.append(kw['message']), status='failed', message='y' * 2300)
    assert len(captured) == 1
    assert len(captured[0]) == 1900


def test_agent_truncate_heartbeat_lists_caps_at_200_and_preserves_control_caps():
    model_caps = [f'ollama:model-{i}:latest' for i in range(250)]
    control_caps = [
        'ollama.model_control',
        'lmstudio.model_control',
        'comfyui.model_control',
        'comfyui.workflow',
        'comfyui.txt2img',
        'mlx.model_control',
    ]
    # Place control capabilities AFTER 250 model entries and include duplicates
    raw_caps = model_caps + ['ollama.model_control'] + control_caps
    raw_catalog = [{'id': f'ollama:model-{i}:latest'} for i in range(240)]

    capped_caps, capped_catalog = agent._truncate_heartbeat_lists(raw_caps, raw_catalog, limit=200)
    assert len(capped_caps) == 200
    assert len(capped_catalog) == 200
    for ctrl in control_caps:
        assert ctrl in capped_caps
    # Deduplicated
    assert len(set(capped_caps)) == len(capped_caps)


def test_agent_job_loop_survives_execution_uncertain_and_value_error_and_stops_pulse(monkeypatch):
    monkeypatch.setenv('API_URL', 'http://api.test')
    monkeypatch.setenv('AGENT_TOKEN', 'test-agent-token')
    monkeypatch.setenv('NODE_ID', 'test-node')
    monkeypatch.delenv('GCC_MLX_MODEL', raising=False)
    monkeypatch.setenv('GCC_REMOTE_CONFIG', 'null')
    monkeypatch.setattr(sys, 'argv', ['agent.py', '--mode', 'host'])

    registered_signals: dict[int, object] = {}

    def fake_signal(sig, handler):
        registered_signals[sig] = handler
        return None

    monkeypatch.setattr(signal, 'signal', fake_signal)
    monkeypatch.setattr(agent, 'host_metrics', lambda: {'simulated': False, 'gpus': []})
    monkeypatch.setattr(
        agent,
        'discover_disk_lmstudio_models',
        lambda: ([], {}, ''),
    )
    monkeypatch.setattr(
        agent,
        'discover_disk_comfyui_snapshot',
        lambda: {'status': 'offline', 'queue_status': 'unavailable', 'models_status': 'unavailable'},
    )

    # Make ollama stream end without `done` -> raises ExecutionUncertain inside job 1
    claim_queue = [
        {'id': 'job-uncertain', 'attempt_id': 'att-1', 'model': 'ollama:llama3', 'parameters': {}},
        {'id': 'job-valerr', 'attempt_id': 'att-2', 'model': 'mlx:not-configured', 'parameters': {}},
    ]
    reports: list[tuple[str, str, str | None]] = []
    event_order: list[tuple[str, object]] = []
    claim_calls = 0

    real_stop_pulse = agent._stop_pulse

    def tracked_stop_pulse(pulse_stop, pulse_thread):
        real_stop_pulse(pulse_stop, pulse_thread)
        event_order.append(('pulse_stopped', pulse_thread.is_alive()))

    monkeypatch.setattr(agent, '_stop_pulse', tracked_stop_pulse)

    def api_handler(request: httpx.Request) -> httpx.Response:
        nonlocal claim_calls
        path = request.url.path
        if path == '/api/agent/nodes/test-node':
            return httpx.Response(200, json={'ok': True})
        if path == '/api/agent/nodes/test-node/claim':
            claim_calls += 1
            if claim_queue:
                return httpx.Response(200, json={'job': claim_queue.pop(0)})
            # Trigger the registered non-blocking SIGTERM handler to exit the loop cleanly
            handler_fn = registered_signals.get(signal.SIGTERM)
            assert callable(handler_fn)
            handler_fn(signal.SIGTERM, None)
            return httpx.Response(200, json={'job': None})
        if path.startswith('/api/agent/jobs/') and path.endswith('/report'):
            job_id = path.split('/')[4]
            body = json.loads(request.content.decode('utf-8'))
            reports.append((job_id, body['status'], body.get('message')))
            if body['status'] in ('unknown', 'failed'):
                event_order.append(('report_terminal', (job_id, body['status'])))
            return httpx.Response(200, json={'status': body['status']})
        if path == '/api/chat':
            # Ollama stream abruptly ends without `done: true` -> ExecutionUncertain
            return httpx.Response(200, content=b'{"message":{"content":"hi"},"done":false}\n')
        return httpx.Response(404)

    transport = httpx.MockTransport(api_handler)
    real_client = httpx.Client

    def patched_client(*args, **kwargs):
        kwargs['transport'] = transport
        return real_client(*args, **kwargs)

    monkeypatch.setattr(agent.httpx, 'Client', patched_client)

    # Should not crash on ExecutionUncertain or ValueError, and should exit cleanly on signal
    agent.main()

    assert signal.SIGTERM in registered_signals
    assert signal.SIGINT in registered_signals
    assert claim_calls >= 3  # both jobs claimed + final empty claim that triggered signal stop

    terminal_reports = [(jid, st) for (jid, st, _) in reports if st in ('unknown', 'failed')]
    assert ('job-uncertain', 'unknown') in terminal_reports
    assert ('job-valerr', 'failed') in terminal_reports

    # Pulse must be stopped (and thread dead) BEFORE reporting terminal 'unknown' or 'failed'
    for idx, item in enumerate(event_order):
        if item[0] == 'report_terminal':
            assert idx > 0
            assert event_order[idx - 1] == ('pulse_stopped', False)


# ---------------------------------------------------------------------------
# 2. runtimes.py (H17)
# ---------------------------------------------------------------------------

def test_generate_ollama_default_180s_timeout_single_ps_and_none_fields():
    ps_calls = 0
    captured_timeouts: list[httpx.Timeout] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal ps_calls
        if request.url.path == '/api/chat':
            stream_lines = [
                # message=None
                json.dumps({'message': None, 'done': False}),
                # content=None, thinking=None
                json.dumps({'message': {'content': None, 'thinking': None}, 'done': False}),
                # normal content chunk
                json.dumps({'message': {'content': 'ok', 'thinking': None}, 'done': False}),
                # final chunk with eval_duration=None, total_duration=None
                json.dumps({'message': None, 'done': True, 'eval_count': 4, 'eval_duration': None, 'total_duration': None}),
            ]
            return httpx.Response(200, content=('\n'.join(stream_lines) + '\n').encode('utf-8'))
        if request.url.path == '/api/ps':
            ps_calls += 1
            if ps_calls == 1:
                # size_vram intentionally missing/None on first check during stream
                return httpx.Response(200, json={'models': [{'name': 'llama3:latest', 'size_vram': None}]})
            # Post-stream check confirms unloaded
            return httpx.Response(200, json={'models': []})
        return httpx.Response(404)

    class SpyClient(httpx.Client):
        def stream(self, method, url, **kwargs):
            if 'timeout' in kwargs and isinstance(kwargs['timeout'], httpx.Timeout):
                captured_timeouts.append(kwargs['timeout'])
            return super().stream(method, url, **kwargs)

    reports: list[dict] = []

    def report(**kwargs):
        reports.append(kwargs)
        return {'status': 'running'}

    job = {'model': 'ollama:llama3:latest', 'keep_model_loaded': False, 'parameters': {'prompt': 'hi'}}
    with SpyClient(base_url='http://ollama.test', transport=httpx.MockTransport(handler)) as client:
        runtimes.generate_ollama(client, job, report)

    assert len(captured_timeouts) == 1
    assert captured_timeouts[0].read == 180.0
    # 1 check during streaming (even with multiple chunks & size_vram=None) + 1 check after stream
    assert ps_calls == 2

    final_report = reports[-1]
    assert final_report['status'] == 'completed'
    assert final_report['result']['text'] == 'ok'
    assert final_report['result']['thinking'] == ''
    assert final_report['result']['tokens_per_second'] is None
    assert final_report['result']['total_duration_ms'] == 0.0


# ---------------------------------------------------------------------------
# 3. openai_runtimes.py (M8)
# ---------------------------------------------------------------------------

def test_openai_runtimes_vllm_repetition_penalty_and_omit_none_max_tokens():
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode('utf-8')))
        body = (
            'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
            'data: {"choices":[],"usage":{"prompt_tokens":2,"completion_tokens":1}}\n\n'
            'data: [DONE]\n\n'
        )
        return httpx.Response(200, headers={'content-type': 'text/event-stream'}, content=body.encode('utf-8'))

    reports: list[dict] = []

    def report(**kwargs):
        reports.append(kwargs)
        return {'status': 'running'}

    with httpx.Client(base_url='http://vllm.test', transport=httpx.MockTransport(handler)) as client:
        openai_runtimes.generate_openai_compat(
            client,
            {
                'model': 'vllm:meta-llama/Llama-3.1-8B',
                'parameters': {
                    'prompt': 'hello',
                    'repeat_penalty': 1.15,
                    'max_tokens': None,
                },
            },
            report,
            runtime_name='vllm',
        )
        openai_runtimes.generate_openai_compat(
            client,
            {
                'model': 'llamacpp:qwen3-8b',
                'parameters': {
                    'prompt': 'hello',
                    'repeat_penalty': 1.2,
                },
            },
            report,
            runtime_name='llamacpp',
        )

    vllm_payload, llamacpp_payload = seen_payloads
    assert vllm_payload['repetition_penalty'] == 1.15
    assert 'repeat_penalty' not in vllm_payload
    assert 'max_tokens' not in vllm_payload

    assert llamacpp_payload['repeat_penalty'] == 1.2
    assert 'repetition_penalty' not in llamacpp_payload
    assert llamacpp_payload['max_tokens'] == 256


def test_llamacpp_inventory_uses_windows_ntpath_basename():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == '/v1/models':
            return httpx.Response(404)
        if request.url.path == '/props':
            return httpx.Response(
                200,
                json={
                    'default_generation_settings': {'n_ctx': 8192},
                    'total_slots': 1,
                    'model_path': r'C:\Users\operator\models\Qwen3-8B-Q4_K_M.gguf',
                },
            )
        return httpx.Response(404)

    with httpx.Client(base_url='http://llamacpp.test', transport=httpx.MockTransport(handler)) as client:
        specs, info = openai_runtimes.llamacpp_inventory(client)

    assert len(specs) == 1
    assert specs[0]['name'] == 'Qwen3-8B-Q4_K_M.gguf'
    assert specs[0]['id'] == 'llamacpp:Qwen3-8B-Q4_K_M.gguf'
    assert specs[0]['max_context_length'] == 8192
    assert info['status'] == 'online'


# ---------------------------------------------------------------------------
# 4. local_runtime.py (H20, M8, R5)
# ---------------------------------------------------------------------------

def test_local_runtime_partial_gpu_offload_reads_gguf_block_count_and_rejects_missing(tmp_path, monkeypatch):
    valid_gguf = tmp_path / 'model-valid.gguf'
    _write_minimal_gguf(valid_gguf, arch='llama', block_count=32)

    missing_kv_gguf = tmp_path / 'model-no-blocks.gguf'
    _write_minimal_gguf(missing_kv_gguf, arch='llama', block_count=None)

    fake_bin = tmp_path / 'llama-server'
    fake_bin.write_text('#!/bin/sh\n', encoding='utf-8')
    fake_bin.chmod(0o755)

    captured_cmds: list[list[str]] = []
    captured_envs: list[dict[str, str]] = []
    seen_trust_env: list[bool] = []

    class FakeProc:
        pid = 42424

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    def fake_popen(cmd, env=None, **kwargs):
        captured_cmds.append(list(cmd))
        captured_envs.append(dict(env or {}))
        return FakeProc()

    real_client = httpx.Client

    class SpyClient(real_client):
        def __init__(self, *args, **kwargs):
            seen_trust_env.append(kwargs.get('trust_env', True))
            kwargs['transport'] = httpx.MockTransport(lambda req: httpx.Response(200, json={'status': 'ok'}))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(local_runtime.subprocess, 'Popen', fake_popen)
    monkeypatch.setattr(local_runtime.httpx, 'Client', SpyClient)

    mgr = local_runtime.LocalLlamaManager(binary_resolver=lambda: (fake_bin, tmp_path))
    inst = mgr.load(
        'test-model',
        {'path': str(valid_gguf), 'size_bytes': 1024, 'model_type': 'llm'},
        target_gpus=[1, 2],
        available_gpu_indices=[0, 1, 2],
        load_config={'gpu_offload_ratio': 0.25},
    )
    try:
        cmd = captured_cmds[0]
        ngl_idx = cmd.index('--n-gpu-layers')
        assert cmd[ngl_idx + 1] == '8'  # 32 * 0.25
        assert inst.load_config['gpu_offload_ratio'] == 0.25
        assert seen_trust_env == [False]
        assert captured_envs[0]['CUDA_VISIBLE_DEVICES'] == '1,2'
        assert captured_envs[0]['HIP_VISIBLE_DEVICES'] == '1,2'
        assert captured_envs[0]['ROCR_VISIBLE_DEVICES'] == '1,2'
        assert captured_envs[0]['GGML_VK_VISIBLE_DEVICES'] == '1,2'
    finally:
        mgr.shutdown_all()

    # Unreadable/missing block_count must raise ValueError for partial gpu_offload_ratio
    with pytest.raises(ValueError):
        mgr.load(
            'missing-blocks',
            {'path': str(missing_kv_gguf), 'size_bytes': 512, 'model_type': 'llm'},
            target_gpus=None,
            available_gpu_indices=[0],
            load_config={'gpu_offload_ratio': 0.5},
        )


def test_local_runtime_gpu_env_isolation_cpu_and_auto(tmp_path, monkeypatch):
    valid_gguf = tmp_path / 'model.gguf'
    _write_minimal_gguf(valid_gguf, block_count=16)
    fake_bin = tmp_path / 'llama-server'
    fake_bin.write_text('#!/bin/sh\n', encoding='utf-8')

    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '9')
    monkeypatch.setenv('HIP_VISIBLE_DEVICES', '9')
    monkeypatch.setenv('ROCR_VISIBLE_DEVICES', '9')
    monkeypatch.setenv('GGML_VK_VISIBLE_DEVICES', '9')

    captured_envs: list[dict[str, str]] = []

    class FakeProc:
        pid = 5151

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    monkeypatch.setattr(local_runtime.subprocess, 'Popen', lambda cmd, env=None, **kw: captured_envs.append(dict(env or {})) or FakeProc())
    real_client = httpx.Client

    class SpyClient(real_client):
        def __init__(self, *args, **kwargs):
            kwargs['transport'] = httpx.MockTransport(lambda req: httpx.Response(200, json={'status': 'ok'}))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(local_runtime.httpx, 'Client', SpyClient)

    mgr = local_runtime.LocalLlamaManager(binary_resolver=lambda: (fake_bin, tmp_path))
    try:
        # CPU-only (ratio=0.0) clears all GPU visibility env vars to ''
        mgr.load(
            'm-cpu',
            {'path': str(valid_gguf), 'size_bytes': 100, 'model_type': 'llm'},
            target_gpus=None,
            available_gpu_indices=[0, 1],
            load_config={'gpu_offload_ratio': 0.0},
        )
        for var in ('CUDA_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'GGML_VK_VISIBLE_DEVICES'):
            assert captured_envs[0][var] == ''

        # Auto GPU placement (target_gpus=None, ratio=1.0) strips inherited GPU masks
        mgr.load(
            'm-auto',
            {'path': str(valid_gguf), 'size_bytes': 100, 'model_type': 'llm'},
            target_gpus=None,
            available_gpu_indices=[0, 1],
            load_config={'gpu_offload_ratio': 1.0},
        )
        for var in ('CUDA_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'GGML_VK_VISIBLE_DEVICES'):
            assert var not in captured_envs[1]
    finally:
        mgr.shutdown_all()


def test_local_runtime_sharded_gguf_total_size(tmp_path):
    model_dir = tmp_path / 'org' / 'BigModel-GGUF'
    model_dir.mkdir(parents=True)
    p1 = model_dir / 'BigModel-Q4_K_M-00001-of-00003.gguf'
    p2 = model_dir / 'BigModel-Q4_K_M-00002-of-00003.gguf'
    p3 = model_dir / 'BigModel-Q4_K_M-00003-of-00003.gguf'
    p1.write_bytes(b'a' * 111)
    p2.write_bytes(b'b' * 222)
    p3.write_bytes(b'c' * 333)

    assert local_runtime._gguf_total_size_bytes(p1) == 666
    catalog, index, _ = local_runtime.discover_disk_lmstudio_models([tmp_path])
    assert len(catalog) == 1
    assert catalog[0]['size_bytes'] == 666
    assert index[catalog[0]['name']]['size_bytes'] == 666


def test_local_runtime_windows_exe_discovery_and_backend_rank(tmp_path, monkeypatch):
    # Backend ranking: cuda12 > cuda > metal/rocm/hip > vulkan > cpu
    assert local_runtime._backend_rank(tmp_path / 'llama.cpp-win-cuda12-1.2.0' / 'llama-server.exe') > \
           local_runtime._backend_rank(tmp_path / 'llama.cpp-win-cuda-1.9.0' / 'llama-server.exe') > \
           local_runtime._backend_rank(tmp_path / 'llama.cpp-mac-metal-1.5.0' / 'llama-server') > \
           local_runtime._backend_rank(tmp_path / 'llama.cpp-win-vulkan-2.0.0' / 'llama-server.exe') > \
           local_runtime._backend_rank(tmp_path / 'llama.cpp-win-cpu-3.0.0' / 'llama-server.exe')

    # Windows .exe discovery on PATH
    win_bin = tmp_path / 'llama-server.exe'
    win_bin.write_bytes(b'MZ')
    monkeypatch.delenv('LLAMA_SERVER_BIN', raising=False)
    monkeypatch.setattr(local_runtime.sys, 'platform', 'win32')
    monkeypatch.setattr(local_runtime.shutil, 'which', lambda name: str(win_bin) if name == 'llama-server.exe' else None)

    found = local_runtime.find_llama_server()
    assert found == (win_bin, tmp_path)


def test_generate_direct_llama_uses_trust_env_false(tmp_path, monkeypatch):
    seen_trust_env: list[bool] = []
    real_client = httpx.Client

    class SpyClient(real_client):
        def __init__(self, *args, **kwargs):
            seen_trust_env.append(kwargs.get('trust_env', True))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(local_runtime.httpx, 'Client', SpyClient)
    monkeypatch.setattr('app.services.generate_lmstudio', lambda client, job, report: report(status='completed', progress=100))

    fake_proc = SimpleNamespace(pid=1234, poll=lambda: None)
    inst = local_runtime.ManagedLlamaInstance(
        model='qwen3',
        model_type='llm',
        path=tmp_path / 'qwen3.gguf',
        port=45678,
        process=fake_proc,
        target_gpus=None,
        available_gpu_indices=[0],
        size_bytes=100,
        log_path=tmp_path / 'llama.log',
        load_config={'gpu_offload_ratio': 1.0},
    )
    mgr = local_runtime.LocalLlamaManager()
    mgr._instances['qwen3'] = inst

    reports: list[dict] = []
    local_runtime.generate_direct_llama(
        mgr,
        {},
        {'model': 'lmstudio:qwen3', 'parameters': {'prompt': 'hi'}},
        lambda **kw: reports.append(kw) or {'status': 'running'},
        available_gpu_indices=[0],
    )
    assert seen_trust_env == [False]
    assert reports[-1]['status'] == 'completed'


# ---------------------------------------------------------------------------
# 5. mlx_manager.py (H7, M2)
# ---------------------------------------------------------------------------

def test_mlx_manager_env_whitelist_and_port_validation(monkeypatch):
    monkeypatch.setenv('AGENT_TOKEN', 'super-secret-agent')
    monkeypatch.setenv('DB_PASSWORD', 'super-secret-db')
    monkeypatch.setenv('POSTGRES_PASSWORD', 'super-secret-pg')
    monkeypatch.setenv('WEB_AUTH_SECRET', 'super-secret-web')
    monkeypatch.setenv('HOST_AUTH_SECRET', 'super-secret-host')
    monkeypatch.setenv('HF_HOME', '/tmp/hf-cache')

    child_env = mlx_manager._mlx_child_env()
    for secret_var in ('AGENT_TOKEN', 'DB_PASSWORD', 'POSTGRES_PASSWORD', 'WEB_AUTH_SECRET', 'HOST_AUTH_SECRET'):
        assert secret_var not in child_env
    assert child_env.get('HF_HOME') == '/tmp/hf-cache'
    assert child_env.get('HF_HUB_OFFLINE') == '1'

    monkeypatch.delenv('GCC_MLX_PORT', raising=False)
    assert mlx_manager.resolve_mlx_port() == 8235
    monkeypatch.setenv('GCC_MLX_PORT', '9100')
    assert mlx_manager.resolve_mlx_port() == 9100
    for bad in ('0', '65536', 'not-a-port'):
        monkeypatch.setenv('GCC_MLX_PORT', bad)
        with pytest.raises(ValueError):
            mlx_manager.resolve_mlx_port()


def test_mlx_manager_rlock_and_503_startup_retry(monkeypatch):
    monkeypatch.delenv('GCC_MLX_PORT', raising=False)
    mgr = mlx_manager.MlxManager('/usr/bin/mlx_lm.server', 'mlx-community/Qwen3-4B', port=8239)
    assert isinstance(mgr._lock, type(threading.RLock()))

    # Re-entrant lock acquisition must not deadlock
    with mgr._lock:
        with mgr._lock:
            assert mgr.port == 8239

    models_attempts = 0
    captured_popen_env: list[dict[str, str]] = []
    monkeypatch.setenv('AGENT_TOKEN', 'leak-check-token')
    monkeypatch.setenv('DB_PASSWORD', 'leak-check-db')

    class FakeProc:
        def __init__(self):
            self.terminated = False

        def poll(self):
            return 0 if self.terminated else None

        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            self.terminated = True
            return 0

        def kill(self):
            self.terminated = True

    def fake_popen(cmd, env=None, **kwargs):
        captured_popen_env.append(dict(env or {}))
        return FakeProc()

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal models_attempts
        models_attempts += 1
        if models_attempts == 1:
            # Initial port-in-use probe -> raise ConnectError so load proceeds
            raise httpx.ConnectError('port free')
        if models_attempts in (2, 3):
            # Transient 503 while mlx_lm.server warms up -> must retry, not abort
            return httpx.Response(503, json={'detail': 'loading model'})
        return httpx.Response(200, json={'object': 'list', 'data': [{'id': 'mlx-community/Qwen3-4B'}]})

    real_client = httpx.Client
    transport = httpx.MockTransport(handler)

    class SpyClient(real_client):
        def __init__(self, *args, **kwargs):
            kwargs['transport'] = transport
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(mlx_manager.subprocess, 'Popen', fake_popen)
    monkeypatch.setattr(mlx_manager.httpx, 'Client', SpyClient)
    monkeypatch.setattr(threading.Event, 'wait', lambda self, timeout=None: False)

    stop = threading.Event()
    mgr.load(stop)
    try:
        assert mgr.ready is True
        assert models_attempts == 4
        assert 'AGENT_TOKEN' not in captured_popen_env[0]
        assert 'DB_PASSWORD' not in captured_popen_env[0]
        # Concurrent inventory/unload thread safety
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda _: mgr.inventory(SpyClient(base_url='http://127.0.0.1:8239')), range(8)))
    finally:
        mgr.unload()
    assert mgr.ready is False
    assert mgr.child is None


# ---------------------------------------------------------------------------
# 6. vram_handoff.py (M1)
# ---------------------------------------------------------------------------

def test_vram_handoff_ollama_none_ack_and_cancelling():
    generated: list[str] = []
    ps_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal ps_calls
        if request.url.path == '/api/ps':
            ps_calls += 1
            if ps_calls <= 1:
                return httpx.Response(200, json={'models': [{'name': 'llama3:latest'}]})
            return httpx.Response(200, json={'models': []})
        if request.url.path == '/api/generate':
            generated.append(json.loads(request.content.decode('utf-8'))['model'])
            return httpx.Response(200, json={'done': True})
        return httpx.Response(404)

    # 1. None ack must not crash and still completes eviction
    with httpx.Client(base_url='http://ollama.test', transport=httpx.MockTransport(handler)) as client:
        unloaded = vram_handoff.evict_ollama_for_comfyui(client, report=lambda **kw: None)
    assert unloaded == ['llama3:latest']
    assert generated == ['llama3:latest']

    # 2. {'status': 'cancelling'} before unload aborts without POST /api/generate
    ps_calls = 0
    generated.clear()
    with httpx.Client(base_url='http://ollama.test', transport=httpx.MockTransport(handler)) as client:
        unloaded = vram_handoff.evict_ollama_for_comfyui(
            client, report=lambda **kw: {'status': 'cancelling'},
        )
    assert unloaded == []
    assert generated == []


def test_vram_handoff_comfyui_rechecks_queue_before_free_and_handles_none_ack():
    queue_calls = 0
    free_calls = 0
    become_busy_on_second_check = True

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal queue_calls, free_calls
        if request.url.path == '/queue':
            queue_calls += 1
            if become_busy_on_second_check and queue_calls >= 2:
                return httpx.Response(200, json={'queue_running': [['prompt-1']], 'queue_pending': []})
            return httpx.Response(200, json={'queue_running': [], 'queue_pending': []})
        if request.url.path == '/free':
            free_calls += 1
            return httpx.Response(200, json={})
        return httpx.Response(404)

    # Queue turns busy during report() -> second /queue check aborts before /free
    with httpx.Client(base_url='http://comfy.test', transport=httpx.MockTransport(handler)) as client:
        freed = vram_handoff.evict_comfyui_for_llm(client, report=lambda **kw: None)
    assert freed is False
    assert queue_calls == 2
    assert free_calls == 0

    # Queue stays idle and report returns None -> re-checks /queue then posts /free
    queue_calls = 0
    become_busy_on_second_check = False
    with httpx.Client(base_url='http://comfy.test', transport=httpx.MockTransport(handler)) as client:
        freed = vram_handoff.evict_comfyui_for_llm(client, report=lambda **kw: None)
    assert freed is True
    assert queue_calls == 2
    assert free_calls == 1


# ---------------------------------------------------------------------------
# 7. platform_telemetry.py & ComfyUI telemetry (M8)
# ---------------------------------------------------------------------------

def test_platform_telemetry_float_or_none_rejects_nan_inf_and_rocm_fallback(monkeypatch):
    for bad in (float('nan'), float('inf'), float('-inf'), 'nan', 'NaN', 'inf', '-Infinity', True, False, None, 'N/A'):
        assert platform_telemetry._float_or_none(bad) is None
    assert platform_telemetry._float_or_none('42.5') == 42.5

    # Simulate Linux without nvidia-smi, falling back to rocm-smi
    monkeypatch.setattr(platform_telemetry.sys, 'platform', 'linux')
    monkeypatch.setattr(
        platform_telemetry.psutil,
        'virtual_memory',
        lambda: SimpleNamespace(total=64 * 1024**3, available=48 * 1024**3, used=16 * 1024**3, percent=25.0),
    )
    monkeypatch.setattr(platform_telemetry.psutil, 'cpu_percent', lambda: 15.0)
    monkeypatch.setattr(
        platform_telemetry.psutil,
        'disk_usage',
        lambda _p: SimpleNamespace(percent=30.0),
    )

    rocm_payload = {
        'card0': {
            'Card Series': 'Radeon RX 7900 XTX',
            'Unique ID': 'amd-001',
            'GPU use (%)': '44',
            'VRAM Total Memory (B)': str(24 * 1024**3),
            'VRAM Total Used Memory (B)': str(4 * 1024**3),
            'Temperature (Sensor edge) (C)': '58.0',
            'Average Graphics Package Power (W)': '185.5',
        }
    }

    def fake_run(cmd, **kwargs):
        if cmd[0] == 'nvidia-smi':
            raise FileNotFoundError('nvidia-smi')
        if cmd[0] == 'rocm-smi':
            return SimpleNamespace(stdout=json.dumps(rocm_payload), stderr='')
        raise AssertionError(f'Unexpected command: {cmd}')

    monkeypatch.setattr(platform_telemetry.subprocess, 'run', fake_run)
    metrics = platform_telemetry.collect_host_metrics()
    assert metrics['gpu_error'] is None
    assert len(metrics['gpus']) == 1
    gpu = metrics['gpus'][0]
    assert gpu['vendor'] == 'amd'
    assert gpu['name'] == 'Radeon RX 7900 XTX'
    assert gpu['utilization'] == 44.0
    assert gpu['memory_total_mb'] == 24576.0
    assert gpu['memory_used_mb'] == 4096.0
    assert gpu['temperature_c'] == 58.0
    assert gpu['power_w'] == 185.5


def test_comfyui_telemetry_path_traversal_rejection_and_offloaded_memory_fallback(monkeypatch):
    mod = _load_comfyui_telemetry_module(monkeypatch)

    # Valid path under /models/<folder>/<file>
    rel, folder = mod._sanitize_model_path('/home/user/ComfyUI/models/checkpoints/sdxl/model.safetensors')
    assert rel == 'sdxl/model.safetensors'
    assert folder == 'checkpoints'

    # '..' folder or traversal segments must not be reported as valid folder
    rel_dotdot, folder_dotdot = mod._sanitize_model_path('/home/user/ComfyUI/models/../secrets/token.safetensors')
    assert folder_dotdot is None
    assert rel_dotdot == 'token.safetensors'

    rel_nested_dotdot, folder_nested_dotdot = mod._sanitize_model_path('/ComfyUI/models/checkpoints/../../etc/passwd')
    assert folder_nested_dotdot is None
    assert rel_nested_dotdot == 'passwd'

    assert mod._sanitize_model_path('/ComfyUI/models/..') == ('', None)

    # Stub comfy.model_management to verify model_offloaded_memory fallback vs explicit method
    class Device:
        def __init__(self, dtype: str, index: int | None = None):
            self.type = dtype
            self.index = index

        def __str__(self):
            return f'{self.type}:{self.index}' if self.index is not None else self.type

    class PatcherWithPath:
        def __init__(self, raw_path: str):
            self.model = SimpleNamespace()
            self.cached_patcher_init = (lambda: None, (raw_path,))
            self.load_device = Device('cuda', 0)

        def loaded_ram_size(self):
            return 1024

        def is_dynamic(self):
            return False

    class LoadedWithOffload:
        device = Device('cuda', 0)
        currently_used = True
        model = PatcherWithPath('/ComfyUI/models/diffusion_models/flux.safetensors')

        def model_memory(self):
            return 10_000

        def model_loaded_memory(self):
            return 7_000

        def model_offloaded_memory(self):
            return 2_500

    class LoadedWithoutOffload:
        device = Device('cuda', 0)
        currently_used = False
        model = PatcherWithPath('/ComfyUI/models/clip/t5xxl.safetensors')

        def model_memory(self):
            return 8_000

        def model_loaded_memory(self):
            return 3_000

    fake_mm = types.ModuleType('comfy.model_management')
    fake_mm.current_loaded_models = [LoadedWithOffload(), LoadedWithoutOffload()]
    fake_mm.is_device_cpu = lambda dev: getattr(dev, 'type', None) == 'cpu'
    fake_comfy = types.ModuleType('comfy')
    fake_comfy.model_management = fake_mm
    monkeypatch.setitem(sys.modules, 'comfy', fake_comfy)
    monkeypatch.setitem(sys.modules, 'comfy.model_management', fake_mm)

    snap = mod.collect_loaded_models_snapshot()
    assert snap['schema_version'] == 1
    by_name = {m['name']: m for m in snap['models']}
    assert by_name['flux.safetensors']['offloaded_bytes'] == 2_500
    assert by_name['flux.safetensors']['folder'] == 'diffusion_models'
    # Fallback: total_bytes (8_000) - vram_bytes (3_000) = 5_000
    assert by_name['t5xxl.safetensors']['offloaded_bytes'] == 5_000
    assert by_name['t5xxl.safetensors']['folder'] == 'clip'
