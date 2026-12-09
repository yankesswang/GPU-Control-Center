"""Concurrency safety of agent-managed llama-server processes.

Regression for the incident where concurrent requests for the same model each cold-loaded their own copy
(VRAM OOM), and the OOM retry then terminated the copy another request was streaming from, leaving that
job `unknown` and blocking the host slot.
"""
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from app import services
from app.local_runtime import (
    AdaptiveContextPlan,
    InstanceBusyError,
    LocalLlamaManager,
    _load_with_oom_downgrade,
    generate_direct_llama,
)
from app.runtimes import ExecutionUncertain


@pytest.fixture
def fake_llama(tmp_path):
    launches = tmp_path / 'launches.log'
    fake_bin = tmp_path / 'llama-server'
    fake_bin.write_text(
        '#!/usr/bin/env python3\n'
        'import sys, time\n'
        'from http.server import BaseHTTPRequestHandler, HTTPServer\n'
        f'open({str(launches)!r}, "a").write(" ".join(sys.argv[1:]) + "\\n")\n'
        'port = int(sys.argv[sys.argv.index("--port") + 1])\n'
        'time.sleep(0.6)  # widen the load window so concurrent callers overlap\n'
        'class H(BaseHTTPRequestHandler):\n'
        '    def do_GET(self):\n'
        '        self.send_response(200)\n'
        '        self.end_headers()\n'
        '        self.wfile.write(b"ok")\n'
        '    def log_message(self, *a): pass\n'
        'HTTPServer(("127.0.0.1", port), H).serve_forever()\n',
        encoding='utf-8',
    )
    fake_bin.chmod(0o755)
    gguf = tmp_path / 'Qwen3.8-27B-Q4_K_S.gguf'
    gguf.write_bytes(b'fake-gguf-data')
    manager = LocalLlamaManager(binary_resolver=lambda: (fake_bin, tmp_path))
    info = {'key': 'qwen3.8-27b', 'path': gguf, 'size_bytes': 14, 'model_type': 'llm'}
    try:
        yield SimpleNamespace(
            manager=manager,
            info=info,
            disk_index={'qwen3.8-27b': info},
            launch_count=lambda: len(launches.read_text().splitlines()) if launches.exists() else 0,
        )
    finally:
        manager.shutdown_all()


def _cold_load(fx, ctx):
    return fx.manager.load(
        'qwen3.8-27b', fx.info, target_gpus=[1], available_gpu_indices=[0, 1],
        load_config={'context_length': ctx}, reuse_existing=True, acquire=True, temporary=True,
    )


def test_concurrent_cold_loads_share_one_process(fake_llama):
    fx = fake_llama
    results, errors = [], []

    def worker(ctx):
        try:
            results.append(_cold_load(fx, ctx))
        except Exception as exc:  # pragma: no cover - surfaced by the assertion below
            errors.append(exc)

    # Different planned configs (as when each request sees slightly different live telemetry).
    threads = [threading.Thread(target=worker, args=(ctx,)) for ctx in (8192, 8192, 4096)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)

    assert not errors
    assert fx.launch_count() == 1
    assert len({id(inst) for inst in results}) == 1
    inst = results[0]
    assert inst.is_alive() and inst.active_requests == 3


def test_replace_waits_for_in_flight_requests_instead_of_killing(fake_llama):
    fx = fake_llama
    inst = _cold_load(fx, 4096)
    assert inst.active_requests == 1

    with pytest.raises(InstanceBusyError):
        fx.manager.load('qwen3.8-27b', fx.info, target_gpus=[1], available_gpu_indices=[0, 1],
                        load_config={'context_length': 16384}, replace=True, busy_wait_s=0.2)
    assert inst.is_alive()
    assert fx.manager.get_instance('qwen3.8-27b') is inst

    # Once the stream finishes the reload proceeds; new leases wait for the swap instead of extending the old one.
    threading.Timer(0.3, fx.manager.release, args=(inst,)).start()
    new = fx.manager.load('qwen3.8-27b', fx.info, target_gpus=[1], available_gpu_indices=[0, 1],
                          load_config={'context_length': 16384}, replace=True, busy_wait_s=10, acquire=True)
    assert new is not inst and new.load_config['context_length'] == 16384
    assert new.active_requests == 1
    assert not inst.is_alive()


def test_idle_only_unloads_never_stop_a_busy_process(fake_llama):
    fx = fake_llama
    inst = _cold_load(fx, 4096)

    assert fx.manager.unload('qwen3.8-27b') is False          # e.g. ComfyUI VRAM handoff
    assert fx.manager.unload_instance_if_idle(inst) is False  # another job's temporary cleanup
    assert fx.manager.revert_idle_adapted(idle_after_s=0.001) == []
    assert inst.is_alive()

    fx.manager.release(inst)
    assert fx.manager.unload_instance_if_idle(inst) is True
    assert not inst.is_alive()

    inst2 = _cold_load(fx, 4096)
    assert fx.manager.unload('qwen3.8-27b', force=True) is True  # explicit user unload still wins
    assert not inst2.is_alive()


def test_oom_retry_never_forces_replace():
    calls = []

    class _Mgr:
        def load(self, model, model_info, **kwargs):
            calls.append(kwargs['replace'])
            if len(calls) < 3:
                raise RuntimeError('GPU 01 顯存不足，無法載入模型。')
            return SimpleNamespace(model=model)

    plans = [
        AdaptiveContextPlan(8192, 4, 'q8_0', True, True, [1], 'keep_parallel', 1.0, 'a'),
        AdaptiveContextPlan(8192, 2, None, True, True, [1], 'reduce_parallel', 1.0, 'b'),
        AdaptiveContextPlan(8192, 2, 'q8_0', True, True, [1], 'reduce_parallel', 1.0, 'c'),
    ]
    _load_with_oom_downgrade(
        _Mgr(), 'qwen3.8-27b', {'path': Path('/tmp/x.gguf')}, {}, plans,
        available_gpu_indices=[0, 1], report=lambda **kw: {'status': 'running'}, replace=False,
        on_vram_oom_free=lambda: True,
    )
    assert calls == [False, False, False]


def _job(prompt='hi'):
    return {'model': 'lmstudio:qwen3.8-27b', 'parameters': {'prompt': prompt, 'max_tokens': 64, 'num_ctx': 4096}}


def test_concurrent_jobs_share_temporary_instance_and_unload_after_last(fake_llama, monkeypatch):
    fx = fake_llama
    seen, gate = [], threading.Event()

    def fake_generate(client, job, report, **kwargs):
        seen.append(str(client.base_url))
        gate.wait(10)
        report(status='completed', progress=100, result={'text': 'ok'})

    monkeypatch.setattr(services, 'generate_lmstudio', fake_generate)
    reports: list[dict] = []
    threads = [
        threading.Thread(target=generate_direct_llama, args=(fx.manager, fx.disk_index, _job(), lambda **kw: reports.append(kw) or {'status': 'running'}),
                         kwargs={'available_gpu_indices': [0, 1]})
        for _ in range(3)
    ]
    for t in threads:
        t.start()
    deadline = time.monotonic() + 15
    while len(seen) < 3 and time.monotonic() < deadline:
        time.sleep(0.05)
    assert len(seen) == 3 and len(set(seen)) == 1
    assert fx.launch_count() == 1
    inst = fx.manager.get_instance('qwen3.8-27b')
    assert inst is not None and inst.active_requests == 3

    gate.set()
    for t in threads:
        t.join(timeout=15)
    assert sum(1 for r in reports if r.get('status') == 'completed') == 3
    # The on-demand instance goes away only after the last request using it has finished.
    assert fx.manager.get_instance('qwen3.8-27b') is None
    assert not inst.is_alive()


def test_stream_break_on_exited_process_is_a_definite_failure(fake_llama, monkeypatch):
    fx = fake_llama

    def broken_stream(client, job, report, **kwargs):
        fx.manager.get_instance('qwen3.8-27b').process.kill()
        raise ExecutionUncertain('LM Studio 串流中斷，無法確認推論已停止。')

    monkeypatch.setattr(services, 'generate_lmstudio', broken_stream)
    with pytest.raises(RuntimeError) as err:
        generate_direct_llama(fx.manager, fx.disk_index, _job(), lambda **kw: {'status': 'running'},
                              available_gpu_indices=[0, 1])
    assert not isinstance(err.value, ExecutionUncertain)
    assert '已確定中止' in str(err.value)


def test_stream_break_on_live_process_stays_uncertain(fake_llama, monkeypatch):
    fx = fake_llama

    def broken_stream(client, job, report, **kwargs):
        raise ExecutionUncertain('LM Studio 串流中斷，無法確認推論已停止。')

    monkeypatch.setattr(services, 'generate_lmstudio', broken_stream)
    monkeypatch.setattr('app.local_runtime._process_exited', lambda inst, timeout_s=3.0: False)
    with pytest.raises(ExecutionUncertain):
        generate_direct_llama(fx.manager, fx.disk_index, _job(), lambda **kw: {'status': 'running'},
                              available_gpu_indices=[0, 1])


def test_shared_instance_only_blocks_replicas_on_its_own_gpu(fake_llama):
    fx = fake_llama
    fx.manager.load('qwen3.8-27b', fx.info, target_gpus=[1], available_gpu_indices=[0, 1],
                    load_config={'context_length': 4096})
    assert fx.manager.unscoped_instance_on_gpu(1) is True
    assert fx.manager.unscoped_instance_on_gpu(0) is False
    fx.manager.unload('qwen3.8-27b', force=True)
    fx.manager.load('qwen3.8-27b', fx.info, target_gpus=None, available_gpu_indices=[0, 1],
                    load_config={'context_length': 4096})
    assert fx.manager.unscoped_instance_on_gpu(0) is True  # unpinned may use any GPU
