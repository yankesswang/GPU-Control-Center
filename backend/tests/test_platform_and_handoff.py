"""Unit tests for cross-platform telemetry and cooperative VRAM handoff."""
from __future__ import annotations

import json
import os
import subprocess
from types import SimpleNamespace

import httpx
import psutil
import pytest

from app import platform_telemetry, vram_handoff


# ---------------------------------------------------------------------------
# Task 1: Cross-Platform Hardware Telemetry
# ---------------------------------------------------------------------------


def test_parse_apple_displays_json_m3_max_unified_memory():
    raw = json.dumps(
        {
            'SPDisplaysDataType': [
                {
                    '_name': 'Apple M3 Max',
                    'sppci_model': 'Apple M3 Max',
                    'sppci_vendor': 'sppci_vendor_Apple',
                    'sppci_cores': '40',
                    'spdisplays_mtlgpufamilysupport': 'spdisplays_metal3',
                }
            ]
        }
    )
    gpus = platform_telemetry.parse_apple_displays_json(
        raw,
        memory_total_mb=131072.0,
        memory_used_mb=32768.5,
    )
    assert len(gpus) == 1
    gpu = gpus[0]
    assert gpu['index'] == 0
    assert gpu['uuid'] is None
    assert gpu['name'] == 'Apple M3 Max'
    assert gpu['vendor'] == 'apple'
    assert gpu['unified_memory'] is True
    assert gpu['cores'] == 40
    assert gpu['memory_total_mb'] == 131072.0
    assert gpu['memory_used_mb'] == 32768.5
    assert gpu['utilization'] is None
    assert gpu['temperature_c'] is None
    assert gpu['power_w'] is None


def test_parse_apple_displays_json_ignores_non_apple_and_empty():
    non_apple = json.dumps(
        {
            'SPDisplaysDataType': [
                {
                    '_name': 'AMD Radeon Pro 5500M',
                    'sppci_model': 'AMD Radeon Pro 5500M',
                    'sppci_vendor': 'AMD',
                }
            ]
        }
    )
    assert platform_telemetry.parse_apple_displays_json(non_apple, 65536.0, 16384.0) == []
    assert platform_telemetry.parse_apple_displays_json('{"SPDisplaysDataType": []}', 65536.0, 16384.0) == []
    assert platform_telemetry.parse_apple_displays_json('not-json', 65536.0, 16384.0) == []


def test_collect_host_metrics_windows_fallbacks(monkeypatch):
    fake_mem = SimpleNamespace(
        percent=42.5,
        used=16 * 1024**3,
        total=64 * 1024**3,
    )
    disk_paths_seen: list[str] = []

    def fake_disk_usage(path: str):
        disk_paths_seen.append(path)
        return SimpleNamespace(percent=61.2)

    def missing_nvidia(*_args, **_kwargs):
        raise FileNotFoundError('nvidia-smi not found')

    def missing_getloadavg():
        raise AttributeError('getloadavg not available on Windows')

    def missing_sensors():
        raise AttributeError('sensors_temperatures not available on Windows')

    monkeypatch.setattr(platform_telemetry.sys, 'platform', 'win32')
    monkeypatch.setattr(platform_telemetry.platform, 'system', lambda: 'Windows')
    monkeypatch.setattr(platform_telemetry.platform, 'machine', lambda: 'AMD64')
    monkeypatch.setattr(platform_telemetry.subprocess, 'run', missing_nvidia)
    monkeypatch.setattr(psutil, 'virtual_memory', lambda: fake_mem)
    monkeypatch.setattr(psutil, 'cpu_percent', lambda: 18.0)
    monkeypatch.setattr(psutil, 'sensors_temperatures', missing_sensors, raising=False)
    monkeypatch.setattr(psutil, 'disk_usage', fake_disk_usage)
    monkeypatch.setattr(os, 'getloadavg', missing_getloadavg, raising=False)

    metrics = platform_telemetry.collect_host_metrics()

    assert metrics['gpus'] == []
    assert metrics['cpu_percent'] == 18.0
    assert metrics['cpu_temp_c'] is None
    assert metrics['load_avg_1m'] is None
    assert metrics['ram_percent'] == 42.5
    assert metrics['ram_used_gb'] == 16.0
    assert metrics['ram_total_gb'] == 64.0
    assert metrics['disk_percent'] == 61.2
    assert metrics['platform_os'] == 'windows'
    assert metrics['platform_arch'] == 'amd64'
    assert metrics['simulated'] is False
    assert disk_paths_seen == [os.path.abspath(os.sep)]


def test_collect_host_metrics_nvidia_adds_vendor_and_unified_flag(monkeypatch):
    monkeypatch.setattr(platform_telemetry.sys, "platform", "linux")
    csv_out = (
        '0, GPU-aaa, NVIDIA RTX 5090, 45, 8192, 32768, 62, 210.5, 575.0, 40, 2400, 14000, P0\n'
    )

    def fake_run(cmd, **_kwargs):
        assert cmd[0] == 'nvidia-smi'
        return subprocess.CompletedProcess(cmd, 0, stdout=csv_out, stderr='')

    fake_mem = SimpleNamespace(percent=30.0, used=10 * 1024**3, total=32 * 1024**3)
    monkeypatch.setattr(platform_telemetry.subprocess, 'run', fake_run)
    monkeypatch.setattr(psutil, 'virtual_memory', lambda: fake_mem)
    monkeypatch.setattr(psutil, 'cpu_percent', lambda: 12.0)

    metrics = platform_telemetry.collect_host_metrics()
    assert len(metrics['gpus']) == 1
    gpu = metrics['gpus'][0]
    assert gpu['index'] == 0
    assert gpu['uuid'] == 'GPU-aaa'
    assert gpu['name'] == 'NVIDIA RTX 5090'
    assert gpu['vendor'] == 'nvidia'
    assert gpu['unified_memory'] is False
    assert gpu['memory_used_mb'] == 8192.0
    assert gpu['memory_total_mb'] == 32768.0
    assert gpu['power_limit_w'] == 575.0
    assert gpu['pstate'] == 'P0'
    assert metrics['simulated'] is False


def test_collect_host_metrics_darwin_uses_apple_silicon_fallback(monkeypatch):
    apple_json = json.dumps(
        {
            'SPHardwareDataType': [{'machine_name': 'MacBook Pro'}],
            'SPDisplaysDataType': [
                {'sppci_model': 'Apple M3 Max', 'sppci_vendor': 'Apple', 'sppci_cores': 40}
            ]
        }
    )

    def fake_run(cmd, **_kwargs):
        if cmd[0] == 'nvidia-smi':
            raise FileNotFoundError('no nvidia-smi on macOS')
        if cmd[-1].endswith('mac_temperatures.py'):
            return subprocess.CompletedProcess(cmd, 0, stdout='{"NAND": 48.0}', stderr='')
        assert cmd == ['system_profiler', 'SPDisplaysDataType', 'SPHardwareDataType', '-json']
        return subprocess.CompletedProcess(cmd, 0, stdout=apple_json, stderr='')

    fake_mem = SimpleNamespace(percent=50.0, used=64 * 1024**3, total=128 * 1024**3)
    monkeypatch.setattr(platform_telemetry.sys, 'platform', 'darwin')
    monkeypatch.setattr(platform_telemetry.platform, 'system', lambda: 'Darwin')
    monkeypatch.setattr(platform_telemetry.platform, 'machine', lambda: 'arm64')
    monkeypatch.setattr(platform_telemetry.subprocess, 'run', fake_run)
    monkeypatch.setattr(psutil, 'virtual_memory', lambda: fake_mem)
    monkeypatch.setattr(psutil, 'cpu_percent', lambda: 9.0)

    metrics = platform_telemetry.collect_host_metrics()
    assert metrics['sensor_temps'] == {'NAND': 48.0}
    assert metrics['platform_os'] == 'darwin'
    assert metrics['platform_arch'] == 'arm64'
    assert len(metrics['gpus']) == 1
    assert metrics['gpus'][0]['vendor'] == 'apple'
    assert metrics['gpus'][0]['unified_memory'] is True
    assert metrics['gpus'][0]['mac_model'] == 'MacBook Pro'
    assert metrics['gpus'][0]['cores'] == 40
    assert metrics['gpus'][0]['memory_total_mb'] == 131072.0
    assert metrics['gpu_error'] is None
    assert metrics['nvml_mismatch'] is False


def test_collect_host_metrics_darwin_counts_compressed_memory_via_available(monkeypatch):
    apple_json = json.dumps(
        {
            'SPHardwareDataType': [{'machine_name': 'Mac mini'}],
            'SPDisplaysDataType': [
                {'sppci_model': 'Apple M6', 'sppci_vendor': 'Apple', 'sppci_cores': 12}
            ],
        }
    )

    def fake_run(cmd, **_kwargs):
        if cmd[0] == 'nvidia-smi':
            raise FileNotFoundError('no nvidia-smi on macOS')
        return subprocess.CompletedProcess(cmd, 0, stdout=apple_json, stderr='')

    # Simulate macOS under memory pressure: psutil.used (active+wired) is only 6.4 GiB,
    # while total - available is 13.6 GiB (85%) due to compressed memory.
    total = 16 * 1024**3
    available = int(2.4 * 1024**3)
    fake_mem = SimpleNamespace(
        percent=85.0,
        used=int(6.4 * 1024**3),
        available=available,
        total=total,
    )
    monkeypatch.setattr(platform_telemetry.sys, 'platform', 'darwin')
    monkeypatch.setattr(platform_telemetry.platform, 'system', lambda: 'Darwin')
    monkeypatch.setattr(platform_telemetry.platform, 'machine', lambda: 'arm64')
    monkeypatch.setattr(platform_telemetry.subprocess, 'run', fake_run)
    monkeypatch.setattr(psutil, 'virtual_memory', lambda: fake_mem)
    monkeypatch.setattr(psutil, 'cpu_percent', lambda: 15.0)

    metrics = platform_telemetry.collect_host_metrics()
    assert metrics['ram_percent'] == 85.0
    assert metrics['ram_used_gb'] == 13.6
    assert metrics['ram_total_gb'] == 16.0
    assert metrics['gpus'][0]['memory_total_mb'] == 16384.0
    assert metrics['gpus'][0]['memory_used_mb'] == round((total - available) / 1024**2, 1)


def test_collect_host_metrics_captures_nvml_mismatch(monkeypatch):
    def fake_run(cmd, **_kwargs):
        raise subprocess.CalledProcessError(
            1,
            cmd,
            output='Failed to initialize NVML: Driver/library version mismatch\n',
            stderr='',
        )

    fake_mem = SimpleNamespace(percent=20.0, used=8 * 1024**3, total=32 * 1024**3)
    monkeypatch.setattr(platform_telemetry.sys, 'platform', 'linux')
    monkeypatch.setattr(platform_telemetry.platform, 'system', lambda: 'Linux')
    monkeypatch.setattr(platform_telemetry.platform, 'machine', lambda: 'x86_64')
    monkeypatch.setattr(platform_telemetry.subprocess, 'run', fake_run)
    monkeypatch.setattr(psutil, 'virtual_memory', lambda: fake_mem)
    monkeypatch.setattr(psutil, 'cpu_percent', lambda: 5.0)

    metrics = platform_telemetry.collect_host_metrics()
    assert metrics['gpus'] == []
    assert metrics['nvml_mismatch'] is True
    assert metrics['gpu_error'] == 'Failed to initialize NVML: Driver/library version mismatch'


# ---------------------------------------------------------------------------
# Task 2: Cooperative Ollama <-> ComfyUI VRAM Handoff
# ---------------------------------------------------------------------------


def test_handoff_disabled_by_default(monkeypatch):
    monkeypatch.delenv('AUTO_VRAM_HANDOFF', raising=False)
    assert vram_handoff.handoff_enabled() is False

    result = vram_handoff.maybe_handoff_vram(
        'comfyui',
        ollama_url='http://127.0.0.1:11434',
        comfyui_url='http://127.0.0.1:8188',
        remote=False,
    )
    assert result == {'performed': False}


def test_handoff_noop_when_remote(monkeypatch):
    monkeypatch.setenv('AUTO_VRAM_HANDOFF', 'true')
    assert vram_handoff.handoff_enabled() is True

    result = vram_handoff.maybe_handoff_vram(
        'comfyui',
        ollama_url='http://127.0.0.1:11434',
        comfyui_url='http://127.0.0.1:8188',
        remote=True,
    )
    assert result == {'performed': False}


def test_evict_ollama_for_comfyui_unloads_and_confirms_empty(monkeypatch):
    monkeypatch.setenv('AUTO_VRAM_HANDOFF', 'true')
    resident = [{'name': 'llama3:8b'}, {'name': 'qwen2.5:14b'}]
    unload_payloads: list[dict] = []
    ps_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal ps_calls
        if request.method == 'GET' and request.url.path == '/api/ps':
            ps_calls += 1
            return httpx.Response(200, json={'models': list(resident)})
        if request.method == 'POST' and request.url.path == '/api/generate':
            body = json.loads(request.content.decode('utf-8'))
            unload_payloads.append(body)
            assert body['keep_alive'] == 0
            assert body['prompt'] == ''
            resident[:] = [m for m in resident if m['name'] != body['model']]
            return httpx.Response(200, json={'done': True})
        raise AssertionError(f'Unexpected request: {request.method} {request.url}')

    reports: list[dict] = []
    client = httpx.Client(base_url='http://ollama.local', transport=httpx.MockTransport(handler))
    try:
        unloaded = vram_handoff.evict_ollama_for_comfyui(
            client,
            report=lambda **kw: reports.append(kw),
            poll_timeout_s=2.0,
            poll_interval_s=0.05,
        )
    finally:
        client.close()

    assert unloaded == ['llama3:8b', 'qwen2.5:14b']
    assert [p['model'] for p in unload_payloads] == ['llama3:8b', 'qwen2.5:14b']
    assert resident == []
    assert ps_calls >= 2
    assert len(reports) == 1
    assert 'unloading idle Ollama models before ComfyUI' in reports[0]['message']


def test_evict_comfyui_for_llm_frees_when_idle(monkeypatch):
    monkeypatch.setenv('AUTO_VRAM_HANDOFF', '1')
    free_calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == 'GET' and request.url.path == '/queue':
            return httpx.Response(200, json={'queue_running': [], 'queue_pending': []})
        if request.method == 'POST' and request.url.path == '/free':
            body = json.loads(request.content.decode('utf-8'))
            free_calls.append(body)
            return httpx.Response(200, json={'status': 'ok'})
        raise AssertionError(f'Unexpected request: {request.method} {request.url}')

    reports: list[dict] = []
    client = httpx.Client(base_url='http://comfy.local', transport=httpx.MockTransport(handler))
    try:
        freed = vram_handoff.evict_comfyui_for_llm(client, report=lambda **kw: reports.append(kw))
    finally:
        client.close()

    assert freed is True
    assert free_calls == [{'unload_models': True, 'free_memory': True}]
    assert len(reports) == 1
    assert 'freeing idle ComfyUI VRAM cache before LLM inference' in reports[0]['message']


@pytest.mark.parametrize(
    'queue_payload',
    [
        {'queue_running': [[0, 'prompt-1', {}]], 'queue_pending': []},
        {'queue_running': [], 'queue_pending': [[1, 'prompt-2', {}]]},
    ],
)
def test_evict_comfyui_for_llm_skips_when_busy(monkeypatch, queue_payload):
    monkeypatch.setenv('AUTO_VRAM_HANDOFF', 'yes')
    free_called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal free_called
        if request.method == 'GET' and request.url.path == '/queue':
            return httpx.Response(200, json=queue_payload)
        if request.method == 'POST' and request.url.path == '/free':
            free_called = True
            return httpx.Response(200)
        raise AssertionError(f'Unexpected request: {request.method} {request.url}')

    reports: list[dict] = []
    client = httpx.Client(base_url='http://comfy.local', transport=httpx.MockTransport(handler))
    try:
        freed = vram_handoff.evict_comfyui_for_llm(client, report=lambda **kw: reports.append(kw))
    finally:
        client.close()

    assert freed is False
    assert free_called is False
    assert reports == []


def test_evict_swallows_offline_connection_errors():
    def offline_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError('connection refused', request=request)

    client = httpx.Client(base_url='http://127.0.0.1:1', transport=httpx.MockTransport(offline_handler))
    try:
        assert vram_handoff.evict_ollama_for_comfyui(client) == []
        assert vram_handoff.evict_comfyui_for_llm(client) is False
    finally:
        client.close()


def test_maybe_handoff_vram_dispatches_by_target_runtime(monkeypatch):
    monkeypatch.setenv('AUTO_VRAM_HANDOFF', 'true')
    calls: list[str] = []

    monkeypatch.setattr(
        vram_handoff,
        'evict_ollama_for_comfyui',
        lambda client, report=None: calls.append('ollama') or ['llama3:8b'],
    )
    monkeypatch.setattr(
        vram_handoff,
        'evict_comfyui_for_llm',
        lambda client, report=None: calls.append('comfyui') or True,
    )

    res_comfy = vram_handoff.maybe_handoff_vram(
        'comfyui',
        ollama_url='http://127.0.0.1:11434',
        comfyui_url='http://127.0.0.1:8188',
        remote=False,
    )
    assert res_comfy['performed'] is True
    assert res_comfy['unloaded_models'] == ['llama3:8b']

    for llm_rt in ('ollama', 'lmstudio', 'vllm', 'llamacpp'):
        res_llm = vram_handoff.maybe_handoff_vram(
            llm_rt,
            ollama_url='http://127.0.0.1:11434',
            comfyui_url='http://127.0.0.1:8188',
            remote=False,
        )
        assert res_llm['performed'] is True
        assert res_llm['comfyui_freed'] is True

    assert calls == ['ollama', 'comfyui', 'comfyui', 'comfyui', 'comfyui']


@pytest.mark.parametrize('raw,expected', [
    ('some avg10=25.50 avg60=10.00 total=123\nfull avg10=2.00 total=4', 25.5),
    ('some avg10=nan total=0', None),
    ('some avg10=101 total=0', None),
    ('invalid', None),
])
def test_memory_psi_parsing(monkeypatch, raw, expected):
    monkeypatch.setattr(platform_telemetry.sys, 'platform', 'linux')
    monkeypatch.setattr(platform_telemetry.Path, 'read_text', lambda _self: raw)
    assert platform_telemetry.collect_memory_psi() == expected


def test_memory_psi_unavailable(monkeypatch):
    monkeypatch.setattr(platform_telemetry.sys, 'platform', 'linux')
    def denied(_self):
        raise PermissionError()
    monkeypatch.setattr(platform_telemetry.Path, 'read_text', denied)
    assert platform_telemetry.collect_memory_psi() is None


def test_host_reports_available_ram_and_swap(monkeypatch):
    monkeypatch.setattr(psutil, 'virtual_memory', lambda: SimpleNamespace(
        total=64 * 1024**3, used=30 * 1024**3, available=32 * 1024**3, percent=50))
    monkeypatch.setattr(psutil, 'swap_memory', lambda: SimpleNamespace(total=16 * 1024**3, used=2 * 1024**3))
    monkeypatch.setattr(platform_telemetry, 'collect_nvidia_gpus', lambda: [])
    monkeypatch.setattr(platform_telemetry, 'collect_memory_psi', lambda: 21.0)
    result = platform_telemetry.collect_host_metrics()
    assert result['ram_available_gb'] == 32
    assert result['swap_total_gb'] == 16
    assert result['swap_used_gb'] == 2
    assert result['memory_psi_some_avg10'] == 21


def test_nvidia_display_activity_and_old_output_compatibility(monkeypatch):
    raw = ('0, GPU-a, RTX, 100, 23000, 24576, 60, 350, 450, 60, 2000, 10000, P2, Enabled\n'
           '1, GPU-b, RTX, 0, 0, 24576, 40, 20, 450, 0, 200, 400, P8, Disabled\n'
           '2, GPU-c, RTX, 0, 0, 24576, 40, 20\n')
    monkeypatch.setattr(platform_telemetry.subprocess, 'run', lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout=raw))
    assert [g['display_active'] for g in platform_telemetry.collect_nvidia_gpus()] == [True, False, None]
