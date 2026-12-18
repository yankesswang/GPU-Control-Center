"""Tests for ComfyUI hardware-aware adaptive execution, cross-runtime VRAM handoff, OOM recovery, and error guards."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app import db as app_db
from app import host_auth, main, vram_handoff, web_auth
from app.comfyui_guard import (
    ComfyClientInputError,
    is_comfyui_client_error,
    is_comfyui_oom_error,
    plan_comfyui_candidates,
    select_best_comfyui_gpu,
)
from app.context_guard import AdaptiveContextPlan, is_client_input_error_job
from app.db import Base, engine
from app.local_runtime import _load_with_oom_downgrade
from app.services import build_comfyui_txt2img_workflow, control_comfyui, generate_comfyui

_COMFY_AUTH = {'X-Agent-Token': 'comfy-guard-test-token'}


@pytest.fixture
def pg_client(monkeypatch):
    host_auth.reset_rate_limit()
    web_auth.reset_rate_limit()
    schema = 'test_comfy_' + uuid4().hex
    with engine.begin() as conn:
        conn.execute(text(f'CREATE SCHEMA {schema}'))
    test_engine = create_engine(engine.url, connect_args={'options': f'-csearch_path={schema}'})
    Base.metadata.create_all(test_engine)
    monkeypatch.setattr(app_db, 'Session', sessionmaker(test_engine, expire_on_commit=False))
    monkeypatch.setattr(app_db, 'engine', test_engine)
    monkeypatch.setenv('ENABLE_REMOTE_WORKERS', 'false')
    monkeypatch.setenv('AGENT_TOKEN', 'comfy-guard-test-token')
    monkeypatch.setenv('ENABLE_DEMO', 'true')
    monkeypatch.delenv('EXTERNAL_API_KEY', raising=False)
    try:
        with TestClient(main.app) as c:
            yield c
    finally:
        test_engine.dispose()
        with engine.begin() as conn:
            conn.execute(text(f'DROP SCHEMA IF EXISTS {schema} CASCADE'))


def _client_for(handler):
    return httpx.Client(base_url='http://comfy.test', transport=httpx.MockTransport(handler))


class _FakeLlamaManager:
    def __init__(self, entries: list[dict]):
        self._entries = list(entries)
        self.unloaded: list[str] = []

    def loaded_models(self):
        return list(self._entries)

    def unload(self, model_name: str) -> bool:
        before = len(self._entries)
        self._entries = [e for e in self._entries if e.get('name') != model_name]
        if len(self._entries) < before:
            self.unloaded.append(model_name)
            return True
        return False


def test_select_best_comfyui_gpu_avoids_display_and_overheating_gpus():
    dual_4090_metrics = {
        'ram_available_gb': 64.0,
        'gpus': [
            {
                'index': 0,
                'name': 'NVIDIA GeForce RTX 4090',
                'memory_total_mb': 24564.0,
                'memory_used_mb': 6300.0,
                'temperature_c': 44.0,
                'display_active': True,
            },
            {
                'index': 1,
                'name': 'NVIDIA GeForce RTX 4090',
                'memory_total_mb': 24564.0,
                'memory_used_mb': 18.0,
                'temperature_c': 41.0,
                'display_active': False,
            },
        ],
    }
    dev, idx, reason = select_best_comfyui_gpu(dual_4090_metrics, ['default', 'cpu', 'gpu:0', 'gpu:1'])
    assert dev == 'gpu:1'
    assert idx == 1
    assert '顯示輸出卡' in (reason or '')

    hot_gpu0_metrics = {
        'gpus': [
            {'index': 0, 'memory_total_mb': 24564.0, 'memory_used_mb': 200.0, 'temperature_c': 83.0, 'display_active': False},
            {'index': 1, 'memory_total_mb': 24564.0, 'memory_used_mb': 2000.0, 'temperature_c': 46.0, 'display_active': False},
        ]
    }
    dev2, idx2, reason2 = select_best_comfyui_gpu(hot_gpu0_metrics, ['default', 'gpu:0', 'gpu:1'])
    assert dev2 == 'gpu:1'
    assert idx2 == 1
    assert '高溫' in (reason2 or '')

    # Single-GPU hosts without gpu:N options return None cleanly.
    assert select_best_comfyui_gpu(dual_4090_metrics, ['default', 'cpu']) == (None, None, None)


def test_plan_comfyui_candidates_across_diverse_hardware():
    # 1. Dual 4090 + idle LLM on GPU 1: prefers evicting idle LLM over degrading precision/resolution.
    dual_metrics = {
        'ram_available_gb': 64.0,
        'gpus': [
            {'index': 0, 'memory_total_mb': 24564.0, 'memory_used_mb': 7000.0, 'temperature_c': 46.0, 'display_active': True},
            {'index': 1, 'memory_total_mb': 24564.0, 'memory_used_mb': 14000.0, 'temperature_c': 43.0, 'display_active': False},
        ],
    }
    plans_evict = plan_comfyui_candidates(
        width=1024,
        height=1024,
        batch_size=1,
        loader_kind='diffusion',
        model_name='flux1-dev-fp8.safetensors',
        clip_name='t5xxl_fp16.safetensors',
        host_metrics=dual_metrics,
        device_options=['default', 'gpu:0', 'gpu:1'],
        supports_tiled_vae=True,
        idle_llm_vram_by_gpu={1: 13500.0},
    )
    assert plans_evict[0].target_device == 'gpu:1'
    assert plans_evict[0].evict_idle_llm is True
    assert (plans_evict[0].width, plans_evict[0].height) == (1024, 1024)

    # 2. Tight 12 GB discrete GPU with 48 GB RAM running split diffusion: offloads CLIP to CPU & fp8 UNet,
    #    keeping full resolution!
    tight_12g = {
        'ram_available_gb': 48.0,
        'gpus': [
            {'index': 0, 'memory_total_mb': 12288.0, 'memory_used_mb': 600.0, 'temperature_c': 50.0, 'display_active': False},
        ],
    }
    plans_12g = plan_comfyui_candidates(
        width=1024,
        height=1024,
        batch_size=2,
        loader_kind='diffusion',
        model_name='qwen_image_bf16.safetensors',
        clip_name='qwen3vl.safetensors',
        host_metrics=tight_12g,
        supports_tiled_vae=True,
    )
    assert plans_12g[0].clip_device == 'cpu'
    assert plans_12g[0].weight_dtype == 'fp8_e4m3fn'
    assert plans_12g[0].use_tiled_vae is True
    assert plans_12g[0].sub_batch_size == 1
    assert (plans_12g[0].width, plans_12g[0].height) == (1024, 1024)

    # 3. Apple Silicon Unified Memory: never tries clip_device='cpu' (shared pool), respects 25% reserve.
    apple_m3 = {
        'ram_available_gb': 18.0,
        'gpus': [
            {
                'index': 0,
                'vendor': 'apple',
                'unified_memory': True,
                'memory_total_mb': 24576.0,
                'memory_used_mb': 6000.0,
                'temperature_c': None,
            }
        ],
    }
    plans_apple = plan_comfyui_candidates(
        width=1024,
        height=1024,
        batch_size=2,
        loader_kind='diffusion',
        model_name='flux1-dev.safetensors',
        clip_name='t5xxl.safetensors',
        host_metrics=apple_m3,
        supports_tiled_vae=True,
    )
    assert all(p.clip_device != 'cpu' for p in plans_apple)
    assert plans_apple[0].weight_dtype == 'fp8_e4m3fn'

    # 4. Extreme 8 GB GPU asked for 2048x2048 batch=4: scales resolution down cleanly (multiples of 64).
    tiny_8g = {
        'ram_available_gb': 32.0,
        'gpus': [
            {'index': 0, 'memory_total_mb': 8192.0, 'memory_used_mb': 1500.0, 'temperature_c': 55.0, 'display_active': True},
        ],
    }
    plans_8g = plan_comfyui_candidates(
        width=2048,
        height=2048,
        batch_size=4,
        loader_kind='checkpoint',
        model_name='sdxl_base_1.0.safetensors',
        host_metrics=tiny_8g,
        supports_tiled_vae=True,
    )
    assert plans_8g[0].tier == 'scale_resolution'
    assert plans_8g[0].sub_batch_size == 1
    assert plans_8g[0].width < 2048 and plans_8g[0].width % 64 == 0
    assert plans_8g[0].height < 2048 and plans_8g[0].height % 64 == 0


def test_staged_clip_before_cpu_when_cached_weights_fill_vram():
    args = dict(
        width=768, height=768, batch_size=1, loader_kind='diffusion',
        model_name='minimax_h3_image_pruned_int8_convrot.safetensors',
        clip_name='qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors',
        host_metrics={'ram_available_gb': 30, 'gpus': [
            {'index': 1, 'memory_total_mb': 24564, 'memory_used_mb': 21455},
        ]},
        supports_tiled_vae=True,
    )
    staged, fallback, *_ = plan_comfyui_candidates(**args)
    assert (staged.tier, staged.clip_device, fallback.clip_device) == ('staged_clip', 'default', 'cpu')
    assert staged.estimated_vram_mb > fallback.estimated_vram_mb
    for key in ('width', 'height', 'weight_dtype', 'gpu_index', 'sub_batch_size', 'use_tiled_vae'):
        assert getattr(staged, key) == getattr(fallback, key)
    for device in ('cpu', 'default'):
        pinned = plan_comfyui_candidates(**args, requested_clip_device=device, explicit_clip_device=True)
        assert all(p.clip_device == device for p in pinned)


def test_generate_comfyui_auto_gpu_tiled_vae_and_sub_batch_splitting():
    submitted_prompts: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == '/object_info/SelectModelDevice':
            return httpx.Response(
                200,
                json={'SelectModelDevice': {'input': {'required': {'device': [['default', 'cpu', 'gpu:0', 'gpu:1']]}}}},
            )
        if request.url.path == '/object_info/VAEDecodeTiled':
            return httpx.Response(200, json={'VAEDecodeTiled': {'input': {}}})
        if request.url.path == '/prompt':
            wf = json.loads(request.content)['prompt']
            submitted_prompts.append(wf)
            return httpx.Response(200, json={'prompt_id': f'p-{len(submitted_prompts)}', 'node_errors': {}})
        if request.url.path.startswith('/history/p-'):
            pid = request.url.path.split('/')[-1]
            idx = int(pid.split('-')[1])
            batch_n = submitted_prompts[idx - 1]['4']['inputs']['batch_size']
            imgs = [{'filename': f'out_{idx}_{k}.png', 'subfolder': '', 'type': 'output'} for k in range(batch_n)]
            return httpx.Response(
                200,
                json={pid: {'status': {'status_str': 'success', 'completed': True}, 'outputs': {'8': {'images': imgs}}}},
            )
        if request.url.path == '/view':
            return httpx.Response(200, content=b'\x89PNG\r\n\x1a\nfake')
        raise AssertionError(f'Unexpected path: {request.url.path}')

    # GPU 0 is display_active; GPU 1 has ~12.5 GiB free — enough for SDXL 1536x1536 batch=1/2 with VAEDecodeTiled,
    # NOT enough for batch=4 all at once!
    metrics = {
        'ram_available_gb': 48.0,
        'gpus': [
            {'index': 0, 'memory_total_mb': 24564.0, 'memory_used_mb': 8000.0, 'temperature_c': 47.0, 'display_active': True},
            {'index': 1, 'memory_total_mb': 24564.0, 'memory_used_mb': 11500.0, 'temperature_c': 42.0, 'display_active': False},
        ],
    }
    reports: list[dict] = []
    with _client_for(handler) as client:
        generate_comfyui(
            client,
            {
                'id': 'job-split-1',
                'model': 'comfyui:sdxl_juggernaut.safetensors',
                'parameters': {
                    'prompt': 'cyberpunk temple',
                    'width': 1536,
                    'height': 1536,
                    'batch_size': 4,
                    'seed': 100,
                },
            },
            lambda **kw: reports.append(kw) or {'status': 'running'},
            host_metrics_snapshot=metrics,
        )

    final = reports[-1]
    assert final['status'] == 'completed'
    # All 4 requested images returned at full 1536x1536 resolution across sequential sub-batches!
    assert len(final['result']['images']) == 4
    assert len(submitted_prompts) >= 2
    for wf in submitted_prompts:
        assert wf['11']['class_type'] == 'SelectModelDevice'
        assert wf['11']['inputs']['device'] == 'gpu:1'
        assert wf['7']['class_type'] == 'VAEDecodeTiled'
        # Current ComfyUI rejects VAEDecodeTiled without the temporal inputs (HTTP 400 required_input_missing).
        assert wf['7']['inputs']['temporal_size'] == 64 and wf['7']['inputs']['temporal_overlap'] == 8
        assert wf['4']['inputs']['width'] == 1536
        assert wf['4']['inputs']['height'] == 1536
        assert wf['4']['inputs']['batch_size'] < 4
    seeds = [wf['6']['inputs']['seed'] for wf in submitted_prompts]
    assert seeds[0] == 100
    assert len(set(seeds)) == len(seeds)
    meta = final['result']['adaptive_comfyui']
    assert meta['adapted'] is True
    assert meta['auto_selected_gpu'] is True
    assert meta['target_device'] == 'gpu:1'
    assert meta['use_tiled_vae'] is True
    assert meta['requested_batch_size'] == 4
    assert meta['effective_sub_batch_size'] < 4


def test_generate_comfyui_oom_auto_recovery_frees_vram_evicts_idle_llm_and_retries():
    submitted: list[dict] = []
    free_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal free_calls
        if request.url.path == '/object_info/VAEDecodeTiled':
            return httpx.Response(200, json={'VAEDecodeTiled': {'input': {}}})
        if request.url.path == '/free':
            free_calls += 1
            return httpx.Response(200, json={'status': 'ok'})
        if request.url.path == '/prompt':
            wf = json.loads(request.content)['prompt']
            submitted.append(wf)
            return httpx.Response(200, json={'prompt_id': f'p-{len(submitted)}', 'node_errors': {}})
        if request.url.path.startswith('/history/p-'):
            pid = request.url.path.split('/')[-1]
            idx = int(pid.split('-')[1])
            # Attempt 1 fails with CUDA OOM; attempt 2 succeeds after POST /free + idle LLM eviction + downgrade!
            if idx == 1:
                return httpx.Response(
                    200,
                    json={
                        pid: {
                            'status': {
                                'status_str': 'error',
                                'messages': [['execution_error', {'exception_message': 'CUDA out of memory. Tried to allocate 4.00 GiB'}]],
                            }
                        }
                    },
                )
            return httpx.Response(
                200,
                json={
                    pid: {
                        'status': {'status_str': 'success', 'completed': True},
                        'outputs': {'8': {'images': [{'filename': f'rec_{idx}.png', 'subfolder': '', 'type': 'output'}]}},
                    }
                },
            )
        if request.url.path == '/view':
            return httpx.Response(200, content=b'\x89PNG\r\n\x1a\nrec')
        raise AssertionError(f'Unexpected path: {request.url.path}')

    fake_mgr = _FakeLlamaManager([
        {'name': 'qwen3.5-4b', 'size_bytes': 2_600_000_000, 'configured_placement': {'mode': 'pinned', 'gpu_indices': [0]}},
    ])
    evict_notified = []
    reports: list[dict] = []
    # Report ample VRAM initially so attempt 1 runs optimal, then hits simulated CUDA OOM at runtime.
    metrics = {
        'ram_available_gb': 48.0,
        'gpus': [
            {'index': 0, 'memory_total_mb': 32768.0, 'memory_used_mb': 1000.0, 'temperature_c': 42.0, 'display_active': False},
        ],
    }
    with _client_for(handler) as client:
        generate_comfyui(
            client,
            {
                'id': 'job-oom-1',
                'model': 'comfyui:flux_dev.safetensors',
                'parameters': {
                    'prompt': 'mountain sunrise',
                    'model_type': 'diffusion',
                    'clip_name': 't5xxl.safetensors',
                    'vae_name': 'ae.safetensors',
                    'width': 1024,
                    'height': 1024,
                    'batch_size': 1,
                    'seed': 7,
                },
            },
            lambda **kw: reports.append(kw) or {'status': 'running'},
            host_metrics_snapshot=metrics,
            llama_manager=fake_mgr,
            on_model_evicted=lambda: evict_notified.append(True),
        )

    assert free_calls == 1
    assert fake_mgr.unloaded == ['qwen3.5-4b']
    assert evict_notified == [True]
    assert len(submitted) == 2
    assert submitted[1]['7']['class_type'] == 'VAEDecodeTiled'
    final = reports[-1]
    assert final['status'] == 'completed'
    assert final['result']['adaptive_comfyui']['oom_recovered'] is True
    assert final['result']['adaptive_comfyui']['evicted_idle_llms'] == ['qwen3.5-4b']


def test_generate_comfyui_custom_workflow_oom_retries_without_mutating_graph():
    submitted: list[dict] = []
    free_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal free_calls
        if request.url.path == '/free':
            free_calls += 1
            return httpx.Response(200, json={'status': 'ok'})
        if request.url.path == '/prompt':
            wf = json.loads(request.content)['prompt']
            submitted.append(wf)
            return httpx.Response(200, json={'prompt_id': f'cw-{len(submitted)}', 'node_errors': {}})
        if request.url.path.startswith('/history/cw-'):
            pid = request.url.path.split('/')[-1]
            if pid == 'cw-1':
                return httpx.Response(
                    200,
                    json={pid: {'status': {'status_str': 'error', 'messages': [['execution_error', {'exception_message': 'Allocation on device 0 failed: out of memory'}]]}}},
                )
            return httpx.Response(
                200,
                json={pid: {'status': {'status_str': 'success', 'completed': True}, 'outputs': {'9': {'images': [{'filename': 'wf.png', 'subfolder': '', 'type': 'output'}]}}}},
            )
        if request.url.path == '/view':
            return httpx.Response(200, content=b'\x89PNG\r\n\x1a\nwf')
        raise AssertionError(f'Unexpected path: {request.url.path}')

    custom_wf = {'1': {'class_type': 'CustomNode', 'inputs': {'steps': 12}}}
    fake_mgr = _FakeLlamaManager([
        {'name': 'qwen3.8-27b', 'size_bytes': 16_000_000_000, 'configured_placement': {'mode': 'pinned', 'gpu_indices': [0]}},
    ])
    reports: list[dict] = []
    with _client_for(handler) as client:
        generate_comfyui(
            client,
            {'id': 'job-wf-oom', 'model': 'comfyui:workflow', 'parameters': {'task_type': 'comfy_workflow', 'workflow': custom_wf}},
            lambda **kw: reports.append(kw) or {'status': 'running'},
            llama_manager=fake_mgr,
        )

    assert free_calls == 1
    assert fake_mgr.unloaded == ['qwen3.8-27b']
    assert submitted == [custom_wf, custom_wf]
    final = reports[-1]
    assert final['status'] == 'completed'
    assert final['result']['adaptive_comfyui']['tier'] == 'oom_free_retry'
    assert final['result']['adaptive_comfyui']['oom_recovered'] is True


def test_control_comfyui_auto_gpu_and_oom_fp8_recovery():
    submitted: list[dict] = []
    free_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal free_calls
        if request.url.path == '/models/diffusion_models':
            return httpx.Response(200, json=['minimax_img.safetensors'])
        if request.url.path.startswith('/models/'):
            return httpx.Response(200, json=[])
        if request.url.path == '/object_info/GCCLoadToGPU':
            return httpx.Response(200, json={'GCCLoadToGPU': {}})
        if request.url.path == '/object_info/SelectModelDevice':
            return httpx.Response(200, json={'SelectModelDevice': {'input': {'required': {'device': [['default', 'gpu:0', 'gpu:1']]}}}})
        if request.url.path == '/free':
            free_calls += 1
            return httpx.Response(200, json={'status': 'ok'})
        if request.url.path == '/prompt':
            wf = json.loads(request.content)['prompt']
            submitted.append(wf)
            return httpx.Response(200, json={'prompt_id': f'ld-{len(submitted)}', 'node_errors': {}})
        if request.url.path.startswith('/history/ld-'):
            pid = request.url.path.split('/')[-1]
            if pid == 'ld-1':
                return httpx.Response(200, json={pid: {'status': {'status_str': 'error', 'messages': ['CUDA out of memory']}}})
            return httpx.Response(200, json={pid: {'status': {'status_str': 'success', 'completed': True}}})
        raise AssertionError(f'Unexpected path: {request.url.path}')

    dual_metrics = {
        'gpus': [
            {'index': 0, 'memory_total_mb': 24564.0, 'memory_used_mb': 6500.0, 'temperature_c': 46.0, 'display_active': True},
            {'index': 1, 'memory_total_mb': 24564.0, 'memory_used_mb': 50.0, 'temperature_c': 41.0, 'display_active': False},
        ]
    }
    reports: list[dict] = []
    with _client_for(handler) as client:
        control_comfyui(
            client,
            {'model': 'comfyui:minimax_img.safetensors', 'parameters': {'model_action': 'load'}},
            lambda **kw: reports.append(kw) or {'status': 'running'},
            host_metrics_snapshot=dual_metrics,
        )

    assert free_calls == 1
    assert len(submitted) == 2
    assert submitted[0]['2']['inputs']['device'] == 'gpu:1'
    assert submitted[0]['1']['inputs']['weight_dtype'] == 'default'
    assert submitted[1]['1']['inputs']['weight_dtype'] == 'fp8_e4m3fn'
    final = reports[-1]
    assert final['status'] == 'completed'
    assert final['result']['target_device'] == 'gpu:1'
    assert final['result']['weight_dtype'] == 'fp8_e4m3fn'
    assert final['result']['adaptive_comfyui']['oom_recovered'] is True


def test_vram_handoff_evicts_direct_llama_and_llm_oom_frees_idle_comfyui(monkeypatch):
    monkeypatch.delenv('AUTO_VRAM_HANDOFF', raising=False)
    mgr = _FakeLlamaManager([
        {'name': 'gpu0-model', 'size_bytes': 4_000_000_000, 'configured_placement': {'mode': 'pinned', 'gpu_indices': [0]}},
        {'name': 'gpu1-model', 'size_bytes': 8_000_000_000, 'configured_placement': {'mode': 'pinned', 'gpu_indices': [1]}},
        {'name': 'cpu-model', 'size_bytes': 2_000_000_000, 'configured_placement': {'mode': 'cpu', 'gpu_indices': []}},
    ])

    # Without AUTO_VRAM_HANDOFF and without force_on_pressure -> no-op.
    assert vram_handoff.maybe_handoff_vram(
        'comfyui', ollama_url='', comfyui_url='', remote=False, llama_manager=mgr
    ) == {'performed': False}
    assert mgr.unloaded == []

    # Pressure-triggered handoff targeting GPU 1 only evicts gpu1-model (leaves gpu0-model & cpu-model intact).
    res = vram_handoff.maybe_handoff_vram(
        'comfyui',
        ollama_url='',
        comfyui_url='',
        remote=False,
        llama_manager=mgr,
        target_gpu_indices=[1],
        force_on_pressure=True,
    )
    assert res['performed'] is True
    assert res['unloaded_direct_llama'] == ['gpu1-model']
    assert mgr.unloaded == ['gpu1-model']

    # Conversely, LLM _load_with_oom_downgrade calls on_vram_oom_free once on CUDA OOM and retries the same tier!
    load_calls = []
    comfy_freed = []

    class _DummyMgr:
        def load(self, model, model_info, **kwargs):
            load_calls.append(kwargs.get('load_config'))
            if len(load_calls) == 1:
                raise RuntimeError('GPU 01 顯存不足，無法載入模型。')
            return SimpleNamespace(model=model, load_config=kwargs.get('load_config') or {})

    plans = [
        AdaptiveContextPlan(16384, 4, None, True, True, [1], 'keep_parallel', 12000.0, 'tier1'),
        AdaptiveContextPlan(16384, 1, 'q8_0', True, True, [1], 'reduce_parallel', 8000.0, 'tier2'),
    ]
    inst, chosen = _load_with_oom_downgrade(
        _DummyMgr(),
        'qwen3.5-4b',
        {'path': Path('/tmp/x.gguf')},
        {'context_length': 4096},
        plans,
        available_gpu_indices=[0, 1],
        report=lambda **kw: {'status': 'running'},
        replace=False,
        on_vram_oom_free=lambda: comfy_freed.append(True) or True,
    )
    assert comfy_freed == [True]
    assert len(load_calls) == 2
    assert chosen.tier == 'keep_parallel'
    assert inst.model == 'qwen3.5-4b'


def test_comfyui_error_classification_and_workflow_builder_options():
    assert is_comfyui_oom_error('torch.cuda.OutOfMemoryError: CUDA out of memory') is True
    assert is_comfyui_oom_error('Allocation on device 0 failed') is True
    assert is_comfyui_oom_error('MPS backend out of memory') is True
    assert is_comfyui_oom_error('invalid node input') is False

    assert is_comfyui_client_error(ComfyClientInputError('bad graph')) is True
    assert is_comfyui_client_error('ComfyUI 拒絕執行流程（HTTP 400）：node_errors') is True
    assert is_comfyui_client_error('CUDA out of memory') is False

    fake_job = SimpleNamespace(
        runtime_state={'phase': 'failed', 'error_code': 'invalid_workflow', 'client_error': True},
        error='ComfyUI 拒絕執行流程',
    )
    assert is_client_input_error_job(fake_job) is True

    wf = build_comfyui_txt2img_workflow(
        {'prompt': 'a cat', 'width': 1536, 'height': 1536, 'seed': 42},
        'flux.safetensors',
        loader_kind='diffusion',
        clip_name='t5.safetensors',
        clip_device='cpu',
        vae_name='ae.safetensors',
        use_tiled_vae=True,
    )
    assert wf['12']['inputs']['device'] == 'cpu'
    assert wf['7']['class_type'] == 'VAEDecodeTiled'
    assert wf['7']['inputs']['tile_size'] == 512


def test_comfyui_node_errors_raise_client_error_and_preserve_circuit_breaker(pg_client):
    # 1. Verify generate_comfyui raises ComfyClientInputError on HTTP 400 / node_errors.
    def bad_wf_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == '/prompt':
            return httpx.Response(400, json={'error': {'type': 'prompt_outputs_failed_validation'}, 'node_errors': {'1': {'errors': ['value_not_in_list']}}})
        raise AssertionError(request.url.path)

    with _client_for(bad_wf_handler) as comfy_client:
        try:
            generate_comfyui(
                comfy_client,
                {'id': 'bad-wf', 'model': 'comfyui:workflow', 'parameters': {'task_type': 'comfy_workflow', 'workflow': {'1': {'class_type': 'Bad'}}}},
                lambda **kw: {'status': 'running'},
            )
            raise AssertionError('Expected ComfyClientInputError')
        except ComfyClientInputError:
            pass

    # 2. Verify repeated invalid_workflow client errors never trip the node/model circuit breaker,
    #    and direct_llama loaded models allow ComfyUI VRAM handoff in scheduler evaluation.
    hb_res = pg_client.put(
        '/api/agent/nodes/comfy-guard-node',
        headers=_COMFY_AUTH,
        json={
            'name': 'Comfy Guard Host',
            'mode': 'host',
            'capabilities': ['comfyui.workflow', 'comfyui.txt2img', 'comfyui:sdxl.safetensors', 'lmstudio:qwen3.5-4b'],
            'model_catalog': [
                {
                    'id': 'comfyui:sdxl.safetensors',
                    'name': 'sdxl.safetensors',
                    'runtime': 'comfyui',
                    'model_type': 'checkpoint',
                    'runtime_model': 'sdxl.safetensors',
                    'capability': 'comfyui:sdxl.safetensors',
                },
            ],
            'metrics': {
                'simulated': False,
                'ram_percent': 35.0,
                'ram_available_gb': 48.0,
                'gpus': [
                    {'index': 0, 'name': 'RTX 4090', 'memory_total_mb': 24564.0, 'memory_used_mb': 23000.0, 'utilization': 5.0, 'temperature_c': 45.0},
                ],
                'vram_handoff': {'enabled': True},
                'lmstudio': {
                    'status': 'online',
                    'backend': 'llama_server_direct',
                    'loaded_models': [{'name': 'qwen3.5-4b', 'size_bytes': 18_000_000_000}],
                },
                'comfyui': {'status': 'online', 'running': [], 'pending': []},
            },
        },
    )
    assert hb_res.status_code == 200, hb_res.text

    # Simulate 5 consecutive bad user workflows (invalid_workflow client_error) — well above circuit threshold 3.
    for i in range(5):
        created = pg_client.post(
            '/api/jobs',
            json={
                'name': f'bad-wf-{i}',
                'model': 'comfyui:sdxl.safetensors',
                'prompt': 'test',
                'target_node_id': 'comfy-guard-node',
            },
        )
        assert created.status_code == 201, created.text
        jid = created.json()['id']
        leased = pg_client.post('/api/agent/nodes/comfy-guard-node/claim', headers=_COMFY_AUTH).json()['job']
        assert leased is not None and leased['id'] == jid
        rep = pg_client.post(
            f'/api/agent/jobs/{jid}/report',
            headers=_COMFY_AUTH,
            json={
                'node_id': 'comfy-guard-node',
                'attempt_id': leased['attempt_id'],
                'progress': 100,
                'status': 'failed',
                'message': 'ComfyUI 拒絕執行流程（HTTP 400）：node_errors',
                'runtime_state': {'phase': 'failed', 'error_code': 'invalid_workflow', 'client_error': True},
            },
        )
        assert rep.status_code == 200

    # Submit a valid ComfyUI job under 93.6% VRAM usage (caused by direct_llama + AUTO_VRAM_HANDOFF=true).
    good = pg_client.post(
        '/api/jobs',
        json={
            'name': 'good-comfy',
            'model': 'comfyui:sdxl.safetensors',
            'prompt': 'sunset',
            'target_node_id': 'comfy-guard-node',
        },
    )
    assert good.status_code == 201, good.text
    explain = pg_client.get(f"/api/jobs/{good.json()['id']}/explain").json()
    cand = next(c for c in explain['candidates'] if c['node_id'] == 'comfy-guard-node')
    assert 'circuit_breaker_open' not in cand['blockers']
    assert 'model_circuit_open' not in cand['blockers']
    assert 'vram_cold_load_guard' not in cand['blockers']
    assert cand['blockers'] == []
    leased_good = pg_client.post('/api/agent/nodes/comfy-guard-node/claim', headers=_COMFY_AUTH).json()['job']
    assert leased_good is not None and leased_good['id'] == good.json()['id']


def test_remote_llm_request_frees_idle_remote_comfyui_cache(monkeypatch):
    calls = []

    def handler(request):
        calls.append((request.method, request.url.path))
        if request.url.path == '/queue':
            return httpx.Response(200, json={'queue_running': [], 'queue_pending': []})
        return httpx.Response(200, json={})

    real_client = httpx.Client
    monkeypatch.setattr(vram_handoff.httpx, 'Client', lambda **kw: real_client(**kw, transport=httpx.MockTransport(handler)))
    res = vram_handoff.maybe_handoff_vram('lmstudio', ollama_url='', comfyui_url='http://10.0.0.9:8188', remote=True)
    assert res['performed'] is True and res['comfyui_freed'] is True
    assert calls == [('GET', '/queue'), ('POST', '/free')]

    # Never the other direction remotely, and it can be switched off.
    calls.clear()
    assert vram_handoff.maybe_handoff_vram('comfyui', ollama_url='', comfyui_url='http://10.0.0.9:8188', remote=True) == {'performed': False}
    monkeypatch.setenv('GCC_REMOTE_COMFYUI_HANDOFF', 'false')
    assert vram_handoff.maybe_handoff_vram('lmstudio', ollama_url='', comfyui_url='http://10.0.0.9:8188', remote=True) == {'performed': False}
    assert calls == []


def test_remote_busy_comfyui_is_not_freed(monkeypatch):
    def handler(request):
        if request.url.path == '/queue':
            return httpx.Response(200, json={'queue_running': [['x']], 'queue_pending': []})
        raise AssertionError('must not call /free while ComfyUI is busy')

    real_client = httpx.Client
    monkeypatch.setattr(vram_handoff.httpx, 'Client', lambda **kw: real_client(**kw, transport=httpx.MockTransport(handler)))
    res = vram_handoff.maybe_handoff_vram('lmstudio', ollama_url='', comfyui_url='http://10.0.0.9:8188', remote=True)
    assert res['performed'] is False
