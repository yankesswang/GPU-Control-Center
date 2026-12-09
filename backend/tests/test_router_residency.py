"""llama.cpp router resident-model cap: sized from VRAM, and visible to the scheduler as a swap cost."""
from pathlib import Path
from types import SimpleNamespace

from app import remote_llama_router as router
from app.scheduler.evaluation import _estimate_model_fit
from app.scheduler.node_state import extract_warm_model_parallel_slots, extract_warm_models, router_residency

GIB = 1024 ** 3


def _gguf(path: Path, size: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as f:
        f.truncate(size)  # Sparse: size without writing gigabytes.
    return path


def _models(tmp_path):
    return [
        ('qwen3.8-27b', _gguf(tmp_path / 'q27.gguf', 15 * GIB), _gguf(tmp_path / 'mmproj27.gguf', GIB)),
        ('qwen3.5-4b', _gguf(tmp_path / 'q4.gguf', 3 * GIB), None),
        ('text-embedding-small', _gguf(tmp_path / 'e.gguf', GIB // 2), None),
    ]


def test_four_card_host_keeps_big_and_small_models_resident(tmp_path):
    assert router.router_models_max(_models(tmp_path), [24564.0] * 4) == 3


def test_single_card_host_keeps_worst_case_within_vram(tmp_path):
    # 27b alone (16 GiB * 2.5) exceeds one 24 GB card: never fewer than one model.
    assert router.router_models_max(_models(tmp_path), [24564.0]) == 1
    # Without the 27b, both small models fit together.
    assert router.router_models_max(_models(tmp_path)[1:], [24564.0]) == 2


def test_no_gpu_telemetry_keeps_single_resident_model(tmp_path):
    assert router.router_models_max(_models(tmp_path), []) == 1
    assert router.router_models_max([], [24564.0]) == 1


def test_changed_cap_changes_preset_so_router_restarts():
    assert router.render_preset([], None, 3) != router.render_preset([], None, 1)
    assert '; models-max: 3' in router.render_preset([], None, 3)


def _remote_router_metrics(loaded, cap):
    return {
        'remote': True,
        'lmstudio': {'status': 'online', 'backend': 'direct_llama', 'loaded_models': []},
        'llamacpp': {'status': 'online', 'router': True, 'max_resident_models': cap,
                     'loaded_models': [{'name': n, 'model_id': f'llamacpp:{n}', 'runtime': 'llamacpp'} for n in loaded]},
    }


def test_remote_router_model_is_warm_for_lmstudio_jobs():
    metrics = _remote_router_metrics(['qwen3.8-27b'], 1)
    warm = extract_warm_models(metrics)
    assert {'llamacpp:qwen3.8-27b', 'lmstudio:qwen3.8-27b'} <= warm
    assert extract_warm_model_parallel_slots(metrics)['lmstudio:qwen3.8-27b'] == 1
    assert router_residency(metrics) == (1, frozenset({'qwen3.8-27b'}), True)


def test_local_lmstudio_is_not_aliased_to_router():
    metrics = _remote_router_metrics(['qwen3.8-27b'], 1)
    metrics['remote'] = False
    assert 'lmstudio:qwen3.8-27b' not in extract_warm_models(metrics)


def _state(loaded, cap, serves_lmstudio=True):
    return SimpleNamespace(
        router_resident_cap=cap, router_loaded_models=frozenset(loaded), router_serves_lmstudio=serves_lmstudio,
        unified_memory=False, free_vram_mb=60000.0, max_gpu_free_vram_mb=15000.0, max_gpu_total_vram_mb=24564.0,
        total_vram_mb=98256.0, gpu_count=4, node=SimpleNamespace(model_catalog=[
            {'id': 'llamacpp:qwen3.5-4b', 'size_bytes': 3 * GIB},
            {'id': 'lmstudio:qwen3.5-4b', 'size_bytes': 3 * GIB},
        ]),
    )


def test_full_router_makes_cold_model_a_swap_despite_free_vram():
    assert _estimate_model_fit(_state(['qwen3.8-27b'], 1), 'llamacpp:qwen3.5-4b', False) == 'cold_evict'
    assert _estimate_model_fit(_state(['qwen3.8-27b'], 1), 'lmstudio:qwen3.5-4b', False) == 'cold_evict'


def test_router_with_room_loads_without_eviction():
    assert _estimate_model_fit(_state(['qwen3.8-27b'], 3), 'llamacpp:qwen3.5-4b', False) == 'cold_fits'
    # lmstudio jobs that a pinned instance or the LM Studio app serves are not router loads.
    assert _estimate_model_fit(_state(['qwen3.8-27b'], 1, False), 'lmstudio:qwen3.5-4b', False) == 'cold_fits'
