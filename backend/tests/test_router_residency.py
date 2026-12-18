"""A llama.cpp server in router mode (`--models-max`): the scheduler sees a full router as a swap cost."""
from types import SimpleNamespace

from app.scheduler.evaluation import _estimate_model_fit
from app.scheduler.node_state import extract_warm_model_parallel_slots, extract_warm_models, router_residency

GIB = 1024 ** 3


def _router_metrics(loaded, cap, *, remote=True):
    return {
        'remote': remote,
        'lmstudio': {'status': 'online', 'backend': 'direct_llama', 'loaded_models': []},
        'llamacpp': {'status': 'online', 'router': True, 'max_resident_models': cap,
                     'loaded_models': [{'name': n, 'model_id': f'llamacpp:{n}', 'runtime': 'llamacpp'} for n in loaded]},
    }


def test_router_models_are_warm_only_under_their_own_runtime():
    metrics = _router_metrics(['qwen3.8-27b'], 1)
    warm = extract_warm_models(metrics)
    assert 'llamacpp:qwen3.8-27b' in warm
    # Never aliased to `lmstudio:`: a router copy is not one of GCC's instances.
    assert 'lmstudio:qwen3.8-27b' not in warm
    assert 'lmstudio:qwen3.8-27b' not in extract_warm_model_parallel_slots(metrics)
    assert router_residency(metrics) == (1, frozenset({'qwen3.8-27b'}))


def _state(loaded, cap):
    return SimpleNamespace(
        router_resident_cap=cap, router_loaded_models=frozenset(loaded),
        unified_memory=False, free_vram_mb=60000.0, max_gpu_free_vram_mb=15000.0, max_gpu_total_vram_mb=24564.0,
        total_vram_mb=98256.0, gpu_count=4, node=SimpleNamespace(model_catalog=[
            {'id': 'llamacpp:qwen3.5-4b', 'size_bytes': 3 * GIB},
            {'id': 'lmstudio:qwen3.5-4b', 'size_bytes': 3 * GIB},
        ]),
    )


def test_full_router_makes_cold_model_a_swap_despite_free_vram():
    assert _estimate_model_fit(_state(['qwen3.8-27b'], 1), 'llamacpp:qwen3.5-4b', False) == 'cold_evict'


def test_router_with_room_loads_without_eviction_and_lmstudio_is_not_a_router_load():
    assert _estimate_model_fit(_state(['qwen3.8-27b'], 3), 'llamacpp:qwen3.5-4b', False) == 'cold_fits'
    assert _estimate_model_fit(_state(['qwen3.8-27b'], 1), 'lmstudio:qwen3.5-4b', False) == 'cold_fits'
