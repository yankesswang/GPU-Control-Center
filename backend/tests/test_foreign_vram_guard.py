"""LLM cold loads must not be sent to a card whose VRAM is held by an idle ComfyUI cache (no DB needed)."""
from types import SimpleNamespace

from app.scheduler.evaluation import _llm_cold_load_blocked_by_foreign_vram

GB = 1024 ** 3
MODEL = 'lmstudio:qwen3.8-27b'


def _state(**over):
    base = dict(
        node=SimpleNamespace(model_catalog=[{'id': MODEL, 'size_bytes': 17 * GB}]),
        unified_memory=False,
        free_vram_mb=1972.0, total_vram_mb=24564.0,
        max_gpu_free_vram_mb=1972.0, max_gpu_total_vram_mb=24564.0, gpu_count=1,
        comfyui_has_vram_cache=True, llm_has_loaded_models=False,
        vram_handoff_enabled=False, comfyui_running=0, comfyui_pending=0,
    )
    base.update(over)
    return SimpleNamespace(**base)


def test_comfyui_cache_holding_the_card_blocks_llm_cold_load():
    # Emily-PC on 2026-12-07: H3 weights left 1.9 GB free, LM Studio had nothing to unload.
    assert _llm_cold_load_blocked_by_foreign_vram(_state(), MODEL, warm=False)


def test_not_blocked_when_it_fits_is_warm_or_handoff_can_free_it():
    assert not _llm_cold_load_blocked_by_foreign_vram(_state(free_vram_mb=22000.0, max_gpu_free_vram_mb=22000.0), MODEL, False)
    assert not _llm_cold_load_blocked_by_foreign_vram(_state(), MODEL, warm=True)
    assert not _llm_cold_load_blocked_by_foreign_vram(_state(vram_handoff_enabled=True), MODEL, False)


def test_not_blocked_when_vram_is_held_by_an_evictable_llm_or_not_by_comfyui():
    assert not _llm_cold_load_blocked_by_foreign_vram(_state(llm_has_loaded_models=True), MODEL, False)
    assert not _llm_cold_load_blocked_by_foreign_vram(_state(comfyui_has_vram_cache=False), MODEL, False)
    # ComfyUI jobs themselves are never affected by this guard.
    assert not _llm_cold_load_blocked_by_foreign_vram(_state(), 'comfyui:flux.safetensors', False)
