"""Hardware-aware adaptive planning, GPU selection, and OOM/error classification for ComfyUI.

Mirrors `context_guard.py` for image/workflow workloads:
- Protects desktop/display GPUs (`display_active`), Apple Silicon unified memory
  (25% OS/Metal reserve), and hot GPUs (>= 78°C).
- Chooses the healthiest GPU automatically on multi-GPU hosts when `SelectModelDevice`
  is available and the caller did not pin `gpu_index`.
- Plans progressive, quality-preserving VRAM mitigations before ever shrinking resolution:
  1. Auto-select best GPU
  2. Enable `VAEDecodeTiled` on large canvases / tight VRAM (zero quality loss)
  3. Evict idle local LLMs (`direct_llama` / Ollama) when cross-runtime VRAM collides
  4. Offload split Text Encoder (`CLIPLoader`) to host CPU RAM (non-unified hosts only)
  5. Switch `UNETLoader` `weight_dtype` to `fp8_e4m3fn`
  6. Split `batch_size` into sequential sub-batches with advancing seeds (full quality & count)
  7. Migrate to another healthy GPU on multi-GPU hosts
  8. Last-resort resolution downscaling (only on severe low-VRAM / post-OOM fallback)
- Classifies ComfyUI validation / `node_errors` as client input errors so broken user
  workflows never trip node/model circuit breakers.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
import re
from typing import Any

from .context_guard import _gpu_is_unified, _gpu_safety_margin_mb

_OOM_PATTERNS = (
    'out of memory',
    'cuda out of memory',
    'torch.cuda.outofmemoryerror',
    'allocation on device',
    'cublas_status_alloc_failed',
    'cudnn_status_alloc_failed',
    'hip out of memory',
    'mps backend out of memory',
    'not enough memory',
    'insufficient memory',
    'unable to allocate',
    'memory allocation',
    '顯存不足',
)
_OOM_WORD_RE = re.compile(r'\boom\b', re.IGNORECASE)

_CLIENT_ERROR_PATTERNS = (
    'node_errors',
    'comfyui 拒絕執行流程',
    'comfyui 拒絕載入流程',
    'comfyui workflow 必須為',
    'workflow override',
    'gpu_index 必須為',
    '使用 diffusion / gguf 模型生圖需要選擇',
    '影像 base64 解碼失敗',
    '影像大小超過上限',
    '上傳至 comfyui 的影像資料為空',
    '影像 data url 格式錯誤',
    'value_not_in_list',
    'required_input_missing',
    'custom_validation_failed',
    'prompt_outputs_failed_validation',
    'not in list',
)

_HEAVY_DIFFUSION_HINTS = (
    'flux',
    'qwen',
    'wan',
    'minimax',
    'hidream',
    'hunyuan',
    'sd3.5',
    'sd35',
    'chroma',
    'lumina',
    'cogvideo',
    'ltx',
    'mochi',
)
_SDXL_HINTS = ('sdxl', 'xl', 'pony', 'illustrious', 'juggernaut', 'animagine', 'noobai')
_HEAVY_CLIP_HINTS = ('t5', 'qwen', 'umt5', 'llama', 'minimax', 'gemma', 'mistral')


class ComfyClientInputError(RuntimeError):
    """Raised when ComfyUI rejects a caller's workflow/parameters (must not trip circuit breakers)."""


def is_comfyui_oom_error(exc_or_text: Any) -> bool:
    """Return True when an exception or ComfyUI error payload indicates GPU/VRAM OOM."""
    text = str(exc_or_text or '')
    if not text:
        return False
    low = text.lower()
    if any(p in low for p in _OOM_PATTERNS):
        return True
    return bool(_OOM_WORD_RE.search(text))


def is_comfyui_client_error(exc_or_text: Any) -> bool:
    """Return True when an exception or ComfyUI message represents an invalid caller input/workflow."""
    if isinstance(exc_or_text, ComfyClientInputError):
        return True
    text = str(exc_or_text or '')
    if not text:
        return False
    low = text.lower()
    return any(p in low for p in _CLIENT_ERROR_PATTERNS)


def adaptive_comfyui_enabled() -> bool:
    return os.getenv('GCC_ADAPTIVE_COMFYUI', 'true').strip().lower() not in ('0', 'false', 'off', 'no')


@dataclass(frozen=True)
class ComfyGpuCandidate:
    index: int
    device: str
    usable_vram_mb: float
    free_vram_mb: float
    total_vram_mb: float
    display_active: bool
    temp_c: float | None
    unified_memory: bool


@dataclass(frozen=True)
class ComfyAdaptivePlan:
    target_device: str | None
    gpu_index: int | None
    width: int
    height: int
    sub_batch_size: int
    requested_batch_size: int
    weight_dtype: str
    clip_device: str
    use_tiled_vae: bool
    evict_idle_llm: bool
    tier: str
    estimated_vram_mb: float
    reason: str
    auto_selected_gpu: bool = False


def _extract_gpu_device_indices(device_options: list[str] | None) -> list[int]:
    if not device_options:
        return []
    out: list[int] = []
    for opt in device_options:
        if isinstance(opt, str) and opt.startswith('gpu:'):
            suffix = opt.split(':', 1)[1].strip()
            if suffix.isdigit():
                idx = int(suffix)
                if idx not in out:
                    out.append(idx)
    return sorted(out)


def rank_comfyui_gpus(
    host_metrics: dict[str, Any] | None,
    device_options: list[str] | None = None,
) -> list[ComfyGpuCandidate]:
    """Rank GPUs for ComfyUI execution: coolest & non-display with highest usable VRAM first."""
    gpus = host_metrics.get('gpus') if isinstance(host_metrics, dict) and isinstance(host_metrics.get('gpus'), list) else []
    if not gpus:
        return []
    allowed = set(_extract_gpu_device_indices(device_options)) if device_options is not None else None
    candidates: list[ComfyGpuCandidate] = []
    for g in gpus:
        if not isinstance(g, dict):
            continue
        idx = g.get('index')
        if not isinstance(idx, int) or isinstance(idx, bool) or idx < 0:
            continue
        if allowed is not None and allowed and idx not in allowed:
            continue
        mt = g.get('memory_total_mb')
        mu = g.get('memory_used_mb')
        if not isinstance(mt, (int, float)) or mt <= 0:
            continue
        used = float(mu) if isinstance(mu, (int, float)) and mu >= 0 else 0.0
        free = max(0.0, float(mt) - used)
        margin = _gpu_safety_margin_mb(g, float(mt))
        usable = round(max(0.0, free - margin), 1)
        temp_raw = g.get('temperature_c')
        temp_c = float(temp_raw) if isinstance(temp_raw, (int, float)) and not isinstance(temp_raw, bool) else None
        candidates.append(
            ComfyGpuCandidate(
                index=idx,
                device=f'gpu:{idx}',
                usable_vram_mb=usable,
                free_vram_mb=round(free, 1),
                total_vram_mb=round(float(mt), 1),
                display_active=g.get('display_active') is True,
                temp_c=temp_c,
                unified_memory=_gpu_is_unified(g),
            )
        )

    candidates.sort(
        key=lambda c: (
            1 if (c.temp_c is not None and c.temp_c >= 78.0) else 0,
            1 if c.display_active else 0,
            -c.usable_vram_mb,
            c.temp_c if c.temp_c is not None else 50.0,
            c.index,
        )
    )
    return candidates


def select_best_comfyui_gpu(
    host_metrics: dict[str, Any] | None,
    device_options: list[str] | None,
) -> tuple[str | None, int | None, str | None]:
    """Return `(target_device, gpu_index, reason)` when multi-GPU auto-selection improves placement."""
    gpu_indices = _extract_gpu_device_indices(device_options)
    if len(gpu_indices) < 2:
        return None, None, None
    ranked = rank_comfyui_gpus(host_metrics, device_options)
    if len(ranked) < 2:
        return None, None, None
    best = ranked[0]
    default_gpu = next((c for c in ranked if c.index == 0), None)
    if best.index == 0:
        return best.device, best.index, f'自動選擇最佳 GPU {best.index}（可用顯存 {best.usable_vram_mb / 1024:.1f} GiB）'
    if default_gpu is not None and default_gpu.display_active and not best.display_active:
        return (
            best.device,
            best.index,
            f'避開顯示輸出卡 GPU 0，自動選擇獨立運算卡 GPU {best.index}（可用顯存 {best.usable_vram_mb / 1024:.1f} GiB）',
        )
    if default_gpu is not None and default_gpu.temp_c is not None and default_gpu.temp_c >= 78.0:
        return (
            best.device,
            best.index,
            f'避開高溫卡 GPU 0（{default_gpu.temp_c:.0f}°C），自動選擇 GPU {best.index}',
        )
    return (
        best.device,
        best.index,
        f'自動選擇剩餘顯存較充裕的 GPU {best.index}（可用 {best.usable_vram_mb / 1024:.1f} GiB）',
    )


def estimate_comfyui_vram_mb(
    width: int,
    height: int,
    batch_size: int,
    *,
    loader_kind: str = 'checkpoint',
    model_name: str = '',
    clip_name: str | None = None,
    weight_dtype: str = 'default',
    clip_device: str = 'default',
    use_tiled_vae: bool = False,
    unified_memory: bool = False,
) -> float:
    """Conservative peak VRAM estimate (MiB) for a ComfyUI txt2img/img2img run."""
    low_model = (model_name or '').lower()
    low_clip = (clip_name or '').lower()
    is_heavy = any(h in low_model for h in _HEAVY_DIFFUSION_HINTS)

    if loader_kind == 'diffusion':
        if weight_dtype in ('fp8_e4m3fn', 'fp8_e4m3fn_fast', 'fp8_e5m2') or 'fp8' in low_model:
            model_mb = 10500.0 if is_heavy else 6500.0
        else:
            model_mb = 19500.0 if is_heavy else 11500.0
    elif loader_kind == 'diffusion_gguf':
        if any(q in low_model for q in ('q4', 'q3', 'iq4')):
            model_mb = 8200.0 if is_heavy else 4800.0
        elif any(q in low_model for q in ('q5', 'q6')):
            model_mb = 10200.0 if is_heavy else 6000.0
        else:
            model_mb = 12800.0 if is_heavy else 7200.0
    else:
        if any(h in low_model for h in _SDXL_HINTS) or is_heavy:
            model_mb = 6800.0
        else:
            model_mb = 3400.0

    clip_mb = 0.0
    if loader_kind in ('diffusion', 'diffusion_gguf'):
        base_clip_mb = 5500.0 if (is_heavy or any(h in low_clip for h in _HEAVY_CLIP_HINTS)) else 2200.0
        # On Apple Silicon unified memory, CPU and GPU share one pool so clip_device='cpu' does not reduce pool usage.
        if clip_device != 'cpu' or unified_memory:
            clip_mb = base_clip_mb

    mp = max(0.25, (max(64, width) * max(64, height)) / (1024.0 * 1024.0))
    eff_batch = max(1, int(batch_size))
    act_per_mp = 1250.0 if loader_kind != 'checkpoint' else 850.0
    activation_mb = mp * eff_batch * act_per_mp
    if use_tiled_vae:
        vae_mb = 380.0
    else:
        vae_mb = (mp ** 1.35) * 950.0 * min(eff_batch, 2)
    overhead_mb = 850.0
    return round(model_mb + clip_mb + activation_mb + vae_mb + overhead_mb, 1)


def _snap_dim(value: float, *, minimum: int = 512, step: int = 64) -> int:
    snapped = int(round(value / step) * step)
    return max(minimum, snapped)


def _host_ram_available_gb(host_metrics: dict[str, Any] | None) -> float | None:
    if not isinstance(host_metrics, dict):
        return None
    avail = host_metrics.get('ram_available_gb')
    if isinstance(avail, (int, float)) and not isinstance(avail, bool) and avail >= 0:
        return float(avail)
    total = host_metrics.get('ram_total_gb')
    used = host_metrics.get('ram_used_gb')
    if isinstance(total, (int, float)) and isinstance(used, (int, float)) and total > 0:
        return max(0.0, float(total) - float(used))
    return None


def plan_comfyui_candidates(
    *,
    width: int,
    height: int,
    batch_size: int,
    loader_kind: str,
    model_name: str,
    clip_name: str | None = None,
    requested_weight_dtype: str = 'default',
    requested_clip_device: str = 'default',
    explicit_weight_dtype: bool = False,
    explicit_clip_device: bool = False,
    explicit_gpu_index: int | None = None,
    explicit_target_device: str | None = None,
    host_metrics: dict[str, Any] | None = None,
    device_options: list[str] | None = None,
    supports_tiled_vae: bool = False,
    idle_llm_vram_by_gpu: dict[int, float] | None = None,
    is_img2img: bool = False,
    allow_adaptive_scale: bool = True,
) -> list[ComfyAdaptivePlan]:
    """Build an ordered list of ComfyUI execution plans from highest quality to safest OOM fallback.

    The first entry is the best upfront plan predicted to fit live hardware headroom;
    subsequent entries are progressively safer fallback tiers used automatically if
    ComfyUI still encounters CUDA OOM at runtime.
    """
    ranked_gpus = rank_comfyui_gpus(host_metrics, device_options)
    multi_gpu_selectable = len(_extract_gpu_device_indices(device_options)) >= 2

    primary_gpu: ComfyGpuCandidate | None = None
    target_device = explicit_target_device
    auto_selected_gpu = False
    auto_gpu_reason = ''

    if explicit_gpu_index is not None:
        primary_gpu = next((g for g in ranked_gpus if g.index == explicit_gpu_index), None)
    elif multi_gpu_selectable and len(ranked_gpus) >= 2:
        auto_dev, auto_idx, auto_reason = select_best_comfyui_gpu(host_metrics, device_options)
        if auto_dev is not None and auto_idx is not None:
            target_device = auto_dev
            primary_gpu = next((g for g in ranked_gpus if g.index == auto_idx), ranked_gpus[0])
            auto_selected_gpu = True
            auto_gpu_reason = auto_reason or ''
    elif ranked_gpus:
        primary_gpu = next((g for g in ranked_gpus if g.index == 0), ranked_gpus[0])

    unified = bool(primary_gpu.unified_memory) if primary_gpu else False
    ram_avail_gb = _host_ram_available_gb(host_metrics)
    can_offload_clip_cpu = (
        loader_kind in ('diffusion', 'diffusion_gguf')
        and not unified
        and not explicit_clip_device
        and requested_clip_device != 'cpu'
        and (ram_avail_gb is None or ram_avail_gb >= 10.0)
    )
    can_fp8_unet = (
        loader_kind == 'diffusion'
        and not explicit_weight_dtype
        and requested_weight_dtype == 'default'
    )

    llm_reclaim_map = idle_llm_vram_by_gpu or {}

    def _reclaimable_for(gpu_idx: int | None) -> float:
        if not llm_reclaim_map:
            return 0.0
        if gpu_idx is not None and gpu_idx in llm_reclaim_map:
            return max(0.0, float(llm_reclaim_map[gpu_idx]))
        if gpu_idx is None:
            return max(0.0, sum(float(v) for v in llm_reclaim_map.values()))
        return 0.0

    def _make_plan(
        *,
        gpu: ComfyGpuCandidate | None,
        dev: str | None,
        w: int,
        h: int,
        sub_b: int,
        w_dtype: str,
        c_dev: str,
        tiled: bool,
        evict_llm: bool,
        tier: str,
        reason: str,
        auto_gpu: bool = False,
    ) -> ComfyAdaptivePlan:
        est = estimate_comfyui_vram_mb(
            w,
            h,
            sub_b,
            loader_kind=loader_kind,
            model_name=model_name,
            clip_name=clip_name,
            weight_dtype=w_dtype,
            clip_device=c_dev,
            use_tiled_vae=tiled,
            unified_memory=bool(gpu.unified_memory) if gpu else unified,
        )
        return ComfyAdaptivePlan(
            target_device=dev,
            gpu_index=gpu.index if gpu else explicit_gpu_index,
            width=w,
            height=h,
            sub_batch_size=sub_b,
            requested_batch_size=batch_size,
            weight_dtype=w_dtype,
            clip_device=c_dev,
            use_tiled_vae=tiled,
            evict_idle_llm=evict_llm,
            tier=tier,
            estimated_vram_mb=est,
            reason=reason,
            auto_selected_gpu=auto_gpu,
        )

    all_tiers: list[ComfyAdaptivePlan] = []
    seen_keys: set[tuple[Any, ...]] = set()

    def _add(plan: ComfyAdaptivePlan) -> None:
        key = (
            plan.target_device,
            plan.width,
            plan.height,
            plan.sub_batch_size,
            plan.weight_dtype,
            plan.clip_device,
            plan.use_tiled_vae,
            plan.evict_idle_llm,
        )
        if key not in seen_keys:
            seen_keys.add(key)
            all_tiers.append(plan)

    mp = (width * height) / (1024.0 * 1024.0)
    proactive_tiled = supports_tiled_vae and mp >= 1.75
    primary_reclaim = _reclaimable_for(primary_gpu.index if primary_gpu else explicit_gpu_index)

    # Tier 1: Full requested quality on best GPU
    _add(
        _make_plan(
            gpu=primary_gpu,
            dev=target_device,
            w=width,
            h=height,
            sub_b=batch_size,
            w_dtype=requested_weight_dtype,
            c_dev=requested_clip_device,
            tiled=proactive_tiled,
            evict_llm=False,
            tier='auto_gpu' if auto_selected_gpu else ('tiled_vae' if proactive_tiled else 'optimal'),
            reason=auto_gpu_reason or ('高解析度自動啟用分塊 VAE 解碼以防止峰值爆顯存' if proactive_tiled else '依硬體狀態以最佳參數執行'),
            auto_gpu=auto_selected_gpu,
        )
    )

    # Tier 2: Enable VAEDecodeTiled (zero visual quality loss)
    if supports_tiled_vae and not proactive_tiled:
        _add(
            _make_plan(
                gpu=primary_gpu,
                dev=target_device,
                w=width,
                h=height,
                sub_b=batch_size,
                w_dtype=requested_weight_dtype,
                c_dev=requested_clip_device,
                tiled=True,
                evict_llm=False,
                tier='tiled_vae',
                reason='啟用 VAEDecodeTiled 分塊解碼，降低解碼峰值顯存（不影響畫質）',
                auto_gpu=auto_selected_gpu,
            )
        )

    # Tier 3: Evict idle local LLM if it's occupying VRAM on this GPU (keeps full quality & batch!)
    if primary_reclaim > 0:
        _add(
            _make_plan(
                gpu=primary_gpu,
                dev=target_device,
                w=width,
                h=height,
                sub_b=batch_size,
                w_dtype=requested_weight_dtype,
                c_dev=requested_clip_device,
                tiled=supports_tiled_vae,
                evict_llm=True,
                tier='evict_idle_llm',
                reason=f'自動釋放閒置本地 LLM 佔用顯存（約 {primary_reclaim / 1024:.1f} GiB），保留完整畫質與批次',
                auto_gpu=auto_selected_gpu,
            )
        )

    # Tier 4: Offload split Text Encoder (CLIP/T5/Qwen) to host CPU RAM (zero image quality loss)
    if can_offload_clip_cpu:
        _add(
            _make_plan(
                gpu=primary_gpu,
                dev=target_device,
                w=width,
                h=height,
                sub_b=batch_size,
                w_dtype=requested_weight_dtype,
                c_dev='cpu',
                tiled=supports_tiled_vae,
                evict_llm=primary_reclaim > 0,
                tier='clip_cpu_offload',
                reason='將文字編碼器（CLIP/Text Encoder）卸載至主機記憶體以節省顯存（不影響畫質）',
                auto_gpu=auto_selected_gpu,
            )
        )

    # Tier 5: Split batch_size into sequential sub-batches (full quality, full resolution, full count!)
    if batch_size > 1 and not is_img2img:
        split_steps: list[int] = []
        half = batch_size // 2
        if half >= 2 and half < batch_size:
            split_steps.append(half)
        split_steps.append(1)
        for sub_b in split_steps:
            _add(
                _make_plan(
                    gpu=primary_gpu,
                    dev=target_device,
                    w=width,
                    h=height,
                    sub_b=sub_b,
                    w_dtype=requested_weight_dtype,
                    c_dev='cpu' if can_offload_clip_cpu else requested_clip_device,
                    tiled=supports_tiled_vae,
                    evict_llm=primary_reclaim > 0,
                    tier='split_batch',
                    reason=f'自動將 batch_size={batch_size} 拆分為每次 {sub_b} 張分段生成（保留完整解析度與總張數）',
                    auto_gpu=auto_selected_gpu,
                )
            )

    # Tier 6: Switch UNETLoader weight_dtype to fp8_e4m3fn (cuts diffusion model VRAM ~45%)
    if can_fp8_unet:
        _add(
            _make_plan(
                gpu=primary_gpu,
                dev=target_device,
                w=width,
                h=height,
                sub_b=1 if (batch_size > 1 and not is_img2img) else batch_size,
                w_dtype='fp8_e4m3fn',
                c_dev='cpu' if can_offload_clip_cpu else requested_clip_device,
                tiled=supports_tiled_vae,
                evict_llm=primary_reclaim > 0,
                tier='fp8_unet',
                reason='自動切換 UNETLoader 為 fp8_e4m3fn 以大幅降低顯存需求',
                auto_gpu=auto_selected_gpu,
            )
        )

    # Tier 7: Alternate GPU migration on multi-GPU hosts (when gpu_index wasn't pinned)
    if explicit_gpu_index is None and multi_gpu_selectable and len(ranked_gpus) >= 2:
        for alt in ranked_gpus[1:]:
            if alt.temp_c is not None and alt.temp_c >= 84.0:
                continue
            alt_reclaim = _reclaimable_for(alt.index)
            _add(
                _make_plan(
                    gpu=alt,
                    dev=alt.device,
                    w=width,
                    h=height,
                    sub_b=1 if (batch_size > 1 and not is_img2img) else batch_size,
                    w_dtype='fp8_e4m3fn' if can_fp8_unet else requested_weight_dtype,
                    c_dev='cpu' if can_offload_clip_cpu else requested_clip_device,
                    tiled=supports_tiled_vae,
                    evict_llm=alt_reclaim > 0,
                    tier='migrate_gpu',
                    reason=f'自動切換至備援 GPU {alt.index} 以避開顯存不足',
                    auto_gpu=True,
                )
            )

    # Tier 8: Last-resort clean resolution downscale (aspect-preserving, multiples of 64)
    if allow_adaptive_scale and not is_img2img and max(width, height) > 768:
        for factor in (0.75, 0.5625):
            sw = _snap_dim(width * factor)
            sh = _snap_dim(height * factor)
            if (sw, sh) == (width, height):
                continue
            _add(
                _make_plan(
                    gpu=primary_gpu,
                    dev=target_device,
                    w=sw,
                    h=sh,
                    sub_b=1,
                    w_dtype='fp8_e4m3fn' if can_fp8_unet else requested_weight_dtype,
                    c_dev='cpu' if can_offload_clip_cpu else requested_clip_device,
                    tiled=supports_tiled_vae,
                    evict_llm=primary_reclaim > 0,
                    tier='scale_resolution',
                    reason=f'顯存嚴重受限，最後備案將解析度由 {width}×{height} 依比例調整為 {sw}×{sh}',
                    auto_gpu=auto_selected_gpu,
                )
            )

    if primary_gpu is None:
        return all_tiers

    # Select the highest-quality tier predicted to fit live hardware headroom,
    # keeping all subsequent safer tiers as runtime OOM fallbacks.
    gpu_by_idx = {g.index: g for g in ranked_gpus}
    chosen_idx = 0
    found_fit = False
    for i, cand in enumerate(all_tiers):
        g = gpu_by_idx.get(cand.gpu_index) if cand.gpu_index is not None else primary_gpu
        if g is None:
            continue
        budget = g.usable_vram_mb
        if cand.evict_idle_llm:
            budget = min(g.total_vram_mb - _gpu_safety_margin_mb({'display_active': g.display_active, 'unified_memory': g.unified_memory}, g.total_vram_mb), budget + _reclaimable_for(g.index))
        if cand.estimated_vram_mb <= budget:
            chosen_idx = i
            found_fit = True
            break

    if not found_fit:
        # ComfyUI has built-in dynamic low-VRAM weight offloading, so never proactively shrink
        # standard (<= 1280px) canvases upfront — try the lightest full-resolution plan first
        # and keep `scale_resolution` strictly as a post-OOM runtime fallback. Only pick
        # `scale_resolution` upfront when an oversized canvas (> 1280px / > 1.5 MP) exceeds
        # total physical GPU VRAM.
        non_scale_indices = [i for i, c in enumerate(all_tiers) if c.tier != 'scale_resolution']
        if non_scale_indices:
            lightest_non_scale = non_scale_indices[-1]
            is_oversized_canvas = max(width, height) > 1280 or mp > 1.5
            if not is_oversized_canvas or all_tiers[lightest_non_scale].estimated_vram_mb <= primary_gpu.total_vram_mb * 0.95:
                chosen_idx = lightest_non_scale
            else:
                chosen_idx = len(all_tiers) - 1
        else:
            chosen_idx = len(all_tiers) - 1

    candidates = all_tiers[chosen_idx:]
    first = candidates[0]
    # Free VRAM includes neither cached weights nor the memory released between
    # encoding and diffusion. Let ComfyUI stage the two models before forcing
    # CPU encoding, but retain the exact CPU plan for a real OOM.
    if can_offload_clip_cpu and first.clip_device == 'cpu':
        gpu = gpu_by_idx.get(first.gpu_index) if first.gpu_index is not None else primary_gpu
        if gpu and not gpu.unified_memory:
            staged = _make_plan(
                gpu=gpu, dev=first.target_device, w=first.width, h=first.height,
                sub_b=first.sub_batch_size, w_dtype=first.weight_dtype,
                c_dev='default', tiled=first.use_tiled_vae, evict_llm=first.evict_idle_llm,
                tier='staged_clip', reason='優先由 ComfyUI 動態載入文字編碼器，顯存不足再改用 CPU',
                auto_gpu=first.auto_selected_gpu,
            )
            reserve = _gpu_safety_margin_mb({'display_active': gpu.display_active}, gpu.total_vram_mb)
            if staged.estimated_vram_mb <= gpu.total_vram_mb - reserve:
                candidates.insert(0, staged)
    return candidates
