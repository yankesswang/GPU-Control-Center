// Derives a human-readable summary from a ComfyUI model filename + folder.
// Pure heuristics on naming conventions; unknown names simply yield fewer tags.

type T = (zh: string, en: string) => string;

export type ComfyTagKind = 'family' | 'task' | 'speed' | 'quant' | 'train' | 'custom';
export interface ComfyTag { kind: ComfyTagKind; label: string; hint?: string }
export interface ComfyModelInfo { summary: string | null; tags: ComfyTag[] }

const FAMILIES: [RegExp, string][] = [
  [/qwen3[_-]?vl[_-]?(\d+b)?/, 'Qwen3-VL'],
  [/minimax[_-]?h3|mmh3/, 'MiniMax-H3'],
  [/qwen[_-]?image[_-]?(\d+(?:\.\d+)?)?/, 'Qwen-Image'],
  [/qwen[_-]?2\.?5[_-]?vl/, 'Qwen2.5-VL'],
  [/viggle/, 'Viggle'],
  [/pi[_-]h3/, 'Pi-H3'],
  [/flux/, 'FLUX'],
  [/sdxl/, 'SDXL'],
  [/sd3/, 'SD3'],
  [/wan[_-]?2/, 'Wan'],
  [/hunyuan/, 'HunyuanVideo'],
  [/ltx/, 'LTX-Video'],
  [/t5xxl|umt5/, 'T5'],
  [/clip[_-]?l\b|clip_l/, 'CLIP-L'],
  [/realesrgan|esrgan/, 'Real-ESRGAN'],
];

function family(name: string): string | null {
  for (const [re, label] of FAMILIES) {
    const m = name.match(re);
    if (!m) continue;
    const ver = m[1];
    if (label === 'Qwen-Image' && ver) return `${label} ${ver}`;
    if (label === 'Qwen3-VL' && ver) return `${label} ${ver.toUpperCase()}`;
    return label;
  }
  return null;
}

function task(name: string, folder: string, t: T): string | null {
  if (folder === 'vae') {
    if (/audio/.test(name)) return t('音訊 VAE（編解碼聲音）', 'Audio VAE');
    if (/video/.test(name)) return t('影片 VAE（編解碼影格）', 'Video VAE');
    return t('圖片 VAE（潛空間 ↔ 像素）', 'Image VAE');
  }
  if (folder === 'text_encoders' || folder === 'clip' || folder === 'clip_gguf') return t('文字編碼器（理解提示詞）', 'Text encoder');
  if (folder === 'upscale_models') {
    const x = name.match(/x(\d)/);
    return t(`圖片放大${x ? ` ×${x[1]}` : ''}`, `Upscaler${x ? ` ×${x[1]}` : ''}`);
  }
  if (folder === 'controlnet') return 'ControlNet';
  if (/swap/.test(name)) return t('角色／臉部替換', 'Character / face swap');
  if (/fl2va/.test(name)) return t('首尾幀 → 影片＋音訊', 'First/last frame → video + audio');
  if (/fl2v/.test(name)) return t('首尾幀 → 影片', 'First/last frame → video');
  if (/i2v/.test(name)) return t('圖 → 影片', 'Image → video');
  if (/t2v/.test(name)) return t('文字 → 影片', 'Text → video');
  if (/edit|kontext/.test(name)) return t('圖片編輯', 'Image editing');
  if (/video/.test(name)) return t('影片生成', 'Video generation');
  if (/image|qwen[_-]?image|flux|sdxl|sd3/.test(name)) return t('文字 → 圖片', 'Text → image');
  if (folder === 'loras' && /dwd|distill|\d+[_-]?step/.test(name)) return t('加速 Adapter（減少取樣步數）', 'Speed-up adapter (fewer steps)');
  if (/adapter/.test(name) && folder === 'loras') return t('Adapter', 'Adapter');
  return null;
}

function quant(name: string, t: T): ComfyTag | null {
  const gguf = name.match(/[._-](i?q\d(?:_[a-z0-9]+)*)\.gguf$/);
  if (/\.gguf$/.test(name)) {
    const q = gguf ? gguf[1].toUpperCase() : 'GGUF';
    return { kind: 'quant', label: `GGUF ${q}`, hint: t('GGUF 量化格式，數字越小越省顯存、畫質損失越多', 'GGUF quantization; lower bits = less VRAM, more quality loss') };
  }
  if (/nvfp4/.test(name)) return { kind: 'quant', label: 'NVFP4', hint: t('4-bit 浮點（Blackwell 原生），極省顯存', '4-bit float (Blackwell native)') };
  if (/w4a8/.test(name)) return { kind: 'quant', label: 'W4A8', hint: t('權重 4-bit、運算 8-bit：比 INT8 再省約 4 成顯存，畫質略降', '4-bit weights / 8-bit activations: ~40% smaller than INT8, slight quality loss') };
  if (/int8|w8a8/.test(name)) return { kind: 'quant', label: 'INT8', hint: t('8-bit 整數量化：接近原版畫質，顯存約減半', '8-bit integer: near-original quality, ~half VRAM') };
  if (/fp8|e4m3|e5m2/.test(name)) return { kind: 'quant', label: 'FP8', hint: t('8-bit 浮點：接近原版畫質，顯存約減半', '8-bit float: near-original quality, ~half VRAM') };
  if (/nf4/.test(name)) return { kind: 'quant', label: 'NF4', hint: t('4-bit NormalFloat 量化', '4-bit NormalFloat') };
  if (/bf16/.test(name)) return { kind: 'quant', label: 'BF16', hint: t('原始精度', 'Full precision') };
  if (/fp16/.test(name)) return { kind: 'quant', label: 'FP16', hint: t('原始精度', 'Full precision') };
  if (/fp32/.test(name)) return { kind: 'quant', label: 'FP32', hint: t('單精度（最大）', 'Single precision') };
  return null;
}

export function describeComfyModel(file: string, folder: string, t: T): ComfyModelInfo {
  const base = (file.split(/[\\/]/).pop() || file).toLowerCase();
  const dir = file.includes('/') ? file.split('/').slice(0, -1).join('/') : '';
  const tags: ComfyTag[] = [];

  const fam = family(base);
  if (fam) tags.push({ kind: 'family', label: fam });

  const tk = task(base, folder, t);

  const steps = base.match(/(\d+)[_-]?step/);
  if (/turbo/.test(base)) tags.push({ kind: 'speed', label: steps ? `Turbo ${steps[1]}${t(' 步', '-step')}` : 'Turbo', hint: t('蒸餾加速版：步數少、出圖快，細節可能稍弱', 'Distilled: fewer steps, faster, slightly less detail') });
  else if (steps) tags.push({ kind: 'speed', label: `${steps[1]}${t(' 步', '-step')}`, hint: t('步數蒸餾：搭配主模型用更少步數取樣', 'Step distillation: sample with fewer steps') });
  if (/dwd|distill/.test(base) && !steps) tags.push({ kind: 'speed', label: t('蒸餾', 'Distilled') });
  if (/pruned/.test(base)) tags.push({ kind: 'speed', label: t('剪枝', 'Pruned'), hint: t('移除部分權重以縮小體積', 'Some weights removed to shrink size') });

  const q = quant(base, t);
  if (q) tags.push(q);

  // Training checkpoints: name_v3_xxx-000020.safetensors
  const epoch = base.match(/-0*(\d+)\.(?:safetensors|ckpt|pt)$/);
  const ver = base.match(/_v(\d+)_/);
  if (folder === 'loras' && (epoch || dir)) {
    const subject = dir || base.replace(/[_-].*$/, '');
    if (ver) tags.push({ kind: 'train', label: `v${ver[1]}` });
    if (epoch) tags.push({ kind: 'train', label: `epoch ${Number(epoch[1])}`, hint: t('訓練存檔點：數字越大訓練越久，不一定越好', 'Training checkpoint; later is not always better') });
    return { summary: tk ?? t(`${subject} · 自訓練 LoRA`, `${subject} · custom LoRA`), tags };
  }

  const summary = tk ?? (folder === 'loras' ? t('LoRA 微調', 'LoRA') : null);
  return { summary, tags };
}

export interface ModelNote { summary?: string; tags?: string[] }

export const comfyFolderForType = (modelType?: string) =>
  modelType === 'text_encoder' ? 'text_encoders' : modelType === 'diffusion_gguf' ? 'unet_gguf' : modelType === 'checkpoint' ? 'checkpoints' : 'diffusion_models';

/** Auto-derived info with the user's saved overrides applied (undefined field = keep auto). */
export function resolveComfyModelInfo(file: string, folder: string, t: T, note?: ModelNote | null): ComfyModelInfo & { edited: boolean } {
  const auto = describeComfyModel(file, folder, t);
  if (!note) return { ...auto, edited: false };
  return {
    summary: note.summary !== undefined ? (note.summary || null) : auto.summary,
    tags: note.tags !== undefined ? note.tags.map(label => ({ kind: 'custom' as ComfyTagKind, label })) : auto.tags,
    edited: true,
  };
}
