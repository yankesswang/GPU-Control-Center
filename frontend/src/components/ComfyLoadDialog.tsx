import React, { useEffect, useRef, useState } from 'react';
import { DownloadSimple, SlidersHorizontal, X } from '@phosphor-icons/react';
import type { ComfyLoadOptions, Node } from '../api';
import { useI18n } from '../i18n';

export const COMFY_WEIGHT_DTYPES: { id: NonNullable<ComfyLoadOptions['weight_dtype']>; label: string }[] = [
  { id: 'default', label: 'Default' },
  { id: 'fp8_e4m3fn', label: 'FP8 E4M3FN' },
  { id: 'fp8_e4m3fn_fast', label: 'FP8 E4M3FN Fast' },
  { id: 'fp8_e5m2', label: 'FP8 E5M2' },
];

export const COMFY_CLIP_TYPES = [
  { id: '', zh: '自動偵測', en: 'Auto-detect' },
  { id: 'qwen_image', zh: 'qwen_image', en: 'qwen_image' },
  { id: 'minimax', zh: 'minimax', en: 'minimax' },
  { id: 'stable_diffusion', zh: 'stable_diffusion', en: 'stable_diffusion' },
  { id: 'sd3', zh: 'sd3', en: 'sd3' },
  { id: 'flux2', zh: 'flux2', en: 'flux2' },
  { id: 'wan', zh: 'wan', en: 'wan' },
  { id: 'chroma', zh: 'chroma', en: 'chroma' },
  { id: 'lumina2', zh: 'lumina2', en: 'lumina2' },
  { id: 'hidream', zh: 'hidream', en: 'hidream' },
];

export function ComfyLoadDialog({
  node,
  modelId,
  displayName,
  modelKind,
  shouldReplaceDefault,
  busy,
  onClose,
  onApply,
}: {
  node: Node;
  modelId: string;
  displayName: string;
  modelKind: 'diffusion' | 'diffusion_gguf' | 'checkpoint' | 'text_encoder';
  shouldReplaceDefault: boolean;
  busy: boolean;
  onClose: () => void;
  onApply: (gpuIndices: number[] | null | undefined, replace: boolean, opts: ComfyLoadOptions) => void;
}) {
  const { t } = useI18n();
  const gpus = (node.metrics.gpus || []).filter((g): g is typeof g & { index: number } => typeof g.index === 'number');
  const canPickGpu = modelKind !== 'text_encoder' && gpus.length > 1 && node.metrics.comfyui?.gpu_placement_supported !== false;

  const [weightDtype, setWeightDtype] = useState<NonNullable<ComfyLoadOptions['weight_dtype']>>('default');
  const [clipType, setClipType] = useState<string>('');
  const [clipDevice, setClipDevice] = useState<'default' | 'cpu'>('default');
  const [targetGpu, setTargetGpu] = useState<number | null>(null);
  const [replaceCache, setReplaceCache] = useState<boolean>(shouldReplaceDefault);

  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = ref.current;
    dialog?.showModal();
    return () => dialog?.close();
  }, []);

  const handleSubmit = (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const opts: ComfyLoadOptions = {};
    if (modelKind === 'diffusion') {
      opts.weight_dtype = weightDtype;
    }
    if (modelKind === 'text_encoder') {
      if (clipType) opts.clip_type = clipType;
      opts.clip_device = clipDevice;
    }
    const gpuArg = canPickGpu && targetGpu !== null ? [targetGpu] : null;
    onApply(gpuArg, replaceCache, opts);
    onClose();
  };

  return (
    <dialog
      ref={ref}
      className="gcc-dialog gcc-lms-load-dialog"
      aria-labelledby="comfy-load-title"
      onCancel={e => { if (busy) e.preventDefault(); else onClose(); }}
      onClick={e => {
        if (e.target === e.currentTarget && !busy) {
          const box = e.currentTarget.getBoundingClientRect();
          if (e.clientX < box.left || e.clientX > box.right || e.clientY < box.top || e.clientY > box.bottom) onClose();
        }
      }}
    >
      <form onSubmit={handleSubmit}>
        <div className="gcc-dialog-head">
          <span><SlidersHorizontal size={17} />{t('ComfyUI 模型載入參數', 'ComfyUI Model Load Parameters')}</span>
          <button type="button" className="gcc-icon-button" aria-label={t('關閉設定', 'Close dialog')} onClick={onClose} disabled={busy}><X size={20} /></button>
        </div>

        <div className="gcc-create-body">
          <div className="gcc-lms-load-head">
            <div>
              <h2 id="comfy-load-title">{displayName}</h2>
              <p className="gcc-create-description" style={{ marginBlockEnd: 0 }}>
                <code>{node.name}</code>
                <span> · ComfyUI · {modelKind === 'text_encoder' ? t('文字編碼器 (CLIPLoader)', 'Text Encoder (CLIPLoader)') : modelKind === 'diffusion' ? 'UNETLoader' : modelKind === 'diffusion_gguf' ? 'UnetLoaderGGUF' : 'CheckpointLoaderSimple'}</span>
              </p>
            </div>
          </div>

          <div className="gcc-param-panel">
            <div className="gcc-param-grid">
              {modelKind === 'diffusion' && (
                <div className="gcc-param-control gcc-param-span-2">
                  <div className="gcc-param-head">
                    <span>{t('權重精度 (Weight Dtype)', 'Weight Dtype')}</span>
                    <small>{t('FP8 可大幅減少顯存佔用並加速推論', 'FP8 reduces VRAM and speeds up inference')}</small>
                  </div>
                  <div className="gcc-tri-toggle" role="radiogroup" aria-label={t('權重精度', 'Weight Dtype')}>
                    {COMFY_WEIGHT_DTYPES.map(opt => (
                      <button
                        key={opt.id}
                        type="button"
                        role="radio"
                        aria-checked={weightDtype === opt.id}
                        className={`gcc-tri-btn${weightDtype === opt.id ? ' is-active' : ''}`}
                        disabled={busy}
                        onClick={() => setWeightDtype(opt.id)}
                      >{opt.label}</button>
                    ))}
                  </div>
                </div>
              )}

              {modelKind === 'text_encoder' && (
                <>
                  <div className="gcc-param-control">
                    <div className="gcc-param-head">
                      <span>{t('編碼器類型 (CLIP Type)', 'CLIP Type')}</span>
                      <small>{t('對應模型架構', 'Matches model family')}</small>
                    </div>
                    <select value={clipType} onChange={e => setClipType(e.target.value)} disabled={busy}>
                      {COMFY_CLIP_TYPES.map(opt => (
                        <option key={opt.id || 'auto'} value={opt.id}>{t(opt.zh, opt.en)}</option>
                      ))}
                    </select>
                  </div>

                  <div className="gcc-param-control">
                    <div className="gcc-param-head">
                      <span>{t('載入裝置 (CLIP Device)', 'CLIP Device')}</span>
                      <small>{t('選 CPU 可保留更多顯存給主模型', 'CPU keeps VRAM free for diffusion')}</small>
                    </div>
                    <div className="gcc-tri-toggle" role="radiogroup" aria-label={t('載入裝置', 'CLIP Device')}>
                      {([
                        { id: 'default', text: t('預設 (GPU)', 'Default (GPU)') },
                        { id: 'cpu', text: 'CPU' },
                      ] as const).map(opt => (
                        <button
                          key={opt.id}
                          type="button"
                          role="radio"
                          aria-checked={clipDevice === opt.id}
                          className={`gcc-tri-btn${clipDevice === opt.id ? ' is-active' : ''}`}
                          disabled={busy}
                          onClick={() => setClipDevice(opt.id)}
                        >{opt.text}</button>
                      ))}
                    </div>
                  </div>
                </>
              )}

              {canPickGpu && (
                <div className="gcc-param-control gcc-param-span-2">
                  <div className="gcc-param-head">
                    <span>{t('目標 GPU (SelectModelDevice)', 'Target GPU (SelectModelDevice)')}</span>
                    <small>{targetGpu === null ? t('使用 ComfyUI 預設裝置', 'Use ComfyUI default device') : `GPU ${targetGpu}`}</small>
                  </div>
                  <div className="gcc-chip-row">
                    <button
                      type="button"
                      className={`gcc-param-chip${targetGpu === null ? ' is-active' : ''}`}
                      onClick={() => setTargetGpu(null)}
                      disabled={busy}
                    >{t('預設裝置', 'Default')}</button>
                    {gpus.map(g => {
                      const freeGb = g.memory_total_mb != null && g.memory_used_mb != null
                        ? Math.max(0, (g.memory_total_mb - g.memory_used_mb) / 1024).toFixed(1)
                        : null;
                      return (
                        <button
                          key={g.index}
                          type="button"
                          className={`gcc-param-chip${targetGpu === g.index ? ' is-active' : ''}`}
                          onClick={() => setTargetGpu(g.index)}
                          disabled={busy}
                        >
                          GPU {g.index}{freeGb !== null ? ` · ${freeGb}G` : ''}
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              <div className="gcc-param-control gcc-param-span-2">
                <div className="gcc-param-head">
                  <span>{t('載入前清除既有快取', 'Clear Existing Cache Before Loading')}</span>
                  <small>{t('先執行 /free 釋放舊模型顯存，避免 OOM', 'Calls /free first to avoid VRAM OOM')}</small>
                </div>
                <div className="gcc-tri-toggle" role="radiogroup" aria-label={t('載入前清除快取', 'Clear cache before loading')}>
                  <button type="button" role="radio" aria-checked={replaceCache} className={`gcc-tri-btn${replaceCache ? ' is-active' : ''}`} disabled={busy} onClick={() => setReplaceCache(true)}>{t('先清除快取', 'Clear Cache First')}</button>
                  <button type="button" role="radio" aria-checked={!replaceCache} className={`gcc-tri-btn${!replaceCache ? ' is-active' : ''}`} disabled={busy} onClick={() => setReplaceCache(false)}>{t('保留既有快取', 'Keep Existing Cache')}</button>
                </div>
              </div>
            </div>
          </div>
        </div>

        <div className="gcc-create-actions">
          <span><code>{modelId.replace(/^comfyui:/, '')}</code></span>
          <div>
            <button type="button" className="gcc-button" onClick={onClose} disabled={busy}>{t('取消', 'Cancel')}</button>
            <button type="submit" className="gcc-button gcc-button--primary" disabled={busy}>
              <DownloadSimple size={16} />
              {t('套用並預載', 'Apply & Preload')}
            </button>
          </div>
        </div>
      </form>
    </dialog>
  );
}
