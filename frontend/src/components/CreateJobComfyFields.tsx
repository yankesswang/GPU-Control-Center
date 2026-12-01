import { ArrowCounterClockwise, Shuffle, SlidersHorizontal, Sparkle, UploadSimple, X } from '@phosphor-icons/react';
import { useI18n } from '../i18n';
import { COMFY_CLIP_TYPES, COMFY_WEIGHT_DTYPES } from './ComfyLoadDialog';
import { COMFY_PRESETS, COMFY_RES_PRESETS, COMFY_SAMPLERS, COMFY_SCHEDULERS, COMFY_STEP_PRESETS } from './createJobPresets';
import type { ComfyTarget } from './useCreateJobTargets';
import type { ComfyGenForm } from './useCreateJobForm';

/** ComfyUI txt2img / img2img: prompts, sampling, resolution and component (CLIP / VAE / LoRA / GPU) selection. */
export function CreateJobComfyFields({ comfy, comfyTarget, comfyModelKind, isComfySplitDiffusion, prompt, setPrompt, setPromptTouched, promptError, busy }: {
  comfy: ComfyGenForm;
  comfyTarget: ComfyTarget;
  comfyModelKind: 'diffusion' | 'diffusion_gguf' | 'checkpoint';
  isComfySplitDiffusion: boolean;
  prompt: string;
  setPrompt: (value: string) => void;
  setPromptTouched: (value: boolean) => void;
  promptError: string;
  busy: boolean;
}) {
  const { t } = useI18n();
  const { comfyGen, setComfyGen, activeComfyPreset, updateComfy, applyComfyPreset, resetComfyParams, handleInputImageFile, comfyAdvancedCount } = comfy;
  return (
    <>
      <label className="gcc-field">
        <span>{t('正向提示詞 (Prompt)', 'Prompt')} <small>{t('必填', 'Required')}</small></span>
        <textarea
          name="prompt"
          rows={4}
          value={prompt}
          onChange={e => setPrompt(e.target.value)}
          onBlur={() => setPromptTouched(true)}
          autoFocus
          required
          aria-invalid={!!promptError}
          aria-describedby="prompt-help"
          maxLength={16000}
          placeholder={t('例如：a cinematic cyberpunk street at night, neon reflections on wet pavement, ultra detailed, 8k', 'e.g. a cinematic cyberpunk street at night, neon reflections on wet pavement, ultra detailed')}
        />
        <span id="prompt-help" className={`gcc-field-help${promptError ? ' is-error' : ''}`}>
          {promptError || t('生成完成後圖片會直接顯示在任務詳情並可下載。', 'Generated images appear in the job details panel for preview and download.')}
        </span>
      </label>

      <label className="gcc-field">
        <span>{t('負向提示詞 (Negative Prompt)', 'Negative Prompt')} <small>{t('選填', 'Optional')}</small></span>
        <textarea
          name="negative_prompt"
          rows={2}
          value={comfyGen.negativePrompt}
          onChange={e => updateComfy('negativePrompt', e.target.value)}
          disabled={busy}
          maxLength={16000}
          placeholder={t('例如：blurry, low quality, watermark, deformed', 'e.g. blurry, low quality, watermark, deformed')}
        />
      </label>

      <section className="gcc-param-panel" aria-label={t('ComfyUI 影像生成參數', 'ComfyUI Generation Parameters')}>
        <div className="gcc-param-panel-head">
          <div>
            <h3><SlidersHorizontal size={15} />{t('ComfyUI 生成參數', 'ComfyUI Generation Parameters')}</h3>
            <p>{t('調整步數、CFG、解析度、取樣器、CLIP / VAE / LoRA 與隨機種子。', 'Tune steps, CFG, resolution, sampler, scheduler, CLIP/VAE/LoRA, and seed.')}</p>
          </div>
          <button type="button" className="gcc-button gcc-button--quiet gcc-btn-sm" onClick={resetComfyParams} disabled={busy}>
            <ArrowCounterClockwise size={14} />{t('重設', 'Reset')}
          </button>
        </div>

        <div className="gcc-param-presets" role="group" aria-label={t('ComfyUI 快速預設', 'ComfyUI presets')}>
          {COMFY_PRESETS.map(p => (
            <button
              key={p.id}
              type="button"
              className={`gcc-preset-btn${activeComfyPreset === p.id ? ' is-active' : ''}`}
              disabled={busy}
              onClick={() => applyComfyPreset(p.id)}
            >
              <Sparkle size={13} />{t(p.zh, p.en)}
            </button>
          ))}
        </div>

        <div className="gcc-param-grid">
          <div className="gcc-param-control">
            <div className="gcc-param-head">
              <span>{t('取樣步數 (Steps)', 'Steps')}</span>
              <strong className="gcc-param-val">{comfyGen.steps}</strong>
            </div>
            <div className="gcc-range-row">
              <input type="range" min={1} max={100} step={1} value={Math.min(100, Math.max(1, Number(comfyGen.steps) || 20))} onChange={e => updateComfy('steps', e.target.value)} disabled={busy} />
              <input type="number" min={1} max={150} value={comfyGen.steps} onChange={e => updateComfy('steps', e.target.value)} required disabled={busy} className="gcc-param-num" />
            </div>
            <div className="gcc-chip-row">
              {COMFY_STEP_PRESETS.map(v => (
                <button key={v} type="button" className={`gcc-param-chip${Number(comfyGen.steps) === v ? ' is-active' : ''}`} onClick={() => updateComfy('steps', String(v))} disabled={busy}>{v}</button>
              ))}
            </div>
          </div>

          <div className="gcc-param-control">
            <div className="gcc-param-head">
              <span>{t('引導係數 (CFG Scale)', 'CFG Scale')}</span>
              <strong className="gcc-param-val">{comfyGen.cfg}</strong>
            </div>
            <div className="gcc-range-row">
              <input type="range" min={0} max={20} step={0.5} value={Math.min(20, Math.max(0, Number(comfyGen.cfg) || 7))} onChange={e => updateComfy('cfg', e.target.value)} disabled={busy} />
              <input type="number" min={0} max={30} step={0.1} value={comfyGen.cfg} onChange={e => updateComfy('cfg', e.target.value)} required disabled={busy} className="gcc-param-num" />
            </div>
            <div className="gcc-chip-row">
              {[1.0, 3.5, 5.0, 7.0, 9.0].map(v => (
                <button key={v} type="button" className={`gcc-param-chip${Number(comfyGen.cfg) === v ? ' is-active' : ''}`} onClick={() => updateComfy('cfg', String(v))} disabled={busy}>{v}</button>
              ))}
            </div>
          </div>

          <div className="gcc-param-control gcc-param-span-2">
            <div className="gcc-param-head">
              <span>{t('影像尺寸 (Width × Height)', 'Image Resolution (W × H)')}</span>
              <strong className="gcc-param-val">{comfyGen.width} × {comfyGen.height}</strong>
            </div>
            <div className="gcc-res-inputs">
              <input type="number" min={256} max={2048} step={8} value={comfyGen.width} onChange={e => updateComfy('width', e.target.value)} required disabled={busy} aria-label={t('寬度', 'Width')} />
              <span className="gcc-muted">×</span>
              <input type="number" min={256} max={2048} step={8} value={comfyGen.height} onChange={e => updateComfy('height', e.target.value)} required disabled={busy} aria-label={t('高度', 'Height')} />
            </div>
            <div className="gcc-chip-row">
              {COMFY_RES_PRESETS.map(([w, h, label]) => (
                <button
                  key={label}
                  type="button"
                  className={`gcc-param-chip${Number(comfyGen.width) === w && Number(comfyGen.height) === h ? ' is-active' : ''}`}
                  onClick={() => setComfyGen(prev => ({ ...prev, width: String(w), height: String(h) }))}
                  disabled={busy}
                >{label}</button>
              ))}
            </div>
          </div>

          <div className="gcc-param-control">
            <div className="gcc-param-head">
              <span>{t('取樣器 (Sampler)', 'Sampler')}</span>
            </div>
            <select value={comfyGen.samplerName} onChange={e => updateComfy('samplerName', e.target.value)} disabled={busy}>
              {COMFY_SAMPLERS.map(s => <option key={s} value={s}>{s}</option>)}
            </select>
          </div>

          <div className="gcc-param-control">
            <div className="gcc-param-head">
              <span>{t('排程器 (Scheduler)', 'Scheduler')}</span>
            </div>
            <select value={comfyGen.scheduler} onChange={e => updateComfy('scheduler', e.target.value)} disabled={busy}>
              {COMFY_SCHEDULERS.map(s => <option key={s} value={s}>{s}</option>)}
            </select>
          </div>

          <div className="gcc-param-control">
            <div className="gcc-param-head">
              <span>{t('生成張數 (Batch Size)', 'Batch Size')}</span>
              <strong className="gcc-param-val">{comfyGen.batchSize}</strong>
            </div>
            <div className="gcc-tri-toggle" role="radiogroup" aria-label={t('生成張數', 'Batch Size')}>
              {['1', '2', '3', '4'].map(n => (
                <button key={n} type="button" role="radio" aria-checked={comfyGen.batchSize === n} className={`gcc-tri-btn${comfyGen.batchSize === n ? ' is-active' : ''}`} disabled={busy} onClick={() => updateComfy('batchSize', n)}>{n}</button>
              ))}
            </div>
          </div>

          <div className="gcc-param-control">
            <div className="gcc-param-head">
              <span>{t('隨機種子 (Seed)', 'Seed')}</span>
              <small>{t('留空為隨機', 'Blank = random')}</small>
            </div>
            <div className="gcc-seed-row">
              <input type="number" min={0} max={2147483647} placeholder={t('隨機', 'Random')} value={comfyGen.seed} onChange={e => updateComfy('seed', e.target.value)} disabled={busy} />
              <button type="button" className="gcc-button gcc-button--quiet gcc-btn-sm" title={t('產生隨機種子', 'Generate random seed')} onClick={() => updateComfy('seed', String(Math.floor(Math.random() * 1000000000)))} disabled={busy}><Shuffle size={14} /></button>
            </div>
          </div>
        </div>

        <details className="gcc-disclosure gcc-param-more" open={isComfySplitDiffusion}>
          <summary>
            {t('進階元件與模型設定（CLIP · VAE · LoRA · Weight Dtype · Denoise · 圖生圖）', 'Components & Advanced (CLIP · VAE · LoRA · Weight Dtype · Denoise · img2img)')}
            {comfyAdvancedCount > 0 && <b className="gcc-param-badge">{comfyAdvancedCount}</b>}
          </summary>
          <div className="gcc-param-grid" style={{ paddingBlockStart: 8 }}>
            {isComfySplitDiffusion && (
              <>
                {comfyModelKind === 'diffusion' && (
                  <div className="gcc-param-control gcc-param-span-2">
                    <div className="gcc-param-head">
                      <span>{t('權重精度 (Weight Dtype)', 'Weight Dtype')}</span>
                      <small>{t('UNETLoader 精度設定', 'UNETLoader precision')}</small>
                    </div>
                    <div className="gcc-tri-toggle" role="radiogroup" aria-label={t('權重精度', 'Weight Dtype')}>
                      {COMFY_WEIGHT_DTYPES.map(opt => (
                        <button key={opt.id} type="button" role="radio" aria-checked={comfyGen.weightDtype === opt.id} className={`gcc-tri-btn${comfyGen.weightDtype === opt.id ? ' is-active' : ''}`} disabled={busy} onClick={() => updateComfy('weightDtype', opt.id)}>{opt.label}</button>
                      ))}
                    </div>
                  </div>
                )}

                <div className="gcc-param-control">
                  <div className="gcc-param-head">
                    <span>{t('文字編碼器 (CLIP / Text Encoder)', 'Text Encoder / CLIP')}</span>
                    <small>{t('留空自動選取第一個', 'Auto-picks first if blank')}</small>
                  </div>
                  <select value={comfyGen.clipName} onChange={e => updateComfy('clipName', e.target.value)} disabled={busy}>
                    <option value="">{t('自動選取', 'Auto-select')}</option>
                    {(comfyTarget?.clips || []).map(f => <option key={f} value={f}>{f}</option>)}
                  </select>
                </div>

                <div className="gcc-param-control">
                  <div className="gcc-param-head">
                    <span>{t('CLIP 類型 (CLIP Type)', 'CLIP Type')}</span>
                    <small>{t('對應模型架構', 'Model family')}</small>
                  </div>
                  <select value={comfyGen.clipType} onChange={e => updateComfy('clipType', e.target.value)} disabled={busy}>
                    {COMFY_CLIP_TYPES.map(opt => <option key={opt.id || 'auto'} value={opt.id}>{t(opt.zh, opt.en)}</option>)}
                  </select>
                </div>

                <div className="gcc-param-control gcc-param-span-2">
                  <div className="gcc-param-head">
                    <span>VAE</span>
                    <small>{t('留空自動選取影像 VAE', 'Auto-picks image VAE if blank')}</small>
                  </div>
                  <select value={comfyGen.vaeName} onChange={e => updateComfy('vaeName', e.target.value)} disabled={busy}>
                    <option value="">{t('自動選取', 'Auto-select')}</option>
                    {(comfyTarget?.vaes || []).map(f => <option key={f} value={f}>{f}</option>)}
                  </select>
                </div>
              </>
            )}

            <div className="gcc-param-control gcc-param-span-2">
              <div className="gcc-param-head">
                <span>LoRA</span>
                <small>{t('選填，套用風格或加速 LoRA', 'Optional style or turbo LoRA')}</small>
              </div>
              <select value={comfyGen.loraName} onChange={e => updateComfy('loraName', e.target.value)} disabled={busy}>
                <option value="">{t('不使用 LoRA', 'None')}</option>
                {(comfyTarget?.loras || []).map(f => <option key={f} value={f}>{f}</option>)}
              </select>
            </div>

            {comfyGen.loraName && (
              <>
                <div className="gcc-param-control">
                  <div className="gcc-param-head">
                    <span>{t('LoRA 模型強度', 'LoRA Model Strength')}</span>
                    <strong className="gcc-param-val">{comfyGen.loraStrengthModel}</strong>
                  </div>
                  <div className="gcc-range-row">
                    <input type="range" min={-2} max={3} step={0.05} value={Number(comfyGen.loraStrengthModel) || 0.8} onChange={e => updateComfy('loraStrengthModel', e.target.value)} disabled={busy} />
                    <input type="number" min={-2} max={3} step={0.05} value={comfyGen.loraStrengthModel} onChange={e => updateComfy('loraStrengthModel', e.target.value)} disabled={busy} className="gcc-param-num" />
                  </div>
                </div>

                <div className="gcc-param-control">
                  <div className="gcc-param-head">
                    <span>{t('LoRA CLIP 強度', 'LoRA CLIP Strength')}</span>
                    <strong className="gcc-param-val">{comfyGen.loraStrengthClip}</strong>
                  </div>
                  <div className="gcc-range-row">
                    <input type="range" min={-2} max={3} step={0.05} value={Number(comfyGen.loraStrengthClip) || 0.8} onChange={e => updateComfy('loraStrengthClip', e.target.value)} disabled={busy} />
                    <input type="number" min={-2} max={3} step={0.05} value={comfyGen.loraStrengthClip} onChange={e => updateComfy('loraStrengthClip', e.target.value)} disabled={busy} className="gcc-param-num" />
                  </div>
                </div>
              </>
            )}

            <div className="gcc-param-control">
              <div className="gcc-param-head">
                <span>{t('去噪強度 (Denoise)', 'Denoise')}</span>
                <strong className="gcc-param-val">{comfyGen.denoise}</strong>
              </div>
              <div className="gcc-range-row">
                <input type="range" min={0.05} max={1} step={0.05} value={Number(comfyGen.denoise) || 1} onChange={e => updateComfy('denoise', e.target.value)} disabled={busy} />
                <input type="number" min={0.05} max={1} step={0.05} value={comfyGen.denoise} onChange={e => updateComfy('denoise', e.target.value)} disabled={busy} className="gcc-param-num" />
              </div>
            </div>

            {comfyTarget?.canPickGpu && (
              <div className="gcc-param-control">
                <div className="gcc-param-head">
                  <span>{t('指定目標 GPU', 'Target GPU')}</span>
                </div>
                <select value={comfyGen.gpuIndex} onChange={e => updateComfy('gpuIndex', e.target.value)} disabled={busy}>
                  <option value="">{t('ComfyUI 預設裝置', 'ComfyUI Default')}</option>
                  {comfyTarget.gpus.map(g => <option key={g.index} value={String(g.index)}>GPU {g.index} · {g.name}</option>)}
                </select>
              </div>
            )}

            <div className="gcc-param-control gcc-param-span-2">
              <div className="gcc-param-head">
                <span>{t('圖生圖參考圖 (img2img)', 'Reference Image (img2img)')}</span>
                <small>{comfyGen.inputImageName || t('選填，上傳後自動啟用圖生圖', 'Optional; upload to enable img2img')}</small>
              </div>
              <div className="gcc-seed-row">
                <label className="gcc-button gcc-button--quiet gcc-btn-sm gcc-file-btn">
                  <UploadSimple size={14} />{comfyGen.inputImage ? t('更換圖片', 'Replace Image') : t('上傳參考圖', 'Upload Image')}
                  <input type="file" accept="image/*" hidden disabled={busy} onChange={e => handleInputImageFile(e.target.files?.[0] || null)} />
                </label>
                {comfyGen.inputImage && (
                  <button type="button" className="gcc-button gcc-button--quiet gcc-btn-sm" onClick={() => handleInputImageFile(null)} disabled={busy}>
                    <X size={13} />{t('移除', 'Clear')}
                  </button>
                )}
              </div>
            </div>
          </div>
        </details>
      </section>
    </>
  );
}
