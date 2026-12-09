import React, { useEffect, useRef, useState } from 'react';
import { ArrowCounterClockwise, DownloadSimple, Shuffle, SlidersHorizontal, X } from '@phosphor-icons/react';
import type { LmStudioLoadConfig, LoadedModel, Node } from '../api';
import { useI18n } from '../i18n';
import { MtpDownloadDialog } from './MtpDownloadDialog';
import { missingLmStudioMtpForLoad, type MtpPrerequisite } from './mtpDownload';

const CTX_PRESETS = [2048, 4096, 8192, 16384, 32768, 65536];
const BATCH_PRESETS = [128, 256, 512, 1024, 2048];
const PARALLEL_PRESETS = [1, 2, 4, 8];
const CACHE_REUSE_PRESETS = [0, 128, 256, 512];
const CACHE_RAM_PRESETS = [0, 2048, 4096, 8192];

type TriBool = 'default' | 'on' | 'off';

function boolToTri(val?: boolean): TriBool {
  if (val === true) return 'on';
  if (val === false) return 'off';
  return 'default';
}

function triToBool(val: TriBool): boolean | undefined {
  if (val === 'on') return true;
  if (val === 'off') return false;
  return undefined;
}

export function formatLoadConfigSummary(cfg?: LmStudioLoadConfig | null): string[] {
  if (!cfg) return [];
  const tags: string[] = [];
  if (typeof cfg.context_length === 'number') tags.push(`ctx ${cfg.context_length}`);
  if (typeof cfg.gpu_offload_ratio === 'number') {
    if (cfg.gpu_offload_ratio <= 0) tags.push('CPU');
    else if (cfg.gpu_offload_ratio < 1) tags.push(`GPU ${Math.round(cfg.gpu_offload_ratio * 100)}%`);
  }
  if (cfg.flash_attention === true) tags.push('FA');
  if (cfg.flash_attention === false) tags.push('No FA');
  if (cfg.kv_cache_quantization) tags.push(`KV ${cfg.kv_cache_quantization}`);
  if (cfg.offload_kv_cache_to_gpu === false) tags.push('KV→RAM');
  if (typeof cfg.mtp_draft_tokens === 'number' && cfg.mtp_draft_tokens > 0) tags.push(`MTP ×${cfg.mtp_draft_tokens}`);
  if (typeof cfg.parallel_slots === 'number' && cfg.parallel_slots > 1) tags.push(`×${cfg.parallel_slots} parallel`);
  if (cfg.prompt_cache === true) tags.push(typeof cfg.cache_reuse === 'number' && cfg.cache_reuse > 0 ? `KV reuse ${cfg.cache_reuse}` : 'KV cache');
  if (cfg.prompt_cache === false) tags.push('No KV cache');
  if (typeof cfg.eval_batch_size === 'number') tags.push(`batch ${cfg.eval_batch_size}`);
  return tags;
}

export function LmStudioLoadDialog({
  node,
  modelId,
  displayName,
  resident,
  maxContextLength,
  busy,
  onClose,
  onApply,
}: {
  node: Node;
  modelId: string;
  displayName: string;
  resident?: LoadedModel | null;
  maxContextLength?: number | null;
  busy: boolean;
  onClose: () => void;
  onApply: (gpuIndices: number[] | null | undefined, replace: boolean, loadConfig: LmStudioLoadConfig) => void;
}) {
  const { t } = useI18n();
  const initialCfg = resident?.load_config || {};
  const gpus = (node.metrics.gpus || []).filter((g): g is typeof g & { index: number } => typeof g.index === 'number');
  const canPickGpu = gpus.length > 1 && node.metrics.lmstudio?.gpu_placement_supported !== false;
  const runtime = node.metrics.lmstudio;
  const isTextModel = !node.model_catalog?.some(model => model.id === modelId && model.model_type !== 'llm');
  const canConfigureMtp = isTextModel && (runtime?.backend === 'direct_llama' ||
    (runtime?.backend === 'lmstudio_app' && runtime.gpu_placement_supported === true));
  const maxCtx = maxContextLength && maxContextLength >= 256 ? Math.min(262144, maxContextLength) : 131072;

  const [contextLength, setContextLength] = useState<string>(
    initialCfg.context_length ? String(initialCfg.context_length) : '4096'
  );
  const [gpuOffloadPct, setGpuOffloadPct] = useState<number>(
    typeof initialCfg.gpu_offload_ratio === 'number' ? Math.round(initialCfg.gpu_offload_ratio * 100) : 100
  );
  const [selectedGpus, setSelectedGpus] = useState<number[]>(() => {
    if (resident?.configured_placement?.mode === 'pinned' && resident.configured_placement.gpu_indices.length) {
      return [...resident.configured_placement.gpu_indices];
    }
    return [];
  });
  const [evalBatchSize, setEvalBatchSize] = useState<string>(
    initialCfg.eval_batch_size ? String(initialCfg.eval_batch_size) : ''
  );
  const [parallelSlots, setParallelSlots] = useState<string>(
    initialCfg.parallel_slots ? String(initialCfg.parallel_slots) : ''
  );
  const [mtpDownload, setMtpDownload] = useState<MtpPrerequisite | null>(null);
  const [mtpDraftTokens, setMtpDraftTokens] = useState(initialCfg.mtp_draft_tokens?.toString() ?? '');
  const [promptCache, setPromptCache] = useState<TriBool>(() => boolToTri(initialCfg.prompt_cache));
  const [cacheReuse, setCacheReuse] = useState<string>(
    initialCfg.cache_reuse != null ? String(initialCfg.cache_reuse) : ''
  );
  const [kvCacheRamMb, setKvCacheRamMb] = useState<string>(
    initialCfg.kv_cache_ram_mb != null ? String(initialCfg.kv_cache_ram_mb) : ''
  );
  const [flashAttention, setFlashAttention] = useState<TriBool>(() => boolToTri(initialCfg.flash_attention));
  const [offloadKvCache, setOffloadKvCache] = useState<TriBool>(() => boolToTri(initialCfg.offload_kv_cache_to_gpu));
  const [kvQuant, setKvQuant] = useState<'' | 'f16' | 'q8_0' | 'q4_0'>(initialCfg.kv_cache_quantization || '');
  const [keepInMemory, setKeepInMemory] = useState<TriBool>(() => boolToTri(initialCfg.keep_model_in_memory));
  const [tryMmap, setTryMmap] = useState<TriBool>(() => boolToTri(initialCfg.try_mmap));
  const [seed, setSeed] = useState<string>(initialCfg.seed != null ? String(initialCfg.seed) : '');

  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = ref.current;
    dialog?.showModal();
    return () => dialog?.close();
  }, []);

  const toggleGpu = (idx: number) => {
    setSelectedGpus(prev => prev.includes(idx) ? prev.filter(x => x !== idx) : [...prev, idx].sort((a, b) => a - b));
  };

  const resetDefaults = () => {
    setContextLength('4096');
    setGpuOffloadPct(100);
    setSelectedGpus([]);
    setEvalBatchSize('');
    setParallelSlots('');
    setMtpDraftTokens('');
    setPromptCache('default');
    setCacheReuse('');
    setKvCacheRamMb('');
    setFlashAttention('default');
    setOffloadKvCache('default');
    setKvQuant('');
    setKeepInMemory('default');
    setTryMmap('default');
    setSeed('');
  };

  const handleSubmit = (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const cfg: LmStudioLoadConfig = {};
    const parsedCtx = parseInt(contextLength, 10);
    if (Number.isFinite(parsedCtx) && parsedCtx >= 256) {
      cfg.context_length = Math.min(262144, parsedCtx);
    }
    cfg.gpu_offload_ratio = Number((Math.max(0, Math.min(100, gpuOffloadPct)) / 100).toFixed(2));
    const parsedBatch = parseInt(evalBatchSize, 10);
    if (Number.isFinite(parsedBatch) && parsedBatch >= 16) {
      cfg.eval_batch_size = Math.min(8192, parsedBatch);
    }
    const parsedParallel = parseInt(parallelSlots, 10);
    if (Number.isFinite(parsedParallel) && parsedParallel >= 1) {
      cfg.parallel_slots = Math.min(16, parsedParallel);
    }
    if (canConfigureMtp && mtpDraftTokens.trim()) cfg.mtp_draft_tokens = Number(mtpDraftTokens);
    const pc = triToBool(promptCache);
    if (pc !== undefined) cfg.prompt_cache = pc;
    const parsedReuse = parseInt(cacheReuse, 10);
    if (cacheReuse.trim() !== '' && Number.isFinite(parsedReuse) && parsedReuse >= 0) {
      cfg.cache_reuse = Math.min(8192, parsedReuse);
    }
    const parsedRam = parseInt(kvCacheRamMb, 10);
    if (kvCacheRamMb.trim() !== '' && Number.isFinite(parsedRam) && parsedRam >= 0) {
      cfg.kv_cache_ram_mb = Math.min(65536, parsedRam);
    }
    const fa = triToBool(flashAttention);
    if (fa !== undefined) cfg.flash_attention = fa;
    const kv = triToBool(offloadKvCache);
    if (kv !== undefined) cfg.offload_kv_cache_to_gpu = kv;
    if (kvQuant) cfg.kv_cache_quantization = kvQuant;
    const mlock = triToBool(keepInMemory);
    if (mlock !== undefined) cfg.keep_model_in_memory = mlock;
    const mmap = triToBool(tryMmap);
    if (mmap !== undefined) cfg.try_mmap = mmap;
    const parsedSeed = parseInt(seed, 10);
    if (seed.trim() !== '' && Number.isFinite(parsedSeed) && parsedSeed >= 0) {
      cfg.seed = Math.min(2147483647, parsedSeed);
    }
    const missingMtp = missingLmStudioMtpForLoad(node, modelId, cfg);
    if (missingMtp) {
      setMtpDownload(missingMtp);
      return;
    }
    const targetGpus = canPickGpu && gpuOffloadPct > 0 && selectedGpus.length > 0 ? selectedGpus : null;
    onApply(targetGpus, !!resident, cfg);
    onClose();
  };

  const visibleCtxPresets = CTX_PRESETS.filter(v => v <= maxCtx);

  const renderTri = (label: string, hint: string, value: TriBool, onChange: (next: TriBool) => void) => (
    <div className="gcc-param-control">
      <div className="gcc-param-head">
        <span>{label}</span>
        <small>{hint}</small>
      </div>
      <div className="gcc-tri-toggle" role="radiogroup" aria-label={label}>
        {([
          { id: 'default', text: t('預設', 'Default') },
          { id: 'on', text: t('開啟', 'On') },
          { id: 'off', text: t('關閉', 'Off') },
        ] as const).map(opt => (
          <button
            key={opt.id}
            type="button"
            role="radio"
            aria-checked={value === opt.id}
            className={`gcc-tri-btn${value === opt.id ? ' is-active' : ''}`}
            disabled={busy}
            onClick={() => onChange(opt.id)}
          >{opt.text}</button>
        ))}
      </div>
    </div>
  );

  return (
    <>
    <dialog
      ref={ref}
      className="gcc-dialog gcc-lms-load-dialog"
      aria-labelledby="lms-load-title"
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
          <span><SlidersHorizontal size={17} />{t('LM Studio 模型載入參數', 'LM Studio Model Load Parameters')}</span>
          <button type="button" className="gcc-icon-button" aria-label={t('關閉設定', 'Close dialog')} onClick={onClose} disabled={busy}><X size={20} /></button>
        </div>

        <div className="gcc-create-body">
          <div className="gcc-lms-load-head">
            <div>
              <h2 id="lms-load-title">{displayName}</h2>
              <p className="gcc-create-description" style={{ marginBlockEnd: 0 }}>
                <code>{node.name}</code>
                <span> · {resident ? t('已載入（套用後會重新載入實例）', 'Currently loaded (applying will reload instance)') : t('尚未載入（套用後立即載入）', 'Unloaded (applying will load immediately)')}</span>
              </p>
            </div>
            <button type="button" className="gcc-button gcc-button--quiet gcc-btn-sm" onClick={resetDefaults} disabled={busy}>
              <ArrowCounterClockwise size={14} />{t('恢復預設', 'Reset')}
            </button>
          </div>

          <div className="gcc-param-panel">
            <div className="gcc-param-grid">
              <div className="gcc-param-control gcc-param-span-2">
                <div className="gcc-param-head">
                  <span>{t('上下文長度 (Context Length)', 'Context Length')}</span>
                  <small>{maxContextLength ? t(`模型上限 ${maxContextLength.toLocaleString()} tokens`, `Model max ${maxContextLength.toLocaleString()} tokens`) : t('決定單次對話可容納的 token 數與 KV 快取顯存', 'Controls token window and KV cache VRAM')}</small>
                </div>
                <div className="gcc-range-row">
                  <input
                    type="range"
                    min={512}
                    max={Math.min(65536, maxCtx)}
                    step={512}
                    value={Math.min(Math.min(65536, maxCtx), Math.max(512, parseInt(contextLength, 10) || 4096))}
                    onChange={e => setContextLength(e.target.value)}
                    disabled={busy}
                  />
                  <input
                    type="number"
                    min={256}
                    max={maxCtx}
                    step={256}
                    value={contextLength}
                    onChange={e => setContextLength(e.target.value)}
                    disabled={busy}
                    className="gcc-param-num"
                  />
                </div>
                <div className="gcc-chip-row">
                  {visibleCtxPresets.map(val => (
                    <button
                      key={val}
                      type="button"
                      className={`gcc-param-chip${parseInt(contextLength, 10) === val ? ' is-active' : ''}`}
                      onClick={() => setContextLength(String(val))}
                      disabled={busy}
                    >{val >= 1024 ? `${val / 1024}K` : val}</button>
                  ))}
                </div>
              </div>

              <div className="gcc-param-control gcc-param-span-2">
                <div className="gcc-param-head">
                  <span>{t('GPU 層卸載比例 (GPU Offload)', 'GPU Offload')}</span>
                  <strong className="gcc-param-val">
                    {gpuOffloadPct === 0 ? t('0%（僅 CPU）', '0% (CPU Only)') : gpuOffloadPct === 100 ? t('100%（全部 GPU）', '100% (Full GPU)') : `${gpuOffloadPct}%`}
                  </strong>
                </div>
                <div className="gcc-range-row">
                  <input
                    type="range"
                    min={0}
                    max={100}
                    step={5}
                    value={gpuOffloadPct}
                    onChange={e => setGpuOffloadPct(Number(e.target.value))}
                    disabled={busy}
                  />
                  <input
                    type="number"
                    min={0}
                    max={100}
                    step={5}
                    value={gpuOffloadPct}
                    onChange={e => setGpuOffloadPct(Math.max(0, Math.min(100, Number(e.target.value) || 0)))}
                    disabled={busy}
                    className="gcc-param-num"
                  />
                </div>
              </div>

              {canPickGpu && gpuOffloadPct > 0 && (
                <div className="gcc-param-control gcc-param-span-2">
                  <div className="gcc-param-head">
                    <span>{t('指定目標 GPU', 'Target GPUs')}</span>
                    <small>{selectedGpus.length ? t(`已指定 ${selectedGpus.map(i => `GPU ${i}`).join(', ')}`, `Pinned to ${selectedGpus.map(i => `GPU ${i}`).join(', ')}`) : t('自動分配全部 GPU', 'Auto across all GPUs')}</small>
                  </div>
                  <div className="gcc-chip-row">
                    <button
                      type="button"
                      className={`gcc-param-chip${selectedGpus.length === 0 ? ' is-active' : ''}`}
                      onClick={() => setSelectedGpus([])}
                      disabled={busy}
                    >{t('自動分配', 'Auto')}</button>
                    {gpus.map(g => {
                      const active = selectedGpus.includes(g.index);
                      const freeGb = g.memory_total_mb != null && g.memory_used_mb != null
                        ? Math.max(0, (g.memory_total_mb - g.memory_used_mb) / 1024).toFixed(1)
                        : null;
                      return (
                        <button
                          key={g.index}
                          type="button"
                          className={`gcc-param-chip${active ? ' is-active' : ''}`}
                          onClick={() => toggleGpu(g.index)}
                          disabled={busy}
                        >
                          GPU {g.index}{freeGb !== null ? ` · ${freeGb}G` : ''}
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              <div className="gcc-param-control">
                <div className="gcc-param-head">
                  <span>{t('並發批次槽數 (Parallel Slots)', 'Parallel Batch Slots')}</span>
                  <small>{parallelSlots ? t(`${parallelSlots} 請求同時推論`, `${parallelSlots} concurrent slots`) : t('預設 (1，單請求)', 'Default (1, sequential)')}</small>
                </div>
                <input
                  type="number"
                  min={1}
                  max={16}
                  step={1}
                  placeholder={t('預設 (1)', 'Default (1)')}
                  value={parallelSlots}
                  onChange={e => setParallelSlots(e.target.value)}
                  disabled={busy}
                />
                <div className="gcc-chip-row">
                  {PARALLEL_PRESETS.map(val => (
                    <button
                      key={val}
                      type="button"
                      className={`gcc-param-chip${parseInt(parallelSlots, 10) === val ? ' is-active' : ''}`}
                      onClick={() => setParallelSlots(String(val))}
                      disabled={busy}
                    >{val}×</button>
                  ))}
                </div>
              </div>

              {canConfigureMtp && (
                <label className="gcc-param-control">
                  <div className="gcc-param-head">
                    <span>{t('MTP 草稿 token 數', 'MTP Draft Tokens')}</span>
                    <small>{t('需模型內嵌 MTP。留空沿用預設，0 關閉。', 'Requires a model with built-in MTP. Blank uses defaults, 0 disables.')}</small>
                  </div>
                  <input type="number" min={0} max={32} step={1} placeholder="2"
                    value={mtpDraftTokens} onChange={e => setMtpDraftTokens(e.target.value)} disabled={busy} />
                </label>
              )}

              {renderTri(
                t('KV 前綴快取 (Prompt Cache)', 'KV Prompt Cache'),
                t('預設開啟，復用共用前綴降低 TTFT', 'On by default; reuses shared prefixes'),
                promptCache,
                setPromptCache,
              )}

              {promptCache !== 'off' && (
                <>
                  <div className="gcc-param-control">
                    <div className="gcc-param-head">
                      <span>{t('KV 復用區塊 (Cache Reuse)', 'KV Cache Reuse Chunk')}</span>
                      <small>{cacheReuse !== '' ? `${cacheReuse} tokens` : t('預設 (256)', 'Default (256)')}</small>
                    </div>
                    <input
                      type="number"
                      min={0}
                      max={8192}
                      step={64}
                      placeholder={t('預設 (256)', 'Default (256)')}
                      value={cacheReuse}
                      onChange={e => setCacheReuse(e.target.value)}
                      disabled={busy}
                    />
                    <div className="gcc-chip-row">
                      {CACHE_REUSE_PRESETS.map(val => (
                        <button
                          key={val}
                          type="button"
                          className={`gcc-param-chip${cacheReuse !== '' && parseInt(cacheReuse, 10) === val ? ' is-active' : ''}`}
                          onClick={() => setCacheReuse(String(val))}
                          disabled={busy}
                        >{val === 0 ? t('停用', 'Off') : val}</button>
                      ))}
                    </div>
                  </div>

                  <div className="gcc-param-control">
                    <div className="gcc-param-head">
                      <span>{t('KV RAM 快取 (MiB)', 'KV Prompt Cache RAM (MiB)')}</span>
                      <small>{kvCacheRamMb !== '' ? `${kvCacheRamMb} MiB` : t('預設 (4096 MiB)', 'Default (4096 MiB)')}</small>
                    </div>
                    <input
                      type="number"
                      min={0}
                      max={65536}
                      step={512}
                      placeholder={t('預設 (4096)', 'Default (4096)')}
                      value={kvCacheRamMb}
                      onChange={e => setKvCacheRamMb(e.target.value)}
                      disabled={busy}
                    />
                    <div className="gcc-chip-row">
                      {CACHE_RAM_PRESETS.map(val => (
                        <button
                          key={val}
                          type="button"
                          className={`gcc-param-chip${kvCacheRamMb !== '' && parseInt(kvCacheRamMb, 10) === val ? ' is-active' : ''}`}
                          onClick={() => setKvCacheRamMb(String(val))}
                          disabled={busy}
                        >{val === 0 ? '0' : `${val / 1024}G`}</button>
                      ))}
                    </div>
                  </div>
                </>
              )}

              <div className="gcc-param-control">
                <div className="gcc-param-head">
                  <span>{t('批次大小 (Eval Batch Size)', 'Eval Batch Size')}</span>
                  <small>{evalBatchSize || t('預設 (512)', 'Default (512)')}</small>
                </div>
                <input
                  type="number"
                  min={16}
                  max={8192}
                  step={64}
                  placeholder={t('預設', 'Default')}
                  value={evalBatchSize}
                  onChange={e => setEvalBatchSize(e.target.value)}
                  disabled={busy}
                />
                <div className="gcc-chip-row">
                  {BATCH_PRESETS.map(val => (
                    <button
                      key={val}
                      type="button"
                      className={`gcc-param-chip${parseInt(evalBatchSize, 10) === val ? ' is-active' : ''}`}
                      onClick={() => setEvalBatchSize(String(val))}
                      disabled={busy}
                    >{val}</button>
                  ))}
                </div>
              </div>

              <div className="gcc-param-control">
                <div className="gcc-param-head">
                  <span>{t('KV 快取量化 (KV Cache Quant)', 'KV Cache Quantization')}</span>
                  <small>{t('降低長上下文顯存佔用', 'Reduces long-context VRAM')}</small>
                </div>
                <div className="gcc-tri-toggle" role="radiogroup" aria-label={t('KV 快取量化', 'KV Cache Quantization')}>
                  {([
                    { id: '', text: t('預設', 'Default') },
                    { id: 'f16', text: 'F16' },
                    { id: 'q8_0', text: 'Q8_0' },
                    { id: 'q4_0', text: 'Q4_0' },
                  ] as const).map(opt => (
                    <button
                      key={opt.id || 'default'}
                      type="button"
                      role="radio"
                      aria-checked={kvQuant === opt.id}
                      className={`gcc-tri-btn${kvQuant === opt.id ? ' is-active' : ''}`}
                      disabled={busy}
                      onClick={() => setKvQuant(opt.id)}
                    >{opt.text}</button>
                  ))}
                </div>
              </div>

              {renderTri('Flash Attention', t('加速注意力並省顯存', 'Faster attention & less VRAM'), flashAttention, setFlashAttention)}
              {renderTri(t('KV 快取放 GPU', 'Offload KV Cache to GPU'), t('關閉可省顯存但變慢', 'Disable to save VRAM'), offloadKvCache, setOffloadKvCache)}
              {renderTri(t('常駐記憶體 (mlock)', 'Keep Model in Memory'), t('防止作業系統換出 RAM', 'Prevent OS swap-out'), keepInMemory, setKeepInMemory)}
              {renderTri(t('記憶體映射 (mmap)', 'Use mmap'), t('加快模型載入速度', 'Faster model loading'), tryMmap, setTryMmap)}

              <div className="gcc-param-control gcc-param-span-2">
                <div className="gcc-param-head">
                  <span>{t('載入隨機種子 (Seed)', 'Load Seed')}</span>
                  <small>{t('留空為隨機', 'Blank = random')}</small>
                </div>
                <div className="gcc-seed-row">
                  <input
                    type="number"
                    min={0}
                    max={2147483647}
                    placeholder={t('隨機', 'Random')}
                    value={seed}
                    onChange={e => setSeed(e.target.value)}
                    disabled={busy}
                  />
                  <button
                    type="button"
                    className="gcc-button gcc-button--quiet gcc-btn-sm"
                    title={t('產生隨機種子', 'Generate random seed')}
                    onClick={() => setSeed(String(Math.floor(Math.random() * 1000000)))}
                    disabled={busy}
                  ><Shuffle size={14} /></button>
                </div>
              </div>
            </div>
          </div>
        </div>

        <div className="gcc-create-actions">
          <span><code>{modelId.replace(/^lmstudio:/, '')}</code></span>
          <div>
            <button type="button" className="gcc-button" onClick={onClose} disabled={busy}>{t('取消', 'Cancel')}</button>
            <button type="submit" className="gcc-button gcc-button--primary" disabled={busy}>
              <DownloadSimple size={16} />
              {resident ? t('套用並重新載入', 'Apply & Reload') : t('套用並載入', 'Apply & Load')}
            </button>
          </div>
        </div>
      </form>
    </dialog>
    {mtpDownload && <MtpDownloadDialog hostId={node.id} hostName={node.name} prerequisite={mtpDownload} onClose={() => setMtpDownload(null)} />}
    </>
  );
}
