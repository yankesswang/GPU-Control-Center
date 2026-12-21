import { CircleNotch, FlowArrow, Image, Lightning, Plus, SlidersHorizontal, WarningCircle, X } from '@phosphor-icons/react';
import React, { useEffect, useMemo, useRef, useState } from 'react';
import { api, isLlmModel, LLM_RUNTIMES, modelDisplayName, recordModelUsage, useFavoriteModels, useModelMemory, type ComfyLoadOptions, type Job, type LmStudioLoadConfig, type Model, type Node, type SlaClass } from '../api';
import { useI18n } from '../i18n';
import { ComfyLoadDialog } from './ComfyLoadDialog';
import { CreateJobComfyFields } from './CreateJobComfyFields';
import { CreateJobComfyWorkflowFields } from './CreateJobComfyWorkflowFields';
import { CreateJobLlmFields } from './CreateJobLlmFields';
import { CreateJobSchedulingFields } from './CreateJobSchedulingFields';
import { buildJobPayload, type JobPayloadError } from './createJobPayload';
import { formatLoadConfigSummary, LmStudioLoadDialog } from './LmStudioLoadDialog';
import { useCreateJobTargets } from './useCreateJobTargets';
import { useComfyGenForm, useSamplingForm } from './useCreateJobForm';

export function CreateJobDialog({
  nodes,
  models,
  onClose,
  onCreated,
  onModelAction,
}: {
  nodes: Node[];
  models: Model[];
  onClose: () => void;
  onCreated: (id: string) => Promise<void>;
  onModelAction?: (
    node: Node,
    model: string,
    action: 'load' | 'unload',
    gpuIndices?: number[] | null,
    replace?: boolean,
    loadConfig?: LmStudioLoadConfig | null,
    comfyOpts?: ComfyLoadOptions | null,
  ) => void;
}) {
  const { t, apiErrorText } = useI18n();
  const { isAnyFavorite } = useFavoriteModels();
  const { getUsageCount } = useModelMemory();

  const sortedModels = useMemo(() => [...models].sort((a, b) => {
    const favDiff = Number(isAnyFavorite(b.id)) - Number(isAnyFavorite(a.id));
    if (favDiff !== 0) return favDiff;
    const useDiff = getUsageCount(null, b.id) - getUsageCount(null, a.id);
    if (useDiff !== 0) return useDiff;
    return Number(b.available) - Number(a.available);
  }), [getUsageCount, isAnyFavorite, models]);

  const llmModels = useMemo(() => sortedModels.filter(m => (LLM_RUNTIMES as readonly string[]).includes(m.runtime) || isLlmModel(m.id)), [sortedModels]);
  const comfyModels = useMemo(() => sortedModels.filter(m => m.runtime === 'comfyui'), [sortedModels]);
  const demoModels = useMemo(() => sortedModels.filter(m => m.runtime === 'demo'), [sortedModels]);

  const [runtimeFilter, setRuntimeFilter] = useState<'all' | 'llm' | 'comfyui'>('all');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [model, setModel] = useState(sortedModels.find(m => m.available)?.id || sortedModels[0]?.id || '');
  const [name, setName] = useState('');
  const [source, setSource] = useState('console');
  const [systemPrompt, setSystemPrompt] = useState('');
  const [prompt, setPrompt] = useState('');
  const [maxTokens, setMaxTokens] = useState('512');
  const [priority, setPriority] = useState('0');
  const [slaClass, setSlaClass] = useState<SlaClass | ''>('');
  const [deadlineSeconds, setDeadlineSeconds] = useState('');
  const [preferredNodeId, setPreferredNodeId] = useState('');
  const [fallbackModel, setFallbackModel] = useState('');
  const [steps, setSteps] = useState('20');
  const [promptTouched, setPromptTouched] = useState(false);
  const [loadConfigOpen, setLoadConfigOpen] = useState(false);
  const [comfyLoadOpen, setComfyLoadOpen] = useState(false);

  const samplingForm = useSamplingForm();
  const { sampling, resetSampling } = samplingForm;
  const comfy = useComfyGenForm();
  const { comfyGen } = comfy;

  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = ref.current;
    dialog?.showModal();
    return () => dialog?.close();
  }, []);

  const selectedModelSpec = useMemo(() => models.find(m => m.id === model) || null, [model, models]);
  const demo = model === 'demo.progress';
  const isLmStudio = model.startsWith('lmstudio:');
  const isOllama = model.startsWith('ollama:');
  const isVllm = model.startsWith('vllm:');
  const isLlamaCpp = model.startsWith('llamacpp:');
  const isLlm = isLmStudio || isOllama || isVllm || isLlamaCpp || isLlmModel(model);
  const isComfy = model.startsWith('comfyui:');
  const isComfyWorkflow = model === 'comfyui:workflow';
  const isComfySplitDiffusion = isComfy && !isComfyWorkflow && (
    selectedModelSpec?.model_type === 'diffusion'
    || selectedModelSpec?.model_type === 'diffusion_gguf'
    || model.toLowerCase().endsWith('.gguf')
  );
  const modelShortName = model.includes(':') ? model.split(':', 2)[1] : model;

  const handleRuntimeFilter = (next: 'all' | 'llm' | 'comfyui') => {
    setRuntimeFilter(next);
    if (next === 'llm' && !isLlm && llmModels.length > 0) {
      setModel(llmModels.find(m => m.available)?.id || llmModels[0].id);
    } else if (next === 'comfyui' && !isComfy && comfyModels.length > 0) {
      setModel(comfyModels.find(m => m.available)?.id || comfyModels[0].id);
    }
  };

  const { lmStudioTarget, comfyTarget } = useCreateJobTargets({ nodes, model, selectedModelSpec, preferredNodeId });

  const resetLlmParams = () => {
    resetSampling();
    setSystemPrompt('');
    setMaxTokens('512');
  };

  const promptError = !demo && !isComfyWorkflow && promptTouched && !prompt.trim()
    ? t('請輸入提示詞，模型才能開始生成。', 'Enter a prompt so the model can start generating.')
    : '';

  const payloadErrorText = (code: JobPayloadError) => code === 'workflow_invalid_json'
    ? t('Workflow JSON 格式錯誤，請匯入 ComfyUI API Format JSON。', 'Invalid Workflow JSON. Export using ComfyUI API Format.')
    : code === 'workflow_empty'
      ? t('請輸入非空的 ComfyUI Workflow JSON 物件。', 'Provide a non-empty ComfyUI Workflow JSON object.')
      : t('Overrides JSON 格式錯誤。', 'Invalid Overrides JSON.');

  async function submit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    setPromptTouched(true);
    if (!demo && !isComfyWorkflow && !prompt.trim()) {
      ref.current?.querySelector<HTMLTextAreaElement>('textarea[name="prompt"]')?.focus();
      return;
    }
    setBusy(true);
    setError('');
    try {
      const defaultName = isComfyWorkflow
        ? t('ComfyUI 工作流', 'ComfyUI Workflow')
        : isComfy
          ? t('ComfyUI 影像生成', 'ComfyUI Image Generation')
          : demo
            ? t('排程驗證工作', 'Scheduler Demo Job')
            : t('文字推論', 'Text Inference');
      const built = buildJobPayload({
        model, defaultName, name, source, priority, prompt, systemPrompt, maxTokens, steps,
        sampling, comfyGen, slaClass, deadlineSeconds, preferredNodeId, fallbackModel,
      });
      if (!built.ok) {
        setError(payloadErrorText(built.error));
        setBusy(false);
        return;
      }
      const job = await api<Job>('/jobs', 'POST', built.payload);
      if (!demo && !isComfyWorkflow) recordModelUsage(preferredNodeId || null, model, job.id);
      await onCreated(job.id);
    } catch (err) {
      setError(apiErrorText(err, t('建立失敗，請稍後重試', 'Failed to create job, please try again')));
      setBusy(false);
    }
  }

  const activeLoadTags = formatLoadConfigSummary(lmStudioTarget?.resident?.load_config);
  const comfyModelKind: 'diffusion' | 'diffusion_gguf' | 'checkpoint' =
    selectedModelSpec?.model_type === 'diffusion_gguf' || model.toLowerCase().endsWith('.gguf')
      ? 'diffusion_gguf'
      : selectedModelSpec?.model_type === 'checkpoint'
        ? 'checkpoint'
        : 'diffusion';

  const renderModelOption = (m: Model) => {
    const uses = getUsageCount(null, m.id);
    const rtLabel = m.runtime === 'lmstudio' ? 'LM Studio'
      : m.runtime === 'ollama' ? 'Ollama'
      : m.runtime === 'vllm' ? 'vLLM'
      : m.runtime === 'llamacpp' ? 'llama.cpp'
      : m.runtime === 'mlx' ? 'MLX'
      : m.runtime === 'comfyui' ? 'ComfyUI'
      : 'Demo';
    const typeHint = m.runtime === 'comfyui' && m.id !== 'comfyui:workflow'
      ? (m.model_type === 'diffusion' ? ' [Diffusion]' : m.model_type === 'diffusion_gguf' ? ' [GGUF]' : m.model_type === 'checkpoint' ? ' [Ckpt]' : '')
      : '';
    return (
      <option key={m.id} value={m.id}>
        {isAnyFavorite(m.id) ? '★ ' : ''}{rtLabel} · {m.display_name || m.name}{typeHint}
        {uses > 0 ? t(` (${uses}次)`, ` (${uses}×)`) : ''}
        {m.available ? '' : t('（離線，可排隊）', ' (Offline, queueable)')}
      </option>
    );
  };

  return (
    <>
      <dialog
        ref={ref}
        className={`gcc-dialog gcc-create-dialog${!demo ? ' is-wide' : ''}`}
        aria-labelledby="create-title"
        onCancel={e => { if (busy) e.preventDefault(); else onClose(); }}
      >
        <form onSubmit={e => void submit(e)}>
          <div className="gcc-dialog-head">
            <span>{isComfy ? <Image size={18} /> : <Plus size={18} />}{t('新增工作', 'New Workload')}</span>
            <button type="button" className="gcc-icon-button" aria-label={t('關閉建立任務', 'Close create job dialog')} onClick={onClose} disabled={busy}><X size={21} /></button>
          </div>

          <div className="gcc-create-body">
            <h2 id="create-title">{isComfy ? t('建立 ComfyUI 推論任務', 'Create ComfyUI Generation Job') : t('建立推論任務', 'Create Inference Job')}</h2>
            <p className="gcc-create-description">
              {t('選擇 LM Studio、Ollama、vLLM、llama.cpp 或 ComfyUI 模型並調整參數，由中央排程引擎安排執行。', 'Select an LM Studio, Ollama, vLLM, llama.cpp, or ComfyUI model, tune parameters, and dispatch via the central scheduler.')}
            </p>

            {llmModels.length > 0 && comfyModels.length > 0 && (
              <div className="gcc-tri-toggle gcc-create-mode-tabs" role="tablist" aria-label={t('篩選推論類型', 'Filter workload type')}>
                <button type="button" role="tab" aria-selected={runtimeFilter === 'all'} className={`gcc-tri-btn${runtimeFilter === 'all' ? ' is-active' : ''}`} onClick={() => handleRuntimeFilter('all')} disabled={busy}>
                  {t('全部模型', 'All Models')} ({sortedModels.length})
                </button>
                <button type="button" role="tab" aria-selected={runtimeFilter === 'llm'} className={`gcc-tri-btn${runtimeFilter === 'llm' ? ' is-active' : ''}`} onClick={() => handleRuntimeFilter('llm')} disabled={busy}>
                  {t('文字推論 (LLM)', 'Text LLMs')} ({llmModels.length})
                </button>
                <button type="button" role="tab" aria-selected={runtimeFilter === 'comfyui'} className={`gcc-tri-btn${runtimeFilter === 'comfyui' ? ' is-active' : ''}`} onClick={() => handleRuntimeFilter('comfyui')} disabled={busy}>
                  <FlowArrow size={13} style={{ verticalAlign: '-2px', marginInlineEnd: 4 }} />
                  {t('影像生成 (ComfyUI)', 'Image Gen (ComfyUI)')} ({comfyModels.length})
                </button>
              </div>
            )}

            <label className="gcc-field">
              <span>{t('模型', 'Model')} <small>{t('必填', 'Required')}</small></span>
              <select value={model} onChange={e => setModel(e.target.value)} required disabled={busy}>
                <option value="" disabled>{t('選擇已安裝模型', 'Select an installed model')}</option>
                {runtimeFilter !== 'comfyui' && llmModels.length > 0 && (
                  <optgroup label={t('文字模型（LM Studio / Ollama / vLLM / llama.cpp）', 'Text LLMs (LM Studio / Ollama / vLLM / llama.cpp)')}>
                    {llmModels.map(renderModelOption)}
                  </optgroup>
                )}
                {runtimeFilter !== 'llm' && comfyModels.length > 0 && (
                  <optgroup label={t('影像生成（ComfyUI）', 'Image Generation (ComfyUI)')}>
                    {comfyModels.map(renderModelOption)}
                  </optgroup>
                )}
                {runtimeFilter === 'all' && demoModels.length > 0 && (
                  <optgroup label={t('模擬測試', 'Simulated')}>
                    {demoModels.map(renderModelOption)}
                  </optgroup>
                )}
              </select>
              <span className="gcc-field-help">
                {isComfy
                  ? isComfyWorkflow
                    ? t('貼上或匯入 ComfyUI API Format JSON 工作流，直接由中央排程執行。', 'Paste or import a ComfyUI API Format JSON workflow.')
                    : t('支援 Checkpoints、Diffusion Models 與 GGUF 模型，生成結果自動存為影像成品。', 'Supports Checkpoints, Diffusion Models, and GGUF; outputs are saved as image artifacts.')
                  : sortedModels.length
                    ? t('使用所選執行器上已安裝的模型。', 'Uses installed models from the selected runtime.')
                    : t('尚無模型。請確認 Agent 已連線，並在執行器中安裝模型。', 'No models found. Ensure the host agent is online with models installed.')}
              </span>
            </label>

            {isLmStudio && lmStudioTarget && (
              <div className="gcc-lms-inline-bar">
                <div className="gcc-lms-inline-info">
                  <span className={`gcc-model-dot${lmStudioTarget.resident ? ' is-loaded' : ''}`} style={{ marginBlockStart: 0 }} aria-hidden="true" />
                  <span>
                    <strong>LM Studio</strong> · {lmStudioTarget.node.name} ·{' '}
                    {lmStudioTarget.resident ? t('已載入', 'Loaded') : t('未預載（推論時自動載入）', 'Not preloaded')}
                  </span>
                  {activeLoadTags.length > 0 && (
                    <span className="gcc-load-cfg-tags">
                      {activeLoadTags.map(tag => <code key={tag}>{tag}</code>)}
                    </span>
                  )}
                </div>
                {onModelAction && (
                  <button type="button" className="gcc-button gcc-button--quiet gcc-btn-sm" disabled={busy} onClick={() => setLoadConfigOpen(true)}>
                    <SlidersHorizontal size={14} />{t('載入參數', 'Load Config')}
                  </button>
                )}
              </div>
            )}

            {isComfy && comfyTarget?.node && (
              <div className="gcc-lms-inline-bar">
                <div className="gcc-lms-inline-info">
                  <span className={`gcc-model-dot${comfyTarget.isActive ? ' is-loaded' : ''}`} style={{ marginBlockStart: 0 }} aria-hidden="true" />
                  <span>
                    <strong>ComfyUI</strong> · {comfyTarget.node.name} ·{' '}
                    {isComfyWorkflow
                      ? t('自訂工作流模式', 'Custom Workflow Mode')
                      : comfyTarget.isActive
                        ? t('已常駐快取', 'Cached in VRAM')
                        : t('推論時自動載入', 'Loads on demand')}
                  </span>
                </div>
                {onModelAction && comfyTarget.canControl && !isComfyWorkflow && model !== 'comfyui:auto' && (
                  <button type="button" className="gcc-button gcc-button--quiet gcc-btn-sm" disabled={busy} onClick={() => setComfyLoadOpen(true)}>
                    <SlidersHorizontal size={14} />{t('預載參數', 'Preload Config')}
                  </button>
                )}
              </div>
            )}

            {/* ================= COMFYUI CUSTOM WORKFLOW ================= */}
            {isComfy && isComfyWorkflow && <CreateJobComfyWorkflowFields comfy={comfy} busy={busy} />}

            {/* ================= COMFYUI TXT2IMG / IMG2IMG ================= */}
            {isComfy && !isComfyWorkflow && (
              <CreateJobComfyFields
                comfy={comfy}
                comfyTarget={comfyTarget}
                comfyModelKind={comfyModelKind}
                isComfySplitDiffusion={isComfySplitDiffusion}
                prompt={prompt}
                setPrompt={setPrompt}
                setPromptTouched={setPromptTouched}
                promptError={promptError}
                busy={busy}
              />
            )}

            {/* ================= LLM (LM STUDIO / OLLAMA / VLLM / LLAMA.CPP) ================= */}
            {!demo && !isComfy && (
              <CreateJobLlmFields
                samplingForm={samplingForm}
                isLmStudio={isLmStudio}
                isOllama={isOllama}
                systemPrompt={systemPrompt}
                setSystemPrompt={setSystemPrompt}
                prompt={prompt}
                setPrompt={setPrompt}
                setPromptTouched={setPromptTouched}
                promptError={promptError}
                maxTokens={maxTokens}
                setMaxTokens={setMaxTokens}
                resetLlmParams={resetLlmParams}
                busy={busy}
              />
            )}

            {demo && (
              <label className="gcc-field gcc-token-field">
                <span>{t('模擬步數', 'Simulated Steps')}</span>
                <input type="number" min={5} max={120} value={steps} onChange={e => setSteps(e.target.value)} required disabled={busy} />
                <span className="gcc-field-help">{t('每一步約 0.5 秒，不執行 AI 推論。', 'Each step takes ~0.5s with no AI inference.')}</span>
              </label>
            )}

            <CreateJobSchedulingFields
              name={name} setName={setName} source={source} setSource={setSource} priority={priority} setPriority={setPriority}
              slaClass={slaClass} setSlaClass={setSlaClass} deadlineSeconds={deadlineSeconds} setDeadlineSeconds={setDeadlineSeconds}
              preferredNodeId={preferredNodeId} setPreferredNodeId={setPreferredNodeId} fallbackModel={fallbackModel} setFallbackModel={setFallbackModel}
              nodes={nodes} llmModels={llmModels} model={model} isComfy={isComfy} busy={busy}
            />

            {error && <div className="gcc-alert" role="alert"><WarningCircle size={19} /><p>{error}</p></div>}
          </div>

          <div className="gcc-create-actions">
            <span><Lightning size={16} />{demo ? t('模擬執行', 'Simulated Execution') : isComfy ? t('ComfyUI 真實影像生成', 'ComfyUI Real Image Generation') : t('真實推論', 'Real Inference')}</span>
            <div>
              <button type="button" className="gcc-button" onClick={onClose} disabled={busy}>{t('取消', 'Cancel')}</button>
              <button type="submit" className="gcc-button gcc-button--primary" disabled={busy || !model}>
                {busy ? <CircleNotch size={17} className="gcc-spin" /> : isComfy ? <Image size={17} /> : <Plus size={17} />}
                {busy ? t('提交中', 'Submitting…') : isComfy ? t('開始生成', 'Start Generation') : t('開始推論', 'Start Inference')}
              </button>
            </div>
          </div>
        </form>
      </dialog>

      {loadConfigOpen && lmStudioTarget && onModelAction && (
        <LmStudioLoadDialog
          node={lmStudioTarget.node}
          modelId={model}
          displayName={modelDisplayName(lmStudioTarget.node, model, selectedModelSpec?.display_name || modelShortName)}
          resident={lmStudioTarget.resident}
          maxContextLength={lmStudioTarget.maxCtx}
          busy={busy}
          onClose={() => setLoadConfigOpen(false)}
          onApply={(gpuIndices, replace, cfg) => {
            onModelAction(lmStudioTarget.node, model, 'load', gpuIndices, replace, cfg);
          }}
        />
      )}

      {comfyLoadOpen && comfyTarget?.node && onModelAction && (
        <ComfyLoadDialog
          node={comfyTarget.node}
          modelId={model}
          displayName={modelDisplayName(comfyTarget.node, model, selectedModelSpec?.display_name || modelShortName)}
          modelKind={comfyModelKind}
          shouldReplaceDefault={comfyTarget.activeCount > 0}
          busy={busy}
          onClose={() => setComfyLoadOpen(false)}
          onApply={(gpuIndices, replace, opts) => {
            onModelAction(comfyTarget.node!, model, 'load', gpuIndices, replace, null, opts);
          }}
        />
      )}
    </>
  );
}
