import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowCounterClockwise, CircleNotch, FlowArrow, Image, Lightning, Plus, Shuffle, SlidersHorizontal, Sparkle, UploadSimple, WarningCircle, X,
} from '@phosphor-icons/react';
import {
  api, modelDisplayName, recordModelUsage, useFavoriteModels, useModelMemory,
  type ComfyLoadOptions, type Job, type LmStudioLoadConfig, type LoadedModel, type Model, type Node, type SlaClass,
} from '../api';
import { useI18n } from '../i18n';
import { COMFY_CLIP_TYPES, COMFY_WEIGHT_DTYPES, ComfyLoadDialog } from './ComfyLoadDialog';
import { formatLoadConfigSummary, LmStudioLoadDialog } from './LmStudioLoadDialog';

type ReasoningEffort = '' | 'off' | 'low' | 'medium' | 'high';
type OllamaThink = '' | 'on' | 'off';

interface SamplingState {
  temperature: string;
  topP: string;
  topK: string;
  minP: string;
  repeatPenalty: string;
  presencePenalty: string;
  frequencyPenalty: string;
  seed: string;
  stop: string;
  numCtx: string;
  reasoningEffort: ReasoningEffort;
  think: OllamaThink;
}

interface ComfyGenState {
  negativePrompt: string;
  width: string;
  height: string;
  steps: string;
  cfg: string;
  samplerName: string;
  scheduler: string;
  denoise: string;
  batchSize: string;
  seed: string;
  weightDtype: NonNullable<ComfyLoadOptions['weight_dtype']>;
  clipName: string;
  clipType: string;
  vaeName: string;
  loraName: string;
  loraStrengthModel: string;
  loraStrengthClip: string;
  gpuIndex: string;
  inputImage: string;
  inputImageName: string;
  workflowJson: string;
  overridesJson: string;
}

const EMPTY_SAMPLING: SamplingState = {
  temperature: '',
  topP: '',
  topK: '',
  minP: '',
  repeatPenalty: '',
  presencePenalty: '',
  frequencyPenalty: '',
  seed: '',
  stop: '',
  numCtx: '',
  reasoningEffort: '',
  think: '',
};

const DEFAULT_COMFY: ComfyGenState = {
  negativePrompt: '',
  width: '1024',
  height: '1024',
  steps: '20',
  cfg: '7.0',
  samplerName: 'euler',
  scheduler: 'normal',
  denoise: '1.0',
  batchSize: '1',
  seed: '',
  weightDtype: 'default',
  clipName: '',
  clipType: '',
  vaeName: '',
  loraName: '',
  loraStrengthModel: '0.8',
  loraStrengthClip: '0.8',
  gpuIndex: '',
  inputImage: '',
  inputImageName: '',
  workflowJson: '',
  overridesJson: '',
};

const LLM_PRESETS: { id: string; zh: string; en: string; descZh: string; descEn: string; values: Partial<SamplingState> }[] = [
  {
    id: 'default',
    zh: '模型預設',
    en: 'Default',
    descZh: '不覆寫取樣參數，依模型原生設定執行',
    descEn: 'Use the model runtime defaults',
    values: { temperature: '', topP: '', topK: '', minP: '', repeatPenalty: '', presencePenalty: '', frequencyPenalty: '' },
  },
  {
    id: 'precise',
    zh: '精準 / 程式',
    en: 'Precise',
    descZh: '低溫度、高確定性，適合程式碼與結構化任務',
    descEn: 'Low temperature for coding and structured answers',
    values: { temperature: '0.2', topP: '0.9', topK: '40', minP: '0.05', repeatPenalty: '1.05', presencePenalty: '', frequencyPenalty: '' },
  },
  {
    id: 'balanced',
    zh: '平衡對話',
    en: 'Balanced',
    descZh: 'LM Studio 常用預設，兼顧流暢度與準確度',
    descEn: 'Standard LM Studio balance of quality and variety',
    values: { temperature: '0.7', topP: '0.95', topK: '40', minP: '0.05', repeatPenalty: '1.1', presencePenalty: '', frequencyPenalty: '' },
  },
  {
    id: 'creative',
    zh: '創意發想',
    en: 'Creative',
    descZh: '提高溫度與候選詞範圍，適合寫作與腦力激盪',
    descEn: 'Higher temperature for creative writing & brainstorming',
    values: { temperature: '1.1', topP: '0.95', topK: '80', minP: '0.05', repeatPenalty: '1.15', presencePenalty: '0.2', frequencyPenalty: '0.1' },
  },
];

const COMFY_PRESETS: { id: string; zh: string; en: string; values: Partial<ComfyGenState> }[] = [
  { id: 'standard', zh: '標準平衡', en: 'Standard', values: { steps: '20', cfg: '7.0', samplerName: 'euler', scheduler: 'normal', width: '1024', height: '1024' } },
  { id: 'turbo', zh: 'Turbo 4步', en: 'Turbo 4-step', values: { steps: '4', cfg: '1.0', samplerName: 'euler', scheduler: 'simple', width: '1024', height: '1024' } },
  { id: 'quality', zh: '高精細 30步', en: 'High Detail', values: { steps: '30', cfg: '6.5', samplerName: 'dpmpp_2m', scheduler: 'karras', width: '1024', height: '1024' } },
  { id: 'landscape', zh: '16:9 橫幅', en: '16:9 Wide', values: { width: '1280', height: '720' } },
  { id: 'portrait', zh: '9:16 直幅', en: '9:16 Tall', values: { width: '720', height: '1280' } },
];

const COMFY_SAMPLERS = [
  'euler', 'euler_ancestral', 'euler_cfg_pp', 'heun', 'heunpp2',
  'dpm_2', 'dpm_2_ancestral', 'dpmpp_2s_ancestral', 'dpmpp_sde',
  'dpmpp_2m', 'dpmpp_2m_sde', 'dpmpp_3m_sde', 'lcm', 'uni_pc',
  'res_multistep', 'ddim', 'deis',
];

const COMFY_SCHEDULERS = [
  'normal', 'karras', 'exponential', 'sgm_uniform', 'simple', 'ddim_uniform', 'beta',
];

const COMFY_RES_PRESETS: [number, number, string][] = [
  [512, 512, '512²'],
  [768, 768, '768²'],
  [1024, 1024, '1024²'],
  [1280, 720, '1280×720'],
  [720, 1280, '720×1280'],
];

const COMFY_STEP_PRESETS = [4, 8, 20, 30, 50];
const MAX_TOKEN_PRESETS = [256, 512, 1024, 2048, 4096, 8192];
const CTX_PRESETS = [2048, 4096, 8192, 16384, 32768];

function parseOptionalNumber(raw: string): number | undefined {
  const trimmed = raw.trim();
  if (!trimmed) return undefined;
  const num = Number(trimmed);
  return Number.isFinite(num) ? num : undefined;
}

function parseOptionalInt(raw: string): number | undefined {
  const num = parseOptionalNumber(raw);
  return num !== undefined ? Math.round(num) : undefined;
}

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
  const { t, translateApiText } = useI18n();
  const { isAnyFavorite } = useFavoriteModels();
  const { getUsageCount } = useModelMemory();

  const sortedModels = useMemo(() => [...models].sort((a, b) => {
    const favDiff = Number(isAnyFavorite(b.id)) - Number(isAnyFavorite(a.id));
    if (favDiff !== 0) return favDiff;
    const useDiff = getUsageCount(null, b.id) - getUsageCount(null, a.id);
    if (useDiff !== 0) return useDiff;
    return Number(b.available) - Number(a.available);
  }), [getUsageCount, isAnyFavorite, models]);

  const llmModels = useMemo(() => sortedModels.filter(m => m.runtime === 'lmstudio' || m.runtime === 'ollama' || m.runtime === 'mlx' || m.runtime === 'vllm' || m.runtime === 'llamacpp'), [sortedModels]);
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
  const [sampling, setSampling] = useState<SamplingState>(EMPTY_SAMPLING);
  const [comfyGen, setComfyGen] = useState<ComfyGenState>(DEFAULT_COMFY);
  const [activePreset, setActivePreset] = useState<string>('default');
  const [activeComfyPreset, setActiveComfyPreset] = useState<string>('standard');
  const [priority, setPriority] = useState('0');
  const [slaClass, setSlaClass] = useState<SlaClass | ''>('');
  const [deadlineSeconds, setDeadlineSeconds] = useState('');
  const [preferredNodeId, setPreferredNodeId] = useState('');
  const [fallbackModel, setFallbackModel] = useState('');
  const [steps, setSteps] = useState('20');
  const [promptTouched, setPromptTouched] = useState(false);
  const [loadConfigOpen, setLoadConfigOpen] = useState(false);
  const [comfyLoadOpen, setComfyLoadOpen] = useState(false);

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
  const isLlm = isLmStudio || isOllama || model.startsWith('mlx:') || isVllm || isLlamaCpp;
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

  // Locate matching online LM Studio host
  const lmStudioTarget = useMemo((): { node: Node; resident: LoadedModel | null; maxCtx: number | null } | null => {
    if (!isLmStudio) return null;
    const candidateNodes = nodes.filter(
      n => n.mode === 'host'
        && n.status === 'online'
        && !n.maintenance
        && n.capabilities.includes('lmstudio.model_control')
        && (
          (n.model_catalog || []).some(c => c.id === model)
          || (n.metrics.lmstudio?.loaded_models || []).some(r => r.name === modelShortName)
        )
    );
    if (!candidateNodes.length) return null;
    const preferred = preferredNodeId ? candidateNodes.find(n => n.id === preferredNodeId) : null;
    const loadedHost = candidateNodes.find(n => (n.metrics.lmstudio?.loaded_models || []).some(r => r.name === modelShortName));
    const chosen = preferred || loadedHost || candidateNodes[0];
    const resident = (chosen.metrics.lmstudio?.loaded_models || []).find(r => r.name === modelShortName) || null;
    const catalogSpec = (chosen.model_catalog || []).find(c => c.id === model);
    return {
      node: chosen,
      resident,
      maxCtx: catalogSpec?.max_context_length ?? selectedModelSpec?.max_context_length ?? null,
    };
  }, [isLmStudio, model, modelShortName, nodes, preferredNodeId, selectedModelSpec]);

  // Locate matching online ComfyUI host + available CLIP / VAE / LoRA files
  const comfyTarget = useMemo(() => {
    if (!isComfy) return null;
    const candidateNodes = nodes.filter(
      n => n.mode === 'host'
        && n.metrics.comfyui?.status === 'online'
        && (
          isComfyWorkflow
          || model === 'comfyui:auto'
          || (n.model_catalog || []).some(c => c.id === model)
        )
    );
    const chosen = (preferredNodeId ? candidateNodes.find(n => n.id === preferredNodeId) : null) || candidateNodes[0] || null;
    const groups = chosen?.metrics.comfyui?.model_groups || [];
    const filesOf = (folders: string[]) => {
      const seen = new Set<string>();
      const out: string[] = [];
      for (const g of groups) {
        if (!folders.includes(g.folder) || g.status !== 'online') continue;
        for (const f of g.files || []) {
          if (!seen.has(f)) {
            seen.add(f);
            out.push(f);
          }
        }
      }
      return out;
    };
    const activeModels = chosen?.metrics.comfyui?.active_models || [];
    const isActive = activeModels.some(m => m.name === modelShortName);
    const gpus = (chosen?.metrics.gpus || []).filter((g): g is typeof g & { index: number } => typeof g.index === 'number');
    const canPickGpu = gpus.length > 1 && chosen?.metrics.comfyui?.gpu_placement_supported !== false;
    return {
      node: chosen,
      isActive,
      activeCount: activeModels.length,
      canControl: !!chosen && chosen.status === 'online' && !chosen.maintenance && chosen.capabilities.includes('comfyui.model_control'),
      clips: filesOf(['text_encoders', 'clip']),
      vaes: filesOf(['vae']),
      loras: filesOf(['loras']),
      gpus,
      canPickGpu,
    };
  }, [isComfy, isComfyWorkflow, model, modelShortName, nodes, preferredNodeId]);

  const updateSampling = <K extends keyof SamplingState>(key: K, value: SamplingState[K]) => {
    setSampling(prev => ({ ...prev, [key]: value }));
    if (key !== 'seed' && key !== 'stop' && key !== 'numCtx' && key !== 'reasoningEffort' && key !== 'think') {
      setActivePreset('custom');
    }
  };

  const updateComfy = <K extends keyof ComfyGenState>(key: K, value: ComfyGenState[K]) => {
    setComfyGen(prev => ({ ...prev, [key]: value }));
    if (['steps', 'cfg', 'samplerName', 'scheduler', 'width', 'height'].includes(key)) {
      setActiveComfyPreset('custom');
    }
  };

  const applyLlmPreset = (presetId: string) => {
    const found = LLM_PRESETS.find(p => p.id === presetId);
    if (!found) return;
    setSampling(prev => ({ ...prev, ...found.values }));
    setActivePreset(presetId);
  };

  const applyComfyPreset = (presetId: string) => {
    const found = COMFY_PRESETS.find(p => p.id === presetId);
    if (!found) return;
    setComfyGen(prev => ({ ...prev, ...found.values }));
    setActiveComfyPreset(presetId);
  };

  const resetLlmParams = () => {
    setSampling(EMPTY_SAMPLING);
    setSystemPrompt('');
    setMaxTokens('512');
    setActivePreset('default');
  };

  const resetComfyParams = () => {
    setComfyGen(DEFAULT_COMFY);
    setActiveComfyPreset('standard');
  };

  const handleInputImageFile = (file: File | null) => {
    if (!file) {
      setComfyGen(prev => ({ ...prev, inputImage: '', inputImageName: '', denoise: '1.0' }));
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        setComfyGen(prev => ({
          ...prev,
          inputImage: reader.result as string,
          inputImageName: file.name,
          denoise: prev.denoise === '1.0' ? '0.75' : prev.denoise,
        }));
      }
    };
    reader.readAsDataURL(file);
  };

  const handleWorkflowFile = (file: File | null) => {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        setComfyGen(prev => ({ ...prev, workflowJson: reader.result as string }));
      }
    };
    reader.readAsText(file);
  };

  const advancedSamplingCount = useMemo(() => {
    let count = 0;
    if (sampling.topK.trim()) count++;
    if (sampling.minP.trim()) count++;
    if (sampling.repeatPenalty.trim()) count++;
    if (sampling.presencePenalty.trim()) count++;
    if (sampling.frequencyPenalty.trim()) count++;
    if (sampling.numCtx.trim()) count++;
    if (sampling.seed.trim()) count++;
    if (sampling.stop.trim()) count++;
    return count;
  }, [sampling]);

  const comfyAdvancedCount = useMemo(() => {
    let count = 0;
    if (comfyGen.weightDtype !== 'default') count++;
    if (comfyGen.clipName) count++;
    if (comfyGen.clipType) count++;
    if (comfyGen.vaeName) count++;
    if (comfyGen.loraName) count++;
    if (comfyGen.gpuIndex !== '') count++;
    if (comfyGen.inputImage) count++;
    if (comfyGen.denoise !== '1.0') count++;
    return count;
  }, [comfyGen]);

  const promptError = !demo && !isComfyWorkflow && promptTouched && !prompt.trim()
    ? t('請輸入提示詞，模型才能開始生成。', 'Enter a prompt so the model can start generating.')
    : '';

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

      const payload: Record<string, unknown> = {
        name: name.trim() || defaultName,
        source: source.trim() || 'console',
        model,
        priority: Number(priority),
      };

      if (isComfy) {
        if (isComfyWorkflow) {
          let parsedWf: unknown;
          try {
            parsedWf = JSON.parse(comfyGen.workflowJson);
          } catch {
            setError(t('Workflow JSON 格式錯誤，請匯入 ComfyUI API Format JSON。', 'Invalid Workflow JSON. Export using ComfyUI API Format.'));
            setBusy(false);
            return;
          }
          if (!parsedWf || typeof parsedWf !== 'object' || Array.isArray(parsedWf) || Object.keys(parsedWf as object).length === 0) {
            setError(t('請輸入非空的 ComfyUI Workflow JSON 物件。', 'Provide a non-empty ComfyUI Workflow JSON object.'));
            setBusy(false);
            return;
          }
          payload.task_type = 'comfy_workflow';
          payload.workflow = parsedWf;
          if (comfyGen.overridesJson.trim()) {
            try {
              const parsedOv = JSON.parse(comfyGen.overridesJson);
              if (parsedOv && typeof parsedOv === 'object' && !Array.isArray(parsedOv)) {
                payload.overrides = parsedOv;
              }
            } catch {
              setError(t('Overrides JSON 格式錯誤。', 'Invalid Overrides JSON.'));
              setBusy(false);
              return;
            }
          }
          payload.steps = 20;
          payload.prompt = prompt.trim();
        } else {
          payload.task_type = 'image_generate';
          payload.prompt = prompt.trim();
          if (comfyGen.negativePrompt.trim()) payload.negative_prompt = comfyGen.negativePrompt.trim();
          payload.width = parseOptionalInt(comfyGen.width) ?? 1024;
          payload.height = parseOptionalInt(comfyGen.height) ?? 1024;
          payload.steps = Math.max(1, Math.min(150, parseOptionalInt(comfyGen.steps) ?? 20));
          payload.cfg = parseOptionalNumber(comfyGen.cfg) ?? 7.0;
          payload.sampler_name = comfyGen.samplerName || 'euler';
          payload.scheduler = comfyGen.scheduler || 'normal';
          payload.batch_size = Math.max(1, Math.min(8, parseOptionalInt(comfyGen.batchSize) ?? 1));
          const denoiseVal = parseOptionalNumber(comfyGen.denoise);
          if (denoiseVal !== undefined) payload.denoise = denoiseVal;
          const seedVal = parseOptionalInt(comfyGen.seed);
          if (seedVal !== undefined && seedVal >= 0) payload.seed = seedVal;
          if (comfyGen.weightDtype && comfyGen.weightDtype !== 'default') payload.weight_dtype = comfyGen.weightDtype;
          if (comfyGen.clipName) payload.clip_name = comfyGen.clipName;
          if (comfyGen.clipType) payload.clip_type = comfyGen.clipType;
          if (comfyGen.vaeName) payload.vae_name = comfyGen.vaeName;
          if (comfyGen.loraName) {
            payload.lora_name = comfyGen.loraName;
            const sm = parseOptionalNumber(comfyGen.loraStrengthModel);
            const sc = parseOptionalNumber(comfyGen.loraStrengthClip);
            if (sm !== undefined) payload.lora_strength_model = sm;
            if (sc !== undefined) payload.lora_strength_clip = sc;
          }
          if (comfyGen.gpuIndex !== '') {
            const gIdx = parseOptionalInt(comfyGen.gpuIndex);
            if (gIdx !== undefined && gIdx >= 0) payload.gpu_index = gIdx;
          }
          if (comfyGen.inputImage) payload.input_image = comfyGen.inputImage;
        }
      } else if (demo) {
        payload.prompt = '';
        payload.max_tokens = 256;
        payload.steps = Number(steps);
      } else {
        payload.prompt = prompt;
        payload.max_tokens = Math.max(1, Math.min(32768, Number(maxTokens) || 512));
        payload.steps = 20;
        if (systemPrompt.trim()) payload.system_prompt = systemPrompt.trim();
        const temp = parseOptionalNumber(sampling.temperature);
        if (temp !== undefined) payload.temperature = temp;
        const topP = parseOptionalNumber(sampling.topP);
        if (topP !== undefined) payload.top_p = topP;
        const topK = parseOptionalInt(sampling.topK);
        if (topK !== undefined) payload.top_k = topK;
        const minP = parseOptionalNumber(sampling.minP);
        if (minP !== undefined) payload.min_p = minP;
        const rep = parseOptionalNumber(sampling.repeatPenalty);
        if (rep !== undefined) payload.repeat_penalty = rep;
        const pres = parseOptionalNumber(sampling.presencePenalty);
        if (pres !== undefined) payload.presence_penalty = pres;
        const freq = parseOptionalNumber(sampling.frequencyPenalty);
        if (freq !== undefined) payload.frequency_penalty = freq;
        const seedVal = parseOptionalInt(sampling.seed);
        if (seedVal !== undefined && seedVal >= 0) payload.seed = seedVal;
        const numCtxVal = parseOptionalInt(sampling.numCtx);
        if (numCtxVal !== undefined && numCtxVal >= 256) payload.num_ctx = numCtxVal;
        if (sampling.stop.trim()) {
          const stopList = sampling.stop
            .split(/[\n,]+/)
            .map(s => s.trim())
            .filter(Boolean)
            .slice(0, 16);
          if (stopList.length) payload.stop = stopList;
        }
        if (isLmStudio && sampling.reasoningEffort) {
          payload.reasoning_effort = sampling.reasoningEffort;
        }
        if (isOllama && sampling.think) {
          payload.think = sampling.think === 'on';
        }
      }

      if (slaClass) payload.sla_class = slaClass;
      if (deadlineSeconds.trim()) payload.deadline_seconds = Number(deadlineSeconds);
      if (preferredNodeId) payload.preferred_node_id = preferredNodeId;
      if (!isComfy && fallbackModel && fallbackModel !== model) payload.fallback_models = [fallbackModel];

      const job = await api<Job>('/jobs', 'POST', payload);
      if (!demo && !isComfyWorkflow) recordModelUsage(preferredNodeId || null, model, job.id);
      await onCreated(job.id);
    } catch (err) {
      setError(err instanceof Error ? translateApiText(err.message) : t('建立失敗，請稍後重試', 'Failed to create job, please try again'));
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
      : m.runtime === 'mlx' ? 'MLX'
      : m.runtime === 'vllm' ? 'vLLM'
      : m.runtime === 'llamacpp' ? 'llama.cpp'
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
              {t('選擇 LM Studio、Ollama、vLLM、MLX、llama.cpp 或 ComfyUI 模型並調整參數，由中央排程引擎安排執行。', 'Select an LM Studio, Ollama, vLLM, MLX, llama.cpp, or ComfyUI model, tune parameters, and dispatch via the central scheduler.')}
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
                  <optgroup label={t('文字模型（LM Studio / Ollama / vLLM / MLX / llama.cpp）', 'Text LLMs (LM Studio / Ollama / vLLM / MLX / llama.cpp)')}>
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
            {isComfy && isComfyWorkflow && (
              <div className="gcc-param-panel">
                <div className="gcc-param-panel-head">
                  <div>
                    <h3><FlowArrow size={15} />{t('ComfyUI API Workflow JSON', 'ComfyUI API Workflow JSON')}</h3>
                    <p>{t('請使用 ComfyUI 的「Export (API)」格式貼上或匯入 JSON 檔案。', 'Paste or import a workflow exported in ComfyUI API Format.')}</p>
                  </div>
                  <label className="gcc-button gcc-button--quiet gcc-btn-sm gcc-file-btn">
                    <UploadSimple size={14} />{t('匯入 JSON', 'Import JSON')}
                    <input type="file" accept=".json,application/json" hidden disabled={busy} onChange={e => handleWorkflowFile(e.target.files?.[0] || null)} />
                  </label>
                </div>
                <label className="gcc-field" style={{ marginBlock: 0 }}>
                  <span>{t('Workflow JSON', 'Workflow JSON')} <small>{t('必填', 'Required')}</small></span>
                  <textarea
                    name="workflow"
                    rows={8}
                    className="gcc-mono-textarea"
                    value={comfyGen.workflowJson}
                    onChange={e => updateComfy('workflowJson', e.target.value)}
                    required
                    disabled={busy}
                    placeholder={'{\n  "6": { "class_type": "KSampler", "inputs": { "seed": 42, "steps": 20, ... } }\n}'}
                  />
                </label>
                <label className="gcc-field" style={{ marginBlock: 0 }}>
                  <span>{t('節點參數覆寫 (Overrides JSON)', 'Node Overrides JSON')} <small>{t('選填', 'Optional')}</small></span>
                  <textarea
                    name="overrides"
                    rows={3}
                    className="gcc-mono-textarea"
                    value={comfyGen.overridesJson}
                    onChange={e => updateComfy('overridesJson', e.target.value)}
                    disabled={busy}
                    placeholder={'{"6": {"seed": 12345, "steps": 25, "cfg": 6.5}}'}
                  />
                </label>
              </div>
            )}

            {/* ================= COMFYUI TXT2IMG / IMG2IMG ================= */}
            {isComfy && !isComfyWorkflow && (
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
            )}

            {/* ================= LLM (LM STUDIO / OLLAMA / VLLM / LLAMA.CPP) ================= */}
            {!demo && !isComfy && (
              <>
                <label className="gcc-field">
                  <span>{t('系統提示詞 (System Prompt)', 'System Prompt')} <small>{t('選填', 'Optional')}</small></span>
                  <textarea
                    name="system_prompt"
                    rows={2}
                    value={systemPrompt}
                    onChange={e => setSystemPrompt(e.target.value)}
                    disabled={busy}
                    maxLength={16000}
                    placeholder={t('例如：你是一位專業的工程助手，請用條列式繁體中文回覆。', 'e.g. You are a concise technical assistant.')}
                  />
                </label>

                <label className="gcc-field">
                  <span>{t('提示詞', 'Prompt')} <small>{t('必填', 'Required')}</small></span>
                  <textarea
                    name="prompt"
                    rows={5}
                    value={prompt}
                    onChange={e => setPrompt(e.target.value)}
                    onBlur={() => setPromptTouched(true)}
                    autoFocus
                    required
                    aria-invalid={!!promptError}
                    aria-describedby="prompt-help"
                    maxLength={32000}
                    placeholder={t('例如：請用三點說明 GPU 排程的用途。', 'e.g. Summarize the benefits of centralized GPU scheduling in 3 bullet points.')}
                  />
                  <span id="prompt-help" className={`gcc-field-help${promptError ? ' is-error' : ''}`}>
                    {promptError || t('文字會逐步顯示在任務詳情中。', 'Generated text streams live in the job details panel.')}
                  </span>
                </label>

                <section className="gcc-param-panel" aria-label={t('模型推論參數', 'Model Inference Parameters')}>
                  <div className="gcc-param-panel-head">
                    <div>
                      <h3><SlidersHorizontal size={15} />{t('模型推論參數', 'Model Parameters')}</h3>
                      <p>{t('相容 LM Studio / Ollama / vLLM / MLX / llama.cpp 取樣控制，未設定項目使用模型預設值。', 'Sampling controls for LM Studio, Ollama, vLLM, and llama.cpp. Blank fields use runtime defaults.')}</p>
                    </div>
                    <button type="button" className="gcc-button gcc-button--quiet gcc-btn-sm" onClick={resetLlmParams} disabled={busy}>
                      <ArrowCounterClockwise size={14} />{t('重設', 'Reset')}
                    </button>
                  </div>

                  <div className="gcc-param-presets" role="group" aria-label={t('參數快速預設', 'Parameter presets')}>
                    {LLM_PRESETS.map(p => (
                      <button
                        key={p.id}
                        type="button"
                        className={`gcc-preset-btn${activePreset === p.id ? ' is-active' : ''}`}
                        title={t(p.descZh, p.descEn)}
                        disabled={busy}
                        onClick={() => applyLlmPreset(p.id)}
                      >
                        {p.id !== 'default' && <Sparkle size={13} />}
                        {t(p.zh, p.en)}
                      </button>
                    ))}
                  </div>

                  <div className="gcc-param-grid">
                    <div className="gcc-param-control">
                      <div className="gcc-param-head">
                        <span>{t('溫度 (Temperature)', 'Temperature')}</span>
                        <span className="gcc-param-val-wrap">
                          <strong className="gcc-param-val">{sampling.temperature || t('預設', 'Default')}</strong>
                          {sampling.temperature && (
                            <button type="button" className="gcc-param-clear" aria-label={t('清除溫度設定', 'Clear temperature')} onClick={() => updateSampling('temperature', '')} disabled={busy}><X size={12} /></button>
                          )}
                        </span>
                      </div>
                      <div className="gcc-range-row">
                        <input type="range" min={0} max={2} step={0.05} value={sampling.temperature === '' ? 0.7 : Number(sampling.temperature)} onChange={e => updateSampling('temperature', e.target.value)} disabled={busy} />
                        <input type="number" min={0} max={2} step={0.05} placeholder={t('預設', 'Auto')} value={sampling.temperature} onChange={e => updateSampling('temperature', e.target.value)} disabled={busy} className="gcc-param-num" />
                      </div>
                    </div>

                    <div className="gcc-param-control">
                      <div className="gcc-param-head">
                        <span>Top P</span>
                        <span className="gcc-param-val-wrap">
                          <strong className="gcc-param-val">{sampling.topP || t('預設', 'Default')}</strong>
                          {sampling.topP && (
                            <button type="button" className="gcc-param-clear" aria-label={t('清除 Top P 設定', 'Clear Top P')} onClick={() => updateSampling('topP', '')} disabled={busy}><X size={12} /></button>
                          )}
                        </span>
                      </div>
                      <div className="gcc-range-row">
                        <input type="range" min={0} max={1} step={0.01} value={sampling.topP === '' ? 0.95 : Number(sampling.topP)} onChange={e => updateSampling('topP', e.target.value)} disabled={busy} />
                        <input type="number" min={0} max={1} step={0.01} placeholder={t('預設', 'Auto')} value={sampling.topP} onChange={e => updateSampling('topP', e.target.value)} disabled={busy} className="gcc-param-num" />
                      </div>
                    </div>

                    <div className="gcc-param-control">
                      <div className="gcc-param-head">
                        <span>{t('最大輸出 Tokens', 'Max Output Tokens')}</span>
                        <strong className="gcc-param-val">{maxTokens}</strong>
                      </div>
                      <div className="gcc-range-row">
                        <input type="range" min={64} max={8192} step={64} value={Math.min(8192, Math.max(64, Number(maxTokens) || 512))} onChange={e => setMaxTokens(e.target.value)} disabled={busy} />
                        <input type="number" min={1} max={32768} value={maxTokens} onChange={e => setMaxTokens(e.target.value)} required disabled={busy} className="gcc-param-num" />
                      </div>
                      <div className="gcc-chip-row">
                        {MAX_TOKEN_PRESETS.map(v => (
                          <button key={v} type="button" className={`gcc-param-chip${Number(maxTokens) === v ? ' is-active' : ''}`} onClick={() => setMaxTokens(String(v))} disabled={busy}>
                            {v >= 1024 ? `${v / 1024}K` : v}
                          </button>
                        ))}
                      </div>
                    </div>

                    {isLmStudio && (
                      <div className="gcc-param-control">
                        <div className="gcc-param-head">
                          <span>{t('思考強度 (Reasoning Effort)', 'Reasoning Effort')}</span>
                          <small>{t('適用支援思考鏈的模型', 'For reasoning models')}</small>
                        </div>
                        <div className="gcc-tri-toggle" role="radiogroup" aria-label={t('思考強度', 'Reasoning Effort')}>
                          {([
                            { id: '', text: t('預設', 'Auto') },
                            { id: 'off', text: t('關閉', 'Off') },
                            { id: 'low', text: t('低', 'Low') },
                            { id: 'medium', text: t('中', 'Med') },
                            { id: 'high', text: t('高', 'High') },
                          ] as const).map(opt => (
                            <button key={opt.id || 'auto'} type="button" role="radio" aria-checked={sampling.reasoningEffort === opt.id} className={`gcc-tri-btn${sampling.reasoningEffort === opt.id ? ' is-active' : ''}`} disabled={busy} onClick={() => updateSampling('reasoningEffort', opt.id)}>{opt.text}</button>
                          ))}
                        </div>
                      </div>
                    )}

                    {isOllama && (
                      <div className="gcc-param-control">
                        <div className="gcc-param-head">
                          <span>{t('思考模式 (Think)', 'Thinking Mode')}</span>
                          <small>{t('適用支援思考鏈的 Ollama 模型', 'For Ollama reasoning models')}</small>
                        </div>
                        <div className="gcc-tri-toggle" role="radiogroup" aria-label={t('思考模式', 'Thinking Mode')}>
                          {([
                            { id: '', text: t('預設', 'Auto') },
                            { id: 'on', text: t('開啟', 'On') },
                            { id: 'off', text: t('關閉', 'Off') },
                          ] as const).map(opt => (
                            <button key={opt.id || 'auto'} type="button" role="radio" aria-checked={sampling.think === opt.id} className={`gcc-tri-btn${sampling.think === opt.id ? ' is-active' : ''}`} disabled={busy} onClick={() => updateSampling('think', opt.id)}>{opt.text}</button>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>

                  <details className="gcc-disclosure gcc-param-more">
                    <summary>
                      {t('進階取樣與上下文參數（Top K · Min P · Penalty · Seed · Stop）', 'Advanced Sampling & Context (Top K · Min P · Penalty · Seed · Stop)')}
                      {advancedSamplingCount > 0 && <b className="gcc-param-badge">{advancedSamplingCount}</b>}
                    </summary>
                    <div className="gcc-param-grid" style={{ paddingBlockStart: 8 }}>
                      <div className="gcc-param-control">
                        <div className="gcc-param-head">
                          <span>Top K</span>
                          <span className="gcc-param-val-wrap">
                            <strong className="gcc-param-val">{sampling.topK || t('預設', 'Default')}</strong>
                            {sampling.topK && <button type="button" className="gcc-param-clear" aria-label="Clear Top K" onClick={() => updateSampling('topK', '')} disabled={busy}><X size={12} /></button>}
                          </span>
                        </div>
                        <div className="gcc-range-row">
                          <input type="range" min={0} max={200} step={1} value={sampling.topK === '' ? 40 : Number(sampling.topK)} onChange={e => updateSampling('topK', e.target.value)} disabled={busy} />
                          <input type="number" min={0} max={500} step={1} placeholder={t('預設', 'Auto')} value={sampling.topK} onChange={e => updateSampling('topK', e.target.value)} disabled={busy} className="gcc-param-num" />
                        </div>
                      </div>

                      <div className="gcc-param-control">
                        <div className="gcc-param-head">
                          <span>Min P</span>
                          <span className="gcc-param-val-wrap">
                            <strong className="gcc-param-val">{sampling.minP || t('預設', 'Default')}</strong>
                            {sampling.minP && <button type="button" className="gcc-param-clear" aria-label="Clear Min P" onClick={() => updateSampling('minP', '')} disabled={busy}><X size={12} /></button>}
                          </span>
                        </div>
                        <div className="gcc-range-row">
                          <input type="range" min={0} max={1} step={0.01} value={sampling.minP === '' ? 0.05 : Number(sampling.minP)} onChange={e => updateSampling('minP', e.target.value)} disabled={busy} />
                          <input type="number" min={0} max={1} step={0.01} placeholder={t('預設', 'Auto')} value={sampling.minP} onChange={e => updateSampling('minP', e.target.value)} disabled={busy} className="gcc-param-num" />
                        </div>
                      </div>

                      <div className="gcc-param-control">
                        <div className="gcc-param-head">
                          <span>{t('重複懲罰 (Repeat Penalty)', 'Repeat Penalty')}</span>
                          <span className="gcc-param-val-wrap">
                            <strong className="gcc-param-val">{sampling.repeatPenalty || t('預設', 'Default')}</strong>
                            {sampling.repeatPenalty && <button type="button" className="gcc-param-clear" aria-label="Clear Repeat Penalty" onClick={() => updateSampling('repeatPenalty', '')} disabled={busy}><X size={12} /></button>}
                          </span>
                        </div>
                        <div className="gcc-range-row">
                          <input type="range" min={0.5} max={2} step={0.05} value={sampling.repeatPenalty === '' ? 1.1 : Number(sampling.repeatPenalty)} onChange={e => updateSampling('repeatPenalty', e.target.value)} disabled={busy} />
                          <input type="number" min={0.5} max={2.5} step={0.05} placeholder={t('預設', 'Auto')} value={sampling.repeatPenalty} onChange={e => updateSampling('repeatPenalty', e.target.value)} disabled={busy} className="gcc-param-num" />
                        </div>
                      </div>

                      <div className="gcc-param-control">
                        <div className="gcc-param-head">
                          <span>{t('存在懲罰 (Presence Penalty)', 'Presence Penalty')}</span>
                          <span className="gcc-param-val-wrap">
                            <strong className="gcc-param-val">{sampling.presencePenalty || t('預設', 'Default')}</strong>
                            {sampling.presencePenalty && <button type="button" className="gcc-param-clear" aria-label="Clear Presence Penalty" onClick={() => updateSampling('presencePenalty', '')} disabled={busy}><X size={12} /></button>}
                          </span>
                        </div>
                        <div className="gcc-range-row">
                          <input type="range" min={-2} max={2} step={0.05} value={sampling.presencePenalty === '' ? 0 : Number(sampling.presencePenalty)} onChange={e => updateSampling('presencePenalty', e.target.value)} disabled={busy} />
                          <input type="number" min={-2} max={2} step={0.05} placeholder={t('預設', 'Auto')} value={sampling.presencePenalty} onChange={e => updateSampling('presencePenalty', e.target.value)} disabled={busy} className="gcc-param-num" />
                        </div>
                      </div>

                      <div className="gcc-param-control">
                        <div className="gcc-param-head">
                          <span>{t('頻率懲罰 (Frequency Penalty)', 'Frequency Penalty')}</span>
                          <span className="gcc-param-val-wrap">
                            <strong className="gcc-param-val">{sampling.frequencyPenalty || t('預設', 'Default')}</strong>
                            {sampling.frequencyPenalty && <button type="button" className="gcc-param-clear" aria-label="Clear Frequency Penalty" onClick={() => updateSampling('frequencyPenalty', '')} disabled={busy}><X size={12} /></button>}
                          </span>
                        </div>
                        <div className="gcc-range-row">
                          <input type="range" min={-2} max={2} step={0.05} value={sampling.frequencyPenalty === '' ? 0 : Number(sampling.frequencyPenalty)} onChange={e => updateSampling('frequencyPenalty', e.target.value)} disabled={busy} />
                          <input type="number" min={-2} max={2} step={0.05} placeholder={t('預設', 'Auto')} value={sampling.frequencyPenalty} onChange={e => updateSampling('frequencyPenalty', e.target.value)} disabled={busy} className="gcc-param-num" />
                        </div>
                      </div>

                      <div className="gcc-param-control">
                        <div className="gcc-param-head">
                          <span>{t('隨機種子 (Seed)', 'Seed')}</span>
                          <small>{t('固定結果可重現', 'Reproducible output')}</small>
                        </div>
                        <div className="gcc-seed-row">
                          <input type="number" min={0} max={2147483647} placeholder={t('隨機', 'Random')} value={sampling.seed} onChange={e => updateSampling('seed', e.target.value)} disabled={busy} />
                          <button type="button" className="gcc-button gcc-button--quiet gcc-btn-sm" title={t('產生隨機種子', 'Generate random seed')} onClick={() => updateSampling('seed', String(Math.floor(Math.random() * 1000000)))} disabled={busy}><Shuffle size={14} /></button>
                        </div>
                      </div>

                      <div className="gcc-param-control">
                        <div className="gcc-param-head">
                          <span>{t('上下文長度 (Context Length)', 'Context Length')}</span>
                          <small>{isLmStudio ? t('直載生效；App 請用上方「載入參數」', 'Direct llama; use Load Config for App') : t('單次請求套用', 'Per-request')}</small>
                        </div>
                        <input type="number" min={256} max={262144} step={256} placeholder={t('模型預設', 'Default')} value={sampling.numCtx} onChange={e => updateSampling('numCtx', e.target.value)} disabled={busy} />
                        <div className="gcc-chip-row">
                          {CTX_PRESETS.map(v => (
                            <button key={v} type="button" className={`gcc-param-chip${Number(sampling.numCtx) === v ? ' is-active' : ''}`} onClick={() => updateSampling('numCtx', String(v))} disabled={busy}>{v / 1024}K</button>
                          ))}
                        </div>
                      </div>

                      <div className="gcc-param-control">
                        <div className="gcc-param-head">
                          <span>{t('停止詞 (Stop Sequences)', 'Stop Sequences')}</span>
                          <small>{t('以逗號分隔', 'Comma-separated')}</small>
                        </div>
                        <input type="text" placeholder={t('例如：###, END', 'e.g. ###, END')} value={sampling.stop} onChange={e => updateSampling('stop', e.target.value)} disabled={busy} />
                      </div>
                    </div>
                  </details>
                </section>
              </>
            )}

            {demo && (
              <label className="gcc-field gcc-token-field">
                <span>{t('模擬步數', 'Simulated Steps')}</span>
                <input type="number" min={5} max={120} value={steps} onChange={e => setSteps(e.target.value)} required disabled={busy} />
                <span className="gcc-field-help">{t('每一步約 0.5 秒，不執行 AI 推論。', 'Each step takes ~0.5s with no AI inference.')}</span>
              </label>
            )}

            <details className="gcc-disclosure gcc-advanced">
              <summary>{t('進階排程與路由設定', 'Advanced Scheduling & Routing')}</summary>
              <div className="gcc-form-grid">
                <label className="gcc-field"><span>{t('任務名稱（選填）', 'Job Name (opt)')}</span><input value={name} onChange={e => setName(e.target.value)} placeholder={isComfy ? t('ComfyUI 影像生成', 'ComfyUI Image Generation') : t('文字推論', 'Text Inference')} maxLength={120} disabled={busy} /></label>
                <label className="gcc-field"><span>{t('來源應用', 'Source App')}</span><input value={source} onChange={e => setSource(e.target.value)} required maxLength={80} disabled={busy} /></label>
                <label className="gcc-field"><span>{t('優先級（0–10）', 'Priority (0–10)')}</span><input type="number" min={0} max={10} value={priority} onChange={e => setPriority(e.target.value)} required disabled={busy} /></label>
                <label className="gcc-field"><span>{t('SLA 等級', 'SLA Class')}</span><select value={slaClass} onChange={e => setSlaClass(e.target.value as SlaClass | '')} disabled={busy}><option value="">{t('標準 (預設)', 'Standard (Default)')}</option><option value="realtime">{t('即時 (realtime)', 'Realtime')}</option><option value="interactive">{t('互動 (interactive)', 'Interactive')}</option><option value="batch">{t('批次 (batch)', 'Batch')}</option><option value="background">{t('背景 (background)', 'Background')}</option></select></label>
                <label className="gcc-field"><span>{t('截止時間（秒，選填）', 'Deadline (s, optional)')}</span><input type="number" min={5} max={86400} placeholder="—" value={deadlineSeconds} onChange={e => setDeadlineSeconds(e.target.value)} disabled={busy} /></label>
                <label className="gcc-field"><span>{t('偏好主機（選填）', 'Preferred Host (opt)')}</span><select value={preferredNodeId} onChange={e => setPreferredNodeId(e.target.value)} disabled={busy}><option value="">{t('交由演算法自動挑選', 'Auto-select by algorithm')}</option>{nodes.map(n => <option key={n.id} value={n.id}>{n.name}</option>)}</select></label>
                {!isComfy && <label className="gcc-field"><span>{t('備援模型（選填）', 'Fallback Model (opt)')}</span><select value={fallbackModel} onChange={e => setFallbackModel(e.target.value)} disabled={busy}><option value="">{t('不降級', 'No fallback')}</option>{llmModels.filter(m => m.id !== model).map(m => <option key={m.id} value={m.id}>{m.display_name || m.name}</option>)}</select></label>}
              </div>
            </details>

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
