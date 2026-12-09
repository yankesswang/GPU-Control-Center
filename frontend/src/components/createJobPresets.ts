import type { ComfyLoadOptions } from '../api';

type ReasoningEffort = '' | 'off' | 'low' | 'medium' | 'high';

type OllamaThink = '' | 'on' | 'off';

export interface SamplingState {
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
  draftNumPredict: string;
}

export interface ComfyGenState {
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

export const EMPTY_SAMPLING: SamplingState = {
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
  draftNumPredict: '',
};

export const DEFAULT_COMFY: ComfyGenState = {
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

export const LLM_PRESETS: { id: string; zh: string; en: string; descZh: string; descEn: string; values: Partial<SamplingState> }[] = [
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

export const COMFY_PRESETS: { id: string; zh: string; en: string; values: Partial<ComfyGenState> }[] = [
  { id: 'standard', zh: '標準平衡', en: 'Standard', values: { steps: '20', cfg: '7.0', samplerName: 'euler', scheduler: 'normal', width: '1024', height: '1024' } },
  { id: 'turbo', zh: 'Turbo 4步', en: 'Turbo 4-step', values: { steps: '4', cfg: '1.0', samplerName: 'euler', scheduler: 'simple', width: '1024', height: '1024' } },
  { id: 'quality', zh: '高精細 30步', en: 'High Detail', values: { steps: '30', cfg: '6.5', samplerName: 'dpmpp_2m', scheduler: 'karras', width: '1024', height: '1024' } },
  { id: 'landscape', zh: '16:9 橫幅', en: '16:9 Wide', values: { width: '1280', height: '720' } },
  { id: 'portrait', zh: '9:16 直幅', en: '9:16 Tall', values: { width: '720', height: '1280' } },
];

export const COMFY_SAMPLERS = [
  'euler', 'euler_ancestral', 'euler_cfg_pp', 'heun', 'heunpp2',
  'dpm_2', 'dpm_2_ancestral', 'dpmpp_2s_ancestral', 'dpmpp_sde',
  'dpmpp_2m', 'dpmpp_2m_sde', 'dpmpp_3m_sde', 'lcm', 'uni_pc',
  'res_multistep', 'ddim', 'deis',
];

export const COMFY_SCHEDULERS = [
  'normal', 'karras', 'exponential', 'sgm_uniform', 'simple', 'ddim_uniform', 'beta',
];

export const COMFY_RES_PRESETS: [number, number, string][] = [
  [512, 512, '512²'],
  [768, 768, '768²'],
  [1024, 1024, '1024²'],
  [1280, 720, '1280×720'],
  [720, 1280, '720×1280'],
];

export const COMFY_STEP_PRESETS = [4, 8, 20, 30, 50];

export const MAX_TOKEN_PRESETS = [256, 512, 1024, 2048, 4096, 8192];

export const CTX_PRESETS = [2048, 4096, 8192, 16384, 32768];

export function parseOptionalNumber(raw: string): number | undefined {
  const trimmed = raw.trim();
  if (!trimmed) return undefined;
  const num = Number(trimmed);
  return Number.isFinite(num) ? num : undefined;
}

export function parseOptionalInt(raw: string): number | undefined {
  const num = parseOptionalNumber(raw);
  return num !== undefined ? Math.round(num) : undefined;
}
