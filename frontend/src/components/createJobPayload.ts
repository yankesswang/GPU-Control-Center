// Request body for POST /api/jobs built from the Create Job form's raw input strings.
// Pure and JSX-free so it can be unit-tested with node:test.
import type { SlaClass } from '../api';
import { parseOptionalInt, parseOptionalNumber, type ComfyGenState, type SamplingState } from './createJobPresets.ts';

export interface JobFormInput {
  model: string;
  /** Localised fallback used when the name field is blank. */
  defaultName: string;
  name: string;
  source: string;
  priority: string;
  prompt: string;
  systemPrompt: string;
  maxTokens: string;
  steps: string;
  sampling: SamplingState;
  comfyGen: ComfyGenState;
  slaClass: SlaClass | '';
  deadlineSeconds: string;
  preferredNodeId: string;
  fallbackModel: string;
}

export type JobPayloadError = 'workflow_invalid_json' | 'workflow_empty' | 'overrides_invalid_json';

export type JobPayloadResult =
  | { ok: true; payload: Record<string, unknown> }
  | { ok: false; error: JobPayloadError };

export function buildJobPayload(form: JobFormInput): JobPayloadResult {
  const { model, comfyGen, sampling } = form;
  const demo = model === 'demo.progress';
  const isLmStudio = model.startsWith('lmstudio:');
  const isOllama = model.startsWith('ollama:');
  const isComfy = model.startsWith('comfyui:');
  const isComfyWorkflow = model === 'comfyui:workflow';

  const payload: Record<string, unknown> = {
    name: form.name.trim() || form.defaultName,
    source: form.source.trim() || 'console',
    model,
    priority: Number(form.priority),
  };

  if (isComfy) {
    if (isComfyWorkflow) {
      let parsedWf: unknown;
      try {
        parsedWf = JSON.parse(comfyGen.workflowJson);
      } catch {
        return { ok: false, error: 'workflow_invalid_json' };
      }
      if (!parsedWf || typeof parsedWf !== 'object' || Array.isArray(parsedWf) || Object.keys(parsedWf as object).length === 0) {
        return { ok: false, error: 'workflow_empty' };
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
          return { ok: false, error: 'overrides_invalid_json' };
        }
      }
      payload.steps = 20;
      payload.prompt = form.prompt.trim();
    } else {
      payload.task_type = 'image_generate';
      payload.prompt = form.prompt.trim();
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
    payload.steps = Number(form.steps);
  } else {
    payload.prompt = form.prompt;
    payload.max_tokens = Math.max(1, Math.min(32768, Number(form.maxTokens) || 512));
    payload.steps = 20;
    if (form.systemPrompt.trim()) payload.system_prompt = form.systemPrompt.trim();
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
    if (isOllama && sampling.draftNumPredict?.trim()) {
      const draftTokens = Number(sampling.draftNumPredict);
      if (Number.isInteger(draftTokens) && draftTokens >= 0 && draftTokens <= 32) {
        payload.draft_num_predict = draftTokens;
      }
    }
  }

  if (form.slaClass) payload.sla_class = form.slaClass;
  if (form.deadlineSeconds.trim()) payload.deadline_seconds = Number(form.deadlineSeconds);
  if (form.preferredNodeId) payload.preferred_node_id = form.preferredNodeId;
  if (!isComfy && form.fallbackModel && form.fallbackModel !== model) payload.fallback_models = [form.fallbackModel];

  return { ok: true, payload };
}
