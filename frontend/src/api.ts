import { useCallback, useEffect, useState } from 'react';

export interface ComfyActiveModel {
  name: string;
  role: 'diffusion' | 'checkpoint' | 'text_encoder' | 'lora' | 'vae' | 'controlnet' | 'clip_vision' | 'upscale' | 'other' | string;
  folder?: string;
  gpu_index?: number | null;
  device?: string | null;
  vram_bytes?: number | null;
  total_bytes?: number | null;
  offloaded_bytes?: number | null;
  ram_bytes?: number | null;
  is_dynamic?: boolean;
  currently_used?: boolean;
  memory_source?: 'comfyui_internal' | string;
}
export type LlmRuntime = 'lmstudio' | 'ollama' | 'vllm' | 'llamacpp' | 'mlx';
export type RuntimeKind = LlmRuntime | 'comfyui';
export const LLM_RUNTIMES = ['ollama', 'lmstudio', 'vllm', 'llamacpp', 'mlx'] as const;

export function splitModelRef(model: string): { runtime: string | null; name: string } {
  const idx = model.indexOf(':');
  if (idx <= 0) return { runtime: null, name: model };
  return { runtime: model.slice(0, idx), name: model.slice(idx + 1) };
}

export function isLlmModel(model?: string | null): boolean {
  if (!model) return false;
  const { runtime } = splitModelRef(model);
  return runtime !== null && (LLM_RUNTIMES as readonly string[]).includes(runtime);
}

const SAFE_RASTER_DATA_URI_RE = /^data:image\/(png|jpeg|gif|webp);base64,[A-Za-z0-9+/=]+$/i;
const SAFE_RASTER_MIMES = new Set(['image/png', 'image/jpeg', 'image/gif', 'image/webp']);

export function isSafeHttpUrl(raw?: string | null): boolean {
  const trimmed = (raw || '').trim();
  if (!trimmed) return false;
  try {
    const parsed = new URL(trimmed);
    return parsed.protocol === 'http:' || parsed.protocol === 'https:';
  } catch {
    return false;
  }
}

export function resolveSafeImageSrc(img: GeneratedImageArtifact): string {
  const rawUrl = (img.url || img.api_url || '').trim();
  if (rawUrl) {
    if (rawUrl.startsWith('/api/') && !rawUrl.startsWith('//')) {
      return rawUrl;
    }
    if (SAFE_RASTER_DATA_URI_RE.test(rawUrl)) {
      return rawUrl;
    }
    if (isSafeHttpUrl(rawUrl)) {
      return rawUrl;
    }
  }
  if (img.b64_json) {
    const mime = (img.mime_type || 'image/png').trim().toLowerCase();
    const cleanedB64 = img.b64_json.replace(/\s+/g, '');
    if (SAFE_RASTER_MIMES.has(mime) && /^[A-Za-z0-9+/=]+$/.test(cleanedB64)) {
      return `data:${mime};base64,${cleanedB64}`;
    }
  }
  return '';
}

export interface GpuProcess { pid: number | null; label: string; category: 'comfyui' | 'lmstudio' | 'ollama' | 'vllm' | 'llamacpp' | 'mlx' | 'external' | string; memory_used_mb: number | null; models?: ComfyActiveModel[] }
export interface GPU { index?: number; uuid?: string; name: string; vendor?: string; mac_model?: string | null; unified_memory?: boolean; cores?: number | null; utilization: number | null; memory_used_mb: number | null; memory_total_mb: number | null; temperature_c: number | null; power_w: number | null; other_processes?: GpuProcess[] }
export interface ObservedGpu { index: number; memory_used_mb: number | null }
export interface ConfiguredPlacement { mode: 'pinned' | 'auto' | 'cpu'; gpu_indices: number[]; main_gpu?: number | null; disabled_gpus?: number[]; split_strategy?: string | null; ratio?: number | string | null }
export interface LmStudioLoadConfig {
  context_length?: number;
  gpu_offload_ratio?: number;
  eval_batch_size?: number;
  parallel_slots?: number;
  mtp_draft_tokens?: number;
  prompt_cache?: boolean;
  cache_reuse?: number;
  kv_cache_ram_mb?: number;
  flash_attention?: boolean;
  offload_kv_cache_to_gpu?: boolean;
  kv_cache_quantization?: 'f16' | 'q8_0' | 'q4_0';
  keep_model_in_memory?: boolean;
  try_mmap?: boolean;
  seed?: number;
}
export interface ComfyLoadOptions {
  weight_dtype?: 'default' | 'fp8_e4m3fn' | 'fp8_e4m3fn_fast' | 'fp8_e5m2';
  clip_type?: string;
  clip_device?: 'default' | 'cpu';
}
export interface LoadedModel { instance_id?: string; name: string; size_bytes: number | null; vram_bytes: number | null; parallel_slots?: number; configured_placement?: ConfiguredPlacement | null; load_config?: LmStudioLoadConfig | null; observed_gpus?: ObservedGpu[]; observed_status?: 'observed' | 'cpu_only' | 'unmatched' | 'ambiguous' | 'unavailable' }
export interface DiskVolume { mount: string; device?: string; fstype?: string; total_bytes: number | null; used_bytes: number | null; free_bytes: number | null; percent: number | null; inode_percent?: number | null; is_system?: boolean; }
export interface VramRecord { mb: number; method: 'runtime' | 'delta'; measured_at: string | null }
export interface Node { vram_records?: Record<string, VramRecord>; ssh_telemetry?: {connected:boolean;sampled_at:string|null;platform:'linux'|'darwin'|'windows'|null;auth_mode?:'key'|'password'|null;auto_connect?:boolean;username?:string|null;port?:number;last_error?:string|null}; connection_host?:string|null; connection_services?:Record<string,string>; auth_required?:boolean; auth_unlocked?:boolean; auth_unlock_expires_at?:string|null; id: string; name: string; mode: 'demo' | 'host'; default_runtime: LlmRuntime; runtime_autostart?: boolean; runtime_autostart_state?: {runtime: string; result: 'starting'|'started'|'not_installed'|'failed'|'skipped'|string; detail?: string|null; attempted_at: string} | null; model_aliases?: Record<string, string>; model_notes?: Record<string, {summary?: string; tags?: string[]}>; hidden_models?: string[]; status: string; maintenance: boolean; reserved_gpus?: number[]; last_seen: string; capabilities: string[]; model_catalog?: Model[]; metrics: {ssh_inventory?:import('./components/RemoteInventory').HostInventory; lmstudio_snapshot?:{source:string;at:string;names:string[]}; ssh_online?:boolean; ssh_remembered?:boolean; gpu_error?: string | null; nvml_mismatch?: boolean; mlx?: RuntimeStatus; simulated?: boolean; cpu_percent?: number; ram_percent?: number; ram_total_gb?: number; disk_percent?: number | null; disk_total_bytes?:number|null; disk_used_bytes?:number|null; disk_free_bytes?:number|null; disk_inode_percent?:number|null; disk_volumes?:DiskVolume[]; gpus?: GPU[]; ollama?: RuntimeStatus; lmstudio?: RuntimeStatus; vllm?: RuntimeStatus; llamacpp?: RuntimeStatus; comfyui?: ComfyStatus} }
export type SlaClass = 'realtime' | 'interactive' | 'standard' | 'batch' | 'background';
export interface GeneratedImageArtifact {
  artifact_id?: string;
  url?: string;
  api_url?: string;
  filename: string;
  mime_type: string;
  size_bytes?: number;
  width?: number | null;
  height?: number | null;
  b64_json?: string;
}
export interface Job { id: string; name: string; source: string; model: string; priority: number; steps: number; status: string; progress: number; node_id: string | null; assigned_gpu_index?: number | null; created_at: string; started_at: string | null; finished_at: string | null; error: string | null; parameters: {prompt?:string; system_prompt?:string; negative_prompt?:string; max_tokens?:number; temperature?:number; top_p?:number; top_k?:number; min_p?:number; repeat_penalty?:number; presence_penalty?:number; frequency_penalty?:number; stop?:string[]|string; num_ctx?:number; draft_num_predict?:number; reasoning_effort?:string; think?:boolean; load_config?:LmStudioLoadConfig; model_action?:'load'|'unload'|'delete'; target_node_id?:string; gpu_indices?:number[]; replace?:boolean; sla_class?:SlaClass; deadline_seconds?:number; preferred_node_id?:string; fallback_models?:string[]; allow_defer?:boolean; original_model?:string; task_type?:string; width?:number; height?:number; steps?:number; cfg?:number; sampler_name?:string; scheduler?:string; denoise?:number; batch_size?:number; weight_dtype?:string; clip_name?:string; clip_type?:string; clip_device?:string; vae_name?:string; lora_name?:string; lora_strength_model?:number; lora_strength_clip?:number; gpu_index?:number; seed?:number; messages?:unknown[]; webhook_url?:string}; runtime_state: {message?:string; phase?:string; client_error?:boolean; mtp_prerequisite?:'model'|'engine'; text?:string; thinking?:string; tokens_generated?:number; chunks_received?:number; prompt_id?:string; task_type?:string; image_count?:number; gpu_index?:number | null}; result: Record<string, unknown> | null; events?: {id: number; message: string; created_at: string}[] }
export interface RuntimeStatus {status: string; mtp_supported?: boolean; backend?: 'lmstudio_app' | 'direct_llama' | 'disk_only' | 'vllm' | 'llamacpp' | 'mlx' | string; catalog_source?: 'api' | 'disk'; models_dir?: string; models: number; gpu_placement_supported?: boolean; loaded_models_status?: string; loaded_models?: LoadedModel[] | null}
export interface ComfyStatus {status: string; version?:string; catalog_source?: 'api' | 'disk'; models_dir?: string; gpu_placement_supported?:boolean; loaded_models_telemetry?:string; loaded_models?:ComfyActiveModel[]; queue_status:string; models_status:string; running?:{id:string}[]; pending?:{id:string}[]; active_models?:ComfyActiveModel[]; active_models_source?:string; model_groups?:{folder:string;status:string;count?:number;files:string[];truncated?:boolean}[]; devices?:{index?:number;name:string;vram_total:number;vram_free:number;torch_vram_total?:number;torch_vram_free?:number}[]; /** Physical GPUs the ComfyUI process uses, sampled over SSH; its device k is gpu_indices[k] when it sees fewer GPUs than the host. */ gpu_indices?:number[]}
export interface Model { model_type?: string; mtp_supported?: boolean | null; display_name?: string; hidden?: boolean; size_bytes?: number | null; max_context_length?: number | null; id: string; name: string; runtime: string; description: string; capability: string; available: boolean; nodes: string[] }
export const modelDisplayName = (node: Node, modelId: string, fallback: string) => node.model_aliases?.[modelId]?.trim() || fallback;

/** The VRAM this model used on this host the last time it was loaded, as measured by the central API. */
export const measuredVramMb = (node: Node, modelId: string): number | null => {
  const mb = node.vram_records?.[modelId]?.mb;
  return typeof mb === 'number' && Number.isFinite(mb) && mb > 0 ? mb : null;
};

export interface VramEstimate {
  mb: number | null;
  source: 'observed' | 'recorded' | 'file' | 'heuristic';
  gbText: string;
}

export function estimateModelVram(opts: {
  name: string;
  modelType?: string;
  runtime: RuntimeKind;
  sizeBytes?: number | null;
  observedMb?: number | null;
  recordedVramMb?: number | null;
  vramBytes?: number | null;
  totalBytes?: number | null;
}): VramEstimate {
  const fmtGb = (mb: number) => mb >= 100 ? `${(mb / 1024).toFixed(1)} GB` : `${Math.round(mb)} MB`;

  if (opts.observedMb != null && Number.isFinite(opts.observedMb) && opts.observedMb > 0) {
    return { mb: opts.observedMb, source: 'observed', gbText: fmtGb(opts.observedMb) };
  }
  if (opts.vramBytes != null && Number.isFinite(opts.vramBytes) && opts.vramBytes > 0) {
    const mb = opts.vramBytes / (1024 * 1024);
    return { mb, source: 'observed', gbText: fmtGb(mb) };
  }
  if (opts.recordedVramMb != null && Number.isFinite(opts.recordedVramMb) && opts.recordedVramMb > 0) {
    return { mb: opts.recordedVramMb, source: 'recorded', gbText: fmtGb(opts.recordedVramMb) };
  }

  const fileBytes = (opts.sizeBytes && opts.sizeBytes > 0 ? opts.sizeBytes : null)
    ?? (opts.totalBytes && opts.totalBytes > 0 ? opts.totalBytes : null);
  if (fileBytes != null) {
    const baseMb = fileBytes / (1024 * 1024);
    const isEmbed = opts.modelType?.toLowerCase().includes('embed');
    const estMb = opts.runtime === 'comfyui'
      ? baseMb * 1.1
      : isEmbed
        ? baseMb * 1.12 + 128
        : baseMb * 1.18 + 384;
    return { mb: estMb, source: 'file', gbText: fmtGb(estMb) };
  }

  const lower = opts.name.toLowerCase();
  // Detect bytes per parameter from quantization / precision tags
  let bpp = opts.runtime === 'comfyui' ? 1.0 : 0.65;
  if (/(bf16|fp16|f16)\b/.test(lower)) bpp = 2.0;
  else if (/(fp32|f32)\b/.test(lower)) bpp = 4.0;
  else if (/(int8|fp8|q8|q8_0|8bit|w8a8)/.test(lower)) bpp = 1.05;
  else if (/(q6_k|q6)/.test(lower)) bpp = 0.82;
  else if (/(q5_k|q5)/.test(lower)) bpp = 0.70;
  else if (/(w4a8|q4_k|q4_0|q4|int4|4bit|awq|gptq|nf4)/.test(lower)) bpp = 0.58;
  else if (/(q3_k|q3|3bit)/.test(lower)) bpp = 0.46;
  else if (/(q2_k|q2|2bit)/.test(lower)) bpp = 0.35;

  // Match parameter counts such as 0.6b, 4b, 8b, 9b, 14b, 32b, 70b, 8x7b
  const moeMatch = lower.match(/(?:^|[^a-z0-9])(\d+)\s*x\s*(\d+(?:\.\d+)?)b(?:$|[^a-z0-9])/);
  const paramMatch = lower.match(/(?:^|[^a-z0-9])(\d+(?:\.\d+)?)b(?:$|[^a-z0-9])/);
  const millionMatch = lower.match(/(?:^|[^a-z0-9])(\d{2,4})m(?:$|[^a-z0-9])/);
  let billions: number | null = null;
  if (moeMatch) {
    billions = Number(moeMatch[1]) * Number(moeMatch[2]) * 0.85;
  } else if (paramMatch) {
    billions = Number(paramMatch[1]);
  } else if (millionMatch) {
    billions = Number(millionMatch[1]) / 1000;
  }

  if (billions != null && Number.isFinite(billions) && billions > 0 && billions <= 1000) {
    const isEmbed = opts.modelType?.toLowerCase().includes('embed') || lower.includes('embed');
    const weightMb = billions * bpp * 1024;
    const overheadMb = isEmbed ? 128 : Math.min(2048, Math.max(384, weightMb * 0.18));
    const estMb = weightMb + overheadMb;
    return { mb: estMb, source: 'heuristic', gbText: fmtGb(estMb) };
  }

  // Known ComfyUI / Diffusion architecture fallbacks when no param count is in the filename
  if (opts.runtime === 'comfyui') {
    let baseGb: number | null = null;
    if (lower.includes('flux')) baseGb = 12 * bpp;
    else if (lower.includes('qwen-image') || lower.includes('qwen_image')) baseGb = 20 * bpp;
    else if (lower.includes('wan2') || lower.includes('wan_2') || lower.includes('hunyuan')) baseGb = 14 * bpp;
    else if (lower.includes('sd3.5') || lower.includes('sd3_5')) baseGb = 8 * bpp;
    else if (lower.includes('sdxl')) baseGb = 3.5 * bpp;
    else if (lower.includes('vae')) baseGb = 0.4;
    else if (lower.includes('minimax') || lower.includes('sulphur') || lower.includes('z_image') || lower.includes('chroma')) baseGb = 10 * bpp;
    if (baseGb != null) {
      const estMb = Math.max(256, baseGb * 1024 * 1.1);
      return { mb: estMb, source: 'heuristic', gbText: fmtGb(estMb) };
    }
  }

  if (opts.modelType?.toLowerCase().includes('embed') || lower.includes('embed')) {
    return { mb: 768, source: 'heuristic', gbText: '0.8 GB' };
  }
  return { mb: null, source: 'heuristic', gbText: '—' };
}

const FAVORITES_STORAGE_KEY = 'gcc.favoriteModels.v1';
const FAVORITES_EVENT = 'gcc:favorites-changed';

function readFavoriteKeys(): string[] {
  if (typeof window === 'undefined') return [];
  try {
    const raw = window.localStorage.getItem(FAVORITES_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.filter((x): x is string => typeof x === 'string') : [];
  } catch {
    return [];
  }
}

export function favoriteModelKey(nodeId: string, modelId: string): string {
  return `${nodeId}::${modelId}`;
}

export function useFavoriteModels() {
  const [keys, setKeys] = useState<string[]>(readFavoriteKeys);

  useEffect(() => {
    const sync = () => setKeys(readFavoriteKeys());
    window.addEventListener(FAVORITES_EVENT, sync);
    window.addEventListener('storage', sync);
    return () => {
      window.removeEventListener(FAVORITES_EVENT, sync);
      window.removeEventListener('storage', sync);
    };
  }, []);

  const toggleFavorite = useCallback((nodeId: string, modelId: string) => {
    const key = favoriteModelKey(nodeId, modelId);
    const current = readFavoriteKeys();
    const next = current.includes(key)
      ? current.filter(k => k !== key)
      : [...current, key];
    try {
      window.localStorage.setItem(FAVORITES_STORAGE_KEY, JSON.stringify(next));
    } catch {
      // Ignore storage write errors
    }
    setKeys(next);
    window.dispatchEvent(new Event(FAVORITES_EVENT));
  }, []);

  const isFavorite = useCallback((nodeId: string, modelId: string) => {
    return keys.includes(favoriteModelKey(nodeId, modelId));
  }, [keys]);

  const isAnyFavorite = useCallback((modelId: string) => {
    const suffix = `::${modelId}`;
    return keys.some(k => k.endsWith(suffix));
  }, [keys]);

  return { favoriteKeys: keys, toggleFavorite, isFavorite, isAnyFavorite };
}

export interface StoredModelStats {
  measuredVramMb?: number;
  measuredAt?: string;
  useCount?: number;
  lastUsedAt?: string;
}

interface ModelMemoryStore {
  byKey: Record<string, StoredModelStats>;
  seenJobs: string[];
}

const MODEL_MEMORY_KEY = 'gcc.modelMemory.v1';
const MODEL_MEMORY_EVENT = 'gcc:model-memory-changed';

function readModelMemory(): ModelMemoryStore {
  if (typeof window === 'undefined') return { byKey: {}, seenJobs: [] };
  try {
    const raw = window.localStorage.getItem(MODEL_MEMORY_KEY);
    if (!raw) return { byKey: {}, seenJobs: [] };
    const parsed = JSON.parse(raw);
    if (parsed && typeof parsed === 'object' && parsed.byKey && typeof parsed.byKey === 'object') {
      return {
        byKey: parsed.byKey as Record<string, StoredModelStats>,
        seenJobs: Array.isArray(parsed.seenJobs) ? parsed.seenJobs.filter((x: unknown): x is string => typeof x === 'string').slice(-500) : [],
      };
    }
  } catch {
    // Ignore storage read errors
  }
  return { byKey: {}, seenJobs: [] };
}

function writeModelMemory(store: ModelMemoryStore) {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(MODEL_MEMORY_KEY, JSON.stringify({
      byKey: store.byKey,
      seenJobs: store.seenJobs.slice(-500),
    }));
  } catch {
    // Ignore storage write errors
  }
  window.dispatchEvent(new Event(MODEL_MEMORY_EVENT));
}

export function recordModelUsage(nodeId: string | null, modelId: string, jobId?: string) {
  if (!modelId || modelId === 'comfyui:*') return;
  const store = readModelMemory();
  if (jobId && store.seenJobs.includes(jobId)) return;
  const nowIso = new Date().toISOString();
  const key = nodeId ? favoriteModelKey(nodeId, modelId) : `*::${modelId}`;
  const prev = store.byKey[key] || {};
  store.byKey[key] = {
    ...prev,
    useCount: (prev.useCount || 0) + 1,
    lastUsedAt: nowIso,
  };
  if (jobId) store.seenJobs.push(jobId);
  writeModelMemory(store);
}

export function syncModelObservations(nodes: Node[], jobs: Job[]) {
  const store = readModelMemory();
  let changed = false;
  const nowIso = new Date().toISOString();

  const saveMeasured = (nodeId: string, modelId: string, mb: number) => {
    if (!Number.isFinite(mb) || mb <= 16) return;
    const rounded = Math.round(mb);
    const key = favoriteModelKey(nodeId, modelId);
    const prev = store.byKey[key] || {};
    const nextUseCount = prev.useCount || 1;
    const nextLastUsed = prev.lastUsedAt || nowIso;
    if (
      prev.measuredVramMb == null
      || Math.abs(prev.measuredVramMb - rounded) >= 24
      || prev.useCount !== nextUseCount
    ) {
      store.byKey[key] = {
        ...prev,
        measuredVramMb: rounded,
        measuredAt: nowIso,
        useCount: nextUseCount,
        lastUsedAt: nextLastUsed,
      };
      changed = true;
    }
  };

  for (const node of nodes) {
    if (node.mode === 'demo' || node.status === 'offline') continue;
    for (const provider of ['lmstudio', 'ollama', 'vllm', 'llamacpp', 'mlx'] as const) {
      for (const m of (node.metrics[provider]?.loaded_models || [])) {
        const modelId = `${provider}:${m.name}`;
        const obsMb = (m.observed_gpus || []).reduce((s, g) => s + (g.memory_used_mb ?? 0), 0);
        const vramMb = obsMb > 0 ? obsMb : (m.vram_bytes && m.vram_bytes > 0 ? m.vram_bytes / (1024 * 1024) : 0);
        if (vramMb > 0) saveMeasured(node.id, modelId, vramMb);
      }
    }
    for (const cm of (node.metrics.comfyui?.active_models || [])) {
      const vramMb = cm.vram_bytes && cm.vram_bytes > 0 ? cm.vram_bytes / (1024 * 1024) : 0;
      if (vramMb > 0) saveMeasured(node.id, `comfyui:${cm.name}`, vramMb);
    }
  }

  const seenSet = new Set(store.seenJobs);
  for (const job of jobs) {
    if (seenSet.has(job.id)) continue;
    if (job.status === 'cancelled' || job.status === 'failed') continue;
    if (job.parameters.model_action && job.parameters.model_action !== 'load') continue;
    if (!job.model || job.model === 'demo.progress' || job.model === 'comfyui:*') continue;
    const targetNode = job.node_id || job.parameters.target_node_id;
    const key = targetNode ? favoriteModelKey(targetNode, job.model) : `*::${job.model}`;
    const prev = store.byKey[key] || {};
    const jobTime = job.created_at || nowIso;
    store.byKey[key] = {
      ...prev,
      useCount: (prev.useCount || 0) + 1,
      lastUsedAt: !prev.lastUsedAt || jobTime > prev.lastUsedAt ? jobTime : prev.lastUsedAt,
    };
    seenSet.add(job.id);
    store.seenJobs.push(job.id);
    changed = true;
  }

  if (changed) writeModelMemory(store);
}

export function useModelMemory() {
  const [store, setStore] = useState<ModelMemoryStore>(readModelMemory);

  useEffect(() => {
    const sync = () => setStore(readModelMemory());
    window.addEventListener(MODEL_MEMORY_EVENT, sync);
    window.addEventListener('storage', sync);
    return () => {
      window.removeEventListener(MODEL_MEMORY_EVENT, sync);
      window.removeEventListener('storage', sync);
    };
  }, []);

  const getRecordedVramMb = useCallback((nodeId: string, modelId: string): number | null => {
    const direct = store.byKey[favoriteModelKey(nodeId, modelId)]?.measuredVramMb;
    if (direct != null && Number.isFinite(direct) && direct > 0) return direct;
    const suffix = `::${modelId}`;
    for (const [k, v] of Object.entries(store.byKey)) {
      if (k.endsWith(suffix) && v.measuredVramMb && v.measuredVramMb > 0) return v.measuredVramMb;
    }
    return null;
  }, [store.byKey]);

  const getUsageCount = useCallback((nodeId: string | null, modelId: string): number => {
    if (nodeId) {
      const exact = store.byKey[favoriteModelKey(nodeId, modelId)]?.useCount || 0;
      const wildcard = store.byKey[`*::${modelId}`]?.useCount || 0;
      return exact + wildcard;
    }
    const suffix = `::${modelId}`;
    let total = 0;
    for (const [k, v] of Object.entries(store.byKey)) {
      if (k.endsWith(suffix)) total += v.useCount || 0;
    }
    return total;
  }, [store.byKey]);

  const getLastUsedAt = useCallback((nodeId: string, modelId: string): string => {
    return store.byKey[favoriteModelKey(nodeId, modelId)]?.lastUsedAt || '';
  }, [store.byKey]);

  return { getRecordedVramMb, getUsageCount, getLastUsedAt };
}
export function formatBytes(bytes?: number | null): string {
  if (bytes == null || !Number.isFinite(bytes)) return '—';
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GiB`;
  if (bytes >= 1024 ** 2) return `${Math.round(bytes / 1024 ** 2)} MiB`;
  if (bytes > 0) return '< 1 MiB';
  return '0 MiB';
}
export function comfyRoleLabel(role: string): string {
  switch (role) {
    case 'diffusion': return '主模型';
    case 'checkpoint': return 'Checkpoint';
    case 'text_encoder': return '文字編碼';
    case 'lora': return 'LoRA';
    case 'vae': return 'VAE';
    case 'controlnet': return 'ControlNet';
    case 'clip_vision': return 'CLIP Vision';
    case 'upscale': return '放大模型';
    default: return '模型';
  }
}
export interface Overview {jobs: Record<string, number>; total: number; online_nodes: number}
export interface WebAuthStatus {
  enabled: boolean;
  authenticated: boolean;
  username: string | null;
}

export const WEB_AUTH_REQUIRED_EVENT = 'gcc:web-auth-required';

export class ApiError extends Error {
  status: number;
  authRequired: boolean;
  webAuthRequired: boolean;
  code?: string;
  constructor(message: string, status: number, authRequired = false, webAuthRequired = false, code?: string) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.authRequired = authRequired;
    this.webAuthRequired = webAuthRequired;
    this.code = code;
  }
}
export async function api<T>(path: string, method = 'GET', body?: unknown, timeoutMs = 12000): Promise<T> {
  const response = await fetch(`/api${path}`, {
    method,
    credentials: 'same-origin',
    headers: body === undefined ? {} : {'Content-Type': 'application/json'},
    body: body === undefined ? undefined : JSON.stringify(body),
    signal: AbortSignal.timeout(path.startsWith('/connections/ssh/') ? Math.max(timeoutMs, 35000) : timeoutMs),
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({} as Record<string, unknown>));
    const detail = error && typeof error === 'object' ? (error as Record<string, unknown>).detail : undefined;
    const topCode = error && typeof error === 'object' ? (error as Record<string, unknown>).code : undefined;
    const detailCode = detail && typeof detail === 'object' && !Array.isArray(detail) ? (detail as Record<string, unknown>).code : undefined;
    const code = typeof topCode === 'string' ? topCode : (typeof detailCode === 'string' ? detailCode : undefined);
    let detailMessage: string | undefined;
    if (typeof detail === 'string') {
      detailMessage = detail;
    } else if (Array.isArray(detail)) {
      const parts = detail
        .map(item => {
          if (typeof item === 'string') return item;
          if (!item || typeof item !== 'object') return '';
          const rec = item as Record<string, unknown>;
          const msg = typeof rec.msg === 'string'
            ? rec.msg
            : (typeof rec.message === 'string' ? rec.message : '');
          const loc = Array.isArray(rec.loc)
            ? rec.loc
                .filter((part): part is string | number => (typeof part === 'string' || typeof part === 'number') && part !== 'body')
                .join('.')
            : '';
          if (loc && msg) return `${loc}: ${msg}`;
          return msg || loc;
        })
        .filter(Boolean);
      if (parts.length > 0) detailMessage = parts.join('; ');
    } else if (detail && typeof detail === 'object' && typeof (detail as Record<string, unknown>).message === 'string') {
      detailMessage = String((detail as Record<string, unknown>).message);
    }
    const message = detailMessage || `Request failed (${response.status})`;
    const authRequired = response.status === 403 && response.headers.get('X-Host-Auth-Required') === 'true';
    const webAuthRequired = response.status === 401 && (
      response.headers.get('X-GCC-Web-Auth-Required') === '1'
      || code === 'web_auth_required'
    );
    if (webAuthRequired && typeof window !== 'undefined') {
      window.dispatchEvent(new CustomEvent(WEB_AUTH_REQUIRED_EVENT));
    }
    throw new ApiError(message, response.status, authRequired, webAuthRequired, code);
  }
  return response.json();
}

export function fetchWebAuthStatus(): Promise<WebAuthStatus> {
  return api<WebAuthStatus>('/auth/status');
}

export function loginWebAuth(username: string, password: string): Promise<WebAuthStatus> {
  return api<WebAuthStatus>('/auth/login', 'POST', { username, password });
}

export function logoutWebAuth(): Promise<WebAuthStatus> {
  return api<WebAuthStatus>('/auth/logout', 'POST');
}

export function resolveJob(
  jobId: string,
  resolution: 'failed' | 'cancelled',
  reason?: string,
): Promise<Job> {
  const body: Record<string, unknown> = { resolution };
  if (reason && reason.trim()) body.reason = reason.trim();
  return api<Job>(`/jobs/${encodeURIComponent(jobId)}/resolve`, 'POST', body);
}

export interface ExplanationCandidate {
  node_id: string;
  name: string;
  ready: boolean;
  blockers: string[];
  holders: { id: string; name: string; source: string; status?: string }[];
  score?: number;
  warm_hit?: boolean;
  health_score?: number;
  vram_used_pct?: number | null;
  max_temp_c?: number | null;
  recommended?: boolean;
  effective_model?: string;
  used_fallback?: boolean;
  score_breakdown?: Record<string, number>;
}

export interface Explanation {
  summary: string;
  reason: string;
  decision_action?: string;
  sla_class?: SlaClass;
  queue_rank: number | null;
  queue_size: number;
  recommended_node_id?: string | null;
  recommended_score?: number | null;
  policy?: string;
  policy_mode?: string;
  tariff_tier?: string;
  fairness?: {
    source: string;
    weight: number;
    active_jobs: number;
    queued_jobs: number;
    recent_compute_s: number;
    fairness_pressure: number;
  } | null;
  candidates: ExplanationCandidate[];
}

export type SchedulerPolicyMode =
  | 'balanced'
  | 'compute_first'
  | 'idle_first'
  | 'latency_first'
  | 'fair_share'
  | 'throughput_warm'
  | 'thermal_eco';

export interface SchedulerPolicyPreset {
  label_zh: string;
  label_en: string;
  description_zh: string;
  description_en: string;
  weights: Record<string, number | boolean>;
}

/** Cluster-wide host ordering applied on top of the preset weights. */
export type HostPreferenceMode = 'auto' | 'local_first' | 'remote_first' | 'compute_first' | 'custom';

export interface SchedulerPolicy {
  id: string;
  mode: SchedulerPolicyMode;
  weight_priority: number;
  weight_aging: number;
  weight_deadline: number;
  weight_fairness: number;
  weight_warm_affinity: number;
  weight_cache_affinity: number;
  weight_compute: number;
  weight_idle: number;
  weight_node_health: number;
  weight_sjf: number;
  aging_interval_s: number;
  fairness_window_s: number;
  max_queued_per_source: number;
  source_weights: Record<string, number>;
  thermal_soft_c: number;
  thermal_hard_c: number;
  vram_guard_pct: number;
  ram_guard_pct: number;
  ram_min_available_gb: number;
  memory_psi_guard_pct: number;
  disk_guard_pct?: number;
  disk_min_free_gb?: number;
  protect_display_gpu: boolean;
  auto_resource_recovery: boolean;
  idle_cache_release_s: number;
  recovery_idle_s: number;
  recovery_cooldown_s: number;
  comfyui_busy_penalty: number;
  defer_batch_on_peak_tariff: boolean;
  route_reservation_s: number;
  routing_margin: number;
  circuit_breaker_threshold: number;
  circuit_breaker_cooldown_s: number;
  host_preference?: HostPreferenceMode;
  host_preference_order?: string[];
  weight_host_preference?: number;
  updated_at?: string;
  presets?: Record<SchedulerPolicyMode, SchedulerPolicyPreset>;
}

export interface SchedulerNodeState {
  node_id: string;
  name: string;
  mode: string;
  is_remote?: boolean;
  online: boolean;
  maintenance: boolean;
  ready_slot: boolean;
  ready_gpu_slot?: boolean;
  gpu_slots_total?: number;
  occupied_gpu_indices?: number[];
  free_gpu_indices?: number[];
  display_guard_gpu_indices?: number[];
  comfyui_gpu_indices?: number[] | null;
  comfyui_queue_known?: boolean;
  gpu_activity?: { index: number; utilization: number | null; loaded_models: string[] }[];
  default_runtime: string;
  gpu_count: number;
  primary_gpu_name?: string | null;
  avg_util_pct: number | null;
  max_util_pct: number | null;
  max_temp_c: number | null;
  vram_used_pct: number | null;
  free_vram_mb: number | null;
  total_vram_mb: number | null;
  power_w: number | null;
  comfyui_running: number;
  comfyui_pending: number;
  external_gpu_vram_mb: number;
  warm_models: string[];
  health_score: number;
  compute_score?: number;
  compute_source?: 'hybrid' | 'observed' | 'hardware' | 'unknown' | string;
  hardware_compute_rating?: number | null;
  observed_tps?: number | null;
  observed_tps_samples?: number;
  observed_ttft_ms?: number | null;
  observed_ttft_samples?: number;
  idle_score?: number;
  idle_state?: 'idle' | 'light' | 'busy' | 'occupied' | string;
  idle_seconds?: number | null;
  circuit_state?: 'closed' | 'half_open' | 'open' | string;
  consecutive_failures?: number;
  circuit_cooldown_remaining_s?: number;
  thermal_hard_blocked: boolean;
  vram_pressure_high: boolean;
  ram_available_gb: number | null;
  ram_used_pct: number | null;
  memory_psi_some_avg10: number | null;
  disk_used_pct?: number | null;
  disk_free_gb?: number | null;
  disk_total_gb?: number | null;
  resource_guard_blockers: string[];
  resource_recovery_supported: boolean;
  health_notes: string[];
  active_holders: { id: string; name: string; source: string; model: string; status: string; assigned_gpu_index?: number | null; gpu_indices?: number[] }[];
}

export interface SchedulerServiceUsage {
  source: string;
  weight: number;
  active_jobs: number;
  queued_jobs: number;
  recent_completed_jobs: number;
  recent_compute_s: number;
  weighted_load: number;
  fairness_pressure: number;
}

export interface SchedulerQueuePlanItem {
  rank: number;
  job_id: string;
  name: string;
  source: string;
  model: string;
  effective_model: string;
  used_fallback: boolean;
  priority: number;
  sla_class: SlaClass;
  wait_seconds: number;
  deadline_seconds: number | null;
  decision_action: string;
  recommended_node_id: string | null;
  recommended_node_name: string | null;
  warm_hit: boolean;
  model_fit?: string | null;
  cache_hit?: string | null;
  score: number;
  node_fit_score?: number | null;
  breakdown: Record<string, number>;
  blockers: string[];
}

export interface SchedulerDecisionItem {
  id: number;
  recorded_at: string;
  action: 'dispatch' | 'yield' | 'defer' | 'reject' | 'fallback' | string;
  job_id: string | null;
  job_name: string | null;
  source: string | null;
  model: string | null;
  sla_class: string | null;
  selected_node_id: string | null;
  selected_node_name: string | null;
  score: number | null;
  policy_mode: string;
  reason: string;
  breakdown: Record<string, unknown>;
}

export interface SchedulerState {
  generated_at: string;
  policy: SchedulerPolicy;
  cluster: {
    total_nodes: number;
    online_nodes: number;
    ready_nodes: number;
    active_jobs: number;
    queued_jobs: number;
    active_services: number;
    tariff_tier: string;
    current_rate: number;
    currency: string;
  };
  nodes: SchedulerNodeState[];
  services: SchedulerServiceUsage[];
  queue_plan: SchedulerQueuePlanItem[];
  recent_decisions: SchedulerDecisionItem[];
}

export interface SchedulerSimulationResult {
  generated_at: string;
  policy_mode: string;
  tariff_tier: string;
  admission_allowed: boolean;
  decision_action: string;
  summary: string;
  selected_node_id: string | null;
  selected_node_name: string | null;
  selected_model: string;
  used_fallback: boolean;
  selected_score: number | null;
  candidates: {
    node_id: string;
    node_name: string;
    runnable: boolean;
    recommended: boolean;
    effective_model: string;
    used_fallback: boolean;
    warm_hit: boolean;
    model_fit?: string;
    cache_hit?: string | null;
    score: number;
    node_fit_score?: number;
    compute_score?: number;
    observed_model_tps?: number | null;
    observed_model_ttft_ms?: number | null;
    circuit_state?: string;
    idle_score?: number;
    idle_state?: string;
    health_score: number;
    vram_used_pct: number | null;
    max_temp_c: number | null;
    avg_util_pct: number | null;
    blockers: string[];
    breakdown: Record<string, number>;
  }[];
}

export type EnergyRange = '1h' | '6h' | '24h' | '7d' | '30d' | '90d' | 'all';
export type TariffMode = 'flat' | 'tiered' | 'tou_tw' | 'tou_custom' | 'tou_3tier';
export type TariffTier = 'peak' | 'mid_peak' | 'off_peak' | 'flat' | 'tiered';
export type CurrencyCode = string;
export type BillCategory = 'utility_bill' | 'smart_plug' | 'meter_reading' | 'other';

export interface TouWindow {
  start: number;
  end: number;
  tier: 'peak' | 'mid_peak' | 'off_peak';
}

export interface TouSchedule {
  weekday: TouWindow[];
  saturday: TouWindow[];
  sunday: TouWindow[];
}

export interface TieredRateBracket {
  up_to_kwh: number | null;
  rate: number;
  non_summer_rate: number | null;
}

export interface TariffPreset {
  id: string;
  region: string;
  name_zh: string;
  name_en: string;
  description_zh: string;
  description_en: string;
  settings: Partial<TariffSetting>;
}

export interface TariffSetting {
  id: string;
  currency: CurrencyCode;
  tariff_mode: TariffMode;
  use_seasonal_rates: boolean;
  flat_rate: number;
  peak_rate: number;
  mid_peak_rate: number;
  off_peak_rate: number;
  non_summer_peak_rate: number;
  non_summer_mid_peak_rate: number;
  non_summer_off_peak_rate: number;
  peak_start_hour: number;
  peak_end_hour: number;
  weekend_off_peak: boolean;
  tou_schedule: TouSchedule;
  non_summer_tou_schedule: TouSchedule | null;
  billing_cycle_months: 1 | 2;
  tiered_baseline_kwh: number;
  tiered_rates: TieredRateBracket[];
  fixed_monthly_charge: number;
  tax_rate_pct: number;
  summer_months: number[];
  timezone_offset_hours: number;
  pue_factor: number;
  base_host_watts: number;
  co2_kg_per_kwh: number;
  monthly_budget: number | null;
  cloud_ref_preset: string;
  cloud_ref_input_usd_per_1m: number;
  cloud_ref_output_usd_per_1m: number;
  cloud_ref_embed_usd_per_1m: number;
  cloud_ref_image_usd_each: number;
  cloud_ref_fx_rate: number | null;
  updated_at?: string;
}

export interface CloudRefPreset {
  id: string;
  provider: string;
  name_zh: string;
  name_en: string;
  description_zh: string;
  description_en: string;
  input_usd_per_1m: number;
  output_usd_per_1m: number;
  embed_usd_per_1m: number;
  image_usd_each: number;
  checked: string;
}

export interface ElectricityBill {
  id: string;
  billing_date: string;
  period_start: string;
  period_end: string;
  label: string;
  category: BillCategory;
  node_id: string | null;
  kwh: number;
  cost: number;
  currency: CurrencyCode;
  peak_kwh: number | null;
  off_peak_kwh: number | null;
  notes: string | null;
  created_at: string;
  unit_rate?: number;
  telemetry_kwh?: number;
  telemetry_cost?: number;
  telemetry_days?: number;
  gpu_share_pct?: number | null;
}

export interface EnergyTimeseriesPoint {
  ts: string;
  label: string;
  avg_total_w: number;
  avg_gpu_w: number;
  max_total_w: number;
  min_total_w: number;
  kwh: number;
  cost: number;
  tariff_tier: TariffTier;
  avg_utilization: number | null;
  avg_temperature_c: number | null;
  samples: number;
}

export interface EnergyHeatmapCell {
  hour: number;
  avg_w: number;
  kwh: number;
  cost: number;
  samples: number;
  is_peak: boolean;
  tier?: TariffTier;
}

export interface EnergyGpuBreakdown {
  node_id: string;
  node_name: string;
  gpu_index: number;
  gpu_name: string;
  kwh: number;
  cost: number;
  share_pct: number;
  avg_w: number;
  max_w: number;
  avg_utilization: number | null;
  avg_temperature_c: number | null;
  idle_pct: number;
  idle_kwh: number;
  idle_cost: number;
  w_per_10pct_util: number | null;
  hours: number;
}

export interface EnergyModelBreakdown {
  model: string;
  is_idle: boolean;
  kwh: number;
  cost: number;
  share_pct: number;
  avg_w: number;
  hours: number;
  job_count: number;
  cost_per_job: number | null;
  total_tokens: number;
  cost_per_1k_tokens: number | null;
}

export interface EnergyInsight {
  id: string;
  severity: 'info' | 'positive' | 'warning';
  title_zh: string;
  title_en: string;
  body_zh: string;
  body_en: string;
  metric: string;
}

export interface EnergyAnalytics {
  range: EnergyRange;
  bucket_seconds: number;
  generated_at: string;
  tariff: TariffSetting;
  live: {
    gpu_power_w: number;
    host_overhead_w: number;
    psu_loss_w: number;
    total_power_w: number;
    current_rate: number;
    effective_current_rate?: number;
    current_tier: TariffTier;
    current_tier_index?: number | null;
    is_summer: boolean;
    cost_per_hour: number;
    cost_per_day: number;
    projected_month_cost_at_current: number;
    active_nodes: { node_id: string; node_name: string; gpu_power_w: number; total_power_w: number; gpu_count: number; simulated: boolean }[];
    live_gpus: { node_id: string; node_name: string; index: number; name: string; power_w: number; utilization: number | null; temperature_c: number | null; simulated: boolean }[];
  };
  summary: {
    sample_count: number;
    observed_hours: number;
    has_simulated: boolean;
    total_kwh: number;
    gpu_kwh: number;
    host_overhead_kwh: number;
    psu_loss_kwh: number;
    base_energy_cost?: number;
    fixed_charge_cost?: number;
    tax_cost?: number;
    total_cost: number;
    current_cycle_kwh?: number | null;
    peak_kwh: number;
    mid_peak_kwh?: number;
    off_peak_kwh: number;
    peak_kwh_share_pct: number;
    peak_cost: number;
    mid_peak_cost?: number;
    off_peak_cost: number;
    effective_rate: number;
    flat_equivalent_cost: number;
    tou_equivalent_cost: number;
    shift_50_peak_savings: number;
    co2_kg: number;
    stats: {
      mean_w: number;
      median_w: number;
      p95_w: number;
      max_w: number;
      min_w: number;
      std_w: number;
      load_factor: number;
      avg_utilization: number | null;
      avg_temperature_c: number | null;
    };
    forecast: {
      daily_avg_kwh: number;
      daily_avg_cost: number;
      projected_30d_kwh: number;
      projected_30d_cost: number;
      projected_30d_co2_kg: number;
      monthly_budget: number | null;
      budget_utilization_pct: number | null;
      projected_days_to_budget: number | null;
    };
  };
  cloud_savings?: {
    currency: string;
    fx_rate_per_usd: number;
    total_workloads: number;
    llm_jobs: number;
    embedding_jobs: number;
    image_jobs: number;
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
    embedding_tokens: number;
    images_generated: number;
    cloud_equivalent_usd: number;
    cloud_equivalent_cost: number;
    electricity_cost: number;
    net_savings: number;
    savings_pct: number | null;
    roi_multiple: number | null;
    breakdown: {
      llm_input_cost: number;
      llm_output_cost: number;
      embedding_cost: number;
      image_cost: number;
    };
    reference_preset: string;
    reference_name_zh: string;
    reference_name_en: string;
    reference_checked: string | null;
    fx_rate_auto: boolean;
    reference_rates_usd: {
      llm_input_per_1m: number;
      llm_output_per_1m: number;
      embedding_per_1m: number;
      image_each: number;
    };
    estimated: boolean;
  };
  timeseries: EnergyTimeseriesPoint[];
  heatmap: { max_w: number; days: { day: number; hours: EnergyHeatmapCell[] }[] };
  gpu_breakdown: EnergyGpuBreakdown[];
  node_breakdown: { node_id: string; node_name: string; kwh: number; gpu_kwh: number; cost: number; share_pct: number; avg_w: number; max_w: number; hours: number; simulated: boolean }[];
  model_breakdown: EnergyModelBreakdown[];
  bill_analytics: {
    count: number;
    total_kwh: number;
    total_cost: number;
    avg_unit_rate: number;
    mom_cost_change_pct: number | null;
    mom_kwh_change_pct: number | null;
    latest_bill: ElectricityBill | null;
    bills: ElectricityBill[];
  };
  insights: EnergyInsight[];
  available_nodes: { id: string; name: string }[];
}

export type McpRole = 'read' | 'infer' | 'admin';
export type AllowedApi = 'mcp' | 'api';

export interface ApiEndpointSpec {
  method: string;
  path: string;
  role: McpRole;
  category: string;
  summary_zh: string;
  summary_en: string;
}

export interface McpToolInfo {
  name: string;
  role: McpRole;
  category: string;
  summary_zh: string;
  summary_en: string;
}

export interface McpResourceInfo {
  uri: string;
  summary_zh: string;
  summary_en: string;
}

export interface McpPromptInfo {
  name: string;
  summary_zh: string;
  summary_en: string;
}

export interface McpInfo {
  protocol: string;
  default_port: number;
  api_port?: number;
  path: string;
  auth_enabled: boolean;
  auth_enforced_by_tokens: boolean;
  static_api_key_configured: boolean;
  require_auth_env: boolean;
  default_role: McpRole;
  active_tokens: number;
  total_tokens: number;
  total_requests: number;
  tools: McpToolInfo[];
  resources: McpResourceInfo[];
  prompts: McpPromptInfo[];
  api_endpoints?: ApiEndpointSpec[];
  api_base_paths?: { openai: string; rest: string };
}

export interface McpToken {
  id: string;
  name: string;
  source_tag: string;
  role: McpRole;
  allowed_apis?: AllowedApi[];
  token_prefix: string;
  notes: string | null;
  request_count: number;
  last_used_at: string | null;
  created_at: string;
  revoked_at: string | null;
  active: boolean;
}

export interface McpCreatedToken extends McpToken {
  token: string;
}

export interface SensorSeriesMeta {
  key: string;
  node_id: string;
  name: string;
  full_label: string;
}

export interface HardwareTimeseriesPoint {
  sensor_temps?: Record<string, number>;
  ts: string;
  label: string;
  avg_gpu_util: number | null;
  max_gpu_util: number | null;
  avg_vram_pct: number | null;
  max_vram_pct: number | null;
  avg_vram_gb: number | null;
  avg_temp_c: number | null;
  max_temp_c: number | null;
  avg_cpu_pct: number | null;
  avg_ram_pct: number | null;
  avg_disk_pct?: number | null;
  max_disk_pct?: number | null;
  min_disk_free_gb?: number | null;
  avg_power_w: number | null;
  avg_fan_pct: number | null;
  avg_clock_mhz: number | null;
  per_gpu_temp: Record<string, number>;
  per_gpu_util: Record<string, number>;
  samples: number;
}

export interface HardwareGpuSeriesMeta {
  key: string;
  node_id: string;
  node_name: string;
  gpu_index: number;
  label: string;
  full_label: string;
}

export interface HardwareThermalCurveBin {
  bin_start: number;
  bin_end: number;
  label: string;
  samples: number;
  avg_temp_c: number | null;
  max_temp_c: number | null;
  avg_power_w: number | null;
  avg_fan_pct: number | null;
}

export interface HardwareGpuProfile {
  node_id: string;
  node_name: string;
  gpu_index: number;
  gpu_name: string;
  health_grade: 'healthy' | 'watch' | 'hot';
  hours: number;
  samples: number;
  avg_util: number | null;
  p95_util: number | null;
  max_util: number | null;
  avg_temp_c: number | null;
  p95_temp_c: number | null;
  max_temp_c: number | null;
  avg_vram_pct: number | null;
  p95_vram_pct: number | null;
  max_vram_pct: number | null;
  peak_vram_gb: number | null;
  total_vram_gb: number | null;
  avg_power_w: number | null;
  max_power_w: number | null;
  avg_fan_pct: number | null;
  max_fan_pct: number | null;
  avg_clock_mhz: number | null;
  max_clock_mhz: number | null;
  cool_pct: number;
  warm_pct: number;
  hot_pct: number;
  idle_pct: number;
  moderate_pct: number;
  heavy_pct: number;
  live?: {
    online: boolean;
    name: string;
    utilization: number | null;
    memory_used_mb: number | null;
    memory_total_mb: number | null;
    temperature_c: number | null;
    power_w: number | null;
    power_limit_w: number | null;
    fan_speed_pct: number | null;
    clock_sm_mhz: number | null;
    clock_mem_mhz: number | null;
    pstate: string | null;
  } | null;
}

export interface HardwareHostProfile {
  node_id: string;
  node_name: string;
  simulated: boolean;
  hours: number;
  samples: number;
  avg_cpu_pct: number | null;
  p95_cpu_pct: number | null;
  max_cpu_pct: number | null;
  avg_ram_pct: number | null;
  p95_ram_pct: number | null;
  max_ram_pct: number | null;
  avg_cpu_temp_c: number | null;
  max_cpu_temp_c: number | null;
  latest_disk_pct: number | null;
  max_disk_pct?: number | null;
  latest_disk_free_gb?: number | null;
  min_disk_free_gb?: number | null;
  avg_load_1m: number | null;
  runtimes_uptime_pct: Record<string, number | null>;
  live?: {
    online: boolean;
    maintenance: boolean;
    cpu_percent: number | null;
    cpu_temp_c: number | null;
    ram_percent: number | null;
    ram_used_gb: number | null;
    ram_total_gb: number | null;
    disk_percent: number | null;
    disk_free_gb?: number | null;
    disk_total_gb?: number | null;
    disk_used_bytes?: number | null;
    disk_free_bytes?: number | null;
    disk_total_bytes?: number | null;
    disk_inode_percent?: number | null;
    disk_volumes?: DiskVolume[];
    load_avg_1m: number | null;
  } | null;
}

export interface HardwareEventItem {
  id: string;
  recorded_at: string;
  node_id: string;
  node_name: string;
  gpu_index: number | null;
  severity: 'info' | 'warning' | 'critical';
  event_type: string;
  metric_name: string | null;
  metric_value: number | null;
  threshold: number | null;
  message: string;
  acknowledged: boolean;
  simulated: boolean;
}

export type HardwareRange = EnergyRange | '15m';

export interface HardwareAnalytics {
  range: HardwareRange;
  bucket_seconds: number;
  generated_at: string;
  thresholds: {
    gpu_temp_warn_c: number;
    gpu_temp_crit_c: number;
    gpu_vram_warn_pct: number;
    gpu_vram_crit_pct: number;
    host_disk_warn_pct?: number;
    host_disk_crit_pct?: number;
    host_disk_warn_free_gb?: number;
    host_disk_crit_free_gb?: number;
  };
  summary: {
    health_score: number;
    sample_count: number;
    observed_hours: number;
    has_simulated: boolean;
    unacked_critical: number;
    unacked_warning: number;
    thermal: {
      mean_c: number | null;
      p50_c: number | null;
      p95_c: number | null;
      max_c: number | null;
      min_c: number | null;
      cool_pct: number;
      warm_pct: number;
      hot_pct: number;
      avg_fan_pct: number | null;
      avg_clock_mhz: number | null;
    };
    utilization: {
      mean_pct: number | null;
      p50_pct: number | null;
      p95_pct: number | null;
      max_pct: number | null;
      idle_pct: number;
      moderate_pct: number;
      heavy_pct: number;
    };
    vram: {
      mean_pct: number | null;
      p95_pct: number | null;
      max_pct: number | null;
      peak_gb: number | null;
      mean_gb: number | null;
    };
    host: {
      cpu_mean_pct: number | null;
      cpu_p95_pct: number | null;
      cpu_max_pct: number | null;
      ram_mean_pct: number | null;
      ram_p95_pct: number | null;
      ram_max_pct: number | null;
      disk_mean_pct?: number | null;
      disk_p95_pct?: number | null;
      disk_max_pct?: number | null;
      disk_latest_pct?: number | null;
      disk_min_free_gb?: number | null;
    };
    runtimes_uptime_pct: Record<string, number | null>;
  };
  sensor_series_meta?: SensorSeriesMeta[];
  gpu_series_meta: HardwareGpuSeriesMeta[];
  timeseries: HardwareTimeseriesPoint[];
  thermal_curve: HardwareThermalCurveBin[];
  gpu_profiles: HardwareGpuProfile[];
  host_profiles: HardwareHostProfile[];
  events: HardwareEventItem[];
  insights: EnergyInsight[];
  available_nodes: { id: string; name: string }[];
  available_gpu_indices: number[];
}

export interface StorageEntry {
  id:string; name:string; provider:string; kind:'file'|'ollama'; path?:string;
  size_bytes:number|null; allocated_bytes?:number|null; on_system_disk:boolean|null; deletable:boolean; delete_reason:string;
}
export interface ModelStorage {
  entries:StorageEntry[]; warnings:string[]; sampled_at?:number;
  disk?:{disk_total_bytes?:number|null; disk_used_bytes?:number|null; disk_free_bytes?:number|null};
}
