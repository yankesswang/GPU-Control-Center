// Pure helpers for GPU cards: resident models per GPU, per-runtime control state and formatting.
import { modelDisplayName, type Job, type LlmRuntime, type LoadedModel, type Node } from '../api';

export const valid = (value?: number | null): value is number => value != null && Number.isFinite(value);

export const memory = (value?: number | null) => valid(value) ? (value / 1024).toFixed(1) : '—';

export const formatMb = (value?: number | null) => !valid(value) ? '—' : value >= 1024 ? `${(value / 1024).toFixed(2)} GiB` : `${Math.round(value)} MiB`;

export interface GpuResidentItem {
  id: string;
  rawName: string;
  provider: LlmRuntime;
  name: string;
  memory_used_mb: number | null;
  role: 'pinned' | 'auto' | 'context' | 'observed';
  loadedModel: LoadedModel;
}

export function runtimeProviderLabel(provider: LlmRuntime, directLlama = false, directLabel = 'Direct GGUF'): string {
  switch (provider) {
    case 'lmstudio': return directLlama ? directLabel : 'LM Studio';
    case 'ollama': return 'Ollama';
    case 'vllm': return 'vLLM';
    case 'mlx': return 'MLX';
    case 'llamacpp': return 'llama.cpp';
  }
}

export function residentsOnGpu(node: Node, gpuIndex: number): GpuResidentItem[] {
  const items: GpuResidentItem[] = [];
  for (const provider of ['lmstudio', 'ollama', 'vllm', 'llamacpp', 'mlx'] as const) {
    const models = node.metrics[provider]?.loaded_models || [];
    for (const model of models) {
      const obs = model.observed_gpus?.find(g => g.index === gpuIndex);
      if (!obs) continue;
      let role: GpuResidentItem['role'] = 'observed';
      const cfg = model.configured_placement;
      if (provider === 'lmstudio' && cfg) {
        if (cfg.mode === 'pinned') role = cfg.gpu_indices.includes(gpuIndex) ? 'pinned' : 'context';
        else if (cfg.mode === 'auto') role = 'auto';
      }
      const id = `${provider}:${model.name}`;
      items.push({ id, rawName: model.name, provider, name: modelDisplayName(node, id, model.name), memory_used_mb: obs.memory_used_mb, role, loadedModel: model });
    }
  }
  items.sort((a, b) => (b.memory_used_mb ?? -1) - (a.memory_used_mb ?? -1));
  return items;
}

export function providerControlState(node: Node, jobs: Job[], busy: boolean, provider: LlmRuntime | 'comfyui') {
  const activeJob = jobs.find(j => (j.node_id === node.id || j.parameters.target_node_id === node.id) && (['running', 'cancelling', 'unknown'].includes(j.status) || (j.status === 'queued' && !!j.parameters.model_action)));
  const latest = jobs.find(j => j.model.startsWith(`${provider}:`) && j.parameters.model_action && (j.node_id === node.id || j.parameters.target_node_id === node.id));
  const syncing = latest?.status === 'completed' && !!latest.finished_at && latest.finished_at > node.last_seen;
  const runtimeOnline = provider === 'comfyui'
    ? node.metrics.comfyui?.status === 'online'
    : node.metrics[provider]?.loaded_models_status === 'online';
  const cannotControl = provider === 'vllm' || provider === 'llamacpp' || busy || node.status !== 'online' || !runtimeOnline || !node.capabilities.includes(`${provider}.model_control`);
  const disabled = cannotControl || !!activeJob || syncing || node.maintenance;
  // A manual unload is accepted on a busy host or one in maintenance: it waits only for the
  // model's own jobs (server-side manual unload lane), so only an unreachable runtime blocks it.
  const unloadDisabled = cannotControl;
  return {activeJob, syncing, disabled, unloadDisabled};
}

/** Models with a manual unload queued or running for this host (keys are full model ids). */
export function pendingManualUnloads(node: Node, jobs: Job[]): Set<string> {
  return new Set(jobs
    .filter(j => ['queued', 'running', 'cancelling', 'unknown'].includes(j.status)
      && j.parameters.model_action === 'unload'
      && (j.parameters.target_node_id === node.id || j.node_id === node.id))
    .map(j => j.model));
}
