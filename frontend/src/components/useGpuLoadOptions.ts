import { useMemo } from 'react';
import { estimateModelVram, modelDisplayName, useFavoriteModels, useModelMemory, type Job, type LlmRuntime, type Node } from '../api';
import { inferModelCategory } from '../modelCategory';
import { useI18n } from '../i18n';
import { type GpuPickerOption } from './GpuModelPicker';
import { comfyFolderForType, resolveComfyModelInfo } from './comfyModelInfo';
import { gpuCode } from './modelDrag';
import { providerControlState } from './gpuDeviceState';

export interface LoadableModel {
  id: string;
  name: string;
  displayName: string;
  provider: 'lmstudio' | 'ollama' | 'comfyui';
  modelType?: string;
  sizeBytes?: number | null;
}

/**
 * Models that can be loaded onto one GPU card, plus the picker rows describing where each is already resident.
 * Ordering: favourites, then most used, then most recently used, then name.
 */
export function useGpuLoadOptions({ node, gpuIndex, jobs, busy, simulated }: {
  node: Node;
  gpuIndex: number;
  jobs: Job[];
  busy: boolean;
  simulated: boolean;
}): { loadableModels: LoadableModel[]; pickerOptions: GpuPickerOption[] } {
  const { t } = useI18n();
  const { isFavorite } = useFavoriteModels();
  const { getRecordedVramMb, getUsageCount, getLastUsedAt } = useModelMemory();
  const isProviderControlDisabled = (provider: LlmRuntime | 'comfyui') => providerControlState(node, jobs, busy, provider).disabled;

  const loadableModels = useMemo(() => {
    if (simulated) return [];
    const hidden = new Set(node.hidden_models || []);
    const primary = node.default_runtime || 'lmstudio';
    const order = primary === 'lmstudio' ? (['lmstudio', 'ollama'] as const) : (['ollama', 'lmstudio'] as const);
    const items: LoadableModel[] = [];
    for (const provider of order) {
      if (node.metrics[provider]?.loaded_models_status !== 'online') continue;
      if (!node.capabilities.includes(`${provider}.model_control`)) continue;
      for (const m of (node.model_catalog || [])) {
        if (m.runtime !== provider || hidden.has(m.id)) continue;
        items.push({ id: m.id, name: m.name, displayName: modelDisplayName(node, m.id, m.name), provider, modelType: m.model_type, sizeBytes: m.size_bytes });
      }
    }
    if (node.metrics.comfyui?.status === 'online' && node.capabilities.includes('comfyui.model_control')) {
      const comfyItems = (node.model_catalog || [])
        .filter(m => m.runtime === 'comfyui' && !hidden.has(m.id))
        .sort((a, b) => {
          const rank = (mt?: string) => (mt === 'diffusion' ? 0 : mt === 'diffusion_gguf' ? 1 : mt === 'checkpoint' ? 2 : 3);
          const diff = rank(a.model_type) - rank(b.model_type);
          return diff !== 0 ? diff : a.name.localeCompare(b.name);
        });
      for (const m of comfyItems) {
        const displayName = modelDisplayName(node, m.id, m.name);
        items.push({ id: m.id, name: m.name, displayName, provider: 'comfyui', modelType: m.model_type, sizeBytes: m.size_bytes });
      }
    }
    return items.sort((a, b) => {
      const af = isFavorite(node.id, a.id) ? 0 : 1;
      const bf = isFavorite(node.id, b.id) ? 0 : 1;
      if (af !== bf) return af - bf;
      const useDiff = getUsageCount(node.id, b.id) - getUsageCount(node.id, a.id);
      if (useDiff !== 0) return useDiff;
      const lastDiff = getLastUsedAt(node.id, b.id).localeCompare(getLastUsedAt(node.id, a.id));
      if (lastDiff !== 0) return lastDiff;
      return a.displayName.localeCompare(b.displayName);
    });
  }, [getLastUsedAt, getUsageCount, isFavorite, node, simulated, t]);

  const comfyResidentMap = useMemo(() => {
    const map = new Map<string, { gpuIndex: number | null; vramBytes: number }>();
    const comfy = node.metrics.comfyui;
    const list = comfy?.loaded_models_telemetry === 'online'
      ? (comfy.loaded_models || [])
      : (comfy?.active_models || []);
    for (const m of list) {
      map.set(m.name, { gpuIndex: m.gpu_index ?? null, vramBytes: m.vram_bytes ?? 0 });
    }
    return map;
  }, [node.metrics.comfyui]);

  const residentIdSet = useMemo(() => {
    const set = new Set<string>();
    for (const provider of ['lmstudio', 'ollama'] as const) {
      for (const m of (node.metrics[provider]?.loaded_models || [])) set.add(`${provider}:${m.name}`);
    }
    for (const name of comfyResidentMap.keys()) set.add(`comfyui:${name}`);
    return set;
  }, [comfyResidentMap, node.metrics]);

  const pickerOptions = useMemo<GpuPickerOption[]>(() => {
    const lmsTag = node.metrics.lmstudio?.backend === 'direct_llama' ? 'GGUF' : 'LM Studio';
    return loadableModels.map(m => {
      const providerLabel = m.provider === 'lmstudio' ? lmsTag : m.provider === 'ollama' ? 'Ollama' : 'ComfyUI';
      const isLoaded = residentIdSet.has(m.id);
      const canPin = m.provider === 'lmstudio'
        ? node.metrics.lmstudio?.gpu_placement_supported !== false
        : m.provider === 'comfyui'
          ? m.modelType !== 'text_encoder' && node.metrics.comfyui?.gpu_placement_supported !== false
          : false;
      let loadedLabel: string | null = null;
      let observedMb: number | null = null;
      let comfyVramBytes: number | null = null;
      let alreadyHere = false;
      if (m.provider === 'comfyui') {
        const c = comfyResidentMap.get(m.name);
        if (c) {
          loadedLabel = c.gpuIndex != null ? gpuCode(c.gpuIndex) : t('已載入', 'Loaded');
          if (c.vramBytes > 0) comfyVramBytes = c.vramBytes;
          alreadyHere = canPin ? c.gpuIndex === gpuIndex : true;
        }
      } else {
        const r = (node.metrics[m.provider]?.loaded_models || []).find(lm => lm.name === m.name);
        if (r) {
          const obs = r.observed_gpus || [];
          const pinned = r.configured_placement?.mode === 'pinned' ? r.configured_placement.gpu_indices : [];
          if (obs.length) {
            loadedLabel = obs.map(g => gpuCode(g.index)).join(', ');
            observedMb = obs.reduce((s, g) => s + (g.memory_used_mb ?? 0), 0) || null;
          } else if (pinned.length) {
            loadedLabel = pinned.map(g => gpuCode(g)).join(', ');
          } else {
            loadedLabel = t('已載入', 'Loaded');
          }
          alreadyHere = canPin
            ? (pinned.length === 1 && pinned[0] === gpuIndex) || (obs.length === 1 && obs[0].index === gpuIndex)
            : true;
        }
      }
      const est = estimateModelVram({
        name: m.name,
        modelType: m.modelType,
        runtime: m.provider,
        sizeBytes: m.sizeBytes,
        observedMb,
        recordedVramMb: getRecordedVramMb(node.id, m.id),
        vramBytes: comfyVramBytes,
      });
      const providerDisabled = isProviderControlDisabled(m.provider);
      return {
        id: m.id,
        name: m.name,
        displayName: m.displayName,
        provider: m.provider,
        providerLabel,
        category: m.provider === 'comfyui' ? 'comfyui' : inferModelCategory(m.name, m.modelType),
        modelType: m.modelType,
        vramText: est.mb != null ? est.gbText : null,
        isLoaded,
        loadedLabel,
        alreadyHere,
        canPin,
        isReassign: canPin && isLoaded && !alreadyHere,
        disabled: providerDisabled,
        isFavorite: isFavorite(node.id, m.id),
        useCount: getUsageCount(node.id, m.id),
        lastUsedAt: getLastUsedAt(node.id, m.id),
        comfyInfo: m.provider === 'comfyui' ? resolveComfyModelInfo(m.name, comfyFolderForType(m.modelType), t, node.model_notes?.[m.id]) : undefined,
      };
    });
  }, [comfyResidentMap, getLastUsedAt, getRecordedVramMb, getUsageCount, gpuIndex, isFavorite, loadableModels, node, residentIdSet, t]);

  return { loadableModels, pickerOptions };
}
