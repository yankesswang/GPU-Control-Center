import { useMemo } from 'react';
import type { LoadedModel, Model, Node } from '../api';

/**
 * Hosts a Create Job selection would run on: the online LM Studio host holding (or able to load) the model, and the
 * online ComfyUI host with its CLIP / VAE / LoRA files and GPU list. `preferredNodeId` wins when it qualifies.
 */
export function useCreateJobTargets({ nodes, model, selectedModelSpec, preferredNodeId }: {
  nodes: Node[];
  model: string;
  selectedModelSpec: Model | null;
  preferredNodeId: string;
}) {
  const isLmStudio = model.startsWith('lmstudio:');
  const isComfy = model.startsWith('comfyui:');
  const isComfyWorkflow = model === 'comfyui:workflow';
  const modelShortName = model.includes(':') ? model.split(':', 2)[1] : model;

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

  return { lmStudioTarget, comfyTarget };
}

export type ComfyTarget = ReturnType<typeof useCreateJobTargets>['comfyTarget'];
