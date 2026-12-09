import { useMemo, useState } from 'react';
import { COMFY_PRESETS, DEFAULT_COMFY, EMPTY_SAMPLING, LLM_PRESETS, type ComfyGenState, type SamplingState } from './createJobPresets';

/** LLM sampling parameters plus the active preset; manual edits to preset-controlled fields switch it to 'custom'. */
export function useSamplingForm() {
  const [sampling, setSampling] = useState<SamplingState>(EMPTY_SAMPLING);
  const [activePreset, setActivePreset] = useState<string>('default');

  const updateSampling = <K extends keyof SamplingState>(key: K, value: SamplingState[K]) => {
    setSampling(prev => ({ ...prev, [key]: value }));
    if (key !== 'seed' && key !== 'stop' && key !== 'numCtx' && key !== 'reasoningEffort' && key !== 'think' && key !== 'draftNumPredict') {
      setActivePreset('custom');
    }
  };

  const applyLlmPreset = (presetId: string) => {
    const found = LLM_PRESETS.find(p => p.id === presetId);
    if (!found) return;
    setSampling(prev => ({ ...prev, ...found.values }));
    setActivePreset(presetId);
  };

  const resetSampling = () => {
    setSampling(EMPTY_SAMPLING);
    setActivePreset('default');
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

  return { sampling, activePreset, updateSampling, applyLlmPreset, resetSampling, advancedSamplingCount };
}

export type SamplingForm = ReturnType<typeof useSamplingForm>;

/** ComfyUI generation parameters, presets, reference-image and workflow file loading. */
export function useComfyGenForm() {
  const [comfyGen, setComfyGen] = useState<ComfyGenState>(DEFAULT_COMFY);
  const [activeComfyPreset, setActiveComfyPreset] = useState<string>('standard');

  const updateComfy = <K extends keyof ComfyGenState>(key: K, value: ComfyGenState[K]) => {
    setComfyGen(prev => ({ ...prev, [key]: value }));
    if (['steps', 'cfg', 'samplerName', 'scheduler', 'width', 'height'].includes(key)) {
      setActiveComfyPreset('custom');
    }
  };

  const applyComfyPreset = (presetId: string) => {
    const found = COMFY_PRESETS.find(p => p.id === presetId);
    if (!found) return;
    setComfyGen(prev => ({ ...prev, ...found.values }));
    setActiveComfyPreset(presetId);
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

  return {
    comfyGen, setComfyGen, activeComfyPreset, updateComfy, applyComfyPreset, resetComfyParams,
    handleInputImageFile, handleWorkflowFile, comfyAdvancedCount,
  };
}

export type ComfyGenForm = ReturnType<typeof useComfyGenForm>;
