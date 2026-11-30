import {useOperationErrorDismissals} from '../useOperationErrorDismissals';
import { useMemo, useState } from 'react';
import { ArrowDown, ArrowRight, ArrowUp, ArrowsLeftRight, CaretDown, CircleNotch, Cpu, Cube, Database, DesktopTower, DotsSixVertical, Eject, FlowArrow, Lightning, Pause, Play, Stack, Thermometer, Queue, CheckCircle, WarningCircle, X } from '@phosphor-icons/react';
import { estimateModelVram, formatBytes, modelDisplayName, useFavoriteModels, useModelMemory, type GPU, type Job, type LlmRuntime, type LoadedModel, type Node } from '../api';
import { inferModelCategory } from '../modelCategory';
import { useI18n } from '../i18n';
import { Badge, Empty, OpErrorBanner } from './ui';
import { GpuModelPicker, type GpuPickerOption } from './GpuModelPicker';
import { comfyFolderForType, resolveComfyModelInfo } from './comfyModelInfo';
import {EditableHostName} from './EditableHostName';
import {type ModelActionHandler, type ModelHiddenHandler, type ModelRenameHandler} from './ModelControls';
import {HostAuthControl} from './HostAuthDialogs';
import {HostResources} from './HostResources';
import {SSHTelemetryControl} from './SSHTelemetryControl';
import {
  buildComfyDragPayload,
  buildLmStudioDragPayload,
  evaluateGpuDrop,
  formatDragMb,
  gpuCode,
  useModelDrag,
} from './modelDrag';

const valid = (value?: number | null): value is number => value != null && Number.isFinite(value);
const memory = (value?: number | null) => valid(value) ? (value / 1024).toFixed(1) : '—';
const formatMb = (value?: number | null) => !valid(value) ? '—' : value >= 1024 ? `${(value / 1024).toFixed(2)} GiB` : `${Math.round(value)} MiB`;

interface GpuResidentItem {
  id: string;
  rawName: string;
  provider: LlmRuntime;
  name: string;
  memory_used_mb: number | null;
  role: 'pinned' | 'auto' | 'context' | 'observed';
  loadedModel: LoadedModel;
}

interface HostRuntimeChip {
  id: 'lmstudio' | 'ollama' | 'comfyui' | 'vllm' | 'llamacpp';
  label: string;
  count: number | null;
}

function hostOnlineRuntimes(node: Node): HostRuntimeChip[] {
  if (node.mode === 'demo' || node.status === 'offline') return [];
  const chips: HostRuntimeChip[] = [];
  const lms = node.metrics.lmstudio;
  if (lms?.status === 'online' || lms?.loaded_models_status === 'online') {
    chips.push({ id: 'lmstudio', label: 'LM Studio', count: Array.isArray(lms.loaded_models) ? lms.loaded_models.length : (lms.models ?? null) });
  }
  const ollama = node.metrics.ollama;
  if (ollama?.status === 'online' || ollama?.loaded_models_status === 'online') {
    chips.push({ id: 'ollama', label: 'Ollama', count: Array.isArray(ollama.loaded_models) ? ollama.loaded_models.length : (ollama.models ?? null) });
  }
  const comfy = node.metrics.comfyui;
  if (comfy?.status === 'online') {
    chips.push({ id: 'comfyui', label: 'ComfyUI', count: comfy.active_models?.length ?? null });
  }
  const vllm = node.metrics.vllm;
  if (vllm?.status === 'online' || vllm?.loaded_models_status === 'online') {
    chips.push({ id: 'vllm', label: 'vLLM', count: Array.isArray(vllm.loaded_models) ? vllm.loaded_models.length : (vllm.models ?? null) });
  }
  const llamacpp = node.metrics.llamacpp;
  if (llamacpp?.status === 'online' || llamacpp?.loaded_models_status === 'online') {
    chips.push({ id: 'llamacpp', label: 'llama.cpp', count: Array.isArray(llamacpp.loaded_models) ? llamacpp.loaded_models.length : (llamacpp.models ?? null) });
  }
  return chips;
}

function runtimeProviderLabel(provider: LlmRuntime, directLlama = false, directLabel = 'Direct GGUF'): string {
  switch (provider) {
    case 'lmstudio': return directLlama ? directLabel : 'LM Studio';
    case 'ollama': return 'Ollama';
    case 'vllm': return 'vLLM';
    case 'llamacpp': return 'llama.cpp';
  }
}

function residentsOnGpu(node: Node, gpuIndex: number): GpuResidentItem[] {
  const items: GpuResidentItem[] = [];
  for (const provider of ['lmstudio', 'ollama', 'vllm', 'llamacpp'] as const) {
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

function providerControlState(node: Node, jobs: Job[], busy: boolean, provider: LlmRuntime | 'comfyui') {
  const activeJob = jobs.find(j => (j.node_id === node.id || j.parameters.target_node_id === node.id) && (['running', 'cancelling', 'unknown'].includes(j.status) || (j.status === 'queued' && !!j.parameters.model_action)));
  const latest = jobs.find(j => j.model.startsWith(`${provider}:`) && j.parameters.model_action && (j.node_id === node.id || j.parameters.target_node_id === node.id));
  const syncing = latest?.status === 'completed' && !!latest.finished_at && latest.finished_at > node.last_seen;
  const runtimeOnline = provider === 'comfyui'
    ? node.metrics.comfyui?.status === 'online'
    : node.metrics[provider]?.loaded_models_status === 'online';
  const disabled = provider === 'vllm' || provider === 'llamacpp' || busy || !!activeJob || syncing || node.status !== 'online' || node.maintenance || !runtimeOnline || !node.capabilities.includes(`${provider}.model_control`);
  return {activeJob, syncing, disabled};
}

function UnmappedRemoteModels({node,busy,jobs,onModelAction}:{node:Node;busy:boolean;jobs:Job[];onModelAction?:ModelActionHandler}) {
  const {t} = useI18n();
  if (!node.connection_host || node.status === 'offline') return null;
  const models = (['lmstudio', 'ollama', 'vllm', 'llamacpp'] as const).flatMap(provider => {
    const runtime = node.metrics[provider];
    return (runtime?.loaded_models_status === 'online' ? runtime.loaded_models || [] : [])
      .filter(model => !model.observed_gpus?.length)
      .map(model => ({provider, model}));
  });
  if (!models.length) return null;
  return <div className="gcc-vram-list" aria-label={t('主機已載入的模型', 'Models Loaded on Host')}>
    {(node.metrics.gpus?.length || 0) > 1 && <small className="gcc-muted">{t('主機模型 · 尚未確認對應 GPU', 'Host models · GPU assignment unverified')}</small>}
    {models.map(({provider,model}) => {
      const modelId = `${provider}:${model.name}`;
      const canUnload = Boolean(
        onModelAction &&
        (provider === 'lmstudio' || provider === 'ollama') &&
        node.status === 'online' &&
        !node.maintenance &&
        node.capabilities.includes(`${provider}.model_control`),
      );
      const {activeJob, syncing, disabled} = providerControlState(node, jobs, busy, provider);
      const unloading = activeJob?.model === modelId && activeJob.parameters.model_action === 'unload';
      const unloadLabel = unloading
        ? activeJob.status === 'queued' ? t('等待中', 'Queued')
          : activeJob.status === 'unknown' ? t('待確認', 'Unconfirmed')
          : t('卸載中', 'Unloading')
        : syncing ? t('同步狀態中', 'Syncing') : t('卸載', 'Unload');
      return <div className="gcc-vram-item" key={provider + ':' + (model.instance_id || model.name)}>
        <div className="gcc-vram-item-head">
          <div className="gcc-vram-item-title">
            <span className="gcc-vram-dot is-resident" aria-hidden="true"/>
            <div className="gcc-vram-item-copy">
              <strong>{modelDisplayName(node, modelId, model.name)}</strong>
              <small>{runtimeProviderLabel(provider)} · {model.observed_status === 'cpu_only' ? 'CPU' : t('GPU 未確認', 'GPU unverified')}</small>
            </div>
          </div>
          <div className="gcc-vram-item-right">
            {canUnload && <button
              type="button"
              draggable={false}
              className="gcc-button gcc-button--unload gcc-gpu-action-btn"
              disabled={disabled}
              aria-label={t(`卸載 ${model.name}`, `Unload ${model.name}`)}
              onMouseDown={e => e.stopPropagation()}
              onClick={e => { e.stopPropagation(); onModelAction?.(node, modelId, 'unload'); }}
            >
              {unloading || syncing ? <CircleNotch size={13} className="gcc-spin"/> : <Eject size={13}/>}
              {unloadLabel}
            </button>}
          </div>
        </div>
      </div>;
    })}
  </div>;
}

function LoadRing({value,label,compact=false}:{value:number|null|undefined;label:string;compact?:boolean}) {
  const { t } = useI18n();
  const amount=valid(value) ? Math.max(0,Math.min(100,value)) : 0;
  const toneClass = !valid(value) ? 'is-idle' : amount >= 85 ? 'is-high' : amount > 5 ? 'is-active' : 'is-idle';
  return <div className={`gcc-load-ring ${toneClass}${compact ? ' is-compact' : ''}`} role="meter" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={valid(value) ? Math.round(amount) : undefined} aria-valuetext={valid(value) ? `${Math.round(amount)}%` : t('無資料', 'No data')}>
    <svg viewBox="0 0 100 100" aria-hidden="true"><circle className="gcc-ring-track" cx="50" cy="50" r="42"/><circle className="gcc-ring-fill" cx="50" cy="50" r="42" pathLength="100" strokeDasharray={`${amount} 100`} transform="rotate(-90 50 50)"/></svg>
    <div><strong>{valid(value) ? Math.round(value) : '—'}<small>{valid(value) ? '%' : ''}</small></strong><span>{label}</span></div>
  </div>;
}

function GraphicsCard() {
  const { t } = useI18n();
  return <svg className="gcc-card-illustration" viewBox="0 0 320 124" role="img" aria-label={t('顯示卡外形示意圖，非實際風扇轉速或硬體照片', 'Stylized GPU illustration (not live fan RPM or hardware photo)')}>
    <path className="gcc-board-bracket" d="M16 22h9v86h-9M16 34H8v18h8M16 65H8v18h8"/>
    <rect className="gcc-board-shell" x="25" y="20" width="280" height="82" rx="10"/>
    <path className="gcc-board-top" d="M36 20h256l-13-8H49z"/>
    {[78,165,252].map(cx => <g key={cx}><circle className="gcc-fan-rim" cx={cx} cy="61" r="32"/>{Array.from({length:7},(_,i) => <path className="gcc-fan-blade" key={i} d={`M${cx} 53c-17-17-26-6-25 4 8-8 15-2 19 5z`} transform={`rotate(${i*360/7} ${cx} 61)`}/>)}<circle className="gcc-fan-center" cx={cx} cy="61" r="7"/></g>)}
    <path className="gcc-board-connector" d="M89 102v9h38v-9m8 0v9h96v-9"/>
    {Array.from({length:16},(_,i) => <path className="gcc-connector-pin" d={`M${94+i*8} 104v5`} key={i}/>)}
    <path className="gcc-board-edge" d="M38 92h253M37 30h254"/>
    <rect className="gcc-board-indicator" x="285" y="56" width="8" height="10" rx="2"/>
  </svg>;
}

function GpuDevice({node,gpu,index,simulated,offline,residents,jobs,busy,onModelAction,wide=false,simple=false,onManageModels}:{node:Node;gpu:GPU;index:number;simulated:boolean;offline:boolean;residents:GpuResidentItem[];jobs:Job[];busy:boolean;onModelAction:ModelActionHandler;wide?:boolean;simple?:boolean;onManageModels?:(tab?:'llm'|'comfyui')=>void}) {
  const { locale, t, comfyRoleLabel, processCategoryLabel, translateApiText } = useI18n();
  const { isFavorite } = useFavoriteModels();
  const { getRecordedVramMb, getUsageCount, getLastUsedAt } = useModelMemory();
  const { dragItem, dropTarget, startDrag, endDrag, setDropTarget, handleDropOnGpu } = useModelDrag();
  const gpuIndex = gpu.index ?? index;
  const hostGpuCount = (node.metrics.gpus || []).length;
  const ratio=valid(gpu.memory_used_mb) && valid(gpu.memory_total_mb) && gpu.memory_total_mb>0 ? gpu.memory_used_mb/gpu.memory_total_mb*100 : null;
  const highMemory=ratio!==null && ratio>90;

  const trackedMb = residents.reduce((sum, r) => sum + (valid(r.memory_used_mb) ? r.memory_used_mb : 0), 0);
  const otherProcesses = useMemo(() => (simulated ? [] : (gpu.other_processes || [])), [gpu.other_processes, simulated]);
  const otherComputeMb = otherProcesses.reduce((sum, p) => sum + (valid(p.memory_used_mb) ? p.memory_used_mb : 0), 0);
  const systemRemainderMb = !simulated && valid(gpu.memory_used_mb) ? Math.max(0, gpu.memory_used_mb - trackedMb - otherComputeMb) : 0;
  const showSystemRow = !simulated && valid(gpu.memory_used_mb) && systemRemainderMb >= 64;
  const totalOtherMb = otherComputeMb + (showSystemRow ? systemRemainderMb : 0);

  const activeJob = jobs.find(j => (j.node_id === node.id || j.parameters.target_node_id === node.id) && (['running', 'cancelling', 'unknown'].includes(j.status) || (j.status === 'queued' && !!j.parameters.model_action)));
  const isProviderControlDisabled = (provider: LlmRuntime | 'comfyui') => providerControlState(node, jobs, busy, provider).disabled;

  const comfyLoadableSet = useMemo(
    () => new Set((node.model_catalog || []).filter(m => m.runtime === 'comfyui').map(m => m.name)),
    [node.model_catalog],
  );
  const canDragLms = !simulated && hostGpuCount > 1 && node.metrics.lmstudio?.gpu_placement_supported !== false && !isProviderControlDisabled('lmstudio');
  const canDragComfy = !simulated && hostGpuCount > 1 && node.metrics.comfyui?.gpu_placement_supported !== false && !isProviderControlDisabled('comfyui');
  const dropEval = !simulated && dragItem ? evaluateGpuDrop(dragItem, node, gpu, gpuIndex, jobs, busy, locale) : null;
  const isDropOver = dropTarget?.nodeId === node.id && dropTarget.gpuIndex === gpuIndex;
  const isDropReady = Boolean(!simulated && dragItem && dropEval?.allowed);
  const isIncoming = Boolean(
    !simulated &&
    activeJob &&
    activeJob.parameters.model_action === 'load' &&
    activeJob.parameters.gpu_indices?.includes(gpuIndex),
  );
  const incomingLabel = isIncoming && activeJob
    ? modelDisplayName(node, activeJob.model, activeJob.model.replace(/^(lmstudio|ollama|comfyui|vllm|llamacpp):/, ''))
    : null;
  const hasDraggableResident = canDragLms && residents.some(r => r.provider === 'lmstudio');

  const loadableModels = useMemo(() => {
    if (simulated) return [];
    const hidden = new Set(node.hidden_models || []);
    const primary = node.default_runtime || 'lmstudio';
    const order = primary === 'lmstudio' ? (['lmstudio', 'ollama'] as const) : (['ollama', 'lmstudio'] as const);
    const items: { id: string; name: string; displayName: string; provider: 'lmstudio' | 'ollama' | 'comfyui'; modelType?: string; sizeBytes?: number | null }[] = [];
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

  const deviceStateClass = offline || !valid(gpu.utilization)
    ? 'is-idle'
    : gpu.utilization >= 90
      ? 'is-high'
      : gpu.utilization > 5
        ? 'is-active'
        : 'is-idle';
  const deviceStateText = offline
    ? t('最後數據', 'Last Snapshot')
    : !valid(gpu.utilization)
      ? t('無數據', 'No Telemetry')
      : gpu.utilization >= 90
        ? t('高負載', 'High Load')
        : gpu.utilization > 5
          ? t('使用中', 'Active')
          : t('低負載', 'Idle');

  const tempClass = !valid(gpu.temperature_c)
    ? ''
    : gpu.temperature_c >= 75
      ? ' is-hot'
      : gpu.temperature_c >= 55
        ? ' is-warm'
        : ' is-cool';

  const deviceDropClass = [
    'gcc-device',
    simple ? 'gcc-device-clean' : '',
    wide ? 'is-wide' : '',
    highMemory ? 'is-memory-high' : '',
    offline ? 'is-stale' : '',
    isDropReady ? 'is-drop-ready' : '',
    isDropOver && dropEval?.allowed ? (dropEval.insufficientVram ? 'is-drop-warning' : 'is-drop-over') : '',
    isDropOver && dropEval && !dropEval.allowed ? 'is-drop-blocked' : '',
  ].filter(Boolean).join(' ');

  const isUnifiedMemory = gpu.unified_memory === true;
  const hasAnyUsage = residents.length > 0 || (isIncoming && !!incomingLabel) || otherProcesses.length > 0;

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

  const anyLoadEnabled = pickerOptions.some(o => !o.disabled);
  const activeLoadOnThisGpu = activeJob && activeJob.parameters.model_action === 'load'
    && (!activeJob.parameters.gpu_indices?.length || activeJob.parameters.gpu_indices.includes(gpuIndex));
  const loadingTriggerLabel = activeLoadOnThisGpu
    ? t(
      `正在載入 ${modelDisplayName(node, activeJob.model, activeJob.model.replace(/^(lmstudio|ollama|comfyui|vllm|llamacpp):/, ''))}…`,
      `Loading ${modelDisplayName(node, activeJob.model, activeJob.model.replace(/^(lmstudio|ollama|comfyui|vllm|llamacpp):/, ''))}…`,
    )
    : null;

  const quickLoadControl = loadableModels.length > 0 ? (
    <div className="gcc-gpu-quickload">
      <GpuModelPicker
        options={pickerOptions}
        triggerLabel={hostGpuCount > 1 ? t(`載入模型至 ${gpuCode(gpuIndex)}`, `Load model to ${gpuCode(gpuIndex)}`) : t('選擇模型並載入', 'Load a model')}
        triggerHint={t(`${loadableModels.length} 個可用`, `${loadableModels.length} available`)}
        loadingLabel={loadingTriggerLabel}
        disabled={busy || !anyLoadEnabled}
        ariaLabel={t(`選擇並載入模型至 ${gpuCode(gpuIndex)}`, `Select and load model onto ${gpuCode(gpuIndex)}`)}
        onLoad={opt => {
          const shouldReplace = opt.provider === 'comfyui' ? Boolean(opt.isReassign) : opt.isLoaded;
          onModelAction(node, opt.id, 'load', opt.canPin ? [gpuIndex] : null, shouldReplace);
        }}
      />
    </div>
  ) : null;

  return <section
    className={deviceDropClass}
    aria-label={`GPU ${gpuIndex} ${gpu.name}`}
    onDragOver={e => {
      if (simulated || !dragItem) return;
      e.preventDefault();
      e.dataTransfer.dropEffect = dropEval?.allowed ? 'move' : 'none';
      if (!isDropOver) setDropTarget({ nodeId: node.id, gpuIndex });
    }}
    onDragLeave={e => {
      if (!e.currentTarget.contains(e.relatedTarget as globalThis.Node | null)) {
        if (isDropOver) setDropTarget(null);
      }
    }}
    onDrop={e => {
      if (simulated) return;
      handleDropOnGpu(e, node, gpu, gpuIndex);
    }}
  >
    <div className="gcc-device-body">
      <div className="gcc-device-telemetry">
        <div className="gcc-device-head">
          <div>
            <div style={{display:'inline-flex',flexWrap:'wrap',alignItems:'center',gap:6}}>
              <span className="gcc-device-label">GPU {String(gpuIndex).padStart(2,'0')}</span>
              {isUnifiedMemory && (
                <span className="gcc-gpu-section-tag">
                  {t('統一記憶體', 'Unified Memory')}
                  {valid(gpu.cores) ? t(` · ${gpu.cores} 核心`, ` · ${gpu.cores} cores`) : ''}
                </span>
              )}
            </div>
            <h4>{gpu.name.replace('NVIDIA GeForce ','')}</h4>
          </div>
          <span className={`gcc-device-state ${deviceStateClass}`}>{deviceStateText}</span>
        </div>
        <GraphicsCard/>
        <div className="gcc-device-readings">
          <LoadRing value={gpu.utilization} label={t('運算負載', 'GPU Load')}/>
          <div className="gcc-memory-readout">
            <span><Database size={15}/>{isUnifiedMemory ? t('統一記憶體', 'Unified Memory') : t('顯存容量', 'VRAM Usage')}{ratio !== null && <b className="gcc-memory-pct">{Math.round(ratio)}%</b>}</span>
            <strong>{memory(gpu.memory_used_mb)}<small> / {memory(gpu.memory_total_mb)} GB</small></strong>
            <div
              className="gcc-memory-cells"
              role="meter"
              aria-label={isUnifiedMemory ? t(`GPU ${gpuIndex} 統一記憶體使用率`, `GPU ${gpuIndex} unified memory utilization`) : t(`GPU ${gpuIndex} 顯存使用率`, `GPU ${gpuIndex} VRAM utilization`)}
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={ratio===null ? undefined : Math.round(ratio)}
              aria-valuetext={ratio===null ? t('等待顯存資料', 'Waiting for VRAM telemetry') : t(`已使用 ${Math.round(ratio)}%`, `${Math.round(ratio)}% used`)}
            >{Array.from({length:12},(_,i) => <span key={i}><i style={{transform:`scaleY(${ratio===null ? 0 : Math.max(0,Math.min(1,ratio/100*12-i))})`}}/></span>)}</div>
          </div>
        </div>
        <div className="gcc-device-vitals"><div className={`gcc-vital--temp${tempClass}`}><Thermometer size={20}/><span>{t('溫度', 'Temp')}<strong>{valid(gpu.temperature_c) ? Math.round(gpu.temperature_c) : '—'}{valid(gpu.temperature_c) && <small>°C</small>}</strong></span></div><div className="gcc-vital--power"><Lightning size={20}/><span>{t('功耗', 'Power')}<strong>{valid(gpu.power_w) ? Math.round(gpu.power_w) : '—'}{valid(gpu.power_w) && <small>W</small>}</strong></span></div></div>
      </div>
      {!simulated && <div className="gcc-device-workloads">
        {simple ? (
          <>
            {!hasAnyUsage ? loadableModels.length === 0 && (
              <div className="gcc-vram-idle-box">
                <p>{t('目前沒有可載入的模型，請至模型管理確認模型與執行器連線。', 'No loadable models available. Check models and runtime connection in model management.')}</p>
                {onManageModels && <button type="button" className="gcc-button gcc-btn-sm" onClick={() => onManageModels('llm')}>
                  <Stack size={14}/>{t('管理模型', 'Manage Models')}<ArrowRight size={13}/>
                </button>}
              </div>
            ) : (
              <div className="gcc-vram-list">
                {residents.map((item, i) => {
                  const isServerManaged = item.provider === 'vllm' || item.provider === 'llamacpp';
                  const unloading = activeJob?.model === item.id && activeJob.parameters.model_action === 'unload';
                  const unloadDisabled = isServerManaged || isProviderControlDisabled(item.provider);
                  return <div key={`${item.id}-${i}`} className="gcc-vram-item">
                    <div className="gcc-vram-item-head">
                      <div className="gcc-vram-item-title">
                        <span className="gcc-vram-dot is-resident" aria-hidden="true"/>
                        <div className="gcc-vram-item-copy">
                          <strong title={item.name}>{item.name}</strong>
                          <small>{runtimeProviderLabel(item.provider)}</small>
                        </div>
                      </div>
                      <div className="gcc-vram-item-right">
                        <code className="gcc-vram-size">{formatMb(item.memory_used_mb)}</code>
                        {isServerManaged ? (
                          <span className="gcc-gpu-section-tag">{t('伺服器常駐', 'Server-managed')}</span>
                        ) : (
                          <button type="button" draggable={false} className="gcc-button gcc-button--unload gcc-gpu-action-btn" disabled={unloadDisabled} onMouseDown={e => e.stopPropagation()} onClick={e => { e.stopPropagation(); onModelAction(node, item.id, 'unload'); }}>
                            {unloading ? <CircleNotch size={13} className="gcc-spin"/> : <Eject size={13}/>}
                            {unloading ? t('卸載中', 'Unloading') : t('卸載', 'Unload')}
                          </button>
                        )}
                      </div>
                    </div>
                  </div>;
                })}
                {isIncoming && incomingLabel && <div className="gcc-vram-item">
                  <div className="gcc-vram-item-head">
                    <div className="gcc-vram-item-title">
                      <CircleNotch size={13} className="gcc-spin gcc-accent-text"/>
                      <div className="gcc-vram-item-copy">
                        <strong>{incomingLabel}</strong>
                        <small>{t('正在載入中…', 'Loading…')}</small>
                      </div>
                    </div>
                  </div>
                </div>}
                {otherProcesses.map((proc, i) => {
                  const isComfy = proc.category === 'comfyui';
                  const freeingComfy = isComfy && activeJob?.model === 'comfyui:*' && activeJob.parameters.model_action === 'unload';
                  const canFreeComfy = isComfy && !isProviderControlDisabled('comfyui');
                  const procModels = proc.models || [];
                  const comfy = node.metrics.comfyui;
                  const comfyRunning = isComfy && (comfy?.running?.length || 0) > 0;
                  const comfyTelemetryOnline = comfy?.loaded_models_telemetry === 'online';
                  const comfyDev = comfy?.devices?.find(d => d.index === gpuIndex);
                  const comfyAllocBytes = comfyDev?.torch_vram_total != null && comfyDev?.torch_vram_free != null
                    ? Math.max(0, comfyDev.torch_vram_total - comfyDev.torch_vram_free)
                    : (comfyDev?.torch_vram_total ?? 0);
                  const comfyHasCacheOnGpu = isComfy && (
                    procModels.length > 0
                    || (comfyTelemetryOnline
                      ? ((comfy?.loaded_models?.length || 0) > 0 && comfyAllocBytes >= 64 * 1024 ** 2)
                      : (comfyAllocBytes >= 64 * 1024 ** 2 || (proc.memory_used_mb ?? 0) >= 1024))
                  );
                  const showFreeComfyBtn = isComfy && node.capabilities.includes('comfyui.model_control') && (comfyRunning || comfyHasCacheOnGpu || freeingComfy);
                  return <div className="gcc-vram-item" key={`${proc.pid ?? proc.label}-${i}`}>
                    <div className="gcc-vram-item-head">
                      <div className="gcc-vram-item-title">
                        <span className={`gcc-vram-dot${isComfy ? (comfyRunning ? ' is-resident' : comfyHasCacheOnGpu ? ' is-cached' : '') : ''}`} aria-hidden="true"/>
                        <div className="gcc-vram-item-copy">
                          <strong>{translateApiText(proc.label)}</strong>
                          <small>
                            {comfyRunning
                              ? t('運作中', 'Running')
                              : isComfy
                                ? (comfyHasCacheOnGpu ? t('快取常駐', 'Cached') : t('待機 · 無常駐模型', 'Idle · No models'))
                                : processCategoryLabel(proc.category)}
                            {!isComfy && proc.pid != null ? ` · PID ${proc.pid}` : ''}
                          </small>
                        </div>
                      </div>
                      <div className="gcc-vram-item-right">
                        <code className="gcc-vram-size">{formatMb(proc.memory_used_mb)}</code>
                        {showFreeComfyBtn && <button
                          type="button"
                          draggable={false}
                          className="gcc-button gcc-button--unload gcc-gpu-action-btn"
                          disabled={!canFreeComfy}
                          title={node.maintenance ? t('主機維護中，請先恢復接單', 'Host is in maintenance mode') : comfyRunning ? t('ComfyUI 運算中', 'ComfyUI is currently running') : t('釋放顯存快取', 'Free VRAM cache')}
                          onMouseDown={e => e.stopPropagation()}
                          onClick={e => { e.stopPropagation(); onModelAction(node, 'comfyui:*', 'unload'); }}
                        >
                          {freeingComfy ? <CircleNotch size={13} className="gcc-spin"/> : <Eject size={13}/>}
                          {freeingComfy ? t('釋放中', 'Freeing') : t('釋放顯存', 'Free VRAM')}
                        </button>}
                      </div>
                    </div>
                    {procModels.length > 0 && (() => {
                      const primaries = procModels.filter(m => m.role === 'diffusion' || m.role === 'checkpoint');
                      const leadModels = primaries.length > 0 ? primaries : [procModels[0]];
                      const leadSet = new Set(leadModels);
                      const companions = procModels.filter(m => !leadSet.has(m));
                      const companionRoles = [...new Set(companions.map(m => comfyRoleLabel(m.role)))];
                      const fullTooltip = procModels
                        .map(m => `${comfyRoleLabel(m.role)}: ${isComfy ? modelDisplayName(node, `comfyui:${m.name}`, m.name) : m.name}${m.vram_bytes ? ` (${formatBytes(m.vram_bytes)})` : ''}`)
                        .join('\n');
                      return <div className="gcc-vram-bundle" title={fullTooltip}>
                        {leadModels.map((m, mi) => {
                          const display = isComfy ? modelDisplayName(node, `comfyui:${m.name}`, m.name) : m.name;
                          return <div className="gcc-vram-bundle-row" key={`${m.name}-${mi}`}>
                            <span className="gcc-vram-bundle-name">{display}</span>
                            {mi === 0 && companionRoles.length > 0 && (
                              <span className="gcc-vram-bundle-extras">
                                +{companionRoles.join(t('、', ', '))}
                              </span>
                            )}
                          </div>;
                        })}
                      </div>;
                    })()}
                  </div>;
                })}
              </div>
            )}
          </>
        ) : (
        <>
        <div className="gcc-gpu-models">
      <div className="gcc-gpu-section-head">
        <span className="gcc-gpu-models-label">
          <Stack size={14}/>
          <span>{t('此卡模型', 'Resident Models')}</span>
          <span className="gcc-gpu-section-tag">{t('實際觀測', 'Observed')}</span>
          {hasDraggableResident && !dragItem && <em className="gcc-drag-inline-hint">{t('可拖曳換卡', 'Drag to move')}</em>}
        </span>
        {trackedMb > 0 ? (
          <code className="gcc-gpu-section-total">{formatMb(trackedMb)}</code>
        ) : (
          <span className="gcc-gpu-idle-badge"><i aria-hidden="true"/>{t('待命', 'Standby')}</span>
        )}
      </div>
      {dragItem && isDropOver && dropEval && (
        <div className={`gcc-drop-banner${!dropEval.allowed ? ' is-blocked' : dropEval.insufficientVram ? ' is-warning' : ' is-ready'}`}>
          {!dropEval.allowed ? (
            <span>{dropEval.reason}</span>
          ) : dropEval.insufficientVram ? (
            <>
              <WarningCircle size={14}/>
              <span>{t(`顯存可能不足（模型約 ${formatDragMb(dropEval.estimatedVramMb)} / 此卡可用 ${formatDragMb(dropEval.effectiveFreeMb)}），放開後確認`, `Low VRAM (model ~${formatDragMb(dropEval.estimatedVramMb)} / free ${formatDragMb(dropEval.effectiveFreeMb)}). Drop to confirm.`)}</span>
            </>
          ) : (
            <>
              <ArrowsLeftRight size={14}/>
              <span>{t(`放開以${dragItem.isLoaded ? '搬移' : '載入'}「${dragItem.displayName}」至 ${gpuCode(gpuIndex)}${dropEval.effectiveFreeMb != null ? `（可用 ${formatDragMb(dropEval.effectiveFreeMb)}）` : ''}`, `Drop to ${dragItem.isLoaded ? 'move' : 'load'} "${dragItem.displayName}" onto ${gpuCode(gpuIndex)}${dropEval.effectiveFreeMb != null ? ` (${formatDragMb(dropEval.effectiveFreeMb)} free)` : ''}`)}</span>
            </>
          )}
        </div>
      )}
      {dragItem && !isDropOver && isDropReady && dropEval && (
        <div className={`gcc-drop-cue${dropEval.insufficientVram ? ' is-warning' : ''}`}>
          <ArrowsLeftRight size={13}/>
          <span>{t(`拖曳至此可移至 ${gpuCode(gpuIndex)}${dropEval.effectiveFreeMb != null ? ` · 可用 ${formatDragMb(dropEval.effectiveFreeMb)}` : ''}`, `Drop here to move to ${gpuCode(gpuIndex)}${dropEval.effectiveFreeMb != null ? ` · ${formatDragMb(dropEval.effectiveFreeMb)} free` : ''}`)}</span>
        </div>
      )}
      {(residents.length > 0 || (isIncoming && incomingLabel)) ? <ul>{residents.map((item,i)=>{
        const isServerManaged = item.provider === 'vllm' || item.provider === 'llamacpp';
        const unloading = activeJob?.model === item.id && activeJob.parameters.model_action === 'unload';
        const unloadDisabled = isServerManaged || isProviderControlDisabled(item.provider);
        const draggable = item.provider === 'lmstudio' && canDragLms;
        const isSelfDragging = dragItem?.nodeId === node.id && dragItem.modelId === item.id;
        const isMovingOut = Boolean(
          activeJob &&
          activeJob.model === item.id &&
          activeJob.parameters.model_action === 'load' &&
          !activeJob.parameters.gpu_indices?.includes(gpuIndex),
        );
        const providerTitle = runtimeProviderLabel(item.provider, node.metrics.lmstudio?.backend==='direct_llama', t('GGUF 直載', 'Direct GGUF'));
        return <li
          key={`${item.id}-${i}`}
          draggable={draggable}
          className={`gcc-gpu-resident-row${item.role === 'pinned' ? ' is-pinned' : ''}${draggable ? ' is-draggable-row' : ''}${isSelfDragging ? ' is-dragging' : ''}${isMovingOut ? ' is-moving-out' : ''}`}
          title={
            item.provider === 'ollama'
              ? t('Ollama 目前不支援逐模型指定 GPU 搬移', 'Ollama does not currently support per-model GPU pinning')
              : isServerManaged
                ? t(`${providerTitle} 由伺服器管理模型常駐`, `${providerTitle} manages model residency at the server level`)
                : draggable
                  ? t(`拖曳 ${item.name} 至另一張 GPU 卡片以搬移`, `Drag ${item.name} to another GPU card to relocate`)
                  : undefined
          }
          onDragStart={e => {
            if (!draggable) return;
            startDrag(e, buildLmStudioDragPayload(node, item.rawName, item.loadedModel, gpuIndex));
          }}
          onDragEnd={endDrag}
        >
          <div className="gcc-gpu-model-left">
            {draggable && <span className="gcc-drag-handle" aria-hidden="true"><DotsSixVertical size={14}/></span>}
            <span className="gcc-gpu-resident-dot" aria-hidden="true"/>
            <div>
              <strong>{item.name}</strong>
              <small>
                {providerTitle}
                {item.role==='pinned' ? t(' · 指定此卡', ' · Pinned') : item.role==='auto' ? t(' · 自動分配', ' · Auto') : item.role==='context' ? t(' · 附帶顯存', ' · Context VRAM') : ''}
                {item.provider==='ollama' && hostGpuCount > 1 ? t(' · 不支援拖移', ' · Drag unsupported') : ''}
                {isMovingOut ? t(' · 正在移出…', ' · Relocating…') : ''}
              </small>
            </div>
          </div>
          <div className="gcc-gpu-model-right">
            <code>{formatMb(item.memory_used_mb)}</code>
            {isServerManaged ? (
              <span className="gcc-gpu-section-tag">{t('伺服器常駐', 'Server-managed')}</span>
            ) : (
              <button
                type="button"
                draggable={false}
                className="gcc-button gcc-button--unload gcc-gpu-action-btn"
                disabled={unloadDisabled}
                aria-label={t(`卸載 ${item.name}`, `Unload ${item.name}`)}
                title={t(`從 ${runtimeProviderLabel(item.provider)} 卸載此模型`, `Unload this model from ${runtimeProviderLabel(item.provider)}`)}
                onMouseDown={e => e.stopPropagation()}
                onClick={e => { e.stopPropagation(); onModelAction(node, item.id, 'unload'); }}
              >
                {unloading ? <CircleNotch size={13} className="gcc-spin"/> : <Eject size={13}/>}
                {unloading ? t('卸載中', 'Unloading') : t('卸載', 'Unload')}
              </button>
            )}
          </div>
        </li>;
      })}
      {isIncoming && incomingLabel && <li className="gcc-gpu-incoming-row">
        <div className="gcc-gpu-model-left">
          <CircleNotch size={14} className="gcc-spin gcc-accent-text"/>
          <div>
            <strong>{incomingLabel}</strong>
            <small>{activeJob?.status === 'queued' ? t('等待 Agent 派送至此卡…', 'Waiting for agent dispatch to this GPU…') : t('正在載入至此卡…', 'Loading onto this GPU…')}</small>
          </div>
        </div>
      </li>}
      </ul> : <div className="gcc-gpu-models-empty">
        <span className="gcc-gpu-empty-icon" aria-hidden="true"><Cube size={15}/></span>
        <div className="gcc-gpu-empty-copy">
          <strong>{t('目前無已觀測常駐模型', 'No resident models observed')}</strong>
          <span>{loadableModels.length > 0 ? t('可由下方快速指派模型載入至此卡', 'Use quick assign below to load a model onto this GPU') : t('此卡目前無常駐推論模型', 'No active inference models on this card')}</span>
        </div>
      </div>}

    </div>
    {(otherProcesses.length > 0 || showSystemRow) && <div className="gcc-gpu-other">
      <div className="gcc-gpu-section-head">
        <span className="gcc-gpu-models-label">
          <span>{t('其他程序顯存', 'Other GPU Processes')}</span>
          <span className="gcc-gpu-section-tag">{t('非本平台託管', 'Unmanaged')}</span>
        </span>
        <code className="gcc-gpu-section-total is-muted">{formatMb(totalOtherMb)}</code>
      </div>
      <ul>
        {otherProcesses.map((proc, i) => {
          const isComfy = proc.category === 'comfyui';
          const freeingComfy = isComfy && activeJob?.model === 'comfyui:*' && activeJob.parameters.model_action === 'unload';
          const canFreeComfy = isComfy && !isProviderControlDisabled('comfyui');
          const procModels = proc.models || [];
          const comfyRunning = isComfy && (node.metrics.comfyui?.running?.length || 0) > 0;
          return <li key={`${proc.pid ?? proc.label}-${i}`} className={procModels.length > 0 ? 'has-models' : undefined}>
            <div className="gcc-gpu-other-head">
              <div>
                <strong>{translateApiText(proc.label)}</strong>
                <small>
                  {processCategoryLabel(proc.category)}
                  {proc.pid != null ? ` · PID ${proc.pid}` : ''}
                  {isComfy && procModels.length > 0 ? (comfyRunning ? t(' · 執行中', ' · Running') : t(' · 快取中', ' · Cached')) : ''}
                </small>
              </div>
              <div className="gcc-gpu-model-right">
                <code>{formatMb(proc.memory_used_mb)}</code>
                {isComfy && node.capabilities.includes('comfyui.model_control') && <button
                  type="button"
                  className="gcc-button gcc-button--unload gcc-gpu-action-btn"
                  disabled={!canFreeComfy}
                  title={t('清空 ComfyUI 顯存快取', 'Free ComfyUI VRAM cache')}
                  onClick={() => onModelAction(node, 'comfyui:*', 'unload')}
                >
                  {freeingComfy ? <CircleNotch size={13} className="gcc-spin"/> : <Eject size={13}/>}
                  {freeingComfy ? t('釋放中', 'Freeing') : t('釋放快取', 'Free Cache')}
                </button>}
              </div>
            </div>
            {procModels.length > 0 && <details className="gcc-gpu-proc-disclosure">
              <summary>
                <span>
                  <Stack size={13}/>
                  {t(`已載入 ${procModels.length} 個模型`, `${procModels.length} loaded models`)}
                  {procModels[0] && <code className="gcc-gpu-proc-compact-name" title={procModels[0].name}>{isComfy ? modelDisplayName(node, `comfyui:${procModels[0].name}`, procModels[0].name) : procModels[0].name}</code>}
                </span>
                <CaretDown size={14} aria-hidden="true"/>
              </summary>
              <ul className="gcc-gpu-proc-compact-list" aria-label={t(`${proc.label} 使用中的模型`, `Active models in ${proc.label}`)}>
                {procModels.map((m, mi) => {
                  const isPrimary = m.role === 'diffusion' || m.role === 'checkpoint';
                  const display = isComfy ? modelDisplayName(node, `comfyui:${m.name}`, m.name) : m.name;
                  const canDragModel = isComfy && canDragComfy && comfyLoadableSet.has(m.name);
                  const isSelfDragging = dragItem?.nodeId === node.id && dragItem.modelId === `comfyui:${m.name}`;
                  const hasVramTelemetry = m.vram_bytes != null;
                  const vramBytes = m.vram_bytes ?? 0;
                  const offloadedBytes = m.offloaded_bytes ?? 0;
                  const showOffload = hasVramTelemetry && offloadedBytes >= 64 * 1024 ** 2;
                  const memTooltip = hasVramTelemetry
                    ? `VRAM ${formatBytes(vramBytes)}${m.total_bytes ? t(` / 總權重 ${formatBytes(m.total_bytes)}`, ` / Total ${formatBytes(m.total_bytes)}`) : ''}${showOffload ? ` · Offload RAM ${formatBytes(offloadedBytes)}` : ''}`
                    : m.name;
                  return <li
                    key={`${m.name}-${mi}`}
                    draggable={canDragModel}
                    data-primary={isPrimary || undefined}
                    title={memTooltip}
                    className={`gcc-gpu-proc-compact-item${canDragModel ? ' is-draggable-row' : ''}${isSelfDragging ? ' is-dragging' : ''}`}
                    onDragStart={e => {
                      if (!canDragModel) return;
                      startDrag(e, buildComfyDragPayload(node, m.name, jobs, gpuIndex));
                    }}
                    onDragEnd={endDrag}
                  >
                    {canDragModel && <span className="gcc-drag-handle" aria-hidden="true"><DotsSixVertical size={12}/></span>}
                    <span className={`gcc-comfy-role${isPrimary ? ' is-primary' : ''}`}>{comfyRoleLabel(m.role)}</span>
                    <span className="gcc-gpu-proc-compact-name">{display}</span>
                    {hasVramTelemetry && <span className="gcc-gpu-proc-mem-group">
                      {vramBytes > 0 ? <>
                        <code className="gcc-gpu-proc-mem is-vram">{formatBytes(vramBytes)}</code>
                        {showOffload && <code className="gcc-gpu-proc-mem is-offload">+{formatBytes(offloadedBytes)}</code>}
                      </> : (
                        <code className="gcc-gpu-proc-mem is-offload">RAM {formatBytes(offloadedBytes || m.total_bytes)}</code>
                      )}
                    </span>}
                  </li>;
                })}
              </ul>
            </details>}
          </li>;
        })}
        {showSystemRow && <li className="is-system-row">
          <div>
            <strong>{t('未歸屬顯存', 'Unattributed VRAM')}</strong>
            <small>{t('無法對應到已辨識的程序', 'Usage not matched to an identified process')}</small>
          </div>
          <div className="gcc-gpu-model-right">
            <code>{formatMb(systemRemainderMb)}</code>
          </div>
        </li>}
      </ul>
    </div>}
        </>
        )}
        {/* Unmapped models stay host-scoped: show once, without guessing GPU usage. */}
        {index === 0 && <UnmappedRemoteModels node={node} busy={busy} jobs={jobs} onModelAction={onModelAction}/>}
        {quickLoadControl}
      </div>}
    </div>
    {simulated && <span className="gcc-device-simulated">{t('模擬資料', 'Simulated Telemetry')}</span>}
  </section>;
}

function ComfyStatusStrip({node,jobs,busy,onModelAction,onManage}:{node:Node;jobs:Job[];busy:boolean;onModelAction:ModelActionHandler;onManage?:()=>void}) {
  const { t } = useI18n();
  const comfy = node.metrics.comfyui;
  if (!comfy) return null;
  const online = node.status !== 'offline' && comfy.status === 'online';
  const runningCount = comfy.running?.length || 0;
  const pendingCount = comfy.pending?.length || 0;
  const activeCount = comfy.active_models?.length || 0;
  const activeJob = jobs.find(j => (j.node_id === node.id || j.parameters.target_node_id === node.id) && (['running', 'cancelling', 'unknown'].includes(j.status) || (j.status === 'queued' && !!j.parameters.model_action)));
  const isFreeing = activeJob?.model === 'comfyui:*' && activeJob.parameters.model_action === 'unload';
  const canFree = online && !node.maintenance && !busy && !activeJob && node.capabilities.includes('comfyui.model_control');
  return <div className="gcc-comfy-strip" aria-label={t(`${node.name} ComfyUI 摘要`, `${node.name} ComfyUI summary`)}>
    <div className="gcc-comfy-strip-left">
      <FlowArrow size={18}/>
      <strong>ComfyUI</strong>
      <Badge value={online ? 'online' : 'offline'}/>
      {comfy.version && <code className="gcc-muted">v{comfy.version}</code>}
      {online && <span className="gcc-comfy-strip-meta">
        <span>{t('執行中', 'Running')} <b>{runningCount}</b></span>
        <span>{t('等待中', 'Pending')} <b>{pendingCount}</b></span>
        <span>{t('常駐模型', 'Active')} <b>{activeCount}</b></span>
      </span>}
    </div>
    <div className="gcc-comfy-strip-actions">
      {online && <button type="button" className="gcc-button gcc-button--quiet gcc-btn-sm" disabled={!canFree} onClick={() => onModelAction(node, 'comfyui:*', 'unload')}>
        {isFreeing ? <CircleNotch size={13} className="gcc-spin"/> : <Eject size={13}/>}
        {isFreeing ? t('釋放中', 'Freeing') : t('釋放顯存', 'Free VRAM')}
      </button>}
      {onManage && <button type="button" className="gcc-button gcc-btn-sm" onClick={onManage}>
        {t('管理 ComfyUI', 'Manage ComfyUI')}<ArrowRight size={13}/>
      </button>}
    </div>
  </div>;
}

function getHostModelStatus(node: Node, jobs: Job[], t: (zh: string, en: string) => string, translateApiText: (s: string) => string) {
  const latest = jobs.find(j => (j.model.startsWith('lmstudio:') || j.model.startsWith('ollama:')) && j.parameters.model_action && j.parameters.target_node_id === node.id);
  const active = jobs.find(j => (j.node_id === node.id || j.parameters.target_node_id === node.id) && (['running', 'cancelling', 'unknown'].includes(j.status) || (j.status === 'queued' && !!j.parameters.model_action)));
  const syncing = latest?.status === 'completed' && !!latest.finished_at && latest.finished_at > node.last_seen;

  if (active && (active.parameters.model_action || active.status === 'unknown')) {
    if (active.status === 'unknown') {
      return {
        id: active.id,
        dismissible: false,
        inline: false,
        tone: 'warning' as const,
        shortText: t('待確認', 'Unconfirmed'),
        text: t('上次操作狀態待確認，已保留主機工作槽。', 'Previous operation state unconfirmed; host execution slot reserved.'),
      };
    }
    const actionLabel = active.parameters.model_action === 'unload'
      ? t('卸載模型中', 'Unloading')
      : t('載入模型中', 'Loading');
    return {
      id: active.id,
      dismissible: false,
      inline: true,
      tone: 'info' as const,
      shortText: active.status === 'queued' ? t('排隊中', 'Queued') : actionLabel,
      text: t(`${active.name}：${active.status === 'queued' ? '等待 Agent 派送' : '正在處理，請稍候'}。`, `${active.name}: ${active.status === 'queued' ? 'waiting for agent dispatch' : 'in progress, please wait'}.`),
    };
  }
  if (syncing) {
    return {
      id: 'syncing',
      dismissible: false,
      inline: true,
      tone: 'info' as const,
      shortText: t('同步狀態中', 'Syncing'),
      text: t('正在同步模型最新狀態…', 'Syncing latest model residency…'),
    };
  }
  if (latest?.status === 'failed') {
    return {
      id: latest.id,
      dismissible: true,
      inline: false,
      tone: 'error' as const,
      job: latest,
      rawError: latest.error,
      shortText: t('操作失敗', 'Failed'),
      text: t(`操作失敗：${latest.error || '請查看任務紀錄。'}`, `Operation failed: ${latest.error ? translateApiText(latest.error) : 'see job log.'}`),
    };
  }
  return null;
}

function HostModelHeaderPill({node, jobs}:{node:Node; jobs:Job[]}) {
  const { t, translateApiText } = useI18n();
  const status = getHostModelStatus(node, jobs, t, translateApiText);
  if (!status || !status.inline) return null;
  return <span role="status" className="gcc-host-sync-pill" title={status.text}>
    <span className="gcc-host-sync-dot" aria-hidden="true"/>
    <span>{status.shortText}</span>
  </span>;
}

function HostModelBanner({node, jobs}:{node:Node; jobs:Job[]}) {
  const { t, translateApiText } = useI18n();
  const {isErrorDismissed,dismissError}=useOperationErrorDismissals();
  const banner = getHostModelStatus(node, jobs, t, translateApiText);
  if (!banner || banner.inline || (banner.dismissible && isErrorDismissed(banner.id))) return null;
  if (banner.tone === 'error') {
    return <OpErrorBanner
      error={banner.rawError}
      job={banner.job}
      onDismiss={banner.dismissible ? () => dismissError(banner.id) : undefined}
    />;
  }
  return <div role="status" className={`gcc-model-op-banner gcc-model-op-banner--${banner.tone}`}>
    <WarningCircle size={15}/>
    <span>{banner.text}</span>
    {banner.dismissible && <button type="button" className="gcc-icon-button gcc-banner-close" aria-label={t('關閉訊息', 'Dismiss message')} onClick={() => dismissError(banner.id)}><X size={14}/></button>}
  </div>;
}

export function HardwarePanel({nodes,jobs,busy,onMaintenance,onModelAction,onRename,onHiddenChange,onManageModels,onUnlockHost,onLockHost,onManageHostPassword,onMoveHost,orderNotice,onNodeChange}:{nodes:Node[];jobs:Job[];busy:boolean;onMaintenance:(node:Node)=>void;onModelAction:ModelActionHandler;onRename:ModelRenameHandler;onHiddenChange:ModelHiddenHandler;onManageModels?:(tab?:'llm'|'comfyui',node?:Node)=>void;onUnlockHost?:(node:Node)=>void;onNodeChange?:(node:Node)=>void;onLockHost?:(node:Node)=>void;onManageHostPassword?:(node:Node)=>void;onMoveHost?:(node:Node,direction:-1|1)=>void;orderNotice?:string}) {
  const { t, formatTime } = useI18n();
  const gpuCount=nodes.reduce((sum,n)=>sum+(n.metrics.gpus?.length || 0),0);
  return <section className="gcc-panel gcc-hardware-panel" aria-label={t('運算設備', 'Compute Hardware')}>
    <span className="gcc-host-order-notice" role="status">{orderNotice}</span>
    {!nodes.length ? <Empty icon={<DesktopTower size={32}/>} title={t('等待設備連線', 'Waiting for Hardware')}>{t('啟動主機 Agent 後，硬體狀態會自動出現在這裡。', 'Start a host agent and live GPU telemetry will appear here automatically.')}</Empty> : nodes.map((node,hostIndex)=>{
      const gpus = node.metrics.gpus || [];
      const sshDisconnected = Boolean(node.connection_host && !node.ssh_telemetry?.connected);
      const sshRetrying = Boolean(sshDisconnected && node.ssh_telemetry?.auto_connect);
      const hostBadgeValue = node.maintenance
        ? 'maintenance'
        : node.status !== 'online'
          ? node.status
          : sshRetrying
            ? 'system_reconnecting'
            : sshDisconnected
              ? 'system_disconnected'
              : 'online';
      const hostBadgeTitle = sshDisconnected && node.status === 'online' && !node.maintenance
        ? t('模型服務仍在線可用，但尚未連上主機系統 SSH 硬體監測。', 'Model services are reachable, but host SSH hardware monitoring is not connected.')
        : undefined;
      const noGpuMessage = sshRetrying
        ? t('SSH Key 自動連線重試中，連線恢復後將自動顯示硬體狀態。', 'SSH key auto-connect is retrying; hardware metrics will appear automatically once connected.')
        : sshDisconnected
          ? t('尚未連接 SSH 硬體監測。請點「設定遠端連線」，設定 SSH Key 自動連線。', 'SSH hardware monitoring is disconnected. Select Set Up Remote Connection to enable SSH key auto-connect.')
          : t('尚未偵測到顯示卡。', 'No GPUs detected on this host.');
      const orderControls = onMoveHost && nodes.length > 1 && <div className="gcc-host-order" role="group"
        aria-label={t(`調整 ${node.name} 的順序`, `Reorder ${node.name}`)}>
        <button type="button" className="gcc-icon-button" disabled={hostIndex === 0}
          aria-label={t(`上移 ${node.name}`, `Move ${node.name} up`)} title={t('上移','Move up')}
          onClick={()=>onMoveHost(node,-1)}><ArrowUp size={15} aria-hidden="true"/></button>
        <button type="button" className="gcc-icon-button" disabled={hostIndex === nodes.length - 1}
          aria-label={t(`下移 ${node.name}`, `Move ${node.name} down`)} title={t('下移','Move down')}
          onClick={()=>onMoveHost(node,1)}><ArrowDown size={15} aria-hidden="true"/></button>
      </div>;
      const comfy = node.metrics.comfyui;
      const onlineRuntimes = hostOnlineRuntimes(node);
      const hostSymbolClass = node.status === 'offline'
        ? 'gcc-host-symbol is-offline'
        : (sshDisconnected || node.maintenance)
          ? 'gcc-host-symbol is-warning'
          : 'gcc-host-symbol';
      const remotePlatform = node.ssh_telemetry?.connected && node.ssh_telemetry.platform
        ? {linux: 'Linux', darwin: 'macOS', windows: 'Windows'}[node.ssh_telemetry.platform]
        : null;
      const remoteSubtitle = node.connection_host
        ? t(`遠端 · ${node.connection_host}${remotePlatform ? ` · ${remotePlatform}` : ''}`, `Remote · ${node.connection_host}${remotePlatform ? ` · ${remotePlatform}` : ''}`)
        : null;
        const comfyOnline = node.status !== 'offline' && comfy?.status === 'online';
        return <article className="gcc-host-clean" key={node.id}>
          <div className="gcc-host-head">
            <div className="gcc-host-name"><span className={hostSymbolClass}><DesktopTower size={19}/></span><div><EditableHostName node={node} disabled={busy} onNodeChange={onNodeChange}/><p>{node.mode==='demo' ? t('模擬設備', 'Simulated') : remoteSubtitle || t('本機主機', 'Local Host')}</p></div></div>
            <div className="gcc-host-head-actions">
              {node.mode!=='demo' && <HostModelHeaderPill node={node} jobs={jobs}/>}
              {orderControls}
              {!sshDisconnected && <SSHTelemetryControl compact node={node} busy={busy} onNodeChange={onNodeChange}/>}
              <Badge value={hostBadgeValue} title={hostBadgeTitle}/>
              {node.maintenance && <button type="button" className="gcc-button gcc-btn-sm" disabled={busy} onClick={() => onMaintenance(node)}><Play size={14}/>{t('恢復接單', 'Resume')}</button>}
            </div>
          </div>
          {node.mode!=='demo' && <HostModelBanner node={node} jobs={jobs}/>}
          {gpus.length === 0 && <UnmappedRemoteModels node={node} busy={busy} jobs={jobs} onModelAction={onModelAction}/>}
          {sshDisconnected && <div className="gcc-connect-ssh gcc-overview-ssh">
            <span>{sshRetrying
              ? t('SSH Key 自動連線重試中', 'SSH key auto-connect retrying')
              : t('SSH 硬體監測未連線', 'SSH hardware monitoring disconnected')}</span>
            <SSHTelemetryControl node={node} busy={busy} onNodeChange={onNodeChange}/>
          </div>}
          {(!sshDisconnected || gpus.length > 0) && <div className="gcc-device-grid">
            {gpus.length ? gpus.map((gpu,i)=><GpuDevice node={node} gpu={gpu} index={i} simple simulated={node.mode==='demo'} offline={node.status==='offline'} residents={node.mode==='demo' ? [] : residentsOnGpu(node, gpu.index ?? i)} jobs={jobs} busy={busy} onModelAction={onModelAction} onManageModels={onManageModels ? tab=>onManageModels(tab,node) : undefined} key={gpu.uuid || i}/>) : <p className="gcc-muted gcc-no-gpu">{noGpuMessage}</p>}
          </div>}
          {!sshDisconnected && <HostResources node={node} jobs={jobs} onUnlockHost={onUnlockHost}/>}
          <div className="gcc-host-services">
            {onlineRuntimes.length > 0 && <>
              <span className="gcc-host-service-label">{t('模型服務', 'Model services')}</span>
              <div className="gcc-host-service-list" aria-label={t('在線模型服務', 'Online model services')}>
                {onlineRuntimes.map(rt => <span className="gcc-host-service" key={rt.id}>
                  <span className="gcc-runtime-dot is-online" aria-hidden="true"/>
                  <span>{rt.label}</span>
                  {rt.count != null && rt.count > 0 && <strong>{rt.count}</strong>}
                </span>)}
              </div>
            </>}
            <div className="gcc-host-manage">
              <span className="gcc-heartbeat" title={node.last_seen}>{node.status==='offline' ? t('最後回報', 'Last seen') : t('最後更新', 'Updated')} <time dateTime={node.last_seen}>{formatTime(node.last_seen)}</time></span>
              {onUnlockHost && onLockHost && onManageHostPassword &&
                <HostAuthControl node={node} busy={busy} onUnlock={onUnlockHost} onLock={onLockHost} onManagePassword={onManageHostPassword}/>}
              {node.mode!=='demo' && !node.maintenance && <button type="button" className="gcc-button gcc-button--quiet gcc-btn-sm" disabled={busy} title={t('暫停派送新任務到這台主機', 'Stop dispatching new jobs to this host')} onClick={() => onMaintenance(node)}><Pause size={14}/>{t('停止接單', 'Pause')}</button>}
              {node.mode!=='demo' && onManageModels && <button type="button" className="gcc-button gcc-button--quiet gcc-btn-sm" onClick={() => onManageModels(comfyOnline && (comfy?.running?.length || 0) > 0 ? 'comfyui' : 'llm',node)}><Stack size={14}/>{t('管理模型', 'Manage Models')}<ArrowRight size={13}/></button>}
            </div>
          </div>
        </article>;
    })}
  </section>;
}

export function SlotPanel({nodes,jobs}:{nodes:Node[];jobs:Job[]}) {
  const { t } = useI18n();
  const active=jobs.filter(j=>['running','cancelling','unknown'].includes(j.status));
  return <section className="gcc-panel gcc-slots" aria-labelledby="slots-title"><div className="gcc-panel-head"><h2 id="slots-title">{t('工作分配', 'Execution Slots')}</h2></div><div className="gcc-flow" aria-hidden="true"><Queue size={25}/><span/><Cpu size={29}/><span/><CheckCircle size={25}/></div>{nodes.length ? nodes.map(node=>{
    const holders=active.filter(j=>j.node_id===node.id);
    return <div className="gcc-slot" key={node.id}><div className="gcc-slot-label"><span>{node.name}</span><span className={holders.length ? 'gcc-accent-text' : 'gcc-muted'}>{holders.length ? t('工作中', 'Busy') : node.status==='online' ? t('待命中', 'Idle') : t('未接單', 'Unavailable')}</span></div>{holders.length ? holders.map(j=><div key={j.id} className="gcc-slot-job"><strong>{j.name}</strong><span>{j.source} · {j.model.replace(/^(ollama|lmstudio|comfyui|vllm|llamacpp):/,'')}</span><Badge value={j.status}/></div>) : <p className="gcc-slot-idle">{node.status==='online' ? t('空閒待命中', 'Idle — ready') : t('等待主機恢復在線', 'Waiting for host')}</p>}</div>;
  }) : <p className="gcc-slot-idle">{t('尚無主機', 'No hosts')}</p>}<div className="gcc-slot-note"><span className="gcc-keyline"/>{t('每台主機單槽執行', 'One central job slot per host')}</div></section>;
}
