import { RemoteApps } from './RemoteModels';
import { RuntimeModels } from './RemoteInventory';
import { ModelActivity } from './ModelActivity';
import { useId, useMemo, useState } from 'react';
import { AppleLogo, ArrowRight, ArrowsLeftRight, CaretDown, CircleNotch, Cpu, Cube, Database, DesktopTower, DotsSixVertical, DownloadSimple, Eject, FlowArrow, Lightning, Pause, Play, Stack, Thermometer, Queue, CheckCircle, WarningCircle, X } from '@phosphor-icons/react';
import { formatBytes, modelDisplayName, type GPU, type Job, type LlmRuntime, type LoadedModel, type Node } from '../api';
import { useI18n } from '../i18n';
import { Badge, Empty } from './ui';
import {type ModelActionHandler, type ModelHiddenHandler, type ModelRenameHandler} from './ModelControls';
import {ComfyPanel} from './ComfyPanel';
import {HostAuthControl} from './HostAuthDialogs';
import {
  buildComfyDragPayload,
  buildLmStudioDragPayload,
  evaluateGpuDrop,
  formatDragMb,
  gpuCode,
  useModelDrag,
} from './modelDrag';

const valid = (value?: number | null): value is number => value != null && Number.isFinite(value);
const percent = (value?: number | null) => valid(value) ? `${value > 0 && value < 1 ? value.toFixed(1) : Math.round(value)}%` : '—';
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
  id: 'lmstudio' | 'ollama' | 'comfyui' | 'vllm' | 'llamacpp' | 'mlx';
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
  const mlx = node.metrics.mlx;
  if (mlx?.status === 'online' || mlx?.loaded_models_status === 'online') {
    chips.push({ id: 'mlx', label: 'MLX', count: Array.isArray(mlx.loaded_models) ? mlx.loaded_models.length : (mlx.models ?? null) });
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
    case 'mlx': return 'MLX';
    case 'llamacpp': return 'llama.cpp';
  }
}

function residentsOnGpu(node: Node, gpuIndex: number): GpuResidentItem[] {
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

function LoadRing({value,label,compact=false}:{value:number|null|undefined;label:string;compact?:boolean}) {
  const { t } = useI18n();
  const amount=valid(value) ? Math.max(0,Math.min(100,value)) : 0;
  const toneClass = !valid(value) ? 'is-idle' : amount >= 85 ? 'is-high' : amount > 5 ? 'is-active' : 'is-idle';
  return <div className={`gcc-load-ring ${toneClass}${compact ? ' is-compact' : ''}`} role="meter" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={valid(value) ? Math.round(amount) : undefined} aria-valuetext={valid(value) ? `${Math.round(amount)}%` : t('無資料', 'No data')}>
    <svg viewBox="0 0 100 100" aria-hidden="true"><circle className="gcc-ring-track" cx="50" cy="50" r="42"/><circle className="gcc-ring-fill" cx="50" cy="50" r="42" pathLength="100" strokeDasharray={`${amount} 100`} transform="rotate(-90 50 50)"/></svg>
    <div><strong>{valid(value) ? Math.round(value) : '—'}<small>{valid(value) ? '%' : ''}</small></strong><span>{label}</span></div>
  </div>;
}

function MacIllustration({model}:{model:string}) {
  const id = useId();
  const notebook = /macbook/i.test(model);
  const desktop = /imac/i.test(model);
  const studio = /mac studio/i.test(model);
  const metal = `url(#${id}-metal)`;
  return <svg className="gcc-mac-illustration" viewBox="0 0 240 130" role="img" aria-label={model}>
    <defs>
      <linearGradient id={`${id}-metal`}>
        <stop stopColor="#737c82"/><stop offset=".08" stopColor="#d5dadd"/>
        <stop offset=".5" stopColor="#bfc6ca"/><stop offset=".9" stopColor="#abb3b9"/><stop offset="1" stopColor="#626b73"/>
      </linearGradient>
      <linearGradient id={`${id}-lid`} x2=".4" y2="1">
        <stop stopColor="#eef1f3"/><stop offset="1" stopColor="#a0aab2"/>
      </linearGradient>
    </defs>
    <ellipse cx="120" cy="117" rx="91" ry="6" fill="#000" opacity=".42"/>
    {notebook || desktop ? <>
      <rect x="38" y="7" width="164" height="101" rx="7" fill="#0a1014" stroke="#acb6ba" strokeWidth="2"/>
      <rect x="43" y="12" width="154" height="90" rx="3" fill="#183344"/>
      <path d="M43 92Q86 10 150 62T197 38V102H43Z" fill="#28797e"/>
      <path d="M43 86Q96 120 130 62T197 28V102H43Z" fill="#4ab599"/>
      <path d="M43 102Q112 98 161 65T197 56V102Z" fill="#21535a"/>
      {notebook ? <>
        <path d="M107 11h26v3q0 3-3 3h-20q-3 0-3-3z" fill="#0a1014"/>
        <path d="M15 108h210q-1 10-17 10H32q-16 0-17-10" fill={metal}/>
        <path d="M99 108h42l-4 4h-34z" fill="#758087"/>
      </> : <path d="M38 95h164v9q0 5-6 5h-58l7 10H95l7-10H44q-6 0-6-5z" fill={metal}/>}
    </> : /mac mini|mac studio/i.test(model) ? <>
      <rect x="64" y="98" width="112" height="17" rx="8" fill="#24282c"/>
      <path d="M40 49h160v43q0 15-21 15H61q-21 0-21-15Z" fill={metal}/>
      <path d={studio ? 'M57 12h126q10 0 14 13l3 14q2 10-19 10H59Q38 49 40 39l3-14q4-13 14-13Z' : 'M71 14h98q12 0 17 10l13 24q6 16-20 16H61q-26 0-20-16l13-24q5-10 17-10Z'} fill={`url(#${id}-lid)`} stroke="#e1e6ea" strokeWidth=".8"/>
      <g transform={`translate(105 ${studio ? 21 : 28}) scale(1 .68)`}><AppleLogo size={30} weight="fill" color="#374048"/></g>
      <g fill="#20272a">
        <rect x="72" y="82" width="12" height="5" rx="2.5"/><rect x="92" y="82" width="12" height="5" rx="2.5"/>
        <circle cx="153" cy="84" r="3.5"/><circle cx="174" cy="84" r="1.7" fill="#fff"/>
      </g>
    </> : <g transform="translate(70 15)"><AppleLogo size={100} weight="fill" color="#bfc6ca"/></g>}
  </svg>;
}

function cardBrand(gpu:GPU) {
  const vendor = gpu.vendor?.trim() || '';
  if (/^(amd\b|advanced micro devices\b|0x1002$)/i.test(vendor)) return 'AMD';
  if (/^(nvidia\b|0x10de$)/i.test(vendor)) return 'NVIDIA';
  if (/\b(AMD|Radeon|Instinct)\b/i.test(gpu.name)) return 'AMD';
  if (/\b(NVIDIA|GeForce|Quadro|RTX|GTX|Tesla)\b/i.test(gpu.name)) return 'NVIDIA';
  return null;
}

function GraphicsCard({brand}:{brand:ReturnType<typeof cardBrand>}) {
  const { t } = useI18n();
  return <svg className="gcc-card-illustration" viewBox="0 0 320 124" role="img" aria-label={[brand, t('顯示卡示意圖', 'GPU illustration')].filter(Boolean).join(' ')}>
    <path className="gcc-board-bracket" d="M16 22h9v86h-9M16 34H8v18h8M16 65H8v18h8"/>
    <rect className="gcc-board-shell" x="25" y="20" width="280" height="82" rx="10"/>
    <path className="gcc-board-top" d="M36 20h256l-13-8H49z"/>
    {brand === 'NVIDIA' && <>
      <path d="M36 22H112L218 100H294M36 100H112L218 22H294" stroke="#91a0a5" strokeWidth="6" fill="none"/>
      <path d="M132 24L198 24L165 48ZM132 98L198 98L165 74Z" fill="#384348"/>
      <path d="M145 17H185" stroke="var(--card-brand)" strokeWidth="4"/>
    </>}
    {brand === 'AMD' && <g fill="var(--card-brand)">
      <path d="M33 22H111L104 27H33ZM297 100H219L226 95H297Z"/>
      {[116,203].map(x=><path key={x} d={`M${x} 23h12l-6 15ZM${x} 99h12l-6-15Z`}/>)}
    </g>}
    {(brand === 'NVIDIA' ? [78,252] : [78,165,252]).map(cx => <g key={cx}><circle className="gcc-fan-rim" cx={cx} cy="61" r="32"/>{Array.from({length:7},(_,i) => <path className="gcc-fan-blade" key={i} d={`M${cx} 53c-17-17-26-6-25 4 8-8 15-2 19 5z`} transform={`rotate(${i*360/7} ${cx} 61)`}/>)}<circle className="gcc-fan-center" cx={cx} cy="61" r="7"/></g>)}
    <path className="gcc-board-connector" d="M89 102v9h38v-9m8 0v9h96v-9"/>
    {Array.from({length:16},(_,i) => <path className="gcc-connector-pin" d={`M${94+i*8} 104v5`} key={i}/>)}
    <path className="gcc-board-edge" d="M38 92h253M37 30h254"/>
    <rect className="gcc-board-indicator" x="285" y="56" width="8" height="10" rx="2"/>
  </svg>;
}

function GpuDevice({node,gpu,index,simulated,offline,residents,jobs,busy,onModelAction,wide=false,simple=false,onManageModels}:{node:Node;gpu:GPU;index:number;simulated:boolean;offline:boolean;residents:GpuResidentItem[];jobs:Job[];busy:boolean;onModelAction:ModelActionHandler;wide?:boolean;simple?:boolean;onManageModels?:(tab?:'llm'|'comfyui')=>void}) {
  const { locale, t, comfyRoleLabel, processCategoryLabel, translateApiText } = useI18n();
  const [selectedModelId, setSelectedModelId] = useState('');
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
  const isProviderControlDisabled = (provider: LlmRuntime | 'comfyui') => {
    if ((provider === 'mlx' && !node.capabilities.includes('mlx.model_control')) || provider === 'vllm' || provider === 'llamacpp') return true;
    const latest = jobs.find(j => j.model.startsWith(`${provider}:`) && j.parameters.model_action && j.parameters.target_node_id === node.id);
    const syncing = latest?.status === 'completed' && !!latest.finished_at && latest.finished_at > node.last_seen;
    const runtimeOnline = provider === 'comfyui'
      ? node.metrics.comfyui?.status === 'online'
      : node.metrics[provider]?.loaded_models_status === 'online';
    return busy || !!activeJob || syncing || node.status !== 'online' || node.maintenance || !runtimeOnline || !node.capabilities.includes(`${provider}.model_control`);
  };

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
    ? modelDisplayName(node, activeJob.model, activeJob.model.replace(/^(lmstudio|ollama|comfyui|vllm|llamacpp|mlx):/, ''))
    : null;
  const hasDraggableResident = canDragLms && residents.some(r => r.provider === 'lmstudio');

  const loadableModels = useMemo(() => {
    if (simulated) return [];
    const hidden = new Set(node.hidden_models || []);
    const primary = node.default_runtime || 'lmstudio';
    const order = primary === 'lmstudio' ? (['lmstudio', 'ollama'] as const) : (['ollama', 'lmstudio'] as const);
    const items: { id: string; name: string; displayName: string; provider: 'lmstudio' | 'ollama' }[] = [];
    for (const provider of order) {
      if (node.metrics[provider]?.loaded_models_status !== 'online') continue;
      if (!node.capabilities.includes(`${provider}.model_control`)) continue;
      for (const m of (node.model_catalog || [])) {
        if (m.runtime !== provider || hidden.has(m.id)) continue;
        items.push({ id: m.id, name: m.name, displayName: modelDisplayName(node, m.id, m.name), provider });
      }
    }
    return items;
  }, [node, simulated]);

  const lmsLoadable = loadableModels.filter(m => m.provider === 'lmstudio');
  const ollamaLoadable = loadableModels.filter(m => m.provider === 'ollama');
  const residentIdSet = useMemo(() => {
    const set = new Set<string>();
    for (const provider of ['lmstudio', 'ollama'] as const) {
      for (const m of (node.metrics[provider]?.loaded_models || [])) set.add(`${provider}:${m.name}`);
    }
    return set;
  }, [node.metrics]);

  const selectedModel = loadableModels.find(m => m.id === selectedModelId)
    || loadableModels.find(m => !residentIdSet.has(m.id))
    || loadableModels[0];

  const selectedResident = selectedModel
    ? (node.metrics[selectedModel.provider]?.loaded_models || []).find(m => m.name === selectedModel.name)
    : undefined;
  const canPinSelected = hostGpuCount > 1 && selectedModel?.provider === 'lmstudio' && node.metrics.lmstudio?.gpu_placement_supported !== false;
  const isAlreadyPinnedHere = Boolean(
    canPinSelected &&
    selectedResident?.configured_placement?.mode === 'pinned' &&
    selectedResident.configured_placement.gpu_indices.length === 1 &&
    selectedResident.configured_placement.gpu_indices[0] === gpuIndex,
  );
  const isAlreadyLoadedNonPin = Boolean(selectedModel && !canPinSelected && selectedResident);
  const isLoadingSelected = Boolean(selectedModel && activeJob?.model === selectedModel.id && activeJob.parameters.model_action === 'load');
  const isReassignSelected = Boolean(canPinSelected && selectedResident && !isAlreadyPinnedHere);
  const loadDisabled = !selectedModel || isProviderControlDisabled(selectedModel.provider) || isAlreadyPinnedHere || isAlreadyLoadedNonPin;
  const loadButtonText = isLoadingSelected
    ? t('載入中', 'Loading…')
    : isAlreadyPinnedHere
      ? t('已在此卡', 'On GPU')
      : isAlreadyLoadedNonPin
        ? t('已載入', 'Loaded')
        : isReassignSelected
          ? t('改指定此卡', 'Move Here')
          : canPinSelected
            ? t('載入此卡', 'Load Here')
            : t('載入模型', 'Load');
  const selectedObservedGpuText = selectedResident?.observed_gpus?.length
    ? selectedResident.observed_gpus.map(g => gpuCode(g.index)).join(', ')
    : null;
  const quickloadHint = isAlreadyPinnedHere
    ? t(`已固定於 ${gpuCode(gpuIndex)}`, `Pinned to ${gpuCode(gpuIndex)}`)
    : isAlreadyLoadedNonPin
      ? t('已於主機常駐', 'Loaded on host')
      : isReassignSelected
        ? selectedObservedGpuText
          ? t(`目前於 ${selectedObservedGpuText} · 將移至此卡`, `On ${selectedObservedGpuText} · will move here`)
          : t('已常駐 · 將改指定此卡', 'Loaded · will reassign here')
        : canPinSelected
          ? t(`指定載入至 ${gpuCode(gpuIndex)}`, `Pin & load to ${gpuCode(gpuIndex)}`)
          : t('由執行器自動分配', 'Auto-placed by runtime');

  const deviceStateClass = offline || !valid(gpu.utilization)
    ? 'is-idle'
    : gpu.utilization >= 90
      ? 'is-high'
      : gpu.utilization > 5
        ? 'is-active'
        : 'is-idle';
  const quickLoad = loadableModels.length > 0 && <div className="gcc-gpu-quickload">
        <div className="gcc-gpu-quickload-head">
          <span className="gcc-gpu-quickload-title">{simple ? (selectedModel?.provider === 'ollama' ? 'Ollama' : node.metrics.lmstudio?.backend === 'direct_llama' ? 'GGUF' : 'LM Studio') : t('快速指派', 'Quick Assign')}</span>
          <span className={`gcc-gpu-quickload-hint${isReassignSelected ? ' is-move' : ''}`}>{quickloadHint}</span>
        </div>
        <div className="gcc-gpu-quickload-bar">
          <div className="gcc-gpu-select-wrap">
            <span className={`gcc-gpu-select-dot${selectedResident ? ' is-loaded' : ''}`} aria-hidden="true"/>
            <select
              aria-label={t(`選擇要載入到 GPU ${String(gpuIndex).padStart(2,'0')} 的模型`, `Select model to load onto GPU ${String(gpuIndex).padStart(2,'0')}`)}
              value={selectedModel?.id || ''}
              disabled={busy}
              onChange={e => setSelectedModelId(e.target.value)}
            >
              {lmsLoadable.length > 0 && ollamaLoadable.length > 0 ? <>
                <optgroup label={node.metrics.lmstudio?.backend==='direct_llama' ? t('GGUF 直載', 'Direct GGUF') : 'LM Studio'}>
                  {lmsLoadable.map(m => <option key={m.id} value={m.id}>{m.displayName}{residentIdSet.has(m.id) ? t(' · 已載入', ' · Loaded') : ''}</option>)}
                </optgroup>
                <optgroup label={t('Ollama（自動分配）', 'Ollama (Auto Placement)')}>
                  {ollamaLoadable.map(m => <option key={m.id} value={m.id}>{m.displayName}{residentIdSet.has(m.id) ? t(' · 已載入', ' · Loaded') : ''}</option>)}
                </optgroup>
              </> : loadableModels.map(m => <option key={m.id} value={m.id}>{m.displayName}{residentIdSet.has(m.id) ? t(' · 已載入', ' · Loaded') : ''}</option>)}
            </select>
            <CaretDown size={13} className="gcc-gpu-select-caret"/>
          </div>
          <button
            type="button"
            className={`gcc-button gcc-gpu-quickload-btn${isAlreadyPinnedHere || isAlreadyLoadedNonPin ? ' is-settled' : isReassignSelected ? ' is-reassign' : ''}`}
            disabled={loadDisabled}
            title={canPinSelected ? t(`指定載入到 GPU ${String(gpuIndex).padStart(2,'0')}`, `Pin and load onto GPU ${String(gpuIndex).padStart(2,'0')}`) : quickloadHint}
            onClick={() => { if (selectedModel) onModelAction(node, selectedModel.id, 'load', canPinSelected ? [gpuIndex] : null, !!selectedResident); }}
          >
            {isLoadingSelected
              ? <CircleNotch size={14} className="gcc-spin"/>
              : isAlreadyPinnedHere || isAlreadyLoadedNonPin
                ? <CheckCircle size={14}/>
                : isReassignSelected
                  ? <ArrowsLeftRight size={14}/>
                  : <DownloadSimple size={14}/>}
            <span>{loadButtonText}</span>
          </button>
        </div>
      </div>;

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

  const freeVramGb = valid(gpu.memory_total_mb) && valid(gpu.memory_used_mb)
    ? Math.max(0, (gpu.memory_total_mb - gpu.memory_used_mb) / 1024).toFixed(1)
    : null;
  const isUnifiedMemory = gpu.unified_memory === true;
  const brand = cardBrand(gpu);
  const apple = isUnifiedMemory && (gpu.vendor === 'apple' || /^Apple /i.test(gpu.name));
  // Older agents only report a host name and chip name.
  const legacyModel = node.name.match(/mac[ -]?(mini|book|studio)|imac/i)?.[0];
  const macModel = gpu.mac_model || legacyModel?.replace(/mac[ -]?mini/i, 'Mac mini').replace(/mac[ -]?book/i, 'MacBook').replace(/mac[ -]?studio/i, 'Mac Studio') || 'Mac';
  const showTemp = !apple || valid(gpu.temperature_c);
  const showPower = !apple || valid(gpu.power_w);
  // Unified memory has host-level residency, without per-GPU allocations.
  const unifiedOverview = simple && isUnifiedMemory && hostGpuCount === 1;
  const hostModels = new Map<string, {provider: LlmRuntime; name: string; loaded: boolean}>();
  if (unifiedOverview) {
    const hidden = new Set(node.hidden_models || []);
    for (const provider of ['lmstudio', 'ollama', 'mlx', 'vllm', 'llamacpp'] as const) {
      const runtime = node.metrics[provider];
      if (runtime?.loaded_models_status !== 'online') continue;
      for (const model of runtime.loaded_models || []) {
        const id = provider + ':' + model.name;
        if (!hidden.has(id)) hostModels.set(id, {provider, name: modelDisplayName(node, id, model.name), loaded: true});
      }
    }
    if (node.capabilities.includes('mlx.model_control')) {
      for (const m of node.model_catalog || []) {
        if (m.runtime === 'mlx' && !hidden.has(m.id) && !hostModels.has(m.id)) {
          hostModels.set(m.id, {provider: 'mlx', name: modelDisplayName(node, m.id, m.name), loaded: false});
        }
      }
    }
    for (const model of loadableModels) {
      if (!hostModels.has(model.id)) hostModels.set(model.id, {provider: model.provider, name: model.displayName, loaded: false});
    }
  }
  const hostLoaded = [...hostModels.values()].filter(m => m.loaded).length;
  const hasAnyUsage = residents.length > 0 || (isIncoming && !!incomingLabel) || otherProcesses.length > 0;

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
      <div data-brand={apple ? undefined : brand} className={`gcc-device-telemetry${apple ? ' gcc-apple-silicon' : ''}`}>
        <div className="gcc-device-head">
          <div>
            <div style={{display:'inline-flex',flexWrap:'wrap',alignItems:'center',gap:6}}>
              <span className="gcc-device-label">{apple ? macModel : [brand, `GPU ${String(gpuIndex).padStart(2,'0')}`].filter(Boolean).join(' · ')}</span>
              {isUnifiedMemory && (
                <span className="gcc-gpu-section-tag">
                  {t('統一記憶體', 'Unified Memory')}
                  {valid(gpu.cores) ? t(` · ${gpu.cores} 核心`, ` · ${gpu.cores} cores`) : ''}
                </span>
              )}
            </div>
            <h4>{brand ? gpu.name.replace(/^(NVIDIA|AMD)\s+/i, '') : gpu.name}</h4>
          </div>
          {(!apple || offline || valid(gpu.utilization)) && <span className={`gcc-device-state ${deviceStateClass}`}>{deviceStateText}</span>}
        </div>
        {apple ? <MacIllustration model={macModel}/> : <GraphicsCard brand={brand}/>}
        {!simulated && !offline && !apple && !valid(gpu.utilization) && !valid(gpu.memory_total_mb) && !valid(gpu.temperature_c) && !valid(gpu.power_w) && (
          <TelemetryErrorBanner
            nvmlMismatch={node.metrics.nvml_mismatch}
            gpuError={node.metrics.gpu_error}
            fallbackMessage={t('已偵測到顯示卡，但無法讀取即時硬體監測數據，請檢查驅動程式與權限。', 'GPU detected, but live hardware telemetry could not be read. Check the GPU driver and permissions.')}
          />
        )}
        <div className="gcc-device-readings">
          {(!apple || valid(gpu.utilization)) && <LoadRing value={gpu.utilization} label={t('運算負載', 'GPU Load')}/>}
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
        {(showTemp || showPower) && <div className="gcc-device-vitals">
          {showTemp && <div className={`gcc-vital--temp${tempClass}`}><Thermometer size={20}/><span>{t('溫度', 'Temp')}<strong>{valid(gpu.temperature_c) ? Math.round(gpu.temperature_c) : '—'}{valid(gpu.temperature_c) && <small>°C</small>}</strong></span></div>}
          {showPower && <div className="gcc-vital--power"><Lightning size={20}/><span>{t('功耗', 'Power')}<strong>{valid(gpu.power_w) ? Math.round(gpu.power_w) : '—'}{valid(gpu.power_w) && <small>W</small>}</strong></span></div>}
        </div>}
      </div>
      {!simulated && <div className="gcc-device-workloads">
        {simple ? (
          <>
            <div className="gcc-vram-usage-title">
              <span>{unifiedOverview
                ? t(`主機模型 · ${hostLoaded} / ${hostModels.size} 已載入`, `Host models · ${hostLoaded} / ${hostModels.size} loaded`)
                : t('目前顯存使用', 'Active on this GPU')}</span>
              {freeVramGb !== null && <code>{t(`剩餘 ${freeVramGb} GB`, `${freeVramGb} GB free`)}</code>}
            </div>
            {unifiedOverview ? hostModels.size > 0 && (
              <ul className="gcc-host-models">
                {[...hostModels].map(([id, {provider, name, loaded}]) => {
                  const managed = provider !== 'lmstudio' && provider !== 'ollama' && !(provider === 'mlx' && node.capabilities.includes('mlx.model_control'));
                  const action = loaded ? 'unload' : 'load';
                  const pending = activeJob?.model === id && activeJob.parameters.model_action;
                  const label = pending === 'load' ? t('載入中', 'Loading') : pending === 'unload' ? t('卸載中', 'Unloading')
                    : loaded ? t('卸載', 'Unload') : t('載入', 'Load');
                  const engine = runtimeProviderLabel(provider, node.metrics.lmstudio?.backend === 'direct_llama');
                  return <li key={id} data-loaded={loaded}>
                    <div>
                      <strong title={name}>{name}</strong>
                      <small>{engine} · {loaded ? t('已載入', 'Loaded') : t('未載入', 'Not loaded')}</small>
                    </div>
                    {managed ? <span>{t('伺服器常駐', 'Server-managed')}</span> :
                      <button type="button" className="gcc-button gcc-btn-sm"
                        aria-label={label + ' ' + engine + ' ' + name}
                        disabled={isProviderControlDisabled(provider)}
                        onClick={() => onModelAction(node, id, action)}>
                        {loaded ? <Eject size={14}/> : <DownloadSimple size={14}/>}{label}
                      </button>}
                  </li>;
                })}
              </ul>
            ) : quickLoad}
            {!hasAnyUsage && (unifiedOverview ? !hostModels.size : !quickLoad) && (
              <div className="gcc-vram-idle-box">
                <p>{t('目前沒有可手動載入的模型', 'No models available for manual loading')}</p>
                {onManageModels && <button type="button" className="gcc-button gcc-btn-sm" onClick={() => onManageModels('llm')}>
                  <Stack size={14}/>{t('管理模型', 'Manage models')}<ArrowRight size={13}/>
                </button>}
              </div>
            )}
            {(unifiedOverview ? otherProcesses.length > 0 : hasAnyUsage) && (
              <div className="gcc-gpu-models">
                {!unifiedOverview && (residents.length > 0 || (isIncoming && incomingLabel)) && <ul>
                  {residents.map((item, i) => {
                    const isServerManaged = (item.provider === 'mlx' && !node.capabilities.includes('mlx.model_control')) || item.provider === 'vllm' || item.provider === 'llamacpp';
                    const unloading = activeJob?.model === item.id && activeJob.parameters.model_action === 'unload';
                    const unloadDisabled = isServerManaged || isProviderControlDisabled(item.provider);
                    return <li key={`${item.id}-${i}`} className={`gcc-gpu-resident-row${item.role === 'pinned' ? ' is-pinned' : ''}`}>
                      <div className="gcc-gpu-model-left">
                        <span className="gcc-gpu-resident-dot" aria-hidden="true"/>
                        <div>
                          <strong>{item.name}</strong>
                          <small>{runtimeProviderLabel(item.provider)}</small>
                        </div>
                      </div>
                      <div className="gcc-gpu-model-right">
                        <code>{formatMb(item.memory_used_mb)}</code>
                        {isServerManaged ? (
                          <span className="gcc-gpu-section-tag">{t('伺服器常駐', 'Server-managed')}</span>
                        ) : (
                          <button type="button" className="gcc-button gcc-button--unload gcc-gpu-action-btn" disabled={unloadDisabled} onClick={() => onModelAction(node, item.id, 'unload')}>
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
                      <div><strong>{incomingLabel}</strong><small>{t('正在載入中…', 'Loading…')}</small></div>
                    </div>
                  </li>}
                </ul>}
                {otherProcesses.map((proc, i) => {
                  const isComfy = proc.category === 'comfyui';
                  const freeingComfy = isComfy && activeJob?.model === 'comfyui:*' && activeJob.parameters.model_action === 'unload';
                  const canFreeComfy = isComfy && !isProviderControlDisabled('comfyui');
                  const procModels = proc.models || [];
                  const comfyRunning = isComfy && (node.metrics.comfyui?.running?.length || 0) > 0;
                  return <div className="gcc-vram-proc-card" key={`${proc.pid ?? proc.label}-${i}`}>
                    <div className="gcc-vram-proc-top">
                      <div>
                        <strong>{translateApiText(proc.label)}</strong>
                        <small>{comfyRunning ? t('運作中', 'Running') : isComfy ? t('快取常駐', 'Cached') : processCategoryLabel(proc.category)} · {formatMb(proc.memory_used_mb)}</small>
                      </div>
                      {isComfy && node.capabilities.includes('comfyui.model_control') && <button
                        type="button"
                        className="gcc-button gcc-button--unload gcc-gpu-action-btn"
                        disabled={!canFreeComfy}
                        title={node.maintenance ? t('主機維護中，請先恢復接單', 'Host is in maintenance mode') : comfyRunning ? t('ComfyUI 運算中', 'ComfyUI is currently running') : t('釋放顯存快取', 'Free VRAM cache')}
                        onClick={() => onModelAction(node, 'comfyui:*', 'unload')}
                      >
                        {freeingComfy ? <CircleNotch size={13} className="gcc-spin"/> : <Eject size={13}/>}
                        {freeingComfy ? t('釋放中', 'Freeing') : t('釋放顯存', 'Free VRAM')}
                      </button>}
                    </div>
                    {procModels.length > 0 && <details className="gcc-gpu-proc-disclosure" open={procModels.length <= 5}>
                      <summary>
                        <span>
                          <Stack size={13}/>
                          {t(`使用中模型（${procModels.length}）`, `Active models (${procModels.length})`)}
                        </span>
                        <CaretDown size={14} aria-hidden="true"/>
                      </summary>
                      <ul className="gcc-gpu-proc-compact-list">
                        {procModels.map((m, mi) => {
                          const isPrimary = m.role === 'diffusion' || m.role === 'checkpoint';
                          const display = isComfy ? modelDisplayName(node, `comfyui:${m.name}`, m.name) : m.name;
                          return <li key={`${m.name}-${mi}`} data-primary={isPrimary || undefined} className="gcc-gpu-proc-compact-item" title={m.name}>
                            <span className={`gcc-comfy-role${isPrimary ? ' is-primary' : ''}`}>{comfyRoleLabel(m.role)}</span>
                            <span className="gcc-gpu-proc-compact-name">{display}</span>
                            {m.vram_bytes != null && m.vram_bytes > 0 && <code className="gcc-gpu-proc-mem is-vram">{formatBytes(m.vram_bytes)}</code>}
                          </li>;
                        })}
                      </ul>
                    </details>}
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
        const isServerManaged = (item.provider === 'mlx' && !node.capabilities.includes('mlx.model_control')) || item.provider === 'vllm' || item.provider === 'llamacpp';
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
                className="gcc-button gcc-button--unload gcc-gpu-action-btn"
                disabled={unloadDisabled}
                aria-label={t(`卸載 ${item.name}`, `Unload ${item.name}`)}
                title={t(`從 ${runtimeProviderLabel(item.provider)} 卸載此模型`, `Unload this model from ${runtimeProviderLabel(item.provider)}`)}
                onClick={() => onModelAction(node, item.id, 'unload')}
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
      {quickLoad}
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
            <strong>{t('系統 / 桌面與圖形程序', 'System / Display & Graphics')}</strong>
            <small>{t('Xorg・瀏覽器・驅動常駐', 'Xorg · Browser · Driver overhead')}</small>
          </div>
          <div className="gcc-gpu-model-right">
            <code>{formatMb(systemRemainderMb)}</code>
          </div>
        </li>}
      </ul>
    </div>}
        </>
        )}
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

function HostModelBanner({node, jobs}:{node:Node; jobs:Job[]}) {
  const { t, translateApiText } = useI18n();
  const [dismissedErrorId, setDismissedErrorId] = useState<string | null>(null);
  const latest = jobs.find(j => (j.model.startsWith('lmstudio:') || j.model.startsWith('ollama:') || j.model.startsWith('mlx:')) && j.parameters.model_action && j.parameters.target_node_id === node.id);
  const active = jobs.find(j => (j.node_id === node.id || j.parameters.target_node_id === node.id) && (['running', 'cancelling', 'unknown'].includes(j.status) || (j.status === 'queued' && !!j.parameters.model_action)));
  const syncing = latest?.status === 'completed' && !!latest.finished_at && latest.finished_at > node.last_seen;

  const banner = active && (active.parameters.model_action || active.status === 'unknown')
    ? {
        id: active.id,
        dismissible: false,
        tone: active.status === 'unknown' ? 'warning' : 'info',
        text: active.status === 'unknown'
          ? t('上次操作狀態待確認，已保留主機工作槽。', 'Previous operation state unconfirmed; host execution slot reserved.')
          : <ModelActivity key={active.id} job={active} node={node}/>,
      }
    : syncing
      ? { id: 'syncing', dismissible: false, tone: 'info', text: t('正在同步模型最新狀態…', 'Syncing latest model residency…') }
      : latest?.status === 'failed' && dismissedErrorId !== latest.id
        ? { id: latest.id, dismissible: true, tone: 'error', text: t(`操作失敗：${latest.error || '請查看任務紀錄。'}`, `Operation failed: ${latest.error ? translateApiText(latest.error) : 'see job log.'}`) }
        : null;

  if (!banner) return null;
  return <div role="status" className={`gcc-model-op-banner gcc-model-op-banner--${banner.tone}`}>
    {banner.tone==='info' ? (typeof banner.text === 'string' && <CircleNotch size={15} className="gcc-spin"/>) : <WarningCircle size={15}/>}
    <span>{banner.text}</span>
    {banner.dismissible && <button type="button" className="gcc-icon-button gcc-banner-close" aria-label={t('關閉訊息', 'Dismiss message')} onClick={() => setDismissedErrorId(banner.id)}><X size={14}/></button>}
  </div>;
}

function TelemetryErrorBanner({
  nvmlMismatch,
  gpuError,
  hardwareError,
  fallbackMessage,
}: {
  nvmlMismatch?: boolean;
  gpuError?: string | null;
  hardwareError?: string | null;
  fallbackMessage?: string | null;
}) {
  const { t } = useI18n();
  const summary = nvmlMismatch
    ? t(
        '無法讀取 GPU 即時資訊：NVIDIA 核心驅動與 NVML 版本不一致（常見於驅動更新後尚未重開機）。',
        'Unable to read live GPU telemetry: NVIDIA kernel driver and NVML version mismatch (commonly after a driver update before reboot).'
      )
    : hardwareError
      ? t('無法透過 SSH 更新硬體即時資訊。', 'Unable to refresh live hardware telemetry over SSH.')
      : gpuError
        ? t('無法讀取 GPU 即時資訊，請檢查顯示卡驅動程式或系統狀態。', 'Unable to read live GPU telemetry. Check the GPU driver and host status.')
        : fallbackMessage || null;
  const detail = hardwareError || gpuError || null;
  if (!summary && !detail) return null;
  return (
    <div role="alert" className="gcc-telemetry-error">
      <WarningCircle size={16} weight="fill" aria-hidden="true"/>
      <div>
        {summary && <p>{summary}</p>}
        {detail && <code>{detail}</code>}
      </div>
    </div>
  );
}

function RemoteTelemetry({node}:{node:Node}) {
  const {t}=useI18n();
  const inventory=node.metrics.ssh_inventory;
  const hw=inventory?.hardware;
  const devices=hw?.gpus.length ? hw.gpus : [null];
  const noHardwareFallback = !inventory
    ? (!node.metrics.ssh_online || node.status === 'offline'
        ? t('無法連線至遠端主機讀取硬體即時資訊，請確認 SSH 連線與主機狀態。', 'Unable to reach the remote host for live hardware telemetry. Check SSH connectivity and host status.')
        : t('尚未透過 SSH 讀取硬體即時資訊，請從「管理應用」登入並偵測。', 'Hardware telemetry has not been scanned over SSH yet. Sign in via Manage apps to detect hardware.'))
    : null;
  return <div className="gcc-device-telemetry">
    {devices.map((gpu,i)=>{
      const total=gpu ? gpu.memory_total_mb : hw?.ram_total_gb && hw.ram_total_gb*1024;
      const used=gpu ? gpu.memory_used_mb : valid(total) && valid(hw?.ram_percent) ? total*hw.ram_percent/100 : null;
      const ratio=valid(total)&&total>0&&valid(used)?Math.min(100,used/total*100):null;
      const brand=gpu ? cardBrand(gpu) : null;
      const missingGpuReadings = !!gpu && gpu.memory_total_mb == null && gpu.utilization == null;
      const showError = missingGpuReadings
        || (i === 0 && (!!hw?.nvml_mismatch || !!hw?.gpu_error || !!inventory?.hardware_error || !!noHardwareFallback));
      return <div key={i} data-brand={brand || undefined}>
        <div className="gcc-device-head">
          <div><span className="gcc-device-label">{gpu ? [brand,gpuCode(gpu.index??i)].filter(Boolean).join(' · ') : 'CPU'}</span>
            <h4>{gpu?.name || hw?.cpu || t('尚未讀取硬體','Hardware not scanned')}</h4></div>
          {inventory && <small className="gcc-muted">{t('最後更新','Updated')} · {new Date(inventory.hardware_at ?? inventory.at).toLocaleString()}</small>}
        </div>
        {gpu ? <GraphicsCard brand={brand}/> : <div className="gcc-cpu-art"><Cpu size={88} weight="duotone" aria-hidden="true"/></div>}
        {showError && (
          <TelemetryErrorBanner
            nvmlMismatch={hw?.nvml_mismatch}
            gpuError={hw?.gpu_error}
            hardwareError={inventory?.hardware_error}
            fallbackMessage={missingGpuReadings
              ? t('已辨識顯示卡，但 nvidia-smi 無法取得即時監測數據，請檢查 NVIDIA 驅動與 NVML 版本。', 'GPU detected, but nvidia-smi returned no live readings. Check the NVIDIA driver and NVML versions.')
              : noHardwareFallback}
          />
        )}
        {hw && <div className="gcc-device-readings">
          <LoadRing value={gpu ? gpu.utilization : hw.cpu_percent} label={gpu?'GPU':'CPU'}/>
          <div className="gcc-memory-readout">
            <span><Database size={15}/>{gpu?t('顯存容量','VRAM Usage'):t('系統記憶體','System RAM')}{ratio!==null && <b className="gcc-memory-pct">{Math.round(ratio)}%</b>}</span>
            <strong>{memory(used)}<small> / {memory(total)} GB</small></strong>
            <div className="gcc-memory-cells">{Array.from({length:12},(_,j)=><span key={j}><i style={{transform:'scaleY('+Math.max(0,Math.min(1,(ratio??0)*.12-j))+')'}}/></span>)}</div>
          </div>
        </div>}
        <div className="gcc-device-vitals">
          {gpu ? <>
            <div className="gcc-vital--temp"><Thermometer size={20}/><span>{t('溫度','Temp')}<strong>{gpu.temperature_c??'—'} °C</strong></span></div>
            <div className="gcc-vital--power"><Lightning size={20}/><span>{t('功耗','Power')}<strong>{gpu.power_w??'—'} W</strong></span></div>
          </> : <>
            <div><Cpu size={20}/><span>{t('邏輯處理器','Logical CPUs')}<strong>{hw?.cores??'—'}</strong></span></div>
            <div><Stack size={20}/><span>GPU<strong>{t('未取得資料','Unavailable')}</strong></span></div>
          </>}
        </div>
      </div>;
    })}
    {hw?.gpus.length ? <small className="gcc-muted">{hw.cpu} · {hw.cores} CPU</small> : null}
  </div>;
}

export function HardwarePanel({nodes,jobs,busy,overviewMode=false,onMaintenance,onModelAction,onRename,onHiddenChange,onManageModels,onUnlockHost,onLockHost,onManageHostPassword}:{nodes:Node[];jobs:Job[];busy:boolean;overviewMode?:boolean;onMaintenance:(node:Node)=>void;onModelAction:ModelActionHandler;onRename:ModelRenameHandler;onHiddenChange:ModelHiddenHandler;onManageModels?:(tab?:'llm'|'comfyui')=>void;onUnlockHost?:(node:Node)=>void;onLockHost?:(node:Node)=>void;onManageHostPassword?:(node:Node)=>void}) {
  const { t, formatTime } = useI18n();
  const gpuCount=nodes.reduce((sum,n)=>sum+(n.metrics.gpus?.length || 0),0);
  return <section className="gcc-panel gcc-hardware-panel" aria-label={t('運算設備', 'Compute Hardware')}>
    {!overviewMode && <div className="gcc-panel-head"><div><h2 id="hardware-title">{t('運算設備', 'Compute Hardware')}</h2><p>{t(`${nodes.length} 台主機 · ${gpuCount} 張顯示卡`, `${nodes.length} ${nodes.length === 1 ? 'host' : 'hosts'} · ${gpuCount} ${gpuCount === 1 ? 'GPU' : 'GPUs'}`)}</p></div><span className="gcc-subtle">{t('每 2 秒更新', '2s polling')}</span></div>}
    {!nodes.length ? <Empty icon={<DesktopTower size={32}/>} title={t('等待設備連線', 'Waiting for Hardware')}>{t('啟動主機 Agent 後，硬體狀態會自動出現在這裡。', 'Start a host agent and live GPU telemetry will appear here automatically.')}</Empty> : nodes.map(node=>{
      const gpus = node.metrics.gpus || [];
      const isSingleGpu = gpus.length === 1;
      const comfy = node.metrics.comfyui;
      const onlineRuntimes = hostOnlineRuntimes(node);
      const waiting = node.connection_host && !onlineRuntimes.length
        ? node.metrics.ssh_online && node.status !== 'offline'
          ? t('SSH 已連線，尚無可連線的模型服務。可從「管理應用」偵測及啟動。','SSH connected. Detect and start model services in Manage apps.')
          : t('目前無法連線至 SSH 或模型服務。','SSH and model services are unreachable.')
        : null;
      const apps = node.connection_host && /^\d+\.\d+\.\d+\.\d+$/.test(node.connection_host)
        ? <RemoteApps name={node.name} ip={node.connection_host}/> : null;
      if (overviewMode) {
        const sample=node.metrics.ssh_inventory?.hardware;
        const ramTotal=node.metrics.ram_total_gb ?? sample?.ram_total_gb;
        const comfyOnline = node.status !== 'offline' && comfy?.status === 'online';
        return <article className="gcc-host-clean" key={node.id}>
          <div className="gcc-host-head">
            <div className="gcc-host-name"><span className="gcc-host-symbol"><DesktopTower size={19}/></span><div><h3>{node.name}</h3><p>{node.mode==='demo' ? t('模擬設備', 'Simulated') : node.connection_host ? t(`遠端 · ${node.connection_host}`, `Remote · ${node.connection_host}`) : t('本機主機', 'Local Host')}</p></div></div>
            <div className="gcc-host-head-actions">
              {apps}<Badge value={node.maintenance ? 'maintenance' : node.status}/>
              {node.maintenance && <button type="button" className="gcc-button gcc-btn-sm" disabled={busy} onClick={() => onMaintenance(node)}><Play size={14}/>{t('恢復接單', 'Resume')}</button>}
            </div>
          </div>
          {node.mode!=='demo' && <HostModelBanner node={node} jobs={jobs}/>}
          {node.connection_host && !gpus.length ? (
            <div className="gcc-device-grid is-single">
              <section className="gcc-device gcc-device-clean is-wide gcc-remote-device">
                <div className="gcc-device-body">
                  <RemoteTelemetry node={node}/>
                  <RuntimeModels node={node} busy={busy || jobs.some(j=>(j.node_id===node.id || j.parameters.target_node_id===node.id) && ['queued','running','cancelling','unknown'].includes(j.status))} onAction={(id,action)=>onModelAction(node,id,action)}/>
                </div>
                {waiting && <p className="gcc-muted">{waiting}</p>}
              </section>
            </div>
          ) : (
          <div className={`gcc-device-grid${isSingleGpu ? ' is-single' : ''}`}>
            {gpus.length ? gpus.map((gpu,i)=><GpuDevice node={node} gpu={gpu} index={i} wide={isSingleGpu} simple simulated={node.mode==='demo'} offline={node.status==='offline'} residents={node.mode==='demo' ? [] : residentsOnGpu(node, gpu.index ?? i)} jobs={jobs} busy={busy} onModelAction={onModelAction} onManageModels={onManageModels} key={gpu.uuid || i}/>) : node.metrics.ssh_inventory ? null : (node.metrics.nvml_mismatch || node.metrics.gpu_error) ? <TelemetryErrorBanner nvmlMismatch={node.metrics.nvml_mismatch} gpuError={node.metrics.gpu_error}/> : <p className="gcc-muted gcc-no-gpu">{waiting ?? t('尚未偵測到顯示卡。', 'No GPUs detected on this host.')}</p>}
          </div>
          )}
          <div className="gcc-host-vitals-bar">
            <span className="gcc-host-vital-chip"><Cpu size={15}/><span>CPU</span><strong>{percent(node.metrics.cpu_percent ?? sample?.cpu_percent)}</strong></span>
            <span className="gcc-host-vital-chip is-ram"><Database size={15}/><span>RAM</span><strong>{percent(node.metrics.ram_percent ?? sample?.ram_percent)}</strong>{ramTotal ? <span>/ {ramTotal} GB</span> : null}</span>
            {onlineRuntimes.map(rt => (
              <span className="gcc-gpu-section-tag" key={rt.id} style={{gap:5}}>
                <span className="gcc-runtime-dot is-online" aria-hidden="true"/>
                <span>{rt.label}</span>
                {rt.count != null && rt.count > 0 && <strong>{rt.count}</strong>}
              </span>
            ))}
            {node.metrics.ssh_inventory?.apps.filter(app=>!onlineRuntimes.some(rt=>rt.id===app.toLowerCase().replace(/\.service$/, ''))).map((app,i)=>
              <span key={app+i} className="gcc-gpu-section-tag">{app} · {t('已安裝','Installed')}</span>)}
            <div className="gcc-host-vitals-right">
              {node.mode!=='demo' && onManageModels && <button type="button" className="gcc-button gcc-button--quiet gcc-btn-sm" onClick={() => onManageModels(comfyOnline && (comfy?.running?.length || 0) > 0 ? 'comfyui' : 'llm')}><Stack size={14}/>{t('管理模型', 'Manage Models')}<ArrowRight size={13}/></button>}
            </div>
          </div>
        </article>;
      }
      return <article className="gcc-host" key={node.id}>
      <div className="gcc-host-head">
        <div className="gcc-host-name"><span className="gcc-host-symbol"><DesktopTower size={20}/></span><div><h3>{node.name}</h3><p>{node.mode==='demo' ? t('模擬設備', 'Simulated Device') : node.connection_host ? t(`遠端服務 · ${node.connection_host}`, `Remote Service · ${node.connection_host}`) : t('本機運算主機', 'Local Compute Host')}</p></div></div>
        <div className="gcc-host-head-actions">
          {node.mode!=='demo' && onUnlockHost && onLockHost && onManageHostPassword && <HostAuthControl node={node} busy={busy} onUnlock={onUnlockHost} onLock={onLockHost} onManagePassword={onManageHostPassword}/>}
          {node.mode!=='demo' && onManageModels && <button type="button" className="gcc-button gcc-button--quiet gcc-btn-sm" onClick={() => onManageModels('llm')}><Stack size={15}/>{t('模型管理', 'Manage Models')}<ArrowRight size={13}/></button>}
          {apps}<Badge value={node.status}/>
        </div>
      </div>
      {node.mode!=='demo' && <HostModelBanner node={node} jobs={jobs}/>}
      {node.connection_host && !gpus.length && node.metrics.ssh_inventory ? (
        <div className="gcc-device-grid is-single">
          <section className="gcc-device gcc-remote-device">
            <RemoteTelemetry node={node}/>
          </section>
        </div>
      ) : (
        <div className={`gcc-device-grid${isSingleGpu ? ' is-single' : ''}`}>
          {gpus.length
            ? gpus.map((gpu,i)=><GpuDevice node={node} gpu={gpu} index={i} wide={isSingleGpu} simulated={node.mode==='demo'} offline={node.status==='offline'} residents={node.mode==='demo' ? [] : residentsOnGpu(node, gpu.index ?? i)} jobs={jobs} busy={busy} onModelAction={onModelAction} onManageModels={onManageModels} key={gpu.uuid || i}/>)
            : (node.metrics.nvml_mismatch || node.metrics.gpu_error)
              ? <TelemetryErrorBanner nvmlMismatch={node.metrics.nvml_mismatch} gpuError={node.metrics.gpu_error}/>
              : <p className="gcc-muted gcc-no-gpu">{waiting || (node.connection_host ? t('硬體監測尚未連線；目前提供遠端模型服務。', 'Hardware telemetry unavailable; providing remote model services.') : t('尚未偵測到顯示卡。', 'No GPUs detected on this host.'))}</p>}
        </div>
      )}
      <div className="gcc-system-resources"><div className="gcc-system-resource gcc-system-resource--cpu"><span className="gcc-chip-visual"><Cpu size={32}/><span>{Array.from({length:9},(_,i)=><i key={i} className={valid(node.metrics.cpu_percent ?? node.metrics.ssh_inventory?.hardware?.cpu_percent) && i/9*100<(node.metrics.cpu_percent ?? node.metrics.ssh_inventory?.hardware?.cpu_percent ?? 0) ? 'is-filled' : ''}/>)}</span></span><div><span>{t('處理器 CPU', 'CPU Utilization')}</span><strong>{percent(node.metrics.cpu_percent ?? node.metrics.ssh_inventory?.hardware?.cpu_percent)}<small>{t('使用中', 'in use')}</small></strong></div></div><div className="gcc-system-resource gcc-system-resource--ram"><span className="gcc-ram-visual" aria-hidden="true">{Array.from({length:5},(_,i)=><i key={i} className={valid(node.metrics.ram_percent ?? node.metrics.ssh_inventory?.hardware?.ram_percent) && i/5*100<(node.metrics.ram_percent ?? node.metrics.ssh_inventory?.hardware?.ram_percent ?? 0) ? 'is-filled' : ''}/>)}</span><div><span>{t('系統記憶體', 'System RAM')}</span><strong>{percent(node.metrics.ram_percent ?? node.metrics.ssh_inventory?.hardware?.ram_percent)}<small>{(node.metrics.ram_total_gb ?? node.metrics.ssh_inventory?.hardware?.ram_total_gb) ? `/ ${node.metrics.ram_total_gb ?? node.metrics.ssh_inventory?.hardware?.ram_total_gb} GB` : t('使用中', 'in use')}</small></strong></div></div></div>
      {onlineRuntimes.length > 0 && (
        <div className="gcc-host-vitals-bar" aria-label={t('在線執行器', 'Online Runtimes')}>
          <span>{t('在線執行器', 'Runtimes')}</span>
          {onlineRuntimes.map(rt => (
            <span className="gcc-gpu-section-tag" key={rt.id} style={{gap:5}}>
              <span className="gcc-runtime-dot is-online" aria-hidden="true"/>
              <span>{rt.label}</span>
              {rt.count != null && rt.count > 0 && <strong>{rt.count}</strong>}
            </span>
          ))}
        </div>
      )}
      {node.mode!=='demo' && comfy && (
        <details className="gcc-host-comfy-details">
          <summary>
            <span className="gcc-comfy-strip-left">
              <FlowArrow size={18}/>
              <span>ComfyUI</span>
              <Badge value={node.status==='offline' || comfy.status!=='online' ? 'offline' : 'online'}/>
              {comfy.version && <code className="gcc-muted">v{comfy.version}</code>}
            </span>
            <span className="gcc-comfy-strip-meta">
              {comfy.status==='online' && <><span>{t('執行中', 'Running')} <b>{comfy.running?.length || 0}</b></span><span>{t('常駐模型', 'Active')} <b>{comfy.active_models?.length || 0}</b></span></>}
              <span>{t('展開檢視詳細與模型控制', 'Expand service details')}</span>
            </span>
          </summary>
          <ComfyPanel node={node} jobs={jobs} busy={busy} onAction={onModelAction} onRename={onRename} onHiddenChange={onHiddenChange}/>
        </details>
      )}
      <div className="gcc-host-footer"><p className="gcc-heartbeat">{node.status==='offline' ? t('顯示最後收到的數據', 'Last received telemetry') : t('最後更新', 'Last updated')} <time dateTime={node.last_seen}>{formatTime(node.last_seen)}</time></p><button className="gcc-button gcc-button--quiet" disabled={busy} onClick={()=>onMaintenance(node)}>{node.maintenance ? <Play size={16}/> : <Pause size={16}/>}{node.maintenance ? t('恢復接單', 'Resume Scheduling') : t('停止接單', 'Pause Scheduling')}</button></div>
    </article>;})}
  </section>;
}

export function SlotPanel({nodes,jobs}:{nodes:Node[];jobs:Job[]}) {
  const { t } = useI18n();
  const active=jobs.filter(j=>['running','cancelling','unknown'].includes(j.status));
  return <section className="gcc-panel gcc-slots" aria-labelledby="slots-title"><div className="gcc-panel-head"><h2 id="slots-title">{t('工作分配', 'Execution Slots')}</h2></div><div className="gcc-flow" aria-hidden="true"><Queue size={25}/><span/><Cpu size={29}/><span/><CheckCircle size={25}/></div>{nodes.length ? nodes.map(node=>{
    const holders=active.filter(j=>j.node_id===node.id);
    return <div className="gcc-slot" key={node.id}><div className="gcc-slot-label"><span>{node.name}</span><span className={holders.length ? 'gcc-accent-text' : 'gcc-muted'}>{holders.length ? t('工作中', 'Busy') : node.status==='online' ? t('待命中', 'Idle') : t('未接單', 'Unavailable')}</span></div>{holders.length ? holders.map(j=><div key={j.id} className="gcc-slot-job"><strong>{j.name}</strong><span>{j.source} · {j.model.replace(/^(ollama|lmstudio|comfyui|vllm|llamacpp|mlx):/,'')}</span><Badge value={j.status}/></div>) : <p className="gcc-slot-idle">{node.status==='online' ? t('空閒待命中', 'Idle — ready') : t('等待主機恢復在線', 'Waiting for host')}</p>}</div>;
  }) : <p className="gcc-slot-idle">{t('尚無主機', 'No hosts')}</p>}<div className="gcc-slot-note"><span className="gcc-keyline"/>{t('每台主機單槽執行', 'One central job slot per host')}</div></section>;
}
