import { RemoteModels } from './RemoteModels';
import { ModelActivity } from './ModelActivity';
import {useEffect, useMemo, useState} from 'react';
import {
  CheckSquare, CircleNotch, Database, DotsSixVertical, DownloadSimple, Eject, Eye, EyeSlash, FunnelSimple, LockSimple, MagnifyingGlass, SlidersHorizontal, Star, WarningCircle, X,
} from '@phosphor-icons/react';
import { estimateModelVram, modelDisplayName, useFavoriteModels, useModelMemory, type ComfyLoadOptions, type ConfiguredPlacement, type Job, type LlmRuntime, type LmStudioLoadConfig, type LoadedModel, type Node } from '../api';
import { useI18n } from '../i18n';
import { EditableModelName } from './ui';
import { buildLmStudioDragPayload, useModelDrag } from './modelDrag';
import { formatLoadConfigSummary, LmStudioLoadDialog } from './LmStudioLoadDialog';

export type RuntimeHandler = (node:Node, runtime:LlmRuntime)=>void;
export type ModelActionHandler = (node:Node, model:string, action:'load'|'unload', gpuIndices?:number[]|null, replace?:boolean, loadConfig?:LmStudioLoadConfig|null, comfyOpts?:ComfyLoadOptions|null)=>void;
export type ModelRenameHandler = (node:Node, model:string, alias:string)=>void;
export type ModelHiddenHandler = (node:Node, hide:string[], unhide:string[])=>void;

const size = (bytes?:number|null) => bytes==null ? '—' : `${(bytes/1024**3).toFixed(2)} GiB`;
const formatMb = (mb?:number|null) => mb==null ? '—' : mb>=1024 ? `${(mb/1024).toFixed(2)} GiB` : `${Math.round(mb)} MiB`;
const gpuLabel = (idx:number) => `GPU ${String(idx).padStart(2,'0')}`;
const shortGpuLabel = (idx:number) => `GPU ${idx}`;
const shortGpuName = (name:string) => name.replace(/^NVIDIA\s+(GeForce\s+)?/i, '');

function configuredTargetKey(cfg?:ConfiguredPlacement|null): string | null {
  if (!cfg) return null;
  if (cfg.mode==='pinned' && cfg.gpu_indices.length) return [...cfg.gpu_indices].sort((a,b)=>a-b).join(',');
  if (cfg.mode==='auto') return 'auto';
  return null;
}

function formatModelType(modelType?:string): string | null {
  if (!modelType) return null;
  const key = modelType.toLowerCase();
  if (key==='llm') return 'LLM';
  if (key==='embedding' || key==='embeddings') return 'Embedding';
  if (key==='vlm' || key==='vision') return 'VLM';
  if (key==='tts' || key==='audio') return 'Audio';
  return modelType.toUpperCase();
}

interface CatalogEntry {
  id: string;
  name: string;
  displayName: string;
  installed: boolean;
  hidden: boolean;
  modelType?: string;
  sizeBytes?: number | null;
  maxContextLength?: number | null;
}

export function ModelControls({node,jobs,busy,onAction,onPreference,onRename,onHiddenChange,onUnlockHost,compact=false,providerOverride,hideRuntimeSwitch=false}:{node:Node;jobs:Job[];busy:boolean;onAction:ModelActionHandler;onPreference:RuntimeHandler;onRename:ModelRenameHandler;onHiddenChange:ModelHiddenHandler;onUnlockHost?:(node:Node)=>void;compact?:boolean;providerOverride?:LlmRuntime;hideRuntimeSwitch?:boolean}) {
  const { t, translateApiText } = useI18n();
  const [localProvider,setLocalProvider]=useState<LlmRuntime|null>(null);
  const [selection,setSelection]=useState('');
  const [search,setSearch]=useState('');
  const [statusFilter,setStatusFilter]=useState<'all'|'loaded'|'unloaded'|'hidden'>('all');
  const [typeFilter,setTypeFilter]=useState<string>('all');
  const [dismissedErrorId,setDismissedErrorId]=useState<string|null>(null);
  const [batchMode,setBatchMode]=useState(false);
  const [showFilters,setShowFilters]=useState(false);
  const [onlyFavorites,setOnlyFavorites]=useState(false);
  const [checkedIds,setCheckedIds]=useState<string[]>([]);
  const [configTarget,setConfigTarget]=useState<CatalogEntry|null>(null);
  const { dragItem, startDrag, endDrag } = useModelDrag();
  const { isFavorite, toggleFavorite } = useFavoriteModels();
  const { getRecordedVramMb, getUsageCount, getLastUsedAt } = useModelMemory();

  const formatConfigured = (cfg?:ConfiguredPlacement|null): string => {
    if (!cfg) return t('未取得', 'Unavailable');
    if (cfg.mode==='cpu') return t('僅 CPU', 'CPU Only');
    if (cfg.mode==='pinned' && cfg.gpu_indices.length) return cfg.gpu_indices.map(gpuLabel).join(', ');
    return t('自動分配（全部 GPU）', 'Auto (All GPUs)');
  };

  const formatObserved = (model:LoadedModel): string => {
    if (model.observed_status==='observed' && model.observed_gpus?.length) {
      return model.observed_gpus.map(g=>`${gpuLabel(g.index)} (${formatMb(g.memory_used_mb)})`).join(' · ');
    }
    if (model.observed_status==='cpu_only') return t('僅使用 CPU / 系統記憶體', 'CPU / System RAM only');
    if (model.observed_status==='ambiguous') return t('多實例共用檔案，無法單獨歸屬', 'Shared across instances');
    if (model.observed_status==='unmatched') return t('尚未對應到 NVIDIA 程序', 'Not matched to NVIDIA process');
    if (model.observed_status==='unavailable') return t('無法讀取 NVIDIA 程序', 'NVIDIA telemetry unavailable');
    return t('等待觀測', 'Pending observation');
  };

  useEffect(() => {
    setLocalProvider(null);
  }, [providerOverride, node.id]);

  const baseProvider: LlmRuntime = providerOverride || (node.default_runtime as LlmRuntime) || 'lmstudio';
  const provider: LlmRuntime = localProvider || baseProvider;
  const runtime=node.metrics[provider];
  const isServerManaged = (provider === 'mlx' && !node.capabilities.includes('mlx.model_control')) || provider === 'vllm' || provider === 'llamacpp';
  const isDirectLlama = provider==='lmstudio' && runtime?.backend==='direct_llama';
  const isDiskOnly = provider==='lmstudio' && runtime?.backend==='disk_only';
  const providerName = provider==='lmstudio'
    ? (isDirectLlama ? t('LM Studio（直載）', 'LM Studio (Direct)') : 'LM Studio')
    : provider==='ollama'
      ? 'Ollama'
      : provider==='mlx' ? 'MLX'
      : provider==='vllm'
        ? 'vLLM'
        : 'llama.cpp';
  const known = isServerManaged
    ? (runtime?.status === 'online' || runtime?.loaded_models_status === 'online')
    : (runtime?.loaded_models_status === 'online' && Array.isArray(runtime.loaded_models));
  const residents=runtime?.loaded_models || [];
  const gpus=(node.metrics.gpus || []).filter((g): g is typeof g & {index:number} => typeof g.index==='number');
  const canPickGpu=provider==='lmstudio' && gpus.length>1 && runtime?.gpu_placement_supported!==false;
  const bestFreeVramMb = useMemo(() => {
    const frees = gpus
      .filter(g => g.memory_total_mb != null && g.memory_used_mb != null && g.memory_total_mb > 0)
      .map(g => Math.max(0, g.memory_total_mb! - g.memory_used_mb!));
    return frees.length ? Math.max(...frees) : null;
  }, [gpus]);

  const {models, allModels, availableTypes} = useMemo(() => {
    const hiddenSet = new Set(node.hidden_models || []);
    const map = new Map<string, CatalogEntry>();
    for (const m of (node.model_catalog || [])) {
      if (m.runtime !== provider) continue;
      map.set(m.id, {id:m.id, name:m.name, displayName:modelDisplayName(node, m.id, m.name), installed:true, hidden:hiddenSet.has(m.id), modelType:m.model_type, sizeBytes:m.size_bytes ?? null, maxContextLength:m.max_context_length ?? null});
    }
    for (const m of residents) {
      const id = `${provider}:${m.name}`;
      if (!map.has(id)) map.set(id, {id, name:m.name, displayName:modelDisplayName(node, id, m.name), installed:false, hidden:hiddenSet.has(id), sizeBytes:m.size_bytes ?? null});
    }
    const list = Array.from(map.values());
    const residentNames = new Set(residents.map(r=>r.name));
    list.sort((a,b) => {
      const aLoaded = residentNames.has(a.name) ? 0 : 1;
      const bLoaded = residentNames.has(b.name) ? 0 : 1;
      if (aLoaded !== bLoaded) return aLoaded - bLoaded;
      const aFav = isFavorite(node.id, a.id) ? 0 : 1;
      const bFav = isFavorite(node.id, b.id) ? 0 : 1;
      if (aFav !== bFav) return aFav - bFav;
      const useDiff = getUsageCount(node.id, b.id) - getUsageCount(node.id, a.id);
      if (useDiff !== 0) return useDiff;
      const lastDiff = getLastUsedAt(node.id, b.id).localeCompare(getLastUsedAt(node.id, a.id));
      if (lastDiff !== 0) return lastDiff;
      return a.displayName.localeCompare(b.displayName);
    });
    const typeSet = new Set<string>();
    list.forEach(item => {
      const label = formatModelType(item.modelType);
      if (label) typeSet.add(label);
    });
    return {models:map, allModels:list, availableTypes:Array.from(typeSet)};
  }, [getLastUsedAt, getUsageCount, isFavorite, node, provider, residents]);

  const residentMap = useMemo(() => {
    const map = new Map<string, LoadedModel>();
    residents.forEach(r => { if (!map.has(r.name)) map.set(r.name, r); });
    return map;
  }, [residents]);

  const isModelLoaded = (name: string) => residentMap.has(name) || (isServerManaged && known);

  const hiddenModelsList = useMemo(() => allModels.filter(m => m.hidden), [allModels]);
  const activeModelsList = useMemo(() => allModels.filter(m => !m.hidden || residentMap.has(m.name) || (isServerManaged && known)), [allModels, isServerManaged, known, residentMap]);
  const effectiveStatusFilter = statusFilter==='hidden' && hiddenModelsList.length===0 ? 'all' : statusFilter;
  const effectiveTypeFilter = typeFilter==='all' || availableTypes.includes(typeFilter) ? typeFilter : 'all';
  const normalizedSearch = search.trim().toLowerCase();

  const filteredModels = useMemo(() => {
    if (compact) return activeModelsList;
    return allModels.filter(m => {
      const isLoaded = residentMap.has(m.name) || (isServerManaged && known);
      if (effectiveStatusFilter==='hidden') {
        if (!m.hidden) return false;
      } else {
        if (m.hidden && !isLoaded) return false;
        if (effectiveStatusFilter==='loaded' && !isLoaded) return false;
        if (effectiveStatusFilter==='unloaded' && isLoaded) return false;
      }
      if (onlyFavorites && !isFavorite(node.id, m.id)) return false;
      if (effectiveTypeFilter!=='all' && formatModelType(m.modelType)!==effectiveTypeFilter) return false;
      if (normalizedSearch && !m.name.toLowerCase().includes(normalizedSearch) && !m.displayName.toLowerCase().includes(normalizedSearch)) return false;
      return true;
    });
  }, [activeModelsList, allModels, compact, effectiveStatusFilter, effectiveTypeFilter, isFavorite, isServerManaged, known, node.id, normalizedSearch, onlyFavorites, residentMap]);

  const selected=models.get(selection) && (!models.get(selection)!.hidden || isModelLoaded(models.get(selection)!.name))
    ? models.get(selection)
    : models.get(`${provider}:${residents[0]?.name}`) || activeModelsList[0];
  const visibleModels=compact ? (selected ? [selected] : []) : filteredModels;
  const loadedVisible = compact || effectiveStatusFilter==='hidden' ? [] : visibleModels.filter(m => isModelLoaded(m.name));
  const favoriteUnloadedVisible = compact || effectiveStatusFilter==='hidden' ? [] : visibleModels.filter(m => !isModelLoaded(m.name) && isFavorite(node.id, m.id));
  const unloadedVisible = compact || effectiveStatusFilter==='hidden' ? [] : visibleModels.filter(m => !isModelLoaded(m.name) && !isFavorite(node.id, m.id));
  const favoriteCount = useMemo(() => activeModelsList.filter(m => isFavorite(node.id, m.id)).length, [activeModelsList, isFavorite, node.id]);

  const visibleIdSet = useMemo(() => new Set(visibleModels.map(m => m.id)), [visibleModels]);
  const activeChecked = useMemo(() => checkedIds.filter(id => visibleIdSet.has(id)), [checkedIds, visibleIdSet]);
  const allChecked = visibleModels.length > 0 && activeChecked.length === visibleModels.length;

  const toggleChecked = (id: string) => {
    setCheckedIds(prev => prev.includes(id) ? prev.filter(x => x !== id) : [...prev, id]);
  };
  const toggleAll = () => {
    setCheckedIds(allChecked ? [] : visibleModels.map(m => m.id));
  };
  const applyBatchHide = () => {
    if (!activeChecked.length) return;
    if (effectiveStatusFilter === 'hidden') {
      onHiddenChange(node, [], activeChecked);
    } else {
      onHiddenChange(node, activeChecked, []);
    }
    setCheckedIds([]);
  };

  const latest=jobs.find(j=>j.model.startsWith(provider+':') && j.parameters.model_action && j.parameters.target_node_id===node.id);
  const active=jobs.find(j=>(j.node_id===node.id || j.parameters.target_node_id===node.id) && (['running','cancelling','unknown'].includes(j.status) || (j.status==='queued' && !!j.parameters.model_action)));
  const syncing=latest?.status==='completed' && !!latest.finished_at && latest.finished_at>node.last_seen;
  const disabled=busy || !!active || syncing || node.status!=='online' || !known || !node.capabilities.includes(`${provider}.model_control`);

  const hasFilters = !compact && (normalizedSearch!=='' || effectiveStatusFilter!=='all' || effectiveTypeFilter!=='all' || onlyFavorites);
  const loadedCount = activeModelsList.filter(m => isModelLoaded(m.name)).length;
  const unloadedCount = activeModelsList.length - loadedCount;
  const hiddenCount = hiddenModelsList.length;

  const vllmOnline = node.metrics.vllm?.status === 'online' || node.metrics.vllm?.loaded_models_status === 'online';
  const mlxOnline = node.metrics.mlx?.status === 'online' || node.metrics.mlx?.loaded_models_status === 'online';
  const llamacppOnline = node.metrics.llamacpp?.status === 'online' || node.metrics.llamacpp?.loaded_models_status === 'online';
  const vllmCatalogCount = (node.model_catalog || []).filter(m => m.runtime === 'vllm').length;
  const mlxCatalogCount = (node.model_catalog || []).filter(m => m.runtime === 'mlx').length;
  const llamacppCatalogCount = (node.model_catalog || []).filter(m => m.runtime === 'llamacpp').length;
  const vllmLoadedCount = vllmOnline
    ? (Array.isArray(node.metrics.vllm?.loaded_models) && node.metrics.vllm.loaded_models.length > 0
      ? node.metrics.vllm.loaded_models.length
      : (vllmCatalogCount || node.metrics.vllm?.models || 0))
    : null;
  const mlxLoadedCount = mlxOnline
    ? (Array.isArray(node.metrics.mlx?.loaded_models)
      ? node.metrics.mlx.loaded_models.length
      : (mlxCatalogCount || node.metrics.mlx?.models || 0))
    : null;
  const llamacppLoadedCount = llamacppOnline
    ? (Array.isArray(node.metrics.llamacpp?.loaded_models) && node.metrics.llamacpp.loaded_models.length > 0
      ? node.metrics.llamacpp.loaded_models.length
      : (llamacppCatalogCount || node.metrics.llamacpp?.models || 0))
    : null;
  const hasVllm = vllmOnline || vllmCatalogCount > 0 || provider === 'vllm';
  const hasMlx = mlxOnline || mlxCatalogCount > 0 || provider === 'mlx';
  const hasLlamaCpp = llamacppOnline || llamacppCatalogCount > 0 || provider === 'llamacpp';

  const runtimes: {id:LlmRuntime; label:string; online:boolean; loaded:number | null; serverManaged?:boolean}[] = [
    {
      id: 'lmstudio',
      label: 'LM Studio',
      online: node.metrics.lmstudio?.loaded_models_status === 'online',
      loaded: node.metrics.lmstudio?.loaded_models_status === 'online' && Array.isArray(node.metrics.lmstudio.loaded_models)
        ? node.metrics.lmstudio.loaded_models.length : null,
    },
    {
      id: 'ollama',
      label: 'Ollama',
      online: node.metrics.ollama?.loaded_models_status === 'online',
      loaded: node.metrics.ollama?.loaded_models_status === 'online' && Array.isArray(node.metrics.ollama.loaded_models)
        ? node.metrics.ollama.loaded_models.length : null,
    },
    ...(hasVllm ? [{
      id: 'vllm' as const,
      label: 'vLLM',
      online: vllmOnline,
      loaded: vllmLoadedCount,
      serverManaged: true,
    }] : []),
    ...(hasMlx ? [{
      id: 'mlx' as const,
      label: 'MLX',
      online: mlxOnline,
      loaded: mlxLoadedCount,
      serverManaged: !node.capabilities.includes('mlx.model_control'),
    }] : []),
    ...(hasLlamaCpp ? [{
      id: 'llamacpp' as const,
      label: 'llama.cpp',
      online: llamacppOnline,
      loaded: llamacppLoadedCount,
      serverManaged: true,
    }] : []),
  ];

  const statusBanner = active
    ? {
        id: active.id,
        dismissible: false,
        tone: active.status==='unknown' ? 'warning' : 'info',
        text: active.status==='unknown'
          ? t('上次操作狀態待確認，已保留主機工作槽。', 'Previous operation state unconfirmed; host slot reserved.')
          : active.parameters.model_action
            ? <ModelActivity key={active.id} job={active} node={node}/>
            : t('主機正在執行推論，完成後即可操作模型。', 'Host is running inference; model controls unlock after completion.'),
      }
    : syncing
      ? { id: 'syncing', dismissible: false, tone: 'info', text: t('正在同步模型最新狀態…', 'Syncing latest model residency…') }
      : latest?.status==='failed' && dismissedErrorId !== latest.id
        ? { id: latest.id, dismissible: true, tone: 'error', text: t(`操作失敗：${latest.error || '請查看任務紀錄。'}`, `Operation failed: ${latest.error ? translateApiText(latest.error) : 'see job log.'}`) }
        : null;

  const renderModelRow = (model: CatalogEntry) => {
    const resident=residentMap.get(model.name);
    const isLoaded = isModelLoaded(model.name);
    const operation=active?.model===model.id ? active.parameters.model_action : undefined;
    const activeTargetKey=active?.model===model.id && operation==='load'
      ? (active.parameters.gpu_indices?.length ? [...active.parameters.gpu_indices].sort((a,b)=>a-b).join(',') : 'auto')
      : null;
    const currentKey=resident ? configuredTargetKey(resident.configured_placement) : null;
    const typeTag=formatModelType(model.modelType);
    const isBusyRow=!!operation;
    const isChecked=activeChecked.includes(model.id);
    const canDrag=!compact && effectiveStatusFilter!=='hidden' && canPickGpu && !disabled && provider==='lmstudio';
    const isSelfDragging=dragItem?.nodeId===node.id && dragItem.modelId===model.id;
    const primarySourceGpu = resident?.observed_gpus?.[0]?.index
      ?? (resident?.configured_placement?.mode === 'pinned' ? resident.configured_placement.gpu_indices[0] ?? null : null);
    const starred = isFavorite(node.id, model.id);
    const useCount = getUsageCount(node.id, model.id);
    const observedMb = resident?.observed_gpus?.reduce((s, g) => s + (g.memory_used_mb ?? 0), 0) || null;
    const recordedMb = getRecordedVramMb(node.id, model.id);
    const vramEst = estimateModelVram({
      name: model.name,
      modelType: model.modelType,
      runtime: provider,
      sizeBytes: model.sizeBytes ?? resident?.size_bytes,
      observedMb,
      recordedVramMb: recordedMb,
      vramBytes: resident?.vram_bytes,
    });
    const isTight = !resident && vramEst.mb != null && bestFreeVramMb != null && vramEst.mb > bestFreeVramMb;
    const vramLabel = vramEst.source === 'observed'
      ? t(`實測 ${vramEst.gbText}`, `Live ${vramEst.gbText}`)
      : vramEst.source === 'recorded'
        ? t(`實測 ${vramEst.gbText}`, `Measured ${vramEst.gbText}`)
        : t(`預估 ${vramEst.gbText}`, `Est. ${vramEst.gbText}`);
    const vramTooltip = vramEst.source === 'observed'
      ? t(`目前實際觀測 VRAM 佔用 ${vramEst.gbText}`, `Currently observed VRAM ${vramEst.gbText}`)
      : vramEst.source === 'recorded'
        ? t(`來自上次實際載入的真實 VRAM 紀錄${isTight && bestFreeVramMb != null ? `；目前剩餘約 ${(bestFreeVramMb / 1024).toFixed(1)} GB` : ''}`, `Real VRAM recorded from previous load${isTight && bestFreeVramMb != null ? `; ~${(bestFreeVramMb / 1024).toFixed(1)} GB free` : ''}`)
        : vramEst.source === 'file'
          ? t(`尚未載入過，依模型檔大小預估（含 KV 快取）；實際載入後將自動記錄真實顯存${isTight && bestFreeVramMb != null ? `。目前剩餘約 ${(bestFreeVramMb / 1024).toFixed(1)} GB` : ''}`, `Estimated from file size before first load; real VRAM will be recorded once loaded${isTight && bestFreeVramMb != null ? `. ~${(bestFreeVramMb / 1024).toFixed(1)} GB free` : ''}`)
          : t(`尚未載入過，依模型規格預估；實際載入後將自動記錄真實顯存${isTight && bestFreeVramMb != null ? `。目前剩餘約 ${(bestFreeVramMb / 1024).toFixed(1)} GB` : ''}`, `Estimated from model spec before first load; real VRAM will be recorded once loaded${isTight && bestFreeVramMb != null ? `. ~${(bestFreeVramMb / 1024).toFixed(1)} GB free` : ''}`);

    return <li
      key={model.id}
      draggable={canDrag}
      className={`gcc-clean-row${isLoaded ? ' is-resident' : ''}${isBusyRow ? ' is-busy' : ''}${isChecked ? ' is-checked' : ''}${canDrag ? ' is-draggable-row' : ''}${isSelfDragging ? ' is-dragging' : ''}`}
      title={canDrag ? t(`拖曳 ${model.displayName} 至右側 GPU 卡片即可指定載入或搬移`, `Drag ${model.displayName} to a GPU card on the right to load or move`) : undefined}
      onDragStart={e => {
        if (!canDrag) return;
        startDrag(e, buildLmStudioDragPayload(node, model.name, resident, primarySourceGpu));
      }}
      onDragEnd={endDrag}
    >
      <div className="gcc-clean-row-main">
        {canDrag && <span className="gcc-drag-handle" aria-hidden="true"><DotsSixVertical size={15}/></span>}
        {batchMode && !compact && <label className="gcc-batch-check">
          <input type="checkbox" checked={isChecked} onChange={()=>toggleChecked(model.id)} aria-label={t(`選取 ${model.displayName}`, `Select ${model.displayName}`)}/>
        </label>}
        {!compact && <button
          type="button"
          className={`gcc-star-btn${starred ? ' is-starred' : ''}`}
          aria-pressed={starred}
          aria-label={starred ? t(`取消 ${model.displayName} 常用`, `Remove ${model.displayName} from favorites`) : t(`將 ${model.displayName} 設為常用`, `Pin ${model.displayName} as favorite`)}
          title={starred ? t('取消常用', 'Remove from favorites') : t('設為常用', 'Set as favorite')}
          onClick={e => { e.stopPropagation(); toggleFavorite(node.id, model.id); }}
        ><Star size={15} weight={starred ? 'fill' : 'regular'}/></button>}
        <span className={`gcc-model-dot${isLoaded ? ' is-loaded' : ''}`} style={{marginBlockStart: 0}} aria-hidden="true"/>
        <div className="gcc-clean-row-copy">
          <div className="gcc-clean-row-head">
            <EditableModelName
              displayName={model.displayName}
              rawName={model.name}
              disabled={busy}
              onSave={alias => onRename(node, model.id, alias)}
            />
            {typeTag && availableTypes.length > 1 && <span className="gcc-model-type-tag">{typeTag}</span>}
            {useCount > 0 && <span className="gcc-usage-badge" title={t(`累計載入／推論 ${useCount} 次`, `Used ${useCount} times`)}>{t(`已用 ${useCount} 次`, `${useCount}×`)}</span>}
          </div>
          {isServerManaged && known ? (
            <div className="gcc-clean-row-sub">
              <span className="is-live">{t('伺服器常駐中', 'Loaded (server-managed)')}</span>
              {resident?.observed_gpus?.length ? <span>{formatObserved(resident)}</span> : null}
            </div>
          ) : resident ? (
            <div className="gcc-clean-row-sub">
              <span className="is-live">{t('已載入', 'Loaded')}</span>
              <span>{provider==='mlx' && gpus.some(g => g.unified_memory) ? t('統一記憶體', 'Unified memory') : formatObserved(resident)}</span>
              {provider==='ollama' && <span>{size(resident.vram_bytes)}</span>}
              {provider==='lmstudio' && canPickGpu && <span>{formatConfigured(resident.configured_placement)}</span>}
              {provider==='lmstudio' && formatLoadConfigSummary(resident.load_config).map(tag => (
                <code className="gcc-load-cfg-pill" key={tag}>{tag}</code>
              ))}
            </div>
          ) : model.hidden ? (
            <div className="gcc-clean-row-sub"><span>{t('已隱藏（保留檔案）', 'Hidden (file preserved)')}</span></div>
          ) : null}
        </div>
      </div>
      <div className="gcc-clean-row-actions">
        {vramEst.mb != null && (
          <span
            className={`gcc-vram-est${vramEst.source === 'observed' ? ' is-observed' : isTight ? ' is-tight' : vramEst.source === 'recorded' ? ' is-recorded' : ''}`}
            title={vramTooltip}
          >
            <Database size={12}/>
            {vramLabel}
            {isTight && <small>· {t('顯存不足', 'Low VRAM')}</small>}
          </span>
        )}
        {provider === 'lmstudio' && effectiveStatusFilter !== 'hidden' && !compact && (
          <button
            type="button"
            className="gcc-button gcc-button--quiet gcc-btn-sm"
            disabled={disabled}
            title={t(`設定 ${model.displayName} 的 LM Studio 載入參數`, `Configure LM Studio load parameters for ${model.displayName}`)}
            aria-label={t(`設定 ${model.displayName} 載入參數`, `Configure load parameters for ${model.displayName}`)}
            onClick={e => { e.stopPropagation(); setConfigTarget(model); }}
          >
            <SlidersHorizontal size={14}/>
            {t('參數', 'Params')}
          </button>
        )}
        {effectiveStatusFilter === 'hidden' ? (
          <button
            type="button"
            className="gcc-button gcc-btn-sm"
            disabled={busy}
            onClick={()=>onHiddenChange(node, [], [model.id])}
          ><Eye size={14}/>{t('恢復顯示', 'Unhide')}</button>
        ) : isServerManaged ? (
          <span
            className="gcc-gpu-section-tag"
            title={t('此模型由伺服器常駐管理，不支援透過介面動態載入／卸載', 'Served directly by the inference server; dynamic load/unload is not supported')}
          >
            {t('伺服器常駐', 'Server-managed')}
          </span>
        ) : canPickGpu ? <>
          <div className="gcc-gpu-seg" role="group" aria-label={t(`${model.displayName} 目標 GPU`, `Target GPU for ${model.displayName}`)}>
            <button
              type="button"
              className={`gcc-gpu-seg-btn${resident && currentKey==='auto' ? ' is-active' : ''}`}
              aria-pressed={!!resident && currentKey==='auto'}
              disabled={disabled || (!!resident && currentKey==='auto')}
              title={t('自動分配全部 GPU', 'Auto-distribute across all GPUs')}
              onClick={()=>onAction(node, model.id, 'load', null, !!resident)}
            >
              {activeTargetKey==='auto' && <CircleNotch size={12} className="gcc-spin"/>}
              {t('自動', 'Auto')}
            </button>
            {gpus.map(g=>{
              const key=String(g.index);
              const isCurrent=!!resident && currentKey===key;
              const isLoadingThis=activeTargetKey===key;
              const freeGb=g.memory_total_mb!=null && g.memory_used_mb!=null ? Math.max(0,(g.memory_total_mb-g.memory_used_mb)/1024).toFixed(1) : null;
              return <button
                key={g.index}
                type="button"
                className={`gcc-gpu-seg-btn${isCurrent ? ' is-active' : ''}`}
                aria-pressed={isCurrent}
                disabled={disabled || isCurrent}
                title={`${gpuLabel(g.index)} · ${shortGpuName(g.name)}${freeGb!==null ? t(`（空閒約 ${freeGb} GB）`, ` (~${freeGb} GB free)`) : ''}`}
                onClick={()=>onAction(node, model.id, 'load', [g.index], !!resident)}
              >
                {isLoadingThis && <CircleNotch size={12} className="gcc-spin"/>}
                {shortGpuLabel(g.index)}
              </button>;
            })}
          </div>
          {resident && <button
            type="button"
            className="gcc-button gcc-btn-unload-clean"
            disabled={disabled}
            aria-label={t(`卸載 ${model.displayName}`, `Unload ${model.displayName}`)}
            onClick={()=>onAction(node, model.id, 'unload')}
          >
            <Eject size={14}/>
            {operation==='unload' ? t('卸載中', 'Unloading') : t('卸載', 'Unload')}
          </button>}
        </> : <button
          type="button"
          className={`gcc-button ${resident ? 'gcc-btn-unload-clean' : 'gcc-btn-load-clean'}`}
          disabled={disabled}
          aria-label={`${resident ? t('卸載', 'Unload') : t('載入', 'Load')} ${model.displayName}`}
          onClick={()=>onAction(node, model.id, resident ? 'unload' : 'load')}
        >
          {operation ? (operation==='load' ? <DownloadSimple size={14}/> : <Eject size={14}/>) : resident ? <Eject size={14}/> : <DownloadSimple size={14}/>}
          {operation ? (active?.status==='queued' ? t('等待中', 'Queued') : operation==='load' ? t('載入中', 'Loading') : t('卸載中', 'Unloading')) : resident ? t('卸載', 'Unload') : t('載入', 'Load')}
        </button>}
      </div>
    </li>;
  };

  return <section className="gcc-model-card" aria-label={t(`${node.name} 模型控制`, `${node.name} model controls`)}>
    <div className="gcc-model-card-bar">
      <div className="gcc-model-card-title">
        <h4>{providerName}</h4>
        <span className={`gcc-model-card-count${known && (isServerManaged ? activeModelsList.length > 0 : residents.length > 0) ? ' is-active' : ''}`}>
          {known
            ? isServerManaged
              ? t(`${activeModelsList.length} 伺服器常駐`, `${activeModelsList.length} server-managed`)
              : t(`${residents.length} / ${activeModelsList.length} 已載入`, `${residents.length} / ${activeModelsList.length} loaded`)
            : t('離線', 'Offline')}
        </span>
      </div>
      {node.mode!=='demo' && !compact && allModels.length > 0 && (
        <div className="gcc-model-card-tools">
          <div className="gcc-search">
            <MagnifyingGlass size={15} aria-hidden="true"/>
            <input
              type="search"
              value={search}
              onChange={e=>setSearch(e.target.value)}
              placeholder={t('搜尋模型…', 'Search models…')}
              aria-label={t(`搜尋 ${node.name} ${providerName} 模型`, `Search ${node.name} ${providerName} models`)}
            />
            {search && <button type="button" className="gcc-icon-button" aria-label={t('清除搜尋', 'Clear search')} onClick={()=>setSearch('')}><X size={14}/></button>}
          </div>
          <button
            type="button"
            aria-pressed={onlyFavorites}
            className={`gcc-fav-toggle${onlyFavorites ? ' is-active' : ''}`}
            onClick={() => setOnlyFavorites(v => !v)}
          >
            <Star size={14} weight={onlyFavorites || favoriteCount > 0 ? 'fill' : 'regular'}/>
            {t('常用', 'Favorites')}{favoriteCount > 0 ? ` (${favoriteCount})` : ''}
          </button>
          <button
            type="button"
            aria-pressed={showFilters || hasFilters || batchMode}
            className={`gcc-button gcc-btn-sm${showFilters || hasFilters || batchMode ? ' gcc-button--accent-soft' : ' gcc-button--quiet'}`}
            onClick={() => setShowFilters(v => !v)}
          >
            <FunnelSimple size={15}/>
            {t('篩選', 'Filter')}
          </button>
        </div>
      )}
    </div>

    {node.mode!=='demo' && !hideRuntimeSwitch && !compact && (
      <div className="gcc-model-filter-drawer">
        <div className="gcc-runtime-switch" role="radiogroup" aria-label={t('預設執行器', 'Default Runtime')}>
          {runtimes.map(rt => {
            const activeRt = provider === rt.id;
            return <button
              key={rt.id}
              type="button"
              role="radio"
              aria-checked={activeRt}
              disabled={busy}
              className={`gcc-runtime-option${activeRt ? ' is-selected' : ''}`}
              onClick={()=>{ if (!activeRt) { setCheckedIds([]); setLocalProvider(null); onPreference(node, rt.id); } }}
            >
              <span className={`gcc-runtime-dot${rt.online ? ' is-online' : ''}`} aria-hidden="true"/>
              <span className="gcc-runtime-name">{rt.label}</span>
              <span className="gcc-runtime-count">
                {rt.loaded !== null
                  ? rt.serverManaged
                    ? t(`${rt.loaded} 常駐`, `${rt.loaded} active`)
                    : t(`${rt.loaded} 載入`, `${rt.loaded} loaded`)
                  : t('離線', 'Offline')}
              </span>
            </button>;
          })}
        </div>
      </div>
    )}

    {node.mode!=='demo' && hideRuntimeSwitch && !compact && (hasVllm || hasLlamaCpp) && (
      <div className="gcc-model-filter-drawer" role="group" aria-label={t('檢視其他執行器模型', 'Inspect additional runtimes')}>
        {runtimes.filter(rt => rt.id === baseProvider || rt.id === 'mlx' || rt.id === 'vllm' || rt.id === 'llamacpp').map(rt => {
          const activeRt = provider === rt.id;
          return <button
            key={rt.id}
            type="button"
            aria-pressed={activeRt}
            className={`gcc-filter-pill${activeRt ? ' is-active' : ''}`}
            onClick={() => { setCheckedIds([]); setLocalProvider(rt.id === baseProvider ? null : rt.id); }}
          >
            <span className={`gcc-runtime-dot${rt.online ? ' is-online' : ''}`} aria-hidden="true"/>
            {rt.label}
            {rt.loaded !== null && <span>{rt.loaded}</span>}
          </button>;
        })}
      </div>
    )}

    {node.mode==='demo' ? <p className="gcc-comfy-empty-pad">{t('模擬主機不提供真實模型控制。', 'Simulated hosts do not support real model controls.')}</p> : <>
      {!compact && (showFilters || batchMode) && allModels.length > 0 && (
        <div className="gcc-model-filter-drawer" role="group" aria-label={t('篩選與批次管理', 'Filter and batch tools')}>
          {([
            {id:'all', label:t('全部', 'All'), count:activeModelsList.length},
            {id:'loaded', label:t('已載入', 'Loaded'), count:loadedCount},
            {id:'unloaded', label:t('未載入', 'Unloaded'), count:unloadedCount},
          ] as const).map(tab => <button
            key={tab.id}
            type="button"
            aria-pressed={effectiveStatusFilter===tab.id}
            className={`gcc-filter-pill${effectiveStatusFilter===tab.id ? ' is-active' : ''}`}
            onClick={()=>{ setStatusFilter(tab.id); setCheckedIds([]); }}
          >{tab.label}<span>{tab.count}</span></button>)}
          {hiddenCount > 0 && <button
            type="button"
            aria-pressed={effectiveStatusFilter==='hidden'}
            className={`gcc-filter-pill${effectiveStatusFilter==='hidden' ? ' is-active' : ''}`}
            onClick={()=>{ setStatusFilter(effectiveStatusFilter==='hidden' ? 'all' : 'hidden'); setCheckedIds([]); }}
          ><EyeSlash size={13}/>{t('已隱藏', 'Hidden')}<span>{hiddenCount}</span></button>}
          {availableTypes.length > 1 && availableTypes.map(typeItem => <button
            key={typeItem}
            type="button"
            aria-pressed={effectiveTypeFilter===typeItem}
            className={`gcc-filter-pill${effectiveTypeFilter===typeItem ? ' is-active' : ''}`}
            onClick={()=>setTypeFilter(effectiveTypeFilter===typeItem ? 'all' : typeItem)}
          >{typeItem}</button>)}
          <button
            type="button"
            aria-pressed={batchMode}
            className={`gcc-filter-pill gcc-batch-toggle${batchMode ? ' is-active' : ''}`}
            onClick={()=>{ setBatchMode(v => !v); setCheckedIds([]); }}
          ><CheckSquare size={14}/>{batchMode ? t('完成批次', 'Done') : t('批次隱藏', 'Batch Hide')}</button>
        </div>
      )}

      {!compact && batchMode && <div className="gcc-model-filter-drawer" role="region" aria-label={t('批次隱藏操作列', 'Batch hide toolbar')}>
        <button type="button" className="gcc-button gcc-btn-sm" onClick={toggleAll} disabled={!visibleModels.length}>
          {allChecked ? t('取消全選', 'Deselect All') : t('全選', 'Select All')}
        </button>
        <span className="gcc-batch-count">{t('已選', 'Selected')} <strong>{activeChecked.length}</strong> / {visibleModels.length}</span>
        <div className="gcc-batch-actions">
          <button
            type="button"
            className={`gcc-button gcc-btn-sm${effectiveStatusFilter==='hidden' ? ' gcc-button--primary' : ' gcc-button--unload'}`}
            disabled={busy || !activeChecked.length}
            onClick={applyBatchHide}
          >
            {effectiveStatusFilter==='hidden' ? <Eye size={14}/> : <EyeSlash size={14}/>}
            {effectiveStatusFilter==='hidden' ? t(`恢復顯示 (${activeChecked.length})`, `Unhide (${activeChecked.length})`) : t(`隱藏所選 (${activeChecked.length})`, `Hide Selected (${activeChecked.length})`)}
          </button>
        </div>
      </div>}

      {(node.auth_required && !node.auth_unlocked) || statusBanner ? (
        <div className="gcc-model-banner-wrap">
          {node.auth_required && !node.auth_unlocked && <div className="gcc-auth-notice" role="status">
            <span><LockSimple size={15}/>{t('此主機已啟用密碼保護，操作模型前須先解鎖。', 'Password protection active. Unlock before managing models.')}</span>
            {onUnlockHost && <button type="button" className="gcc-button gcc-btn-sm gcc-auth-btn is-locked" disabled={busy} onClick={()=>onUnlockHost(node)}>{t('解鎖', 'Unlock')}</button>}
          </div>}
          {statusBanner && <div role="status" className={`gcc-model-op-banner gcc-model-op-banner--${statusBanner.tone}`}>
            {statusBanner.tone==='info' ? (typeof statusBanner.text === 'string' && <CircleNotch size={15} className="gcc-spin"/>) : <WarningCircle size={15}/>}
            <span>{statusBanner.text}</span>
            {statusBanner.dismissible && <button type="button" className="gcc-icon-button gcc-banner-close" aria-label={t('關閉訊息', 'Dismiss message')} onClick={()=>setDismissedErrorId(statusBanner.id)}><X size={14}/></button>}
          </div>}
        </div>
      ) : null}

      {!known && !models.size && (provider==='lmstudio' && node.connection_host ? <RemoteModels node={node} scan/> : <p className="gcc-comfy-empty-pad">{runtime?.loaded_models_status==='unavailable' || runtime?.status==='unavailable' || runtime?.status==='offline' ? t(`${providerName} 目前未連線或尚未啟動。`, `${providerName} is currently offline or not running.`) : t('等待 Agent 回報模型清單。', 'Waiting for host agent to report models.')}</p>)}

      {compact ? (
        <ul className="gcc-clean-list">{visibleModels.map(renderModelRow)}</ul>
      ) : effectiveStatusFilter === 'hidden' ? (
        <ul className="gcc-clean-list">{visibleModels.map(renderModelRow)}</ul>
      ) : (
        <>
          {loadedVisible.length > 0 && <>
            <div className="gcc-clean-group-label">
              <span>{t('使用中', 'Loaded')}</span>
              <span>{loadedVisible.length}</span>
            </div>
            <ul className="gcc-clean-list">{loadedVisible.map(renderModelRow)}</ul>
          </>}

          {favoriteUnloadedVisible.length > 0 && <>
            <div className="gcc-clean-group-label">
              <span className="gcc-group-star"><Star size={12} weight="fill"/>{t('常用模型', 'Favorites')}</span>
              <span>{favoriteUnloadedVisible.length}</span>
            </div>
            <ul className="gcc-clean-list">{favoriteUnloadedVisible.map(renderModelRow)}</ul>
          </>}

          {unloadedVisible.length > 0 && <>
            {(loadedVisible.length > 0 || favoriteUnloadedVisible.length > 0) && <div className="gcc-clean-group-label">
              <span>{t('其他已安裝', 'Installed')}</span>
              <span>{unloadedVisible.length}</span>
            </div>}
            <ul className="gcc-clean-list">{unloadedVisible.map(renderModelRow)}</ul>
          </>}

          {allModels.length > 0 && visibleModels.length === 0 && <div className="gcc-comfy-empty-pad" style={{display:'flex',alignItems:'center',justifyContent:'space-between',gap:12}}>
            <span>{onlyFavorites && favoriteCount === 0 ? t('尚未設定任何常用模型，點選模型旁的星號即可加入。', 'No favorites yet. Click the star next to any model to pin it.') : t('沒有符合條件的模型。', 'No matching models.')}</span>
            {hasFilters && <button type="button" className="gcc-button gcc-button--quiet gcc-btn-sm" onClick={()=>{setSearch('');setStatusFilter('all');setTypeFilter('all');setOnlyFavorites(false);}}>{t('顯示全部', 'Show All')}</button>}
          </div>}
        </>
      )}

      {known && !models.size && <p className="gcc-comfy-empty-pad">{isDiskOnly ? t('偵測到磁碟目錄但尚無可用模型。', 'Disk catalog detected but no loadable models found.') : t('尚無已安裝模型。', 'No installed models found.')}</p>}
      {node.maintenance && <p className="gcc-comfy-empty-pad">{t('主機目前處於維護模式，恢復接單後即可操作模型。', 'Host is in maintenance mode; resume scheduling to manage models.')}</p>}
    </>}
    {configTarget && provider === 'lmstudio' && (
      <LmStudioLoadDialog
        node={node}
        modelId={configTarget.id}
        displayName={configTarget.displayName}
        resident={residentMap.get(configTarget.name) || null}
        maxContextLength={configTarget.maxContextLength}
        busy={busy}
        onClose={() => setConfigTarget(null)}
        onApply={(gpuIndices, replace, cfg) => {
          onAction(node, configTarget.id, 'load', gpuIndices, replace, cfg);
        }}
      />
    )}
  </section>;
}
