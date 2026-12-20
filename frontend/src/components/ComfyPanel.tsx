import {useMemo, useState} from 'react';
import { CheckSquare, CircleNotch, Cpu, Database, DotsSixVertical, DownloadSimple, Eject, Eye, EyeSlash, FlowArrow, Queue, SlidersHorizontal, Stack, Star, WarningCircle, X } from '@phosphor-icons/react';
import { estimateModelVram, formatBytes, measuredVramMb, modelDisplayName, useFavoriteModels, useModelMemory, type Job, type Node } from '../api';
import { useI18n } from '../i18n';
import type { ModelActionHandler, ModelHiddenHandler, ModelRenameHandler } from './ModelControls';
import { ComfyLoadDialog } from './ComfyLoadDialog';
import { Badge, EditableModelName, VramSourceIcon } from './ui';
import { buildComfyDragPayload, useModelDrag } from './modelDrag';
import { RuntimeStartBar } from './RemoteInventory';

const NON_MODEL_FOLDERS = new Set(['custom_nodes', 'configs', 'datasets']);
const LOADABLE_FOLDERS = new Set(['diffusion_models', 'unet_gguf', 'checkpoints', 'text_encoders', 'clip']);
const PRIORITY_FOLDERS = ['diffusion_models', 'checkpoints', 'unet_gguf', 'text_encoders', 'clip_gguf', 'vae', 'loras', 'controlnet', 'upscale_models'];
const gpuLabel = (idx: number) => `GPU ${String(idx).padStart(2, '0')}`;
const shortGpuLabel = (idx: number) => `GPU ${idx}`;
const shortGpuName = (name: string) => name.replace(/^NVIDIA\s+(GeForce\s+)?/i, '');

function folderToComfyKind(folder: string): 'diffusion' | 'diffusion_gguf' | 'checkpoint' | 'text_encoder' {
  if (folder === 'unet_gguf') return 'diffusion_gguf';
  if (folder === 'checkpoints') return 'checkpoint';
  if (folder === 'text_encoders' || folder === 'clip') return 'text_encoder';
  return 'diffusion';
}

function formatDeviceName(raw: string): string {
  const match = raw.match(/^cuda:(\d+)\s+(.+?)(?:\s*:\s*(.+))?$/i);
  if (!match) return raw;
  const [, idx, gpuName] = match;
  return `${gpuLabel(Number(idx))}　${shortGpuName(gpuName)}`;
}

export function ComfyPanel({node,jobs,busy,onAction,onRename,onHiddenChange}:{node:Node;jobs:Job[];busy:boolean;onAction:ModelActionHandler;onRename:ModelRenameHandler;onHiddenChange:ModelHiddenHandler}) {
  const { t, comfyRoleLabel, translateApiText } = useI18n();
  const [dismissedErrorId, setDismissedErrorId] = useState<string | null>(null);
  const [batchMode, setBatchMode] = useState(false);
  const [showHidden, setShowHidden] = useState(false);
  const [onlyFavorites, setOnlyFavorites] = useState(false);
  const [checkedIds, setCheckedIds] = useState<string[]>([]);
  const [configTarget, setConfigTarget] = useState<{ file: string; modelId: string; displayName: string; kind: 'diffusion' | 'diffusion_gguf' | 'checkpoint' | 'text_encoder'; shouldReplace: boolean } | null>(null);
  const { dragItem, startDrag, endDrag } = useModelDrag();
  const { isFavorite, toggleFavorite } = useFavoriteModels();
  const { getRecordedVramMb, getUsageCount, getLastUsedAt } = useModelMemory();

  const formatTargetDevice = (device?: string | null): string => {
    if (!device || device === 'default') return t('預設裝置', 'Default Device');
    const match = device.match(/^gpu:(\d+)$/);
    return match ? gpuLabel(Number(match[1])) : device;
  };

  const comfy=node.metrics.comfyui;
  const hiddenSet = useMemo(() => new Set(node.hidden_models || []), [node.hidden_models]);
  const allGroups=comfy?.model_groups || [];
  const sortFolders=(a:{folder:string},b:{folder:string})=>{
    const ai=PRIORITY_FOLDERS.indexOf(a.folder);
    const bi=PRIORITY_FOLDERS.indexOf(b.folder);
    if (ai!==-1 || bi!==-1) return (ai===-1 ? 999 : ai)-(bi===-1 ? 999 : bi);
    return a.folder.localeCompare(b.folder);
  };
  const modelGroups=allGroups.filter(g=>!NON_MODEL_FOLDERS.has(g.folder));
  const diffusionGroup=modelGroups.find(g=>g.folder==='diffusion_models');
  const otherModelGroups=modelGroups.filter(g=>g.folder!=='diffusion_models');
  const populatedOthers=otherModelGroups.filter(g=>g.status!=='online' || (g.count ?? g.files.length)>0).sort(sortFolders);
  const emptyModelFolders=otherModelGroups.filter(g=>g.status==='online' && (g.count ?? g.files.length)===0).length;
  const auxGroups=allGroups.filter(g=>NON_MODEL_FOLDERS.has(g.folder) && (g.count ?? g.files.length)>0).sort(sortFolders);

  const visibleDiffusionFiles = (diffusionGroup?.files || []).filter(f => !hiddenSet.has(`comfyui:${f}`));
  const hiddenLoadableFiles = useMemo(() => {
    const out: {folder: string; file: string; id: string}[] = [];
    for (const g of modelGroups) {
      if (!LOADABLE_FOLDERS.has(g.folder)) continue;
      for (const f of g.files || []) {
        const id = `comfyui:${f}`;
        if (hiddenSet.has(id)) out.push({folder: g.folder, file: f, id});
      }
    }
    return out;
  }, [hiddenSet, modelGroups]);

  const effectiveShowHidden = showHidden && hiddenLoadableFiles.length > 0;
  const batchScopeIds = effectiveShowHidden
    ? hiddenLoadableFiles.map(x => x.id)
    : visibleDiffusionFiles.map(f => `comfyui:${f}`);
  const batchScopeSet = useMemo(() => new Set(batchScopeIds), [batchScopeIds]);
  const activeChecked = useMemo(() => checkedIds.filter(id => batchScopeSet.has(id)), [checkedIds, batchScopeSet]);
  const allChecked = batchScopeIds.length > 0 && activeChecked.length === batchScopeIds.length;

  const toggleChecked = (id: string) => setCheckedIds(prev => prev.includes(id) ? prev.filter(x => x !== id) : [...prev, id]);
  const toggleAll = () => setCheckedIds(allChecked ? [] : batchScopeIds);
  const applyBatch = () => {
    if (!activeChecked.length) return;
    if (effectiveShowHidden) onHiddenChange(node, [], activeChecked);
    else onHiddenChange(node, activeChecked, []);
    setCheckedIds([]);
  };

  const otherModelsCount=populatedOthers.reduce((sum,g)=>{
    if (g.status!=='online') return sum;
    if (LOADABLE_FOLDERS.has(g.folder)) return sum + (g.files || []).filter(f => !hiddenSet.has(`comfyui:${f}`)).length;
    return sum + (g.count ?? g.files.length);
  },0);

  const gpus=(node.metrics.gpus || []).filter((g): g is typeof g & {index:number} => typeof g.index==='number');
  const canPickGpu=gpus.length>1 && comfy?.gpu_placement_supported!==false;
  const bestFreeVramMb = useMemo(() => {
    const frees = gpus
      .filter(g => g.memory_total_mb != null && g.memory_used_mb != null && g.memory_total_mb > 0)
      .map(g => Math.max(0, g.memory_total_mb! - g.memory_used_mb!));
    return frees.length ? Math.max(...frees) : null;
  }, [gpus]);
  const activeModelMap = useMemo(() => {
    const map = new Map<string, (typeof activeModels)[number]>();
    for (const m of (comfy?.active_models || [])) map.set(m.name, m);
    return map;
  }, [comfy?.active_models]);
  const sortedDiffusionFiles = useMemo(() => {
    const base = onlyFavorites
      ? visibleDiffusionFiles.filter(f => isFavorite(node.id, `comfyui:${f}`))
      : visibleDiffusionFiles;
    return [...base].sort((a, b) => {
      const af = isFavorite(node.id, `comfyui:${a}`) ? 0 : 1;
      const bf = isFavorite(node.id, `comfyui:${b}`) ? 0 : 1;
      if (af !== bf) return af - bf;
      const useDiff = getUsageCount(node.id, `comfyui:${b}`) - getUsageCount(node.id, `comfyui:${a}`);
      if (useDiff !== 0) return useDiff;
      const lastDiff = getLastUsedAt(node.id, `comfyui:${b}`).localeCompare(getLastUsedAt(node.id, `comfyui:${a}`));
      if (lastDiff !== 0) return lastDiff;
      return a.localeCompare(b);
    });
  }, [getLastUsedAt, getUsageCount, isFavorite, node.id, onlyFavorites, visibleDiffusionFiles]);
  const comfyFavCount = useMemo(
    () => visibleDiffusionFiles.filter(f => isFavorite(node.id, `comfyui:${f}`)).length,
    [isFavorite, node.id, visibleDiffusionFiles],
  );

  const latest=jobs.find(j=>j.model.startsWith('comfyui:') && j.parameters.model_action && j.parameters.target_node_id===node.id);
  const lastCompleted=jobs.find(j=>j.model.startsWith('comfyui:') && j.parameters.model_action && j.parameters.target_node_id===node.id && j.status==='completed');
  const active=jobs.find(j=>(j.node_id===node.id || j.parameters.target_node_id===node.id) && (['running','cancelling','unknown'].includes(j.status) || (j.status==='queued' && !!j.parameters.model_action)));
  const preloadedModel=lastCompleted?.parameters.model_action==='load' ? lastCompleted.model.slice('comfyui:'.length) : null;
  const preloadedDevice=lastCompleted?.parameters.model_action==='load' && typeof lastCompleted.result?.target_device==='string' ? lastCompleted.result.target_device : null;
  const preloadedKey=preloadedDevice && preloadedDevice.startsWith('gpu:') ? preloadedDevice.slice(4) : 'default';
  const activeModels=comfy?.active_models || [];
  const activeModelNames=useMemo(()=>new Set(activeModels.map(m=>m.name)), [activeModels]);
  const isQueueRunning=(comfy?.running?.length || 0) > 0;
  const telemetryOnline=comfy?.loaded_models_telemetry === 'online';
  const activeModelsTitle=isQueueRunning
    ? (telemetryOnline ? t('目前執行使用模型（ComfyUI 即時顯存）', 'Active Models (ComfyUI Live VRAM)') : t('目前執行使用模型', 'Active Models'))
    : telemetryOnline
      ? t('目前常駐快取模型（ComfyUI 即時顯存）', 'Cached Models (ComfyUI Live VRAM)')
      : comfy?.active_models_source === 'process'
        ? t('目前常駐快取模型（實際觀測）', 'Cached Models (Observed)')
        : t('最近執行使用模型', 'Recently Used Models');

  const canControl=node.status==='online' && !node.maintenance && comfy?.status==='online' && node.capabilities.includes('comfyui.model_control');
  const disabled=busy || !!active || !canControl;
  const isUnloadingAll=active?.model==='comfyui:*' && active.parameters.model_action==='unload';

  // Warm-up and unload progress shows in the model's own row.
  const statusBanner = active?.model.startsWith('comfyui:') && !active.parameters.model_action
    ? { id: active.id, dismissible: false, tone: 'info' as const, text: active.name }
    : latest?.status==='failed' && dismissedErrorId !== latest.id
      ? { id: latest.id, dismissible: true, tone: 'error' as const, text: t(`ComfyUI 操作失敗：${latest.error || '請查看任務紀錄。'}`, `ComfyUI operation failed: ${latest.error ? translateApiText(latest.error) : 'see job log.'}`) }
      : null;

  const renderLoadableRow = (file: string, allowCheck = false, hiddenMode = false, folder = 'diffusion_models') => {
    const modelId = `comfyui:${file}`;
    const displayName = modelDisplayName(node, modelId, file);
    const kind = folderToComfyKind(folder);
    const isPreloaded = preloadedModel === file;
    const isObservedActive = activeModelNames.has(file);
    // Warming only caches the loader; the model counts as loaded once it is seen in VRAM.
    const isLoaded = isObservedActive;
    // Keep the row busy until the host reports after the job, so it never flashes its old state.
    const operation = active?.model === modelId ? active.parameters.model_action
      : latest?.model === modelId && latest.status === 'completed' && !!latest.finished_at && latest.finished_at > node.last_seen
        ? latest.parameters.model_action : undefined;
    const activeTargetKey = active?.model === modelId && operation === 'load'
      ? (active.parameters.gpu_indices?.length ? String(active.parameters.gpu_indices[0]) : 'default')
      : null;
    const shouldReplace = Boolean(preloadedModel || activeModels.length);
    const isChecked = activeChecked.includes(modelId);
    const statusTag = operation
      ? (operation === 'unload' ? t('卸載中…', 'Unloading…') : t('預熱中…', 'Warming up…'))
      : isObservedActive && isQueueRunning
      ? `${t('執行中', 'Running')}${isPreloaded ? `　${formatTargetDevice(preloadedDevice)}` : ''}`
      : isPreloaded
        ? `${t('已預熱 · 執行時載入顯存', 'Warmed · loads into VRAM when a workflow runs')}　${formatTargetDevice(preloadedDevice)}`
        : isObservedActive
          ? t('已載入快取', 'Cached')
          : null;

    const canDrag = !hiddenMode && canPickGpu && !disabled;
    const isSelfDragging = dragItem?.nodeId === node.id && dragItem.modelId === modelId;
    const sourceGpuIdx = isPreloaded && preloadedKey !== 'default' ? Number(preloadedKey) : null;
    const starred = isFavorite(node.id, modelId);
    const useCount = getUsageCount(node.id, modelId);
    const activeInfo = activeModelMap.get(file);
    const recordedMb = measuredVramMb(node, modelId) ?? getRecordedVramMb(node.id, modelId);
    const vramEst = estimateModelVram({
      name: file,
      runtime: 'comfyui',
      recordedVramMb: recordedMb,
      vramBytes: activeInfo?.vram_bytes,
      totalBytes: activeInfo?.total_bytes,
    });
    const isTight = !isLoaded && vramEst.mb != null && bestFreeVramMb != null && vramEst.mb > bestFreeVramMb;
    const vramLabel = vramEst.source === 'observed'
      ? t(`實測 ${vramEst.gbText}`, `Live ${vramEst.gbText}`)
      : vramEst.source === 'recorded'
        ? t(`實測 ${vramEst.gbText}`, `Measured ${vramEst.gbText}`)
        : t(`預估 ${vramEst.gbText}`, `Est. ${vramEst.gbText}`);

    return <li
      key={file}
      draggable={canDrag}
      data-busy={operation}
      className={`gcc-clean-row${isLoaded && !operation ? ' is-resident' : ''}${operation ? ' is-busy' : ''}${isChecked ? ' is-checked' : ''}${canDrag ? ' is-draggable-row' : ''}${isSelfDragging ? ' is-dragging' : ''}`}
      title={canDrag ? t(`拖曳 ${displayName} 至 GPU 卡片以指定裝置預熱`, `Drag ${displayName} to a GPU card to warm it up on that device`) : undefined}
      onDragStart={e => {
        if (!canDrag) return;
        startDrag(e, buildComfyDragPayload(node, file, jobs, sourceGpuIdx));
      }}
      onDragEnd={endDrag}
    >
      <div className="gcc-clean-row-main">
        {canDrag && <span className="gcc-drag-handle" aria-hidden="true"><DotsSixVertical size={14}/></span>}
        {batchMode && allowCheck && <label className="gcc-batch-check">
          <input type="checkbox" checked={isChecked} onChange={()=>toggleChecked(modelId)} aria-label={t(`選取 ${displayName}`, `Select ${displayName}`)}/>
        </label>}
        {!hiddenMode && <button
          type="button"
          className={`gcc-star-btn${starred ? ' is-starred' : ''}`}
          aria-pressed={starred}
          aria-label={starred ? t(`取消 ${displayName} 常用`, `Remove ${displayName} from favorites`) : t(`將 ${displayName} 設為常用`, `Pin ${displayName} as favorite`)}
          title={starred ? t('取消常用', 'Remove from favorites') : t('設為常用', 'Set as favorite')}
          onClick={e => { e.stopPropagation(); toggleFavorite(node.id, modelId); }}
        ><Star size={15} weight={starred ? 'fill' : 'regular'}/></button>}
        <span className={`gcc-model-dot${isLoaded && !operation ? ' is-loaded' : ''}`} style={{marginBlockStart: 0}} aria-hidden="true"/>
        <div className="gcc-clean-row-copy">
          <div className="gcc-clean-row-head">
            <EditableModelName
              displayName={displayName}
              rawName={file}
              disabled={busy}
              onSave={alias => onRename(node, modelId, alias)}
            />
            {useCount > 0 && <span className="gcc-usage-badge" title={t(`累計使用 ${useCount} 次`, `Used ${useCount} times`)}>{t(`已用 ${useCount} 次`, `${useCount}×`)}</span>}
          </div>
          {statusTag && <div className="gcc-clean-row-sub"><span className={operation ? undefined : 'is-live'}>{statusTag}</span></div>}
        </div>
      </div>
      <div className="gcc-clean-row-actions">
        {!hiddenMode && vramEst.mb != null && (
          <span
            className={`gcc-vram-est${vramEst.source === 'observed' ? ' is-observed' : isTight ? ' is-tight' : vramEst.source === 'recorded' ? ' is-recorded' : ''}`}
            title={vramEst.source === 'observed' ? t(`ComfyUI 即時實測顯存 ${vramEst.gbText}`, `ComfyUI live VRAM ${vramEst.gbText}`) : vramEst.source === 'recorded' ? t(`來自上次實際載入的真實 VRAM 紀錄${isTight && bestFreeVramMb != null ? `；目前剩餘約 ${(bestFreeVramMb / 1024).toFixed(1)} GB` : ''}`, `Real VRAM recorded from previous load${isTight && bestFreeVramMb != null ? `; ~${(bestFreeVramMb / 1024).toFixed(1)} GB free` : ''}`) : t(`尚未載入過，依檔名規格預估；實際載入後將自動記錄真實顯存${isTight && bestFreeVramMb != null ? `。目前剩餘約 ${(bestFreeVramMb / 1024).toFixed(1)} GB` : ''}`, `Estimated before first load; real VRAM will be recorded once loaded${isTight && bestFreeVramMb != null ? `. ~${(bestFreeVramMb / 1024).toFixed(1)} GB free` : ''}`)}
          >
            <b>{vramEst.gbText}</b>
            <VramSourceIcon source={vramEst.source} tight={isTight}/>
          </span>
        )}
        {!hiddenMode && (
          <button
            type="button"
            className="gcc-button gcc-button--quiet gcc-btn-sm"
            disabled={disabled}
            title={t(`設定 ${displayName} 的 ComfyUI 載入參數`, `Configure ComfyUI load parameters for ${displayName}`)}
            aria-label={t(`設定 ${displayName} 載入參數`, `Configure load parameters for ${displayName}`)}
            onClick={e => { e.stopPropagation(); setConfigTarget({ file, modelId, displayName, kind, shouldReplace }); }}
          >
            <SlidersHorizontal size={14}/>
            {t('參數', 'Params')}
          </button>
        )}
        {hiddenMode ? (
          <button type="button" className="gcc-button gcc-btn-sm" disabled={busy} onClick={()=>onHiddenChange(node, [], [modelId])}>
            <Eye size={14}/>{t('恢復顯示', 'Unhide')}
          </button>
        ) : canPickGpu ? <>
          <div className="gcc-gpu-seg" role="group" aria-label={t(`${displayName} 目標 GPU`, `Target GPU for ${displayName}`)}>
            <button
              type="button"
              className={`gcc-gpu-seg-btn${isPreloaded && preloadedKey==='default' ? ' is-active' : ''}`}
              aria-pressed={isPreloaded && preloadedKey==='default'}
              disabled={disabled || (isPreloaded && preloadedKey==='default')}
              title={t('使用 ComfyUI 預設裝置', 'Use ComfyUI default device')}
              onClick={()=>onAction(node, modelId, 'load', null, shouldReplace)}
            >
              {activeTargetKey==='default' && <CircleNotch size={12} className="gcc-spin"/>}
              {t('預設', 'Default')}
            </button>
            {gpus.map(g=>{
              const key=String(g.index);
              const isCurrent=isPreloaded && preloadedKey===key;
              const isLoadingThis=activeTargetKey===key;
              const freeGb=g.memory_total_mb!=null && g.memory_used_mb!=null ? Math.max(0,(g.memory_total_mb-g.memory_used_mb)/1024).toFixed(1) : null;
              return <button
                key={g.index}
                type="button"
                className={`gcc-gpu-seg-btn${isCurrent ? ' is-active' : ''}`}
                aria-pressed={isCurrent}
                disabled={disabled || isCurrent}
                title={`${gpuLabel(g.index)}　${shortGpuName(g.name)}${freeGb!==null ? t(`（空閒約 ${freeGb} GB）`, ` (~${freeGb} GB free)`) : ''}`}
                onClick={()=>onAction(node, modelId, 'load', [g.index], shouldReplace)}
              >
                {isLoadingThis && <CircleNotch size={12} className="gcc-spin"/>}
                {shortGpuLabel(g.index)}
              </button>;
            })}
          </div>
          {isLoaded && <button
            type="button"
            className="gcc-button gcc-btn-unload-clean"
            disabled={disabled}
            aria-label={t(`卸載 ${displayName}`, `Unload ${displayName}`)}
            onClick={()=>onAction(node, modelId, 'unload')}
          >
            <Eject size={14}/>
            {operation==='unload' ? t('卸載中', 'Unloading') : t('卸載', 'Unload')}
          </button>}
        </> : <button
          type="button"
          className={`gcc-button ${isLoaded ? 'gcc-btn-unload-clean' : 'gcc-btn-load-clean'}`}
          disabled={disabled}
          aria-label={`${isLoaded ? t('卸載', 'Unload') : t('預熱', 'Warm up')} ${displayName}`}
          onClick={()=>onAction(node, modelId, isLoaded ? 'unload' : 'load', undefined, !isLoaded && shouldReplace)}
        >
          {operation ? (operation==='load' ? <DownloadSimple size={14}/> : <Eject size={14}/>) : isLoaded ? <Eject size={14}/> : <DownloadSimple size={14}/>}
          {operation ? (operation==='load' ? t('預熱中', 'Warming up') : t('卸載中', 'Unloading')) : isLoaded ? t('卸載', 'Unload') : t('預熱', 'Warm up')}
        </button>}
      </div>
    </li>;
  };

  return <section className="gcc-model-card" aria-label={t(`${node.name} ComfyUI 狀態`, `${node.name} ComfyUI status`)}>
    <div className="gcc-model-card-bar">
      <div className="gcc-model-card-title">
        <FlowArrow size={18} style={{color:'var(--color-accent)',flexShrink:0}}/>
        <h4>ComfyUI</h4>
        <Badge value={node.status==='offline' || comfy?.status!=='online' ? 'offline' : 'online'}/>
        {comfy?.version && <code className="gcc-muted">v{comfy.version}</code>}
      </div>
      <div className="gcc-model-card-tools">
        {comfy?.status==='online' && <span className="gcc-comfy-inline-stats">
          <span>{t('執行中', 'Running')} <b>{comfy.queue_status==='online' ? comfy.running?.length ?? 0 : '—'}</b></span>
          <span>{t('等待中', 'Pending')} <b>{comfy.queue_status==='online' ? comfy.pending?.length ?? 0 : '—'}</b></span>
        </span>}
        {comfy?.status==='online' && <button type="button" className="gcc-button gcc-btn-unload-clean" disabled={disabled} onClick={()=>onAction(node,'comfyui:*','unload')}>
          {isUnloadingAll ? <CircleNotch size={14} className="gcc-spin"/> : <Eject size={14}/>}{isUnloadingAll ? t('釋放中', 'Freeing') : t('釋放顯存', 'Free VRAM')}
        </button>}
      </div>
    </div>

    {node.status!=='offline' && comfy?.status!=='online' && <RuntimeStartBar node={node} provider="comfyui" label="ComfyUI" busy={busy}/>}

    {!comfy || (comfy.status!=='online' && !allGroups.length) ? <p className="gcc-comfy-empty-pad">{comfy ? t('無法連接 ComfyUI，且未偵測到磁碟模型目錄。', 'Unable to reach ComfyUI and no disk model directory detected.') : t('等待 Agent 讀取 ComfyUI。', 'Waiting for host agent to inspect ComfyUI.')}</p> : <>
      {statusBanner && <div className="gcc-model-banner-wrap"><div role="status" className={`gcc-model-op-banner gcc-model-op-banner--${statusBanner.tone}`}>
        {statusBanner.tone!=='info' && <WarningCircle size={15}/>}
        <span>{statusBanner.text}</span>
        {statusBanner.dismissible && <button type="button" className="gcc-icon-button gcc-banner-close" aria-label={t('關閉訊息', 'Dismiss message')} onClick={()=>setDismissedErrorId(statusBanner.id)}><X size={14}/></button>}
      </div></div>}

      {comfy.status==='online' && activeModels.length > 0 && <>
        <div className="gcc-clean-group-label">
          <span>{activeModelsTitle}</span>
          <span>{activeModels.length}</span>
        </div>
        <ul className="gcc-clean-list">
          {activeModels.map((m, i) => {
            const isPrimary = m.role === 'diffusion' || m.role === 'checkpoint';
            const display = modelDisplayName(node, `comfyui:${m.name}`, m.name);
            const hasVram = m.vram_bytes != null;
            const vramBytes = m.vram_bytes ?? 0;
            const offloadedBytes = m.offloaded_bytes ?? 0;
            const showOffload = hasVram && offloadedBytes >= 64 * 1024 ** 2;
            return <li key={`${m.name}-${i}`} className="gcc-clean-row is-resident">
              <div className="gcc-clean-row-main">
                <span className={`gcc-comfy-role${isPrimary ? ' is-primary' : ''}`}>{comfyRoleLabel(m.role)}</span>
                <span className="gcc-gpu-proc-compact-name" title={m.name}>{display}</span>
              </div>
              {hasVram && <div className="gcc-clean-row-actions">
                {m.gpu_index != null && gpus.length > 1 && <code className="gcc-gpu-proc-mem is-device">{shortGpuLabel(m.gpu_index)}</code>}
                {vramBytes > 0 ? <>
                  <code className="gcc-gpu-proc-mem is-vram">{formatBytes(vramBytes)}</code>
                  {showOffload && <code className="gcc-gpu-proc-mem is-offload">+{formatBytes(offloadedBytes)} RAM</code>}
                </> : (
                  <code className="gcc-gpu-proc-mem is-offload">RAM {formatBytes(offloadedBytes || m.total_bytes)}</code>
                )}
              </div>}
            </li>;
          })}
        </ul>
      </>}

      {comfy.models_status!=='unavailable' && <>
        <div className="gcc-clean-group-label">
          <span>{effectiveShowHidden ? t('已隱藏模型', 'Hidden Models') : 'Diffusion Models'} ({effectiveShowHidden ? hiddenLoadableFiles.length : (diffusionGroup?.status==='online' ? sortedDiffusionFiles.length : 0)})</span>
          <div className="gcc-comfy-section-tools">
            {!effectiveShowHidden && visibleDiffusionFiles.length > 0 && <button type="button" className={`gcc-filter-pill${onlyFavorites ? ' is-active' : ''}`} onClick={()=>setOnlyFavorites(v=>!v)}>
              <Star size={12} weight={onlyFavorites || comfyFavCount > 0 ? 'fill' : 'regular'}/>{t('常用', 'Fav')}{comfyFavCount > 0 && <span>{comfyFavCount}</span>}
            </button>}
            {hiddenLoadableFiles.length > 0 && <button type="button" className={`gcc-filter-pill${effectiveShowHidden ? ' is-active' : ''}`} onClick={()=>{ setShowHidden(v=>!v); setCheckedIds([]); }}>
              <EyeSlash size={12}/>{t('已隱藏', 'Hidden')}<span>{hiddenLoadableFiles.length}</span>
            </button>}
            {(visibleDiffusionFiles.length > 0 || effectiveShowHidden) && <button type="button" className={`gcc-filter-pill${batchMode ? ' is-active' : ''}`} onClick={()=>{ setBatchMode(v=>!v); setCheckedIds([]); }}>
              <CheckSquare size={12}/>{batchMode ? t('完成', 'Done') : t('批次', 'Batch')}
            </button>}
          </div>
        </div>
        {batchMode && <div className="gcc-model-filter-drawer" role="region" aria-label={t('ComfyUI 批次隱藏操作列', 'ComfyUI batch hide bar')}>
          <button type="button" className="gcc-button gcc-btn-sm" onClick={toggleAll} disabled={!batchScopeIds.length}>{allChecked ? t('取消全選', 'Deselect All') : t('全選', 'Select All')}</button>
          <span className="gcc-batch-count">{t('已選', 'Selected')} <strong>{activeChecked.length}</strong></span>
          <div className="gcc-batch-actions">
            <button type="button" className={`gcc-button gcc-btn-sm${effectiveShowHidden ? ' gcc-button--primary' : ' gcc-button--unload'}`} disabled={busy || !activeChecked.length} onClick={applyBatch}>
              {effectiveShowHidden ? <Eye size={13}/> : <EyeSlash size={13}/>}
              {effectiveShowHidden ? t(`恢復 (${activeChecked.length})`, `Unhide (${activeChecked.length})`) : t(`隱藏 (${activeChecked.length})`, `Hide (${activeChecked.length})`)}
            </button>
          </div>
        </div>}
        {effectiveShowHidden ? (
          <ul className="gcc-clean-list">{hiddenLoadableFiles.map(item => renderLoadableRow(item.file, true, true, item.folder))}</ul>
        ) : diffusionGroup && diffusionGroup.status==='online' && sortedDiffusionFiles.length ? (
          <ul className="gcc-clean-list">{sortedDiffusionFiles.map(f => renderLoadableRow(f, true, false, 'diffusion_models'))}</ul>
        ) : (
          <p className="gcc-comfy-empty-pad">{onlyFavorites ? t('尚未設定任何常用 ComfyUI 模型，點選星號即可加入。', 'No favorite ComfyUI models yet. Click the star next to any model.') : diffusionGroup?.status==='unavailable' ? t('無法讀取 diffusion_models。', 'Unable to read diffusion_models.') : hiddenLoadableFiles.length ? t('Diffusion Models 已全部隱藏，可點「已隱藏」恢復。', 'All diffusion models are hidden.') : t('目前沒有 diffusion_models 檔案。', 'No files in diffusion_models.')}</p>
        )}
      </>}

      <div className="gcc-comfy-extras">
        {comfy.status==='online' && ((comfy.running?.length || 0)+(comfy.pending?.length || 0)>0) && <details className="gcc-disclosure"><summary><Queue size={16}/>{t('服務佇列', 'Service Queue')}<span>{(comfy.running?.length || 0)+(comfy.pending?.length || 0)}</span></summary><div><ul className="gcc-comfy-queue">{comfy.running?.map(j=><li key={j.id}>{t('執行中', 'Running')} <code>{j.id}</code></li>)}{comfy.pending?.map(j=><li key={j.id}>{t('等待中', 'Pending')} <code>{j.id}</code></li>)}</ul></div></details>}
        {comfy.models_status!=='unavailable' && (populatedOthers.length>0 || auxGroups.length>0) && <details className="gcc-disclosure"><summary><Stack size={16}/>{t('其他模型分類', 'Other Model Categories')}<span>{t(`${otherModelsCount} 個模型　${populatedOthers.length} 分類`, `${otherModelsCount} models　${populatedOthers.length} folders`)}</span></summary><div>
          {populatedOthers.map(group=>{
            const isLoadable = LOADABLE_FOLDERS.has(group.folder);
            const files = isLoadable ? (group.files || []).filter(f => !hiddenSet.has(`comfyui:${f}`)) : (group.files || []);
            return <details className="gcc-disclosure" key={group.folder}><summary>{group.folder}<span>{group.status==='online' ? (isLoadable ? files.length : group.count) : t('無法讀取', 'Unavailable')}</span></summary><div>{files.length ? (isLoadable ? <ul className="gcc-clean-list">{files.map(f => renderLoadableRow(f, false, false, group.folder))}</ul> : <ul className="gcc-comfy-models">{files.map(file=><li key={file}>{file}</li>)}</ul>) : <p className="gcc-muted">{t('此分類沒有顯示中的模型。', 'No visible models in this category.')}</p>}</div></details>;
          })}
          {emptyModelFolders>0 && <p className="gcc-muted" style={{marginBlockStart:8}}>{t(`已略過 ${emptyModelFolders} 個空資料夾。`, `${emptyModelFolders} empty folder(s) hidden.`)}</p>}
          {!!auxGroups.length && <details className="gcc-disclosure"><summary>{t('其他 ComfyUI 目錄', 'Other ComfyUI Folders')}<span>{auxGroups.map(g=>`${g.folder} ${g.count}`).join('　')}</span></summary><div>{auxGroups.map(group=><details className="gcc-disclosure" key={group.folder}><summary>{group.folder}<span>{group.count}</span></summary><div><ul className="gcc-comfy-models">{group.files.map(file=><li key={file}>{file}</li>)}</ul></div></details>)}</div></details>}
        </div></details>}
        {!!comfy.devices?.length && <details className="gcc-disclosure"><summary><Cpu size={16}/>{t('ComfyUI 裝置顯存', 'ComfyUI Device VRAM')}<span>{comfy.devices.length}</span></summary><div><div className="gcc-comfy-devices" style={{marginBlock:0,paddingBlockStart:0,borderBlockStart:0}}><ul>{comfy.devices.map((device,i)=><li key={i}><strong>{formatDeviceName(device.name)}</strong><code>{(device.vram_free/1024**3).toFixed(1)} / {(device.vram_total/1024**3).toFixed(1)} GiB {t('可用', 'free')}</code></li>)}</ul></div></div></details>}
      </div>
    </>}
    {configTarget && (
      <ComfyLoadDialog
        node={node}
        modelId={configTarget.modelId}
        displayName={configTarget.displayName}
        modelKind={configTarget.kind}
        shouldReplaceDefault={configTarget.shouldReplace}
        busy={busy}
        onClose={() => setConfigTarget(null)}
        onApply={(gpuIndices, replace, opts) => {
          onAction(node, configTarget.modelId, 'load', gpuIndices, replace, null, opts);
        }}
      />
    )}
  </section>;
}
