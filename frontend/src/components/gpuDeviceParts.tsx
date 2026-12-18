import { CircleNotch, Database, DotsSixVertical, Eject, Lightning, Thermometer } from '@phosphor-icons/react';
import { formatBytes, modelDisplayName, type GPU, type GpuProcess, type Job, type LlmRuntime, type Node } from '../api';
import { useI18n } from '../i18n';
import { type ModelActionHandler } from './ModelControls';
import { buildComfyDragPayload, buildLmStudioDragPayload, useModelDrag } from './modelDrag';
import { formatMb, memory, pendingManualUnloads, providerControlState, runtimeProviderLabel, valid, type GpuResidentItem } from './gpuDeviceState';

export function UnmappedRemoteModels({node,busy,jobs,onModelAction}:{node:Node;busy:boolean;jobs:Job[];onModelAction?:ModelActionHandler}) {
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
        node.capabilities.includes(`${provider}.model_control`),
      );
      const {syncing, unloadDisabled} = providerControlState(node, jobs, busy, provider);
      const unloading = pendingManualUnloads(node, jobs).has(modelId);
      const disabled = unloadDisabled || unloading;
      const unloadLabel = unloading ? t('等待卸載', 'Unload queued')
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

export function LoadRing({value,label,compact=false}:{value:number|null|undefined;label:string;compact?:boolean}) {
  const { t } = useI18n();
  const amount=valid(value) ? Math.max(0,Math.min(100,value)) : 0;
  const toneClass = !valid(value) ? 'is-idle' : amount >= 85 ? 'is-high' : amount > 5 ? 'is-active' : 'is-idle';
  return <div className={`gcc-load-ring ${toneClass}${compact ? ' is-compact' : ''}`} role="meter" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={valid(value) ? Math.round(amount) : undefined} aria-valuetext={valid(value) ? `${Math.round(amount)}%` : t('無資料', 'No data')}>
    <svg viewBox="0 0 100 100" aria-hidden="true"><circle className="gcc-ring-track" cx="50" cy="50" r="42"/><circle className="gcc-ring-fill" cx="50" cy="50" r="42" pathLength="100" strokeDasharray={`${amount} 100`} transform="rotate(-90 50 50)"/></svg>
    <div><strong>{valid(value) ? Math.round(value) : '—'}<small>{valid(value) ? '%' : ''}</small></strong><span>{label}</span></div>
  </div>;
}

export function GraphicsCard() {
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


export function memoryRatio(gpu: GPU): number | null {
  return valid(gpu.memory_used_mb) && valid(gpu.memory_total_mb) && gpu.memory_total_mb>0 ? gpu.memory_used_mb/gpu.memory_total_mb*100 : null;
}

/** Card header, illustration, load ring, VRAM meter and temperature/power vitals. */
export function GpuTelemetry({gpu,gpuIndex,offline,reserved=false}:{gpu:GPU;gpuIndex:number;offline:boolean;reserved?:boolean}) {
  const { t } = useI18n();
  const ratio=memoryRatio(gpu);
  const isUnifiedMemory = gpu.unified_memory === true;
  // The load ring already shows the load level by value and colour; the corner tag only
  // flags readings that are not live.
  const deviceStateText = offline
    ? t('最後數據', 'Last Snapshot')
    : !valid(gpu.utilization)
      ? t('無數據', 'No Telemetry')
      : null;
  const tempClass = !valid(gpu.temperature_c)
    ? ''
    : gpu.temperature_c >= 75
      ? ' is-hot'
      : gpu.temperature_c >= 55
        ? ' is-warm'
        : ' is-cool';
  return <div className="gcc-device-telemetry">
    <div className="gcc-device-head">
      <div>
        <div style={{display:'inline-flex',flexWrap:'wrap',alignItems:'center',gap:6}}>
          <span className="gcc-device-label">GPU {String(gpuIndex).padStart(2,'0')}</span>
          {reserved && <span className="gcc-gpu-section-tag gcc-gpu-reserved-tag">{t('保留自用・不派發', 'Reserved · no jobs')}</span>}
          {isUnifiedMemory && (
            <span className="gcc-gpu-section-tag">
              {t('統一記憶體', 'Unified Memory')}
              {valid(gpu.cores) ? t(` · ${gpu.cores} 核心`, ` · ${gpu.cores} cores`) : ''}
            </span>
          )}
        </div>
        <h4>{gpu.name.replace('NVIDIA GeForce ','')}</h4>
      </div>
      {deviceStateText && <span className="gcc-device-state is-idle">{deviceStateText}</span>}
    </div>
    <GraphicsCard/>
    <div className="gcc-device-readings">
      <LoadRing value={gpu.utilization} label={t('運算負載', 'GPU Load')}/>
      <div className="gcc-memory-readout">
        <span><Database size={15}/>{isUnifiedMemory ? t('統一記憶體', 'Unified Memory') : t('顯存容量', 'VRAM Usage')}</span>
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
  </div>;
}

/** One inference model resident on this GPU, with its unload control. LM Studio rows can be dragged onto another GPU card to move them. */
function GpuResidentRow({node,gpuIndex,item,disabled,unloadDisabled,unloadPending,onModelAction}:{node:Node;gpuIndex:number;item:GpuResidentItem;disabled:boolean;unloadDisabled:boolean;unloadPending:boolean;onModelAction:ModelActionHandler}) {
  const { t } = useI18n();
  const { dragItem, startDrag, endDrag } = useModelDrag();
  const isServerManaged = item.provider === 'vllm' || item.provider === 'llamacpp';
  // Unloading works on a busy host; a request waits for this model's own jobs to finish.
  const unloading = unloadPending;
  const unloadBlocked = isServerManaged || unloadDisabled || unloading;
  const canDrag = item.provider === 'lmstudio' && !disabled
    && (node.metrics.gpus?.length || 0) > 1
    && node.metrics.lmstudio?.gpu_placement_supported !== false;
  const isSelfDragging = dragItem?.nodeId === node.id && dragItem.modelId === item.id;
  return <div
    className={`gcc-vram-item${canDrag ? ' is-draggable-row' : ''}${isSelfDragging ? ' is-dragging' : ''}`}
    draggable={canDrag}
    title={canDrag ? t(`拖曳 ${item.name} 至其他 GPU 卡片即可搬移`, `Drag ${item.name} onto another GPU card to move it`) : undefined}
    onDragStart={e => {
      if (!canDrag) return;
      startDrag(e, buildLmStudioDragPayload(node, item.rawName, item.loadedModel, gpuIndex));
    }}
    onDragEnd={endDrag}
  >
    <div className="gcc-vram-item-head">
      <div className="gcc-vram-item-title">
        {canDrag && <span className="gcc-drag-handle" aria-hidden="true"><DotsSixVertical size={14}/></span>}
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
          <button type="button" draggable={false} className="gcc-button gcc-button--unload gcc-gpu-action-btn" disabled={unloadBlocked} title={unloading ? t('等這個模型正在跑的 job 結束後卸載', 'Unloads once this model’s running jobs finish') : undefined} onMouseDown={e => e.stopPropagation()} onClick={e => { e.stopPropagation(); onModelAction(node, item.id, 'unload'); }}>
            {unloading ? <CircleNotch size={13} className="gcc-spin"/> : <Eject size={13}/>}
            {unloading ? t('等待卸載', 'Unload queued') : t('卸載', 'Unload')}
          </button>
        )}
      </div>
    </div>
  </div>;
}

/** A process using this GPU that the platform does not manage; ComfyUI rows can free their VRAM cache. */
function GpuProcessRow({node,proc,gpuIndex,jobs,comfyControlDisabled,comfyFreeDisabled,comfyFreePending,onModelAction}:{node:Node;proc:GpuProcess;gpuIndex:number;jobs:Job[];comfyControlDisabled:boolean;comfyFreeDisabled:boolean;comfyFreePending:boolean;onModelAction:ModelActionHandler}) {
  const { t, comfyRoleLabel, processCategoryLabel, translateApiText } = useI18n();
  const { dragItem, startDrag, endDrag } = useModelDrag();
  const isComfy = proc.category === 'comfyui';
  const freeingComfy = isComfy && comfyFreePending;
  const canFreeComfy = isComfy && !comfyFreeDisabled && !freeingComfy;
  const procModels = proc.models || [];
  const comfy = node.metrics.comfyui;
  const comfyRunning = isComfy && (comfy?.running?.length || 0) > 0;
  const comfyTelemetryOnline = comfy?.loaded_models_telemetry === 'online';
  // ComfyUI numbers devices among the GPUs it can see; map this physical GPU to its device index.
  const comfyRestricted = (comfy?.devices?.length || 0) < (node.metrics.gpus?.length || 0) && !!comfy?.gpu_indices?.length;
  const comfyLocalIndex = comfyRestricted ? comfy!.gpu_indices!.indexOf(gpuIndex) : gpuIndex;
  const comfyDev = comfy?.devices?.find(d => d.index === comfyLocalIndex);
  const comfyAllocBytes = comfyDev?.torch_vram_total != null && comfyDev?.torch_vram_free != null
    ? Math.max(0, comfyDev.torch_vram_total - comfyDev.torch_vram_free)
    : (comfyDev?.torch_vram_total ?? 0);
  const comfyHasCacheOnGpu = isComfy && (
    procModels.length > 0
    || (comfyTelemetryOnline
      ? ((comfy?.loaded_models?.length || 0) > 0 && comfyAllocBytes >= 64 * 1024 ** 2)
      : (comfyAllocBytes >= 64 * 1024 ** 2 || (proc.memory_used_mb ?? 0) >= 1024))
  );
  const canDragComfy = isComfy && !comfyControlDisabled && !comfyRunning
    && (node.metrics.gpus?.length || 0) > 1
    && comfy?.gpu_placement_supported !== false;
  // Always offer it: cache detection can miss memory ComfyUI still holds (allocator pools, device mapping).
  const showFreeComfyBtn = isComfy && node.capabilities.includes('comfyui.model_control');
  return <div className="gcc-vram-item">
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
          title={freeingComfy || comfyRunning ? t('等 ComfyUI 正在跑的 job 結束後釋放', 'Frees once ComfyUI’s running jobs finish') : t('釋放顯存快取', 'Free VRAM cache')}
          onMouseDown={e => e.stopPropagation()}
          onClick={e => { e.stopPropagation(); onModelAction(node, 'comfyui:*', 'unload'); }}
        >
          {freeingComfy ? <CircleNotch size={13} className="gcc-spin"/> : <Eject size={13}/>}
          {freeingComfy ? t('等待釋放', 'Free queued') : t('釋放顯存', 'Free VRAM')}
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
          const draggableLead = canDragComfy && m.role !== 'text_encoder';
          const selfDragging = dragItem?.nodeId === node.id && dragItem.modelId === `comfyui:${m.name}`;
          return <div
            className={`gcc-vram-bundle-row${draggableLead ? ' is-draggable-row' : ''}${selfDragging ? ' is-dragging' : ''}`}
            key={`${m.name}-${mi}`}
            draggable={draggableLead}
            title={draggableLead ? t(`拖曳 ${display} 至其他 GPU 卡片即可搬移`, `Drag ${display} onto another GPU card to move it`) : undefined}
            onDragStart={e => {
              if (!draggableLead) return;
              e.stopPropagation();
              startDrag(e, buildComfyDragPayload(node, m.name, jobs, gpuIndex));
            }}
            onDragEnd={endDrag}
          >
            {draggableLead && <span className="gcc-drag-handle" aria-hidden="true"><DotsSixVertical size={13}/></span>}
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
}

/** Everything using this GPU: resident models, an in-flight load, and unmanaged processes. */
export function GpuWorkloadList({node,gpuIndex,residents,otherProcesses,jobs,incomingLabel,isProviderControlDisabled,isProviderUnloadDisabled,onModelAction}:{
  node:Node;
  gpuIndex:number;
  jobs:Job[];
  residents:GpuResidentItem[];
  otherProcesses:GpuProcess[];
  incomingLabel:string|null;
  isProviderControlDisabled:(provider: LlmRuntime | 'comfyui') => boolean;
  isProviderUnloadDisabled:(provider: LlmRuntime | 'comfyui') => boolean;
  onModelAction:ModelActionHandler;
}) {
  const { t } = useI18n();
  const pendingUnloads = pendingManualUnloads(node, jobs);
  return <div className="gcc-vram-list">
    {residents.map((item, i) => <GpuResidentRow key={`${item.id}-${i}`} node={node} gpuIndex={gpuIndex} item={item} disabled={isProviderControlDisabled(item.provider)} unloadDisabled={isProviderUnloadDisabled(item.provider)} unloadPending={pendingUnloads.has(item.id)} onModelAction={onModelAction}/>)}
    {incomingLabel && <div className="gcc-vram-item">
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
    {otherProcesses.map((proc, i) => <GpuProcessRow key={`${proc.pid ?? proc.label}-${i}`} node={node} proc={proc} gpuIndex={gpuIndex} jobs={jobs} comfyControlDisabled={isProviderControlDisabled('comfyui')} comfyFreeDisabled={isProviderUnloadDisabled('comfyui')} comfyFreePending={pendingUnloads.has('comfyui:*')} onModelAction={onModelAction}/>)}
  </div>;
}
