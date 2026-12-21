import { useId } from 'react';
import { AppleLogo, CircleNotch, Database, DotsSixVertical, Eject, Lightning, Thermometer } from '@phosphor-icons/react';
import { formatBytes, modelDisplayName, type GPU, type GpuProcess, type Job, type LlmRuntime, type Node } from '../api';
import { useI18n } from '../i18n';
import { type ModelActionHandler } from './ModelControls';
import { TelemetryErrorBanner } from './TelemetryErrorBanner';
import { buildComfyDragPayload, buildLmStudioDragPayload, useModelDrag } from './modelDrag';
import { formatMb, memory, pendingManualUnloads, providerControlState, runtimeProviderLabel, valid, type GpuResidentItem } from './gpuDeviceState';

export function UnmappedRemoteModels({node,busy,jobs,onModelAction}:{node:Node;busy:boolean;jobs:Job[];onModelAction?:ModelActionHandler}) {
  const {t} = useI18n();
  if (!node.connection_host || node.status === 'offline') return null;
  const models = (['lmstudio', 'ollama', 'vllm', 'llamacpp', 'mlx'] as const).flatMap(provider => {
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

export function MacIllustration({model}:{model:string}) {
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

export function cardBrand(gpu:GPU) {
  const vendor = gpu.vendor?.trim() || '';
  if (/^(amd\b|advanced micro devices\b|0x1002$)/i.test(vendor)) return 'AMD';
  if (/^(nvidia\b|0x10de$)/i.test(vendor)) return 'NVIDIA';
  if (/\b(AMD|Radeon|Instinct)\b/i.test(gpu.name)) return 'AMD';
  if (/\b(NVIDIA|GeForce|Quadro|RTX|GTX|Tesla)\b/i.test(gpu.name)) return 'NVIDIA';
  return null;
}

export function GraphicsCard({brand}:{brand:ReturnType<typeof cardBrand>}) {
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


export function memoryRatio(gpu: GPU): number | null {
  return valid(gpu.memory_used_mb) && valid(gpu.memory_total_mb) && gpu.memory_total_mb>0 ? gpu.memory_used_mb/gpu.memory_total_mb*100 : null;
}

/** Card header, illustration, load ring, VRAM meter and temperature/power vitals. */
export function GpuTelemetry({gpu,gpuIndex,offline,reserved=false,node,simulated=false}:{gpu:GPU;gpuIndex:number;offline:boolean;reserved?:boolean;node?:Node;simulated?:boolean}) {
  const { t } = useI18n();
  const ratio=memoryRatio(gpu);
  const isUnifiedMemory = gpu.unified_memory === true;
  const brand = cardBrand(gpu);
  const apple = isUnifiedMemory && (gpu.vendor === 'apple' || /^Apple /i.test(gpu.name));
  // Older agents only report a host name and chip name.
  const legacyModel = node?.name.match(/mac[ -]?(mini|book|studio)|imac/i)?.[0];
  const macModel = gpu.mac_model || legacyModel?.replace(/mac[ -]?mini/i, 'Mac mini').replace(/mac[ -]?book/i, 'MacBook').replace(/mac[ -]?studio/i, 'Mac Studio') || 'Mac';
  const showTemp = !apple || valid(gpu.temperature_c);
  const showPower = !apple || valid(gpu.power_w);
  const noReadings = !simulated && !offline && !apple && !valid(gpu.utilization) && !valid(gpu.memory_total_mb)
    && !valid(gpu.temperature_c) && !valid(gpu.power_w);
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
  return <div data-brand={apple ? undefined : brand ?? undefined} className={`gcc-device-telemetry${apple ? ' gcc-apple-silicon' : ''}`}>
    <div className="gcc-device-head">
      <div>
        <div style={{display:'inline-flex',flexWrap:'wrap',alignItems:'center',gap:6}}>
          <span className="gcc-device-label">{apple ? macModel : [brand, `GPU ${String(gpuIndex).padStart(2,'0')}`].filter(Boolean).join(' ')}</span>
          {reserved && <span className="gcc-gpu-section-tag gcc-gpu-reserved-tag">{t('保留自用・不派發', 'Reserved · no jobs')}</span>}
          {isUnifiedMemory && (
            <span className="gcc-gpu-section-tag">
              {t('統一記憶體', 'Unified Memory')}
              {valid(gpu.cores) ? t(` · ${gpu.cores} 核心`, ` · ${gpu.cores} cores`) : ''}
            </span>
          )}
        </div>
        <h4>{brand ? gpu.name.replace(/^(NVIDIA|AMD)\s+/i, '').replace(/^GeForce\s+/i, '') : gpu.name}</h4>
      </div>
      {deviceStateText && (!apple || offline || valid(gpu.utilization)) && <span className="gcc-device-state is-idle">{deviceStateText}</span>}
    </div>
    {apple ? <MacIllustration model={macModel}/> : <GraphicsCard brand={brand}/>}
    {noReadings && <TelemetryErrorBanner
      nvmlMismatch={node?.metrics.nvml_mismatch}
      gpuError={node?.metrics.gpu_error}
      fallbackMessage={t('已偵測到顯示卡，但無法讀取即時硬體監測數據，請檢查驅動程式與權限。', 'GPU detected, but live hardware telemetry could not be read. Check the GPU driver and permissions.')}
    />}
    <div className="gcc-device-readings">
      {(!apple || valid(gpu.utilization)) && <LoadRing value={gpu.utilization} label={t('運算負載', 'GPU Load')}/>}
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
    {(showTemp || showPower) && <div className="gcc-device-vitals">
      {showTemp && <div className={`gcc-vital--temp${tempClass}`}><Thermometer size={20}/><span>{t('溫度', 'Temp')}<strong>{valid(gpu.temperature_c) ? Math.round(gpu.temperature_c) : '—'}{valid(gpu.temperature_c) && <small>°C</small>}</strong></span></div>}
      {showPower && <div className="gcc-vital--power"><Lightning size={20}/><span>{t('功耗', 'Power')}<strong>{valid(gpu.power_w) ? Math.round(gpu.power_w) : '—'}{valid(gpu.power_w) && <small>W</small>}</strong></span></div>}
    </div>}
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
