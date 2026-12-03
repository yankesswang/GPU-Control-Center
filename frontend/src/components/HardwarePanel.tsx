import { useOperationErrorDismissals } from '../useOperationErrorDismissals';
import { ArrowDown, ArrowRight, ArrowUp, CircleNotch, Cpu, DesktopTower, Eject, FlowArrow, Pause, Play, Stack, Queue, CheckCircle, WarningCircle, X } from '@phosphor-icons/react';
import { type Job, type Node } from '../api';
import { useI18n } from '../i18n';
import { Badge, Empty, OpErrorBanner } from './ui';
import { EditableHostName } from './EditableHostName';
import { type ModelActionHandler, type ModelHiddenHandler, type ModelRenameHandler } from './ModelControls';
import { HostAuthControl } from './HostAuthDialogs';
import { HostResources } from './HostResources';
import { SSHTelemetryControl } from './SSHTelemetryControl';
import { RuntimeSettingsControl } from './RuntimeSettingsControl';
import { GpuDevice } from './GpuDevice';
import { UnmappedRemoteModels } from './gpuDeviceParts';
import { residentsOnGpu } from './gpuDeviceState';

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
              <RuntimeSettingsControl node={node} busy={busy} onNodeChange={onNodeChange}/>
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
            {gpus.length ? gpus.map((gpu,i)=><GpuDevice node={node} gpu={gpu} index={i} simulated={node.mode==='demo'} offline={node.status==='offline'} residents={node.mode==='demo' ? [] : residentsOnGpu(node, gpu.index ?? i)} jobs={jobs} busy={busy} onModelAction={onModelAction} onManageModels={onManageModels ? tab=>onManageModels(tab,node) : undefined} key={gpu.uuid || i}/>) : <p className="gcc-muted gcc-no-gpu">{noGpuMessage}</p>}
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
    const gpuCount=(node.metrics.gpus || []).length;
    const pinnedCount=holders.filter(j=>typeof j.assigned_gpu_index==='number').length;
    const busyLabel=holders.length
      ? (gpuCount > 1 && pinnedCount === holders.length ? t(`工作中 (${holders.length}/${gpuCount} 卡)`, `Busy (${holders.length}/${gpuCount} GPUs)`) : t('工作中', 'Busy'))
      : node.status==='online' ? t('待命中', 'Idle') : t('未接單', 'Unavailable');
    return <div className="gcc-slot" key={node.id}><div className="gcc-slot-label"><span>{node.name}</span><span className={holders.length ? 'gcc-accent-text' : 'gcc-muted'}>{busyLabel}</span></div>{holders.length ? holders.map(j=><div key={j.id} className="gcc-slot-job"><strong>{j.name}</strong><span>{typeof j.assigned_gpu_index==='number' ? `GPU ${j.assigned_gpu_index} · ` : ''}{j.source} · {j.model.replace(/^(ollama|lmstudio|comfyui|vllm|llamacpp|dkol):/,'')}</span><Badge value={j.status}/></div>) : <p className="gcc-slot-idle">{node.status==='online' ? t('空閒待命中', 'Idle — ready') : t('等待主機恢復在線', 'Waiting for host')}</p>}</div>;
  }) : <p className="gcc-slot-idle">{t('尚無主機', 'No hosts')}</p>}<div className="gcc-slot-note"><span className="gcc-keyline"/>{t('單卡隔離任務依 GPU 並行，其餘引擎單機獨占', 'GPU-pinned jobs run per card; other runtimes are host-exclusive')}</div></section>;
}
