import { ArrowRight, LockKey, LockKeyOpen, Stack } from '@phosphor-icons/react';
import { modelDisplayName, type GPU, type Job, type LlmRuntime, type Node } from '../api';
import { useI18n } from '../i18n';
import { GpuModelPicker } from './GpuModelPicker';
import { type ModelActionHandler } from './ModelControls';
import { GpuTelemetry, GpuWorkloadList, memoryRatio, UnmappedRemoteModels } from './gpuDeviceParts';
import { providerControlState, type GpuResidentItem } from './gpuDeviceState';
import { evaluateGpuDrop, gpuCode, useModelDrag } from './modelDrag';
import { useGpuLoadOptions } from './useGpuLoadOptions';


/** One GPU card: live telemetry, what is using its memory, and quick model loading. Also a drop target for model drags. */
export function GpuDevice({node,gpu,index,simulated,offline,residents,jobs,busy,onModelAction,onManageModels,onToggleReserved}:{node:Node;gpu:GPU;index:number;simulated:boolean;offline:boolean;residents:GpuResidentItem[];jobs:Job[];busy:boolean;onModelAction:ModelActionHandler;onManageModels?:(tab?:'llm'|'comfyui')=>void;onToggleReserved?:(gpuIndex:number)=>void}) {
  const { locale, t } = useI18n();
  const { dragItem, dropTarget, setDropTarget, handleDropOnGpu } = useModelDrag();
  const gpuIndex = gpu.index ?? index;
  const hostGpuCount = (node.metrics.gpus || []).length;
  const reserved = (node.reserved_gpus || []).includes(gpuIndex);
  const ratio = memoryRatio(gpu);
  const highMemory=ratio!==null && ratio>90;
  const otherProcesses = simulated ? [] : (gpu.other_processes || []);

  const activeJob = jobs.find(
    j => (j.node_id === node.id || j.parameters.target_node_id === node.id)
      && (['running', 'cancelling', 'unknown'].includes(j.status) || (j.status === 'queued' && !!j.parameters.model_action))
      && (j.assigned_gpu_index == null || j.assigned_gpu_index === gpuIndex),
  );
  const isProviderControlDisabled = (provider: LlmRuntime | 'comfyui') => providerControlState(node, jobs, busy, provider).disabled;
  const isProviderUnloadDisabled = (provider: LlmRuntime | 'comfyui') => providerControlState(node, jobs, busy, provider).unloadDisabled;
  const { loadableModels, pickerOptions } = useGpuLoadOptions({ node, gpuIndex, jobs, busy, simulated });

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

  const deviceDropClass = [
    'gcc-device',
    'gcc-device-clean',
    highMemory ? 'is-memory-high' : '',
    reserved ? 'is-reserved' : '',
    offline ? 'is-stale' : '',
    isDropReady ? 'is-drop-ready' : '',
    isDropOver && dropEval?.allowed ? (dropEval.insufficientVram ? 'is-drop-warning' : 'is-drop-over') : '',
    isDropOver && dropEval && !dropEval.allowed ? 'is-drop-blocked' : '',
  ].filter(Boolean).join(' ');

  const hasAnyUsage = residents.length > 0 || (isIncoming && !!incomingLabel) || otherProcesses.length > 0;
  const anyLoadEnabled = pickerOptions.some(o => !o.disabled);
  const activeLoadOnThisGpu = activeJob && activeJob.parameters.model_action === 'load'
    && (!activeJob.parameters.gpu_indices?.length || activeJob.parameters.gpu_indices.includes(gpuIndex));
  const activeModelName = activeJob ? modelDisplayName(node, activeJob.model, activeJob.model.replace(/^(lmstudio|ollama|comfyui|vllm|llamacpp):/, '')) : '';
  const loadingTriggerLabel = activeLoadOnThisGpu ? t(`正在載入 ${activeModelName}…`, `Loading ${activeModelName}…`) : null;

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
      <GpuTelemetry gpu={gpu} gpuIndex={gpuIndex} offline={offline} reserved={reserved} node={node} simulated={simulated}/>
      {onToggleReserved && <div className="gcc-gpu-reserve">
        <button type="button" className="gcc-button gcc-btn-sm gcc-button--quiet" disabled={busy}
          aria-pressed={reserved}
          title={reserved
            ? t('釋出後 GCC 會恢復派發任務到這張卡。', 'GCC resumes placing jobs on this card once released.')
            : t('保留後 GCC 不會把任務派到這張卡；會用到整台主機的任務（LM Studio、ComfyUI 等）也會暫停派到這台主機。', 'While reserved, GCC places no jobs on this card; whole-host jobs (LM Studio, ComfyUI, …) also skip this host.')}
          onClick={() => onToggleReserved(gpuIndex)}>
          {reserved ? <LockKeyOpen size={14} aria-hidden="true"/> : <LockKey size={14} aria-hidden="true"/>}
          {reserved ? t('釋出給 GCC', 'Release to GCC') : t('保留自用', 'Reserve for me')}
        </button>
      </div>}
      {!simulated && <div className="gcc-device-workloads">
        {!hasAnyUsage ? loadableModels.length === 0 && (
          <div className="gcc-vram-idle-box">
            <p>{t('目前沒有可載入的模型，請至模型管理確認模型與執行器連線。', 'No loadable models available. Check models and runtime connection in model management.')}</p>
            {onManageModels && <button type="button" className="gcc-button gcc-btn-sm" onClick={() => onManageModels('llm')}>
              <Stack size={14}/>{t('管理模型', 'Manage Models')}<ArrowRight size={13}/>
            </button>}
          </div>
        ) : (
          <GpuWorkloadList node={node} gpuIndex={gpuIndex} residents={residents} otherProcesses={otherProcesses} jobs={jobs}
            incomingLabel={isIncoming ? incomingLabel : null} isProviderControlDisabled={isProviderControlDisabled}
            isProviderUnloadDisabled={isProviderUnloadDisabled} onModelAction={onModelAction}/>
        )}
        {/* Unmapped models stay host-scoped: show once, without guessing GPU usage. */}
        {index === 0 && <UnmappedRemoteModels node={node} busy={busy} jobs={jobs} onModelAction={onModelAction}/>}
        {loadableModels.length > 0 && <div className="gcc-gpu-quickload">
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
        </div>}
      </div>}
    </div>
    {simulated && <span className="gcc-device-simulated">{t('模擬資料', 'Simulated Telemetry')}</span>}
  </section>;
}
