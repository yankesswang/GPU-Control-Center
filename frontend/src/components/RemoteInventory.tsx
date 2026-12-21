import {CircleNotch, DownloadSimple, Eject, WarningCircle} from '@phosphor-icons/react';
import {useState} from 'react';
import {api, estimateModelVram, measuredVramMb, useModelMemory, type Node, type GPU, type Job, type LoadedModel} from '../api';
import {useI18n} from '../i18n';
import {SubTabs, VramSourceIcon} from './ui';

export type HardwareSample = {nvml_mismatch?:boolean; gpu_error?:string|null; cpu:string; cores?:number; ram_total_gb?:number; ram_percent?:number; cpu_percent?:number; gpus:GPU[]};
export type HostInventory = {hardware_at?:string; hardware_error?:string|null; hardware:HardwareSample; apps:string[]; at:string; models:Record<string,string[]>};

export function HardwareSummary({sample,at,error}:{sample:HardwareSample;at?:string;error?:string|null}) {
  const {t}=useI18n();
  const missingGpuReadings = sample.gpus.some(g => g.memory_total_mb == null && g.utilization == null);
  const errorMessage = sample.nvml_mismatch
    ? t('無法讀取 GPU 即時資訊：NVIDIA 核心驅動與 NVML 版本不一致。','Unable to read live GPU telemetry: NVIDIA driver and NVML version mismatch.')
    : error
      ? t('無法透過 SSH 更新硬體即時資訊。','Unable to refresh live hardware telemetry over SSH.')
      : sample.gpu_error
        ? t('無法讀取 GPU 即時資訊，請檢查驅動程式狀態。','Unable to read live GPU telemetry. Check the GPU driver.')
        : missingGpuReadings
          ? t('已辨識顯卡，但無法讀取即時監測數據。','GPU detected, but live telemetry could not be read.')
          : null;
  const errorDetail = error || sample.gpu_error || null;
  return <section className="gcc-snapshot">
    <strong>{t('硬體資訊','Hardware')}　{at ? new Date(at).toLocaleString() : t('本次偵測','Current scan')}</strong>
    {(errorMessage || errorDetail) && <div role="alert" className="gcc-telemetry-error">
      <WarningCircle size={15} weight="fill" aria-hidden="true"/>
      <div>
        {errorMessage && <p>{errorMessage}</p>}
        {errorDetail && <code>{errorDetail}</code>}
      </div>
    </div>}
    <ul>
      <li>CPU　{sample.cpu} {sample.cores ? ' × '+sample.cores : ''} {sample.cpu_percent!=null && '　'+sample.cpu_percent+'%'}</li>
      {sample.ram_total_gb!=null && <li>RAM　{sample.ram_total_gb} GB {sample.ram_percent!=null && '　'+sample.ram_percent+'%'}</li>}
      {sample.gpus.map(g=><li key={g.index}>GPU {g.index}　{g.name}
        {g.memory_total_mb!=null && <small>{t('顯存','VRAM')}　{g.memory_used_mb??'—'} / {g.memory_total_mb} MiB
          {g.utilization!=null && '　'+g.utilization+'%'}{g.temperature_c!=null && '　'+g.temperature_c+' °C'}</small>}
      </li>)}
      {!sample.gpus.length && !errorMessage && <li>{t('未取得 NVIDIA 顯卡資訊','NVIDIA GPU data unavailable')}</li>}
    </ul>
  </section>;
}

type Provider='lmstudio'|'ollama'|'mlx'|'comfyui'|'vllm'|'llamacpp';
export type Startable='lmstudio'|'ollama'|'comfyui';
const PROVIDERS:Provider[]=['lmstudio','ollama','mlx','comfyui','vllm','llamacpp'];
const STARTABLE:Provider[]=['lmstudio','ollama','comfyui'];
// ComfyUI folders whose files can be preloaded (others, e.g. loras and vae, ride along with a workflow).
const COMFY_LOADABLE=new Set(['diffusion_models','unet_gguf','checkpoints','text_encoders','clip']);
const squash=(text:string)=>text.toLowerCase().replace(/\.(gguf|safetensors)$/,'').replace(/[^a-z0-9]+/g,'');

/** Map a model seen on disk to the id the runtime reports once it is online. */
export function matchLiveModel(node:Node, provider:Provider, name:string):string|undefined {
  const live=(node.model_catalog||[]).filter(m=>m.runtime===provider);
  const exact=live.find(m=>m.name===name || m.id===provider+':'+name);
  if (exact) return exact.id;
  if (provider==='comfyui') return live.find(m=>m.name===name.split('/').pop())?.id;
  // LM Studio keys come from the file or folder name without the quantization, e.g.
  // "qwen3.5-4b" for unsloth/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_S.gguf. Match whole names only,
  // so a different model that merely shares a prefix is never loaded.
  const parts=name.split('/');
  const file=(parts.pop() || '').replace(/\.(gguf|safetensors)$/i,'');
  const names=new Set([file, file.replace(/[-_.](i?q\d\w*|f16|bf16|f32|fp16)$/i,''), ...parts.slice(-1).map(p=>p.replace(/[-_]gguf$/i,''))].map(squash).filter(Boolean));
  const found=live.filter(m=>names.has(squash(m.name)) || names.has(squash(m.name.replace(/^text-embedding-/,''))));
  return found.length===1 ? found[0].id : undefined;
}

const observedMb=(entry?:LoadedModel)=>(entry?.observed_gpus||[]).reduce((sum,g)=>sum+(g.memory_used_mb??0),0) || null;

const wait=(ms:number)=>new Promise(resolve=>setTimeout(resolve,ms));

/** Whether a stopped runtime on this host can be started with its saved SSH login. */
export const canStartRemote=(node:Node, provider:string)=>
  !!node.connection_host && !!node.metrics.ssh_remembered && !!node.metrics.ssh_online
  && (STARTABLE as string[]).includes(provider);

/** Start a runtime over SSH and wait until it reports models it can control; resolves the updated host. */
export async function startRemoteRuntime(node:Node, provider:Startable):Promise<Node|undefined> {
  await api('/connections/ssh/start-runtime','POST',{ip:node.connection_host,provider});
  for (let i=0;i<45;i++) {
    await wait(2000);
    const current=(await api<Node[]>('/nodes')).find(n=>n.id===node.id);
    const runtime=current?.metrics[provider];
    const ready=provider==='comfyui' || (runtime && 'loaded_models_status' in runtime && runtime.loaded_models_status==='online');
    if (current && runtime?.status==='online' && ready && current.capabilities.includes(provider+'.model_control')) return current;
  }
  return undefined;
}

/** Offer to start a stopped runtime on an SSH host, shown in place of an empty model list. */
export function RuntimeStartBar({node,provider,label,busy=false,onReady}:{node:Node;provider:Startable;label:string;busy?:boolean;onReady?:()=>void|Promise<void>}) {
  const {t,translateApiText}=useI18n();
  const [state,setState]=useState<{running:boolean;error:string}>({running:false,error:''});
  if (!canStartRemote(node,provider)) return null;
  return <div className="gcc-model-start-bar" role="status">
    <span>{state.running ? t(`正在透過 SSH 啟動 ${label}，等待上線…`,`Starting ${label} over SSH…`) : state.error || t(`${label} 未啟動`,`${label} is not running`)}</span>
    <button type="button" className="gcc-button gcc-btn-sm" disabled={busy || state.running || node.maintenance}
      onClick={async()=>{
        setState({running:true,error:''});
        try {
          const ready=await startRemoteRuntime(node,provider);
          setState({running:false,error:ready ? '' : t(`${label} 已啟動但尚未回應，請稍後再試。`,`${label} started but is not responding yet.`)});
          await onReady?.();
        } catch (e) {
          setState({running:false,error:e instanceof Error ? translateApiText(e.message) : t('啟動失敗','Start failed')});
        }
      }}>
      {state.running ? <CircleNotch size={14} className="gcc-spin"/> : <DownloadSimple size={14}/>}{t('啟動','Start')}
    </button>
  </div>;
}

export function RuntimeModels({node,busy,jobs=[],onAction}:{node:Node;busy:boolean;jobs?:Job[];onAction:(id:string,action:'load'|'unload')=>void}) {
  const {t,translateApiText}=useI18n();
  const [starting,setStarting]=useState<string>();
  const [notice,setNotice]=useState('');
  const [tab,setTab]=useState<Provider>();
  const {getRecordedVramMb}=useModelMemory();
  async function startAndLoad(provider:Startable, engine:string, name:string) {
    const key=provider+':'+name;
    setStarting(key); setNotice(t(`正在透過 SSH 啟動 ${engine}，等待上線…`,`Starting ${engine} over SSH…`));
    try {
      const current=await startRemoteRuntime(node,provider);
      if (!current) {
        setNotice(t(`${engine} 已啟動但尚未回應，請稍後再試。`,`${engine} started but is not responding yet. Try again shortly.`));
        return;
      }
      const id=matchLiveModel(current,provider,name);
      if (!id) {
        setNotice(t(`${engine} 已啟動，但找不到對應的模型，請從清單選擇後載入。`,`${engine} is online, but this model was not matched. Pick it from the list.`));
        return;
      }
      setNotice('');
      onAction(id,'load');
    } catch (e) {
      setNotice(e instanceof Error ? translateApiText(e.message) : t('啟動失敗','Start failed'));
    } finally {setStarting(undefined);}
  }
  const rows = PROVIDERS.flatMap(provider=>{
    const engine={lmstudio:node.metrics.lmstudio?.backend==='direct_llama'?'llama.cpp (LM Studio)':'LM Studio',ollama:'Ollama',mlx:'MLX',comfyui:'ComfyUI',vllm:'vLLM',llamacpp:'llama.cpp'}[provider];
    const online=node.status!=='offline' && node.metrics[provider]?.status==='online';
    const live=(node.model_catalog||[]).filter(m=>m.runtime===provider && !node.hidden_models?.includes(m.id));
    const disk=provider==='lmstudio'
      ? node.metrics.lmstudio_snapshot?.names
      : (node.metrics.ssh_inventory?.models?.[provider]
          // Only preloadable ComfyUI folders; loras and vae load with a workflow.
          ?.filter(n=>provider!=='comfyui' || COMFY_LOADABLE.has(n.split('/')[0]))
        ?? (provider==='comfyui' && live.length ? live.map(m=>m.name) : undefined));
    const names=online ? live.map(m=>m.name) : disk || [];
    const runtime=provider==='comfyui'?undefined:node.metrics[provider];
    const comfyActive=provider==='comfyui' && online ? (node.metrics.comfyui?.active_models || []) : [];
    return names.map((name,i)=>{
      const id=online ? live[i].id : provider+':'+name;
      const known=provider==='comfyui' ? online : (online && runtime?.loaded_models_status==='online');
      const entry=known && provider!=='comfyui' ? runtime?.loaded_models?.find(m=>m.name===name) : undefined;
      const comfyEntry=provider==='comfyui' ? comfyActive.find(m=>m.name===name) : undefined;
      const loaded=provider==='comfyui' ? Boolean(comfyEntry) : Boolean(entry);
      // Same estimate as the model management page: measured, then last recorded, then estimated.
      const vram=estimateModelVram({name, runtime:provider, modelType:online ? live[i].model_type : undefined,
        sizeBytes:online ? live[i].size_bytes : undefined, observedMb:observedMb(entry),
        vramBytes:provider==='comfyui' ? comfyEntry?.vram_bytes : entry?.vram_bytes, recordedVramMb:measuredVramMb(node,id) ?? getRecordedVramMb(node.id,id)});
      const startable=!online && canStartRemote(node,provider)
        && !(provider==='lmstudio' && /(^|\/)mmproj[^/]*$/i.test(name));
      return {id,provider,engine,name,loaded,online,known,startable,vram,controllable:known && node.capabilities.includes(provider+'.model_control')};
    });
  }).filter(r=>!node.hidden_models?.includes(r.id)).sort((a,b)=>Number(b.loaded)-Number(a.loaded)||Number(b.online)-Number(a.online));
  const loadedCount=rows.filter(r=>r.loaded).length;
  const disabled=busy||!!starting||node.maintenance||node.status!=='online';
  // One tab per app that has models (keep ComfyUI visible when offline if configured).
  const hasComfyConfigured = Boolean(node.metrics.comfyui || node.connection_services?.comfyui);
  const apps=PROVIDERS.filter(p=>rows.some(r=>r.provider===p) || (p==='comfyui' && hasComfyConfigured));
  const fallback=rows.find(r=>r.loaded)?.provider ?? rows.find(r=>r.online)?.provider ?? apps[0];
  const active=tab && apps.includes(tab) ? tab : fallback;
  const shown=rows.filter(r=>r.provider===active);
  // ComfyUI loads weights into VRAM only while a workflow runs, so "load" only warms its node cache,
  // and the cache holds the latest prompt: the last completed ComfyUI load is the warmed model.
  const lastComfy=jobs.filter(j=>(j.node_id===node.id || j.parameters.target_node_id===node.id)
      && j.model.startsWith('comfyui:') && !!j.parameters.model_action && j.status==='completed')
    .sort((a,b)=>(b.finished_at||'').localeCompare(a.finished_at||''))[0];
  const warmedId=lastComfy?.parameters.model_action==='load' ? lastComfy.model : undefined;
  const pending=jobs.find(j=>(j.node_id===node.id || j.parameters.target_node_id===node.id) && !!j.parameters.model_action
    && ['queued','running','cancelling','unknown'].includes(j.status))
    // A finished job stays "in progress" until the host reports again, so the row never flashes its old state.
    ?? jobs.find(j=>j.parameters.target_node_id===node.id && !!j.parameters.model_action && j.status==='completed'
      && !!j.finished_at && j.finished_at>node.last_seen);
  return <div className="gcc-device-workloads">
    <div className="gcc-vram-usage-title"><span>{t('主機模型','Host models')}</span><span className="gcc-vram-usage-count">{t(`${loadedCount} / ${rows.length} 已載入`,`${loadedCount} of ${rows.length} loaded`)}</span>
    </div>
    {apps.length>0 && active && <SubTabs ariaLabel={t('依應用切換模型','Models by app')} active={active} onChange={setTab}
      items={apps.map(provider=>{
        const own=rows.filter(r=>r.provider===provider);
        const loaded=own.filter(r=>r.loaded).length;
        const providerOnline=node.status!=='offline' && node.metrics[provider]?.status==='online';
        const label={lmstudio:node.metrics.lmstudio?.backend==='direct_llama'?'llama.cpp (LM Studio)':'LM Studio',ollama:'Ollama',mlx:'MLX',comfyui:'ComfyUI',vllm:'vLLM',llamacpp:'llama.cpp'}[provider];
        return {id:provider,label:own[0]?.engine || label,badge:own.length ? (loaded ? `${loaded}/${own.length}` : own.length) : providerOnline ? 0 : t('離線','Off'),
          badgeTone:loaded ? 'accent' as const : providerOnline ? 'default' as const : 'warning' as const};
      })}/>}
    {notice && <p role="status" className="gcc-muted">{notice}</p>}
    {shown.length ? <ul className="gcc-host-models">{shown.map(({id,provider,name,engine,known,loaded,online,startable,controllable,vram})=>{
      const action=starting===id ? 'load' : pending?.model===id ? pending.parameters.model_action : undefined;
      const progress=action && pending?.model===id && pending.progress>0 && pending.progress<100 ? pending.progress : undefined;
      const memory=loaded && !action && vram.mb!=null ? vram.gbText : null;
      const comfy=provider==='comfyui';
      const warmed=comfy && online && !loaded && warmedId===id;
      const title=loaded?t('卸載','Unload'):comfy?t('預熱','Warm up'):t('載入','Load');
      // The dot shows the state (green loaded, gray not); text appears only while something changes.
      const transient=starting===id?t('啟動服務中…','Starting service…')
        :action==='load'?(comfy?t('預熱中…','Warming up…'):t('載入中…','Loading…')):action==='unload'?t('卸載中…','Unloading…')
        :warmed?t('已預熱，執行時載入顯存','Warmed, loads into VRAM when a workflow runs'):null;
      // While loading or unloading, only the operation shows; the loaded state resumes once it settles.
      const state=transient && action ? transient : loaded?t('已載入','Loaded'):t('未載入','Not loaded');
      return <li key={id} data-loaded={loaded && !action} data-busy={action}>
      {action && <span className="gcc-model-progress" aria-hidden="true"
        style={progress!=null ? {width:progress+'%'} : undefined} data-indeterminate={progress==null}/>}
      <div>
        <strong title={name}>{node.model_aliases?.[id] || name}</strong>
        <span className="sr-only gcc-row-state">{state}</span>
        {transient ? <small>{transient}</small> : memory && <small className="gcc-vram-est"><b className="gcc-model-memory">{memory}</b><VramSourceIcon source={vram.source}/></small>}
      </div>
      {controllable && <button type="button" className="gcc-button gcc-btn-sm"
        aria-label={title+' '+engine+' '+name} disabled={disabled}
        onClick={()=>onAction(provider==='comfyui' && loaded ? 'comfyui:*' : id,loaded?'unload':'load')}>
        {action?<CircleNotch size={14} className="gcc-spin"/>:loaded?<Eject size={14}/>:<DownloadSimple size={14}/>}{title}
      </button>}
      {online && !controllable && ['vllm','llamacpp','mlx'].includes(provider) && <span>{t('伺服器常駐','Server-managed')}</span>}
      {startable && <button type="button" className="gcc-button gcc-btn-sm"
        aria-label={(comfy?t('啟動並預熱','Start and warm up'):t('啟動並載入','Start and load'))+' '+engine+' '+name} disabled={disabled}
        onClick={()=>void startAndLoad(provider as Startable,engine,name)}>
        {action?<CircleNotch size={14} className="gcc-spin"/>:<DownloadSimple size={14}/>}{comfy?t('預熱','Warm up'):t('載入','Load')}
      </button>}</li>;
    })}</ul> : active === 'comfyui' && hasComfyConfigured ? <p className="gcc-muted gcc-host-models-empty">{
      node.status!=='offline' && node.metrics.comfyui?.status==='online'
        ? t('尚無模型','No models')
        : t('未啟動','Not running')}</p> : <p className="gcc-muted">{t('從「管理應用」讀取遠端模型。','Open Manage apps to scan models.')}</p>}
  </div>;
}
