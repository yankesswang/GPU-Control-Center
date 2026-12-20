import {DownloadSimple, Eject, WarningCircle} from '@phosphor-icons/react';
import {useState} from 'react';
import {api, type Node, type GPU} from '../api';
import {useI18n} from '../i18n';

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
    <strong>{t('硬體資訊','Hardware')} · {at ? new Date(at).toLocaleString() : t('本次偵測','Current scan')}</strong>
    {(errorMessage || errorDetail) && <div role="alert" className="gcc-telemetry-error">
      <WarningCircle size={15} weight="fill" aria-hidden="true"/>
      <div>
        {errorMessage && <p>{errorMessage}</p>}
        {errorDetail && <code>{errorDetail}</code>}
      </div>
    </div>}
    <ul>
      <li>CPU · {sample.cpu} {sample.cores ? ' × '+sample.cores : ''} {sample.cpu_percent!=null && ' · '+sample.cpu_percent+'%'}</li>
      {sample.ram_total_gb!=null && <li>RAM · {sample.ram_total_gb} GB {sample.ram_percent!=null && ' · '+sample.ram_percent+'%'}</li>}
      {sample.gpus.map(g=><li key={g.index}>GPU {g.index} · {g.name}
        {g.memory_total_mb!=null && <small>{t('顯存','VRAM')} · {g.memory_used_mb??'—'} / {g.memory_total_mb} MiB
          {g.utilization!=null && ' · '+g.utilization+'%'}{g.temperature_c!=null && ' · '+g.temperature_c+' °C'}</small>}
      </li>)}
      {!sample.gpus.length && !errorMessage && <li>{t('未取得 NVIDIA 顯卡資訊','NVIDIA GPU data unavailable')}</li>}
    </ul>
  </section>;
}

type Provider='lmstudio'|'ollama'|'comfyui'|'vllm'|'llamacpp';
type Startable='lmstudio'|'ollama';
const STARTABLE:Provider[]=['lmstudio','ollama'];
const squash=(text:string)=>text.toLowerCase().replace(/\.(gguf|safetensors)$/,'').replace(/[^a-z0-9]+/g,'');

/** Map a model seen on disk to the id the runtime reports once it is online. */
export function matchLiveModel(node:Node, provider:Provider, name:string):string|undefined {
  const live=(node.model_catalog||[]).filter(m=>m.runtime===provider);
  const exact=live.find(m=>m.name===name || m.id===provider+':'+name);
  if (exact) return exact.id;
  // LM Studio keys come from the file or folder name without the quantization, e.g.
  // "qwen3.5-4b" for unsloth/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_S.gguf. Match whole names only,
  // so a different model that merely shares a prefix is never loaded.
  const parts=name.split('/');
  const file=(parts.pop() || '').replace(/\.(gguf|safetensors)$/i,'');
  const names=new Set([file, file.replace(/[-_.](i?q\d\w*|f16|bf16|f32|fp16)$/i,''), ...parts.slice(-1).map(p=>p.replace(/[-_]gguf$/i,''))].map(squash).filter(Boolean));
  const found=live.filter(m=>names.has(squash(m.name)) || names.has(squash(m.name.replace(/^text-embedding-/,''))));
  return found.length===1 ? found[0].id : undefined;
}

const wait=(ms:number)=>new Promise(resolve=>setTimeout(resolve,ms));

export function RuntimeModels({node,busy,onAction}:{node:Node;busy:boolean;onAction:(id:string,action:'load'|'unload')=>void}) {
  const {t,translateApiText}=useI18n();
  const [starting,setStarting]=useState<string>();
  const [notice,setNotice]=useState('');
  const canStart=!!node.connection_host && !!node.metrics.ssh_remembered && !!node.metrics.ssh_online;
  async function startAndLoad(provider:Startable, engine:string, name:string) {
    const key=provider+':'+name;
    setStarting(key); setNotice(t(`正在透過 SSH 啟動 ${engine}…`,`Starting ${engine} over SSH…`));
    try {
      await api('/connections/ssh/start-runtime','POST',{ip:node.connection_host,provider});
      setNotice(t(`正在等待 ${engine} 上線…`,`Waiting for ${engine}…`));
      for (let i=0;i<30;i++) {
        await wait(2000);
        const current=(await api<Node[]>('/nodes')).find(n=>n.id===node.id);
        const runtime=current?.metrics[provider];
        if (!current || runtime?.status!=='online' || runtime.loaded_models_status!=='online'
          || !current.capabilities.includes(provider+'.model_control')) continue;
        const id=matchLiveModel(current,provider,name);
        if (!id) {
          setNotice(t(`${engine} 已啟動，但找不到對應的模型，請從清單選擇後載入。`,`${engine} is online, but this model was not matched. Pick it from the list.`));
          return;
        }
        setNotice('');
        onAction(id,'load');
        return;
      }
      setNotice(t(`${engine} 已啟動但尚未回應，請稍後再試。`,`${engine} started but is not responding yet. Try again shortly.`));
    } catch (e) {
      setNotice(e instanceof Error ? translateApiText(e.message) : t('啟動失敗','Start failed'));
    } finally {setStarting(undefined);}
  }
  const rows = (['lmstudio','ollama','comfyui','vllm','llamacpp'] as const).flatMap(provider=>{
    const engine={lmstudio:'LM Studio',ollama:'Ollama',comfyui:'ComfyUI',vllm:'vLLM',llamacpp:'llama.cpp'}[provider];
    const online=node.status!=='offline' && node.metrics[provider]?.status==='online';
    const disk=provider==='lmstudio'?node.metrics.lmstudio_snapshot?.names:node.metrics.ssh_inventory?.models[provider];
    const live=(node.model_catalog||[]).filter(m=>m.runtime===provider && !node.hidden_models?.includes(m.id));
    const names=online ? live.map(m=>m.name) : disk || [];
    const runtime=provider==='comfyui'?undefined:node.metrics[provider];
    return names.map((name,i)=>{
      const id=online ? live[i].id : provider+':'+name;
      const known=online && runtime?.loaded_models_status==='online';
      const loaded=known && !!runtime?.loaded_models?.some(m=>m.name===name);
      const startable=!online && canStart && STARTABLE.includes(provider)
        && !(provider==='lmstudio' && /(^|\/)mmproj[^/]*$/i.test(name));
      return {id,provider,engine,name,loaded,online,known,startable,controllable:known && node.capabilities.includes(provider+'.model_control')};
    });
  }).filter(r=>!node.hidden_models?.includes(r.id)).sort((a,b)=>Number(b.loaded)-Number(a.loaded)||Number(b.online)-Number(a.online));
  const loadedCount=rows.filter(r=>r.loaded).length;
  const disabled=busy||!!starting||node.maintenance||node.status!=='online';
  return <div className="gcc-device-workloads">
    <div className="gcc-vram-usage-title"><span>{t(`主機模型 · ${loadedCount} / ${rows.length} 已載入`,`Host models · ${loadedCount} / ${rows.length} loaded`)}</span>
      <code>{rows.filter(r=>r.online).length} {t('可用','available')}</code>
    </div>
    {notice && <p role="status" className="gcc-muted">{notice}</p>}
    {rows.length ? <ul className="gcc-host-models">{rows.map(({id,provider,name,engine,known,loaded,online,startable,controllable})=>{
      const title=loaded?t('卸載','Unload'):t('載入','Load');
      const status=starting===id?t('啟動服務中…','Starting service…')
        :!online?(startable?t(`服務未啟動 · 載入時自動啟動`,`Service stopped · starts on load`):t('上次偵測 · 服務未連線','Last scan · Offline'))
        :loaded?t('已載入','Loaded'):known?t('未載入','Not loaded'):t('可用','Available');
      return <li key={id} data-loaded={loaded}><div>
        <strong title={name}>{node.model_aliases?.[id] || name}</strong>
        <small>{engine} · {status}</small>
      </div>
      {controllable && <button type="button" className="gcc-button gcc-btn-sm"
        aria-label={title+' '+engine+' '+name} disabled={disabled}
        onClick={()=>onAction(id,loaded?'unload':'load')}>
        {loaded?<Eject size={14}/>:<DownloadSimple size={14}/>}{title}
      </button>}
      {startable && <button type="button" className="gcc-button gcc-btn-sm"
        aria-label={t('啟動並載入','Start and load')+' '+engine+' '+name} disabled={disabled}
        onClick={()=>void startAndLoad(provider as Startable,engine,name)}>
        <DownloadSimple size={14}/>{t('載入','Load')}
      </button>}</li>;
    })}</ul> : <p className="gcc-muted">{t('從「管理應用」讀取遠端模型。','Open Manage apps to scan models.')}</p>}
  </div>;
}
