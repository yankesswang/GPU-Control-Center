import {HardwareSummary, RuntimeModels} from './RemoteInventory';
import type {ModelActionHandler} from './ModelControls';
import {useState} from 'react';
import type {Node} from '../api';
import {useI18n} from '../i18n';
import {SshSetup} from './SshSetup';

export function RemoteModels({node,scan=false,onAction,onAdded,busy=false}:{node:Node;scan?:boolean;onAction?:ModelActionHandler;onAdded?:()=>Promise<void>;busy?:boolean}) {
  const {t}=useI18n();
  const saved=node.metrics.lmstudio_snapshot;
  if (!node.connection_host) return null;
  const inventory=node.metrics.ssh_inventory;
  if(onAction && (inventory || saved || node.model_catalog?.length)) return <>
    {inventory && <>
      <HardwareSummary sample={inventory.hardware} at={inventory.hardware_at ?? inventory.at} error={inventory.hardware_error}/>
      <section className="gcc-snapshot"><strong>{t('已偵測應用','Detected apps')}</strong>
        <small>{inventory.apps.join('　') || t('未偵測到支援的應用','No supported apps detected')}</small></section>
    </>}
    <RuntimeModels node={node} busy={busy} onAction={(id,action)=>onAction(node,id,action)}/>
  </>;
  const online=node.metrics.lmstudio?.status==='online' && node.status!=='offline';
  const live=(node.model_catalog || []).filter(m=>m.runtime==='lmstudio').map(m=>m.name);
  const names=online ? live : saved?.names;
  return <section className="gcc-snapshot">
    <div>
      <strong>LM Studio　{names ? t(`${names.length} 個模型`,`${names.length} models`) : t('尚未讀取模型','Not scanned')}</strong>
      {scan && <RemoteApps name={node.name} ip={node.connection_host} onAdded={onAdded}/>}
    </div>
    {!online && <small>{saved ? t('服務未連線，顯示上次清單','Offline　last inventory')+'　'+saved.source+'　'+new Date(saved.at).toLocaleString()
      : t('請從「管理應用」登入 SSH，讀取遠端模型目錄。','Sign in via Manage apps to read the remote model directory.')}</small>}
    {names && <ul>{names.map((m,i)=><li key={i}>{m}</li>)}</ul>}
  </section>;
}

export function RemoteApps({name,ip,onAdded}:{name:string;ip:string;onAdded?:()=>Promise<void>}) {
  const {t} = useI18n();
  const [open,setOpen] = useState(false);
  return <>
    <button className="gcc-button gcc-btn-sm" type="button" onClick={()=>setOpen(true)}>{t('管理應用','Manage apps')}</button>
    {open && <dialog className="gcc-app-dialog" aria-label={t('管理應用','Manage apps')}
      ref={el=>{if(el && !el.open) el.showModal();}} onCancel={()=>setOpen(false)}>
      <h3>{name}　{t('管理應用','Manage apps')}</h3>
      <p>{t('透過 SSH 偵測硬體、應用與模型。','Discover hardware, apps and models via SSH.')}</p>
      <SshSetup host={{name,ip}} onCancel={()=>setOpen(false)} onAdded={onAdded || (async()=>{})}/>
    </dialog>}
  </>;
}
