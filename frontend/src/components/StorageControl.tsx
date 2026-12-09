import {useCallback, useEffect, useRef, useState} from 'react';
import {ArrowClockwise, ArrowRight, Cube, HardDrive, MagnifyingGlass, Trash, X} from '@phosphor-icons/react';
import {api, type Job, type ModelStorage, type Node, type StorageEntry} from '../api';
import {inferModelCategory, modelCategoryLabel, MODEL_CATEGORIES} from '../modelCategory';
import {useI18n} from '../i18n';
import {assessNodeDisk, formatDiskSize, volumeDiskLevel} from './diskStatus';
import {Badge} from './ui';
import './storage.css';

const occupied = (entry:StorageEntry) => entry.allocated_bytes ?? entry.size_bytes;
const bytes = formatDiskSize;
const storageCategory = (entry:StorageEntry) => entry.provider==='comfyui' ? null : inferModelCategory(entry.name);
// A short name for a mount point: its last path segment (e.g. /home/z890/mount_temp → mount_temp).
const volumeLabel = (mount:string) => mount.replace(/[\\/]+$/, '').split(/[\\/]/).pop() || mount;
const providerName = (provider:string) => ({lmstudio:'LM Studio',ollama:'Ollama',comfyui:'ComfyUI'}[provider] || provider);

export function StorageControl({node, jobs, onUnlockHost, summary=false}:{node:Node; jobs:Job[]; onUnlockHost?:(node:Node)=>void; summary?:boolean}) {
  const {t} = useI18n();
  const [open,setOpen] = useState(false);
  const m = node.metrics;
  const diskStatus = assessNodeDisk(node);
  // System volume first, then the rest by mount point.
  const volumes = [...(m.disk_volumes || [])].filter(vol=>vol && typeof vol.mount==='string')
    .sort((a,b)=>Number(!!b.is_system)-Number(!!a.is_system) || a.mount.localeCompare(b.mount));
  const toneClass = diskStatus.level === 'critical' ? ' is-critical' : diskStatus.level === 'warning' ? ' is-high' : '';
  const freeLabel = m.disk_free_bytes != null
    ? t(`剩 ${bytes(m.disk_free_bytes)}`, `${bytes(m.disk_free_bytes)} free`)
    : null;
  return <>
    <button type="button" className={summary ? `gcc-host-resource gcc-storage-summary${toneClass}` : `gcc-host-vital-chip is-disk gcc-storage-trigger${toneClass}`} onClick={()=>setOpen(true)}
      aria-label={t('開啟磁碟與模型儲存空間', 'Open disk and model storage')}
      title={t('查看磁碟容量、掛載分割區與模型檔案', 'View disk capacity, mounted volumes, and model files')}>
      {summary ? <>
        <span className="gcc-resource-heading">
          <span>
            <HardDrive size={15}/>
            {volumes.length > 1 ? t(`磁碟 · ${volumes.length} 個分割區`, `Disks · ${volumes.length} volumes`) : t('系統磁碟', 'System Disk')}
            {diskStatus.level === 'critical' && <span className="gcc-disk-state-pill is-critical">{t('空間危急', 'Critical')}</span>}
            {diskStatus.level === 'warning' && <span className="gcc-disk-state-pill is-warning">{t('空間偏低', 'Low')}</span>}
          </span>
          <span className="gcc-resource-link" aria-hidden="true"><ArrowRight size={17}/></span>
        </span>
        {volumes.length > 1 ? <span className="gcc-disk-volume-list">
          {volumes.map(vol=>{
            const level=volumeDiskLevel(vol.percent, vol.free_bytes);
            const pct=vol.percent != null && Number.isFinite(vol.percent) ? vol.percent : null;
            return <span key={vol.mount} className={`gcc-disk-volume-row${level==='critical' ? ' is-critical' : level==='warning' ? ' is-high' : ''}`}
              title={`${vol.mount}${vol.device ? ` (${vol.device})` : ''} · ${bytes(vol.used_bytes)} / ${bytes(vol.total_bytes)}`}>
              <span className="gcc-disk-volume-name">{vol.is_system ? t('系統', 'System') : volumeLabel(vol.mount)}</span>
              <span className="gcc-resource-track" aria-hidden="true"><span style={{transform:`scaleX(${Math.max(0,Math.min(100,pct ?? 0))/100})`}}/></span>
              <strong>{pct == null ? '—' : `${Math.round(pct)}%`}</strong>
              <span className="gcc-disk-volume-free">{t(`剩 ${bytes(vol.free_bytes)}`, `${bytes(vol.free_bytes)} free`)}</span>
            </span>;
          })}
        </span> : <>
          <span className="gcc-resource-reading">
            <strong>{m.disk_percent == null ? '—' : `${Math.round(m.disk_percent)}%`}</strong>
            <span>{freeLabel ? `${freeLabel} · ` : ''}{bytes(m.disk_used_bytes)} / {bytes(m.disk_total_bytes)}</span>
          </span>
          <span className="gcc-resource-track" aria-hidden="true"><span style={{transform:`scaleX(${Math.max(0,Math.min(100,m.disk_percent ?? 0))/100})`}}/></span>
        </>}
      </> : <>
        <HardDrive size={15}/><span>{t('系統磁碟', 'System Disk')}</span>
        <strong>{m.disk_percent == null ? '—' : `${Math.round(m.disk_percent)}%`}</strong>
        <span>{freeLabel ? `${freeLabel} · ` : ''}{bytes(m.disk_used_bytes)} / {bytes(m.disk_total_bytes)}</span>
      </>}
    </button>
    {open && <StorageDialog node={node} jobs={jobs} onClose={()=>setOpen(false)} onUnlockHost={onUnlockHost}/>}
  </>;
}

function StorageDialog({node,jobs,onClose,onUnlockHost}:{node:Node;jobs:Job[];onClose:()=>void;onUnlockHost?:(node:Node)=>void}) {
  const {t} = useI18n();
  const ref = useRef<HTMLDialogElement>(null);
  const confirmRef = useRef<HTMLDivElement>(null);
  const [data,setData] = useState<ModelStorage|null>(null);
  const [loading,setLoading] = useState(false);
  const [error,setError] = useState('');
  const [search,setSearch] = useState('');
  const [provider,setProvider] = useState('all');
  const [category,setCategory] = useState('all');
  const [selected,setSelected] = useState<StorageEntry|null>(null);
  const [submitting,setSubmitting] = useState(false);
  const [operation,setOperation] = useState<Job|null>(null);
  const [trackingError,setTrackingError] = useState('');
  const refresh = useCallback(async()=>{
    setLoading(true); setError('');
    try {setData(await api<ModelStorage>(`/nodes/${encodeURIComponent(node.id)}/storage`, 'GET', undefined, 35000));}
    catch (e) {setError(e instanceof Error ? e.message : String(e));}
    finally {setLoading(false);}
  },[node.id]);
  useEffect(()=>{ref.current?.showModal(); void refresh();},[refresh]);
  useEffect(()=>{if(selected) {confirmRef.current?.scrollIntoView({block:'nearest'}); confirmRef.current?.focus();}},[selected?.id]);
  useEffect(()=>{
    if (!operation || !['queued','running','cancelling','unknown'].includes(operation.status)) return;
    let disposed=false;
    const timer=window.setInterval(()=>{
      api<Job>(`/jobs/${operation.id}`).then(job=>{
        if (disposed) return;
        setOperation(job); setTrackingError('');
        if (job.status==='completed') {setSelected(null); void refresh();}
      }).catch(e=>{if (!disposed) setTrackingError(e instanceof Error ? e.message : String(e));});
    },2500);
    return ()=>{disposed=true; clearInterval(timer);};
  },[operation?.id,operation?.status,refresh]);
  useEffect(()=>{
    if (operation?.status !== 'completed') return;
    const timer=window.setTimeout(()=>void refresh(),6000);
    return ()=>clearTimeout(timer);
  },[operation?.id,operation?.status,refresh]);
  const hostBusy=jobs.some(j=>(j.node_id===node.id || j.parameters.target_node_id===node.id) && ['queued','running','cancelling','unknown'].includes(j.status));
  const pending=!!operation && ['queued','running','cancelling','unknown'].includes(operation.status);
  const locked=!!node.auth_required && !node.auth_unlocked;
  const blocked=hostBusy || pending || submitting || loading || node.status!=='online' || node.maintenance || locked || node.mode==='demo';
  const disk=data?.disk || node.metrics;
  const reserved=disk.disk_total_bytes != null && disk.disk_used_bytes != null && disk.disk_free_bytes != null
    ? Math.max(0,disk.disk_total_bytes-disk.disk_used_bytes-disk.disk_free_bytes) : 0;
  const providerEntries=(data?.entries || []).filter(e=>provider==='all' || e.provider===provider);
  const categories=MODEL_CATEGORIES.filter(key=>providerEntries.some(entry=>storageCategory(entry)===key));
  const effectiveCategory=categories.some(key=>key===category) ? category : 'all';
  const entries=providerEntries.filter(e=>(effectiveCategory==='all' || storageCategory(e)===effectiveCategory) && `${e.name} ${e.provider} ${e.path || ''}`.toLowerCase().includes(search.toLowerCase()));
  const total=(data?.entries || []).reduce((sum,e)=>sum+(occupied(e) || 0),0);
  const remove=async()=>{
    if (!selected || blocked) return;
    setSubmitting(true);setError('');
    try {
      const job=await api<Job>(`/nodes/${encodeURIComponent(node.id)}/storage/deletions`, 'POST', {entry_id:selected.id},35000);
      setOperation(job);setSelected(null);
    } catch(e) {setError(e instanceof Error ? e.message : String(e));}
    finally {setSubmitting(false);}
  };
  const diskTotal=disk.disk_total_bytes;
  const usedRatio=diskTotal && disk.disk_used_bytes != null ? Math.max(0,Math.min(100,100*disk.disk_used_bytes/diskTotal)) : 0;
  const reservedRatio=diskTotal ? Math.max(0,Math.min(100-usedRatio,100*reserved/diskTotal)) : 0;
  const diskStatus=assessNodeDisk(node);
  const dialogTone=diskStatus.level==='critical' ? ' is-critical' : diskStatus.level==='warning' ? ' is-high' : '';
  const volumes=node.metrics.disk_volumes || [];
  const providers=Array.from(new Set((data?.entries || []).map(entry=>entry.provider)));
  return <dialog ref={ref} className="gcc-dialog gcc-storage-dialog" aria-labelledby="storage-title" onCancel={onClose} onClose={onClose}>
    <header className="gcc-storage-header">
      <span className="gcc-storage-symbol" aria-hidden="true"><HardDrive size={23}/></span>
      <div><h2 id="storage-title">{t('磁碟與模型儲存空間', 'Disk & model storage')}</h2><p>{node.name}{node.mode==='demo' ? t(' · 模擬設備', ' · Simulated') : ''}</p></div>
      <button type="button" className="gcc-icon-button" onClick={onClose} aria-label={t('關閉', 'Close')}><X size={20}/></button>
    </header>
    <div className="gcc-storage-body">
      <section className="gcc-storage-overview" aria-label={t('磁碟容量摘要','Disk capacity summary')}>
        <div className="gcc-storage-overview-head">
          <div><p>{t('系統磁碟總容量', 'System disk capacity')}</p><strong>{bytes(diskTotal)}</strong></div>
          <div className={`gcc-storage-utilization${dialogTone}`}><strong>{node.metrics.disk_percent == null ? '—' : `${Math.round(node.metrics.disk_percent)}%`}</strong><span>{t('使用率','Used')}</span></div>
        </div>
        <div className="gcc-storage-volume-bar" aria-hidden="true"><span className={`is-used${dialogTone}`} style={{width:`${usedRatio}%`}}/><span className="is-reserved" style={{width:`${reservedRatio}%`}}/></div>
        <dl className="gcc-storage-capacity">
          <div><dt><i className="is-used"/>{t('已使用', 'Used')}</dt><dd>{bytes(disk.disk_used_bytes)}</dd></div>
          <div><dt><i className="is-free"/>{t('可用空間', 'Available')}</dt><dd>{bytes(disk.disk_free_bytes)}</dd></div>
          {reserved > 1024**3 && <div><dt><i className="is-reserved"/>{t('檔案系統保留', 'Filesystem reserved')}</dt><dd>{bytes(reserved)}</dd></div>}
          {node.metrics.disk_inode_percent != null && <div><dt><i className="is-reserved"/>Inode</dt><dd>{node.metrics.disk_inode_percent.toFixed(1)}%</dd></div>}
        </dl>
        {diskStatus.level === 'critical' && (
          <p className="gcc-storage-error" role="alert" style={{marginTop:14,marginBottom:0}}>
            {t('系統磁碟空間已達危急水位（可能導致主機卡死）。排程保護已暫緩新推論，但您仍可立即在此刪除不再使用的模型以釋放空間。', 'System disk is critically full (risk of host freeze). New inference is deferred by disk guard, while model deletion remains enabled to reclaim space.')}
          </p>
        )}
        {diskStatus.level === 'warning' && (
          <p className="gcc-storage-notice" role="status" style={{marginTop:14,marginBottom:0}}>
            {t('系統磁碟空間偏低，建議提早清理不再使用的模型檔案或系統暫存。', 'System disk space is running low. Consider removing unused models or temporary caches proactively.')}
          </p>
        )}
        {volumes.length > 1 && (
          <div className="gcc-storage-volumes">
            <p className="gcc-storage-volumes-title">{t('所有掛載磁碟分割區', 'All mounted volumes')}</p>
            <div className="gcc-storage-volumes-grid">
              {volumes.map(vol => {
                const vLevel = volumeDiskLevel(vol.percent, vol.free_bytes);
                const vTone = vLevel === 'critical' ? ' is-critical' : vLevel === 'warning' ? ' is-high' : '';
                return <div key={vol.mount} className={`gcc-storage-vol-card${vTone}`}>
                  <div className="gcc-storage-vol-head">
                    <code title={vol.device || vol.mount}>{vol.mount}</code>
                    <strong>{vol.percent != null ? `${Math.round(vol.percent)}%` : '—'}</strong>
                  </div>
                  <div className="gcc-storage-vol-bar" aria-hidden="true"><span style={{width:`${Math.max(0,Math.min(100,vol.percent ?? 0))}%`}}/></div>
                  <div className="gcc-storage-vol-meta">
                    <span>{t('剩餘', 'Free')} {bytes(vol.free_bytes)}</span>
                    <span>{bytes(vol.used_bytes)} / {bytes(vol.total_bytes)}</span>
                  </div>
                </div>;
              })}
            </div>
          </div>
        )}
      </section>
      <section className="gcc-storage-models" aria-labelledby="storage-models-title">
        <div className="gcc-storage-section-head"><div><h3 id="storage-models-title">{t('模型檔案','Model files')}<span>{data?.entries.length ?? '—'}</span></h3><p>{t('查看每個模型的磁碟佔用，清理不再使用的檔案。','Review model sizes and remove files you no longer need.')}</p></div>
          <div className="gcc-storage-model-total"><strong>{bytes(data ? total : undefined)}</strong><span>{t('已列出模型合計','Listed models total')}</span></div>
        </div>
        <div className="gcc-storage-notices">
          {locked && <button type="button" className="gcc-button" onClick={()=>onUnlockHost?.(node)} disabled={!onUnlockHost}>{t('解鎖主機以刪除模型', 'Unlock host to delete models')}</button>}
          {node.maintenance && <p className="gcc-storage-notice" role="status">{t('主機目前停止接單，請先恢復接單再執行刪除。', 'Host scheduling is paused. Resume the host before deleting models.')}</p>}
          {node.status==='offline' && <p className="gcc-storage-notice" role="status">{t('主機離線，無法執行刪除。', 'Host is offline; deletion is unavailable.')}</p>}
          {hostBusy && <p className="gcc-storage-notice" role="status">{t('主機仍有工作，完成後才能刪除。', 'Wait for host jobs to finish before deleting.')}</p>}
          {error && <p role="alert" className="gcc-storage-error">{error}</p>}
          {trackingError && <p role="alert" className="gcc-storage-error">{trackingError}</p>}
          {operation && <div className="gcc-storage-operation" role="status"><span>{operation.name}</span><Badge value={operation.status}/>{operation.error && <p>{operation.error}</p>}{operation.status==='completed' && <span>{t('已刪除，容量同步中。', 'Deleted; refreshing capacity.')}</span>}</div>}
          {data?.warnings.map((warning,i)=><p className="gcc-storage-notice" key={i}>{warning}</p>)}
        </div>
        <div className="gcc-storage-toolbar"><label><MagnifyingGlass size={17}/><input type="search" value={search} onChange={e=>setSearch(e.target.value)} placeholder={t('搜尋模型名稱或檔案路徑', 'Search model names or file paths')} aria-label={t('搜尋模型', 'Search models')}/></label>
          <button type="button" className="gcc-button" disabled={loading || submitting} onClick={()=>void refresh()}><ArrowClockwise size={16} className={loading ? 'gcc-spin' : undefined}/>{loading ? t('讀取中…','Loading…') : t('重新整理','Refresh')}</button></div>
        <div className="gcc-storage-filters" role="group" aria-label={t('依模型服務篩選','Filter by model service')}>
          {['all',...providers].map(item=><button type="button" key={item} aria-pressed={provider===item} onClick={()=>{setProvider(item);setCategory('all');}}>{item==='all' ? t('全部','All files') : providerName(item)}<span>{item==='all' ? data?.entries.length ?? 0 : data?.entries.filter(entry=>entry.provider===item).length}</span></button>)}
        </div>
        {categories.length > 0 && <div className="gcc-storage-categories" role="group" aria-label={t('依 LM 模型用途分類','Filter LM models by category')}>
          <span>{t('LM 模型分類','LM categories')}</span>
          <button type="button" aria-pressed={effectiveCategory==='all'} onClick={()=>setCategory('all')}>{t('全部','All')}</button>
          {categories.map(key=><button type="button" key={key} aria-pressed={effectiveCategory===key} onClick={()=>setCategory(key)}>{modelCategoryLabel(key)}<span>{providerEntries.filter(entry=>storageCategory(entry)===key).length}</span></button>)}
        </div>}
        {selected && <div ref={confirmRef} tabIndex={-1} className="gcc-storage-confirm" role="region" aria-label={t('確認刪除模型', 'Confirm model deletion')}>
          <strong>{t('永久刪除此模型？', 'Permanently delete this model?')}</strong>
          <p>{selected.name} · {bytes(occupied(selected))}</p><code>{selected.path || selected.provider}</code>
          <p>{t('這會刪除磁碟上的模型檔案，無法復原。之後需重新下載才能使用。', 'This removes the model from disk and cannot be undone. Download it again to use it later.')}</p>
          <div><button type="button" className="gcc-button" disabled={submitting} onClick={()=>setSelected(null)}>{t('取消','Cancel')}</button>
          <button type="button" className="gcc-button gcc-storage-delete" disabled={blocked} onClick={()=>void remove()}>{submitting ? t('提交中…','Submitting…') : t('確認永久刪除','Delete permanently')}</button></div>
        </div>}
        <div className="gcc-storage-list" aria-busy={loading}>
          <div className="gcc-storage-list-head" aria-hidden="true"><span>{t('模型 / 來源','Model / source')}</span><span>{t('磁碟佔用','Disk usage')}</span><span>{t('操作','Action')}</span></div>
          {loading && !data && <div className="gcc-storage-empty" role="status">{t('正在讀取模型檔案…','Reading model files…')}</div>}
          {entries.map(entry=><div className="gcc-storage-row" key={entry.id}>
            <div className="gcc-storage-model-info"><span className="gcc-storage-file-icon" aria-hidden="true"><Cube size={20}/></span><div>
              <strong title={entry.name}>{entry.name.split(/[\\/]/).pop() || entry.name}</strong>
              <div className="gcc-storage-file-meta"><span>{providerName(entry.provider)}</span>{storageCategory(entry) && <span className="gcc-storage-category-tag">{modelCategoryLabel(storageCategory(entry)!)}</span>}<span>{entry.kind==='ollama' ? t('可能共用檔案','May share files') : entry.on_system_disk ? t('系統磁碟','System disk') : t('其他分割區','Other volume')}</span></div>
              {(entry.path || entry.delete_reason) && <details className="gcc-storage-file-details"><summary>{t('檔案資訊','File info')}</summary>{entry.path && <code>{entry.path}</code>}{!entry.deletable && entry.delete_reason && <p>{entry.delete_reason}</p>}</details>}
            </div></div>
            <b>{bytes(occupied(entry))}</b><button type="button" className="gcc-button gcc-storage-delete" disabled={blocked || !entry.deletable} onClick={()=>setSelected(entry)} title={entry.delete_reason || undefined} aria-label={t(`刪除 ${entry.name}`, `Delete ${entry.name}`)}><Trash size={16}/><span>{t('刪除','Delete')}</span></button>
          </div>)}
          {!entries.length && !loading && <div className="gcc-storage-empty">{t(search ? '找不到符合的模型。' : '沒有可列出的模型檔案。', search ? 'No models match your search.' : 'No model files to display.')}</div>}
        </div>
      </section>
      <details className="gcc-storage-footnote"><summary>{t('容量計算與掃描範圍','About capacity and scanned folders')}</summary>
        <p>{t('掃描 LM Studio 設定的模型目錄及 ComfyUI 模型目錄。模型可能位於其他分割區；Ollama 可能共用檔案，因此模型合計不代表可釋放的空間。','Scans configured LM Studio and ComfyUI model folders. Models may use other volumes; Ollama may share files, so the listed total does not equal reclaimable space.')}</p>
        {reserved > 1024**3 && <p>{t('檔案系統保留空間不供一般使用者使用；使用率依一般使用者可用容量計算。','Filesystem reserved space is unavailable to regular users; usage percentage reflects space available to regular users.')}</p>}
      </details>
    </div>
  </dialog>;
}
