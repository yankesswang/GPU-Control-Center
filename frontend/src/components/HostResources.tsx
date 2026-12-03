import {Cpu, Database} from '@phosphor-icons/react';
import type {Job, Node} from '../api';
import {useI18n} from '../i18n';
import {StorageControl} from './StorageControl';
import './host-resources.css';

export function HostResources({node,jobs,onUnlockHost}:{node:Node;jobs:Job[];onUnlockHost?:(node:Node)=>void}) {
  const {t}=useI18n();
  const resources=[
    {label:'CPU', icon:Cpu, value:node.metrics.cpu_percent, detail:''},
    {label:'RAM', icon:Database, value:node.metrics.ram_percent,
      detail:node.metrics.ram_total_gb ? t(`總容量 ${node.metrics.ram_total_gb} GB`, `${node.metrics.ram_total_gb} GB total`) : ''},
  ];
  return <div className="gcc-host-resources" aria-label={t('主機資源用量','Host resource usage')}>
    {resources.map(({label,icon:Icon,value,detail})=>{
      const known=value != null && Number.isFinite(value);
      return <div className={`gcc-host-resource${known && value>=85 ? ' is-high' : ''}`} key={label}>
        <span className="gcc-resource-heading"><span><Icon size={15}/>{label}</span></span>
        <span className="gcc-resource-reading"><strong>{known ? `${Math.round(value)}%` : '—'}</strong>{detail && <span>{detail}</span>}</span>
        <span className="gcc-resource-track" aria-hidden="true"><span style={{transform:`scaleX(${known ? Math.max(0,Math.min(100,value))/100 : 0})`}}/></span>
      </div>;
    })}
    <StorageControl summary node={node} jobs={jobs} onUnlockHost={onUnlockHost}/>
  </div>;
}
