import { useEffect, useState } from 'react';
import { Clock, DownloadSimple, Eject } from '@phosphor-icons/react';
import { modelDisplayName, type Job, type Node } from '../api';
import { useI18n } from '../i18n';

export function ModelActivity({job, node}: {job: Job; node: Node}) {
  const { t } = useI18n();
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, []);
  const waiting = job.status === 'queued';
  const unloading = job.parameters.model_action === 'unload';
  const Icon = waiting ? Clock : unloading ? Eject : DownloadSimple;
  const label = job.status === 'cancelling' ? t('取消中', 'Cancelling')
    : job.status === 'unknown' ? t('狀態待確認', 'Unconfirmed')
    : waiting ? t('排隊中', 'Queued')
    : unloading ? t('卸載中', 'Unloading') : t('載入中', 'Loading');
  const name = job.model === 'comfyui:*' ? t('全部 ComfyUI 模型', 'All ComfyUI models')
    : modelDisplayName(node, job.model, job.model.replace(/^[^:]+:/, ''));
  const elapsed = Math.max(0, Math.floor((now - Date.parse(job.started_at || job.created_at)) / 1000));
  return <span className="gcc-transfer" data-action={job.parameters.model_action} data-status={job.status}>
    <Icon size={16} weight="bold" aria-hidden="true"/>
    <strong>{label}</strong>
    <span className="gcc-transfer-name" title={name}>{name}</span>
    <span className="gcc-transfer-wave" aria-hidden="true"><i/><i/><i/><i/><i/></span>
    {Number.isFinite(elapsed) && <time aria-hidden="true">{Math.floor(elapsed / 60)}:{String(elapsed % 60).padStart(2,'0')}</time>}
  </span>;
}
