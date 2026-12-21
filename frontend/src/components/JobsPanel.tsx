import { ArrowClockwise, CheckCircle, MagnifyingGlass, Stack, X } from '@phosphor-icons/react';
import { isLlmModel, splitModelRef, type Job } from '../api';
import { useI18n } from '../i18n';
import { Badge, Empty, UsageBar } from './ui';

function isComfyImageJob(job: Job): boolean {
  return !job.parameters.model_action && (
    job.model.startsWith('comfyui:')
    || job.model.startsWith('dkol:')
    || job.parameters.task_type === 'image_generate'
    || job.parameters.task_type === 'comfy_workflow'
  );
}

function formatJobModel(model: string): string {
  if (model.startsWith('dkol:')) return `Digital KOL · ${model.slice(5)}`;
  const { runtime, name } = splitModelRef(model);
  if (runtime === 'comfyui') {
    return `ComfyUI · ${name}`;
  }
  if (isLlmModel(model)) {
    return name;
  }
  return model;
}

export function Progress({ job }: { job: Job }) {
  const { t } = useI18n();
  if (job.parameters.model_action) {
    return <span className="gcc-progress-value">{
      job.status === 'completed' ? t('操作已完成', 'Completed')
        : job.status === 'running' ? (job.parameters.model_action === 'delete' ? t('刪除中', 'Deleting') : job.parameters.model_action === 'load' ? t('載入中', 'Loading') : t('卸載中', 'Unloading'))
        : job.status === 'queued' ? t('等待派送', 'Queued')
        : job.status === 'unknown' ? t('狀態待確認', 'Unconfirmed')
        : job.status === 'failed' ? t('操作失敗', 'Failed')
        : t('已取消', 'Cancelled')
    }</span>;
  }
  if (isComfyImageJob(job)) {
    if (job.status === 'completed') {
      const resultImages = Array.isArray(job.result?.images) ? job.result.images.length : null;
      const count = resultImages ?? job.runtime_state.image_count ?? null;
      return (
        <span className="gcc-progress-value">
          <CheckCircle size={15} />
          {typeof count === 'number' && count > 0
            ? t(`${count} 張圖`, `${count} ${count === 1 ? 'image' : 'images'}`)
            : t('已完成', 'Completed')}
        </span>
      );
    }
    if (job.status === 'running') {
      return (
        <span className="gcc-progress-value">
          {job.model.startsWith('dkol:') ? `${job.runtime_state.message || t('生圖執行中', 'Generating images')} · ${Math.round(job.progress)}%` : job.runtime_state.phase === 'preparing'
            ? t('準備工作流', 'Preparing workflow')
            : t('ComfyUI 生成中', 'Generating in ComfyUI')}
        </span>
      );
    }
    return <span className="gcc-muted">{job.status === 'queued' ? t('等待派送', 'Pending dispatch') : job.status === 'cancelled' ? t('已停止', 'Stopped') : job.status === 'cancelling' ? t('等待確認停止', 'Stopping…') : job.status === 'unknown' ? t('狀態待確認', 'Unconfirmed') : job.status === 'failed' ? t('執行失敗', 'Failed') : '—'}</span>;
  }
  if (isLlmModel(job.model)) {
    // The status column already says completed: show only the output size here.
    if (job.status === 'completed') return <span className="gcc-progress-value">{job.runtime_state.tokens_generated==null ? '—' : <>{job.runtime_state.tokens_generated}<small>tokens</small></>}</span>;
    if (job.status === 'running') return <span className="gcc-progress-value">{job.runtime_state.phase === 'loading' ? t('載入模型', 'Loading model') : t(`生成中 · ${job.runtime_state.chunks_received ?? 0} 片段`, `Generating · ${job.runtime_state.chunks_received ?? 0} chunks`)}</span>;
    return <span className="gcc-muted">{job.status === 'queued' ? t('等待派送', 'Pending dispatch') : job.status === 'cancelled' ? t('已停止', 'Stopped') : job.status === 'cancelling' ? t('等待確認停止', 'Stopping…') : '—'}</span>;
  }
  return <div className="gcc-demo-progress"><UsageBar value={job.progress} label={t(`${job.name} 模擬進度`, `${job.name} simulated progress`)} /><span>{Math.round(job.progress)}%</span></div>;
}

export function JobsPanel({ jobs, filter, query, setFilter, setQuery, onOpen, compact = false, onAll, onCreate }: {
  jobs: Job[]; filter: string; query: string; setFilter: (value: string) => void; setQuery: (value: string) => void;
  onOpen: (id: string) => void; compact?: boolean; onAll: () => void; onCreate: () => void;
}) {
  const { t, statusLabel, formatTime, formatClock } = useI18n();
  const filtered = jobs.filter(j => (filter === 'all' || j.status === filter) && `${j.name} ${j.source} ${j.model} ${j.id}`.toLowerCase().includes(query.toLowerCase()));
  const visible = filtered.slice(0, compact ? 5 : 100);
  const showTools = !compact && jobs.length > 0;
  return <section className="gcc-panel gcc-jobs" aria-labelledby="jobs-title">{/* On the jobs page the tab names this list and its footer gives the count, so only the overview's compact copy shows a header. */}
    {compact
      ? <div className="gcc-panel-head"><h2 id="jobs-title">{t('最近任務', 'Recent Jobs')}</h2>{jobs.length > 0 && <button className="gcc-button gcc-button--quiet gcc-btn-sm" onClick={onAll}>{t('查看全部', 'View All')}</button>}</div>
      : <h2 id="jobs-title" className="gcc-sr-only">{t('任務紀錄', 'Job History')}</h2>}
    {showTools && <div className="gcc-table-tools"><label className="gcc-search"><span className="sr-only">{t('搜尋任務', 'Search jobs')}</span><MagnifyingGlass size={18} /><input value={query} onChange={e => setQuery(e.target.value)} placeholder={t('搜尋名稱、來源或模型', 'Search by name, source, or model')} />{query && <button aria-label={t('清除搜尋', 'Clear search')} className="gcc-icon-button" onClick={() => setQuery('')}><X size={16} /></button>}</label><label className="gcc-filter"><span className="sr-only">{t('篩選任務狀態', 'Filter job status')}</span><select value={filter} onChange={e => setFilter(e.target.value)}><option value="all">{t('所有狀態', 'All Statuses')}</option>{['queued', 'running', 'completed', 'cancelled', 'failed', 'unknown', 'cancelling'].map(s => <option key={s} value={s}>{statusLabel(s)}</option>)}</select></label></div>}
    {visible.length ? <>
      <div className="gcc-desktop-table"><table><thead><tr><th>{t('任務', 'Job')}</th><th>{t('來源 / 模型', 'Source / Model')}</th><th>{t('狀態', 'Status')}</th><th>{t('進度', 'Progress')}</th><th>{t('建立時間', 'Created')}</th></tr></thead><tbody>{visible.map(job => <tr key={job.id}><td><button className="gcc-job-link" onClick={() => onOpen(job.id)}>{job.name}</button><span className="gcc-job-id">{job.id.slice(0, 8)}</span></td><td><span className="gcc-source">{job.source}</span><span className="gcc-model-name">{formatJobModel(job.model)}</span></td><td><Badge value={job.status} /></td><td><Progress job={job} /></td><td><time className="gcc-time" dateTime={job.created_at} title={formatTime(job.created_at)}>{formatClock(job.created_at)}</time></td></tr>)}</tbody></table></div>
      <div className="gcc-mobile-jobs">{visible.map(job => <article className="gcc-mobile-job" key={job.id}><div><button className="gcc-job-link" onClick={() => onOpen(job.id)}>{job.name}</button><Badge value={job.status} /></div><p>{job.source}<span>{formatJobModel(job.model)}</span></p><div><Progress job={job} /><time dateTime={job.created_at}>{formatClock(job.created_at)}</time></div></article>)}</div>
    </> : compact && !jobs.length ? <div className="gcc-empty-inline"><div className="gcc-empty-inline-copy"><span aria-hidden="true"><Stack size={17} /></span><div><p>{t('尚無推論任務', 'No inference jobs yet')}</p></div></div></div> : <Empty icon={jobs.length ? <MagnifyingGlass size={28} /> : <Stack size={28} />} title={jobs.length ? t('無符合任務', 'No matching jobs') : t('尚無推論任務', 'No jobs yet')} action={jobs.length ? <button className="gcc-button" onClick={() => { setQuery(''); setFilter('all'); }}><ArrowClockwise size={16} />{t('清除篩選', 'Clear')}</button> : <button className="gcc-button gcc-button--primary" onClick={onCreate}>{t('新增任務', 'New Job')}</button>}>{jobs.length ? t('請調整搜尋或篩選條件。', 'Adjust search or filter.') : t('選擇模型即可開始推論。', 'Pick a model to start.')}</Empty>}
    {!!visible.length && !compact && <div className="gcc-table-footer"><span>{t(`顯示 ${visible.length} / ${filtered.length} 筆`, `Showing ${visible.length} of ${filtered.length}`)}</span></div>}
  </section>;
}
