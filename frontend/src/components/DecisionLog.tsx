import { CaretDown, ShieldCheck, SlidersHorizontal } from '@phosphor-icons/react';
import { type SchedulerDecisionItem } from '../api';
import { useI18n } from '../i18n';
import { Empty } from './ui';
import { actionBadgeClass, actionLabel } from './schedulerLabels';

/** Recent scheduler decisions, filterable by action. */
export function DecisionLog({ decisions, actionFilter, onFilter, onOpenJob }: {
  decisions: SchedulerDecisionItem[];
  actionFilter: string;
  onFilter: (action: string) => void;
  onOpenJob: (id: string) => void;
}) {
  const { t, formatTime } = useI18n();
  return (
    <details className="gcc-accordion">
      <summary>
        <span className="gcc-accordion-title"><ShieldCheck size={16} />{t('決策日誌', 'Decision Log')}</span>
        <span className="gcc-accordion-meta">{decisions.length} {t('筆', 'entries')}<CaretDown size={15} className="gcc-accordion-chevron" /></span>
      </summary>
      <div className="gcc-accordion-body">
    <article className="gcc-mcp-card">
      <div className="gcc-panel-head">
        <h2><ShieldCheck size={18} /> {t('決策日誌', 'Decision Log')}</h2>
        <div className="gcc-mcp-role-filter" role="group" aria-label={t('篩選決策類型', 'Filter decision actions')}>
          {['all', 'dispatch', 'yield', 'fallback', 'defer', 'reject'].map(act => (
            <button
              key={act}
              type="button"
              className={`gcc-button gcc-button--quiet gcc-btn-sm${actionFilter === act ? ' is-selected' : ''}`}
              onClick={() => onFilter(act)}
            >
              {act === 'all' ? t('全部', 'All') : actionLabel(act, t)}
            </button>
          ))}
        </div>
      </div>
      {decisions.length ? (
        <div className="gcc-desktop-table">
          <table className="gcc-bill-table">
            <thead>
              <tr>
                <th>{t('時間', 'Time')}</th>
                <th>{t('動作', 'Action')}</th>
                <th>{t('來源 / 任務', 'Source / Job')}</th>
                <th>{t('目標主機 / 分數', 'Host / Score')}</th>
                <th>{t('決策原因', 'Reason')}</th>
              </tr>
            </thead>
            <tbody>
              {decisions.map(d => (
                <tr key={d.id}>
                  <td><time dateTime={d.recorded_at}>{formatTime(d.recorded_at)}</time></td>
                  <td><span className={`gcc-sched-pill ${actionBadgeClass(d.action)}`}>{actionLabel(d.action, t)}</span></td>
                  <td>
                    <div><code>{d.source || '—'}</code>{d.sla_class && <small className="gcc-muted"> · {d.sla_class}</small>}</div>
                    {d.job_id ? (
                      <button type="button" className="gcc-job-link" onClick={() => onOpenJob(d.job_id!)}>
                        {d.job_name || d.job_id.slice(0, 8)}
                      </button>
                    ) : (
                      <span className="gcc-muted">{d.model || '—'}</span>
                    )}
                  </td>
                  <td>
                    <strong>{d.selected_node_name || '—'}</strong>
                    {d.score != null && <div className="gcc-muted">Score {d.score.toFixed(2)}</div>}
                  </td>
                  <td>{d.reason}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <Empty icon={<SlidersHorizontal size={24} />} title={t('尚無決策紀錄', 'No Decisions Yet')}>
          {t('任務提交與派送後，這裡會自動紀錄每次演算法決策。', 'Decisions will appear here automatically as jobs are submitted and routed.')}
        </Empty>
      )}
    </article>
      </div>
    </details>
  );
}
