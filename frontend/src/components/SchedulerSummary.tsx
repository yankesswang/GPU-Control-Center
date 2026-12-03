import { DesktopTower, Lightning, Queue, SlidersHorizontal } from '@phosphor-icons/react';
import { type SchedulerPolicy, type SchedulerState } from '../api';
import { useI18n } from '../i18n';

/** Active mode, ready hosts, queue depth and tariff tier. */
export function SchedulerSummary({ state, draft }: { state: SchedulerState; draft: SchedulerPolicy }) {
  const { isZh, t } = useI18n();
  const presets = draft.presets || state.policy.presets;
  const activePresetMeta = presets?.[draft.mode];
  return (
    <div className="gcc-summary" aria-label={t('排程概況', 'Scheduler summary')}>
      <div className="gcc-stat gcc-stat--online gcc-stat--text is-highlighted">
        <span>
          <span className="gcc-stat-icon" aria-hidden="true"><SlidersHorizontal size={15} /></span>
          {t('排程模式', 'Active Mode')}
        </span>
        <div>
          <strong>{activePresetMeta ? (isZh ? activePresetMeta.label_zh.split('（')[0] : activePresetMeta.label_en.split(' (')[0]) : draft.mode}</strong>
          <span>{draft.mode}</span>
        </div>
      </div>
      <div className={`gcc-stat gcc-stat--running${state.cluster.ready_nodes > 0 ? ' is-highlighted' : ''}`}>
        <span>
          <span className="gcc-stat-icon" aria-hidden="true"><DesktopTower size={15} /></span>
          {t('可接單主機', 'Ready Hosts')}
        </span>
        <div>
          <strong>{state.cluster.ready_nodes}</strong>
          <span>/ {state.cluster.online_nodes} {t('在線', 'online')}</span>
        </div>
      </div>
      <div className={`gcc-stat gcc-stat--queued${state.cluster.queued_jobs > 0 ? ' is-highlighted' : ''}`}>
        <span>
          <span className="gcc-stat-icon" aria-hidden="true"><Queue size={15} /></span>
          {t('動態佇列', 'Queued Jobs')}
        </span>
        <div>
          <strong>{state.cluster.queued_jobs}</strong>
          <span>{state.cluster.active_services} {t('個來源服務', 'services')}</span>
        </div>
      </div>
      <div className="gcc-stat gcc-stat--completed gcc-stat--text">
        <span>
          <span className="gcc-stat-icon" aria-hidden="true"><Lightning size={15} /></span>
          {t('即時電價時段', 'Tariff Tier')}
        </span>
        <div>
          <strong>{state.cluster.tariff_tier === 'peak' ? t('尖峰', 'Peak') : state.cluster.tariff_tier === 'off_peak' ? t('離峰', 'Off-Peak') : t('單一', 'Flat')}</strong>
          <span>{state.cluster.current_rate.toFixed(2)} {state.cluster.currency}/kWh</span>
        </div>
      </div>
    </div>
  );
}
