import type { SchedulerNodeState, SchedulerQueuePlanItem } from '../api';
import { useI18n } from '../i18n';
import { modelShort, queueBlockReason } from './factoryModel';

/*
 * Plain 2D readout for the dispatch floor: per host GPU load, VRAM, temperature, the jobs it is running and
 * the jobs queued for it. Shown above either version of the animated scene.
 */

function Meter({ label, pct, detail }: { label: string; pct: number | null; detail?: string }) {
  const value = pct == null ? null : Math.max(0, Math.min(100, pct));
  const level = value == null ? '' : value >= 90 ? ' is-high' : value >= 70 ? ' is-mid' : '';
  return (
    <div className={`gcc-fh-meter${level}`}>
      <span>{label}</span>
      <i><s style={{ width: `${value ?? 0}%` }} /></i>
      <b>{value == null ? '—' : `${Math.round(value)}%`}</b>
      {detail && <small>{detail}</small>}
    </div>
  );
}

export function FactoryHostBoard({ nodes, queue, onOpenJob }: {
  nodes: SchedulerNodeState[];
  queue: SchedulerQueuePlanItem[];
  onOpenJob: (id: string) => void;
}) {
  const { t, statusLabel, blockerLabel } = useI18n();
  const byNode = new Map<string, SchedulerQueuePlanItem[]>();
  const unrouted: SchedulerQueuePlanItem[] = [];
  for (const item of queue) {
    if (item.recommended_node_id) byNode.set(item.recommended_node_id, [...(byNode.get(item.recommended_node_id) || []), item]);
    else unrouted.push(item);
  }
  const gb = (mb: number | null) => (mb == null ? '' : (mb / 1024).toFixed(1));

  const queueList = (items: SchedulerQueuePlanItem[]) => (
    <ul className="gcc-fh-jobs">
      {items.slice(0, 6).map(q => {
        const reason = queueBlockReason(q);
        return <li key={q.job_id} className={reason ? 'is-blocked' : 'is-queued'}>
          <button type="button" onClick={() => onOpenJob(q.job_id)} title={q.blockers.map(blockerLabel).join(', ') || q.decision_action}>
            <span>#{q.rank}</span><b>{q.name}</b><em>{modelShort(q.effective_model || q.model)}</em>
            <small>{reason ? blockerLabel(reason) : `${Math.round(q.wait_seconds)}s`}</small>
          </button>
        </li>;
      })}
      {items.length > 6 && <li className="gcc-fh-more">+{items.length - 6}</li>}
    </ul>
  );

  return (
    <div className="gcc-fh">
      {nodes.map(n => {
        const queued = byNode.get(n.node_id) || [];
        const status = !n.online ? 'offline' : n.maintenance ? 'maintenance' : n.active_holders.length || n.comfyui_running ? 'busy' : 'idle';
        return (
          <section key={n.node_id} className={`gcc-fh-host is-${status}`} aria-label={n.name}>
            <header>
              <i />
              <b>{n.name}</b>
              <span>{n.gpu_count ? `${n.gpu_count}× ${n.primary_gpu_name || 'GPU'}` : 'GPU —'}</span>
              <em>{!n.online ? t('離線', 'Offline') : n.maintenance ? t('維護中', 'Maintenance')
                : t(`已派工 ${n.active_holders.length} · 排隊 ${queued.length}`, `Assigned ${n.active_holders.length} · Queued ${queued.length}`)}</em>
            </header>
            {n.online && (
              <div className="gcc-fh-meters">
                <Meter label={t('GPU 使用率', 'GPU load')} pct={n.avg_util_pct}
                  detail={n.max_util_pct != null && n.gpu_count > 1 ? t(`最高 ${Math.round(n.max_util_pct)}%`, `max ${Math.round(n.max_util_pct)}%`) : undefined} />
                <Meter label="VRAM" pct={n.vram_used_pct}
                  detail={n.total_vram_mb ? `${gb(n.total_vram_mb - (n.free_vram_mb ?? 0))} / ${gb(n.total_vram_mb)} GB` : undefined} />
                <div className="gcc-fh-facts">
                  <span>{n.max_temp_c != null ? `${Math.round(n.max_temp_c)}°C` : '—'}</span>
                  <span>{n.power_w != null ? `${Math.round(n.power_w)} W` : '—'}</span>
                  {n.observed_tps != null && <span>{n.observed_tps.toFixed(0)} tok/s</span>}
                  {n.circuit_state && n.circuit_state !== 'closed' && <span className="is-warn">{t('熔斷', 'Circuit')} {n.circuit_state}</span>}
                </div>
              </div>
            )}
            {n.active_holders.length > 0 && (
              <ul className="gcc-fh-jobs">
                {n.active_holders.map(h => (
                  <li key={h.id} className={h.status === 'unknown' ? 'is-unknown' : 'is-running'}>
                    <button type="button" onClick={() => onOpenJob(h.id)}>
                      <span>{h.model.startsWith('comfyui:') && (n.comfyui_gpu_indices?.length ?? 0) > 1
                        ? 'ComfyUI' : h.gpu_indices?.length ? `GPU ${h.gpu_indices.join(',')}` : h.assigned_gpu_index != null ? `GPU ${h.assigned_gpu_index}` : t('執行', 'Run')}</span>
                      <b>{h.name}</b><em>{modelShort(h.model)}</em><small>{statusLabel(h.status)}</small>
                    </button>
                  </li>
                ))}
              </ul>
            )}
            {queued.length > 0 && queueList(queued)}
          </section>
        );
      })}
      {unrouted.length > 0 && (
        <section className="gcc-fh-host is-unrouted" aria-label={t('尚無可派主機', 'No host yet')}>
          <header><i /><b>{t('尚無可派主機', 'Waiting for any host')}</b><em>{t(`排隊 ${unrouted.length}`, `Queued ${unrouted.length}`)}</em></header>
          {queueList(unrouted)}
        </section>
      )}
    </div>
  );
}
