import type { SchedulerNodeState } from '../api';
import { useI18n } from '../i18n';
import { MAX_LINE, modelShort, type FactoryLayout } from './factoryModel';
import { comfyActivity, resourceGuardLabel } from './schedulerLabels';

function CardActivity({ node }: { node: SchedulerNodeState }) {
  const { t, statusLabel } = useI18n();
  const cards = node.comfyui_gpu_indices;
  const showComfy = cards?.length || node.comfyui_pending || node.comfyui_running;
  const inlineCard = cards?.length === 1 && node.gpu_activity?.some(g => g.index === cards[0]) ? cards[0] : null;
  // A multi-GPU ComfyUI process reports one shared queue, not one queue per card.
  const holders = node.active_holders.filter(h =>
    !(h.model.startsWith('comfyui:') && h.assigned_gpu_index == null && (cards?.length ?? 0) > 1 && h.status === 'running')
  );
  return (
    <div className="gcc-f3-activity">
      {node.gpu_activity?.map(gpu => {
        const onCard = holders.filter(h => h.gpu_indices?.includes(gpu.index) || h.assigned_gpu_index === gpu.index);
        const inline = inlineCard === gpu.index;
        const jobs = onCard
          .filter(h => !(inline && node.comfyui_running && h.status === 'running' && h.model.startsWith('comfyui:')))
          .map(h => `${statusLabel(h.status)} · ${modelShort(h.model)}`);
        const resident = gpu.loaded_models.filter(m => !onCard.some(h => modelShort(h.model) === modelShort(m)));
        const details = [...new Set(jobs)];
        if (resident.length) details.push(t('已載入', 'Loaded') + ' · ' + resident.map(modelShort).join(', '));
        if (inline) details.push(comfyActivity(node, t, true));
        else if (cards?.includes(gpu.index) && !onCard.some(h => h.model.startsWith('comfyui:'))) {
          details.push(t('偵測到 ComfyUI', 'ComfyUI detected'));
        }
        const running = onCard.some(h => h.status === 'running') || (inline && node.comfyui_running > 0);
        return (
          <div key={gpu.index} className="gcc-f3-card">
            <b>GPU {gpu.index}</b>
            <span>{gpu.utilization == null ? '—' : `${Math.round(gpu.utilization)}%`}</span>
            <span className={running ? 'has-jobs' : ''}>
              {details.join(' · ') || t('未確認工作內容', 'Workload unknown')}
            </span>
          </div>
        );
      })}
      {holders.filter(h => !h.gpu_indices?.length && h.assigned_gpu_index == null).map(h => (
        <span key={h.id}>{t('卡號未確認', 'GPU unknown')} · {statusLabel(h.status)} · {modelShort(h.model)}</span>
      ))}
      {!!showComfy && inlineCard == null && <span className="gcc-f3-comfy">{comfyActivity(node, t)}</span>}
    </div>
  );
}

export function FactoryActivity({ layout }: { layout: FactoryLayout }) {
  const { t, blockerLabel } = useI18n();
  function counts(queued: number, blocked: number) {
    return <>
      {queued > 0 && <span>{t('一般排隊', 'Waiting')} <b>{queued - blocked}</b></span>}
      {blocked > 0 && <span className="is-blocked">{t('受阻', 'Blocked')} <b>{blocked}</b></span>}
      {queued > MAX_LINE && <small>{t(`顯示前 ${MAX_LINE} 位`, `Showing first ${MAX_LINE}`)}</small>}
    </>;
  }
  return (
    <ul className="gcc-f3-notices">
      {[...layout.stations.values()].map(({ node, queued, blockedQueued }) => {
        const warnings = node.resource_guard_blockers
          .filter(code => code !== 'external_inference_busy')
          .map(code => resourceGuardLabel(node, code, t, blockerLabel));
        if (node.circuit_state === 'open') warnings.unshift(t('熔斷冷卻', 'Breaker') +
          (node.circuit_cooldown_remaining_s ? ` ${Math.ceil(node.circuit_cooldown_remaining_s)}s` : ''));
        if (node.thermal_hard_blocked) warnings.push(t('過熱保護', 'Thermal guard'));
        return (
          <li key={node.node_id}>
            <strong>{node.name}</strong>
            {counts(queued, blockedQueued)}
            {node.online ? <CardActivity node={node} /> : <span>{t('離線，狀態未確認', 'Offline · state unknown')}</span>}
            {node.online && warnings.map(message => <span key={message} className="is-warning">⚠ {message}</span>)}
          </li>
        );
      })}
      {layout.lobbyQueued > 0 && <li><strong>{t('待分配', 'Unrouted')}</strong>{counts(layout.lobbyQueued, layout.lobbyBlocked)}</li>}
    </ul>
  );
}
