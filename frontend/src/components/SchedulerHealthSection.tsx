import { CaretDown, DesktopTower, Fire, Queue, Scales, ShieldCheck, Sparkle, Thermometer } from '@phosphor-icons/react';
import { type SchedulerState } from '../api';
import { useI18n } from '../i18n';
import { Empty } from './ui';
import { actionBadgeClass, actionLabel, breakdownKeyLabel, idleStateLabel, resourceGuardLabel } from './schedulerLabels';

/** Host health and warm models, per-service fairness and the live queue dispatch plan. */
export function SchedulerHealthSection({ state, fairnessWindowS, onOpenJob }: { state: SchedulerState; fairnessWindowS: number; onOpenJob: (id: string) => void }) {
  const { t, blockerLabel } = useI18n();
  return (
    <details className="gcc-accordion" open={state.queue_plan.length > 0}>
      <summary>
        <span className="gcc-accordion-title"><DesktopTower size={16} />{t('主機健康與佇列計畫', 'Host Health & Queue Plan')}</span>
        <span className="gcc-accordion-meta">{state.nodes.length} {t('主機', 'hosts')} · {state.queue_plan.length} {t('排隊', 'queued')}<CaretDown size={15} className="gcc-accordion-chevron" /></span>
      </summary>
      <div className="gcc-accordion-body">
    <div className="gcc-mcp-grid">
      <article className="gcc-mcp-card">
        <div className="gcc-panel-head">
          <h2><DesktopTower size={18} /> {t('主機健康與熱模型', 'Host Health & Warm Models')}</h2>
        </div>
        {state.nodes.length ? (
          <div className="gcc-sched-node-list">
            {state.nodes.map(n => (
              <div className={`gcc-sched-node-card${n.ready_slot ? ' is-ready' : ''}`} key={n.node_id}>
                <div className="gcc-sched-node-top">
                  <div>
                    <strong>{n.name}</strong>
                    <small>{n.ready_slot ? ((n.resource_guard_blockers || []).length > 0 || n.thermal_hard_blocked ? t('保護中', 'Guarded') : t('可接單', 'Ready')) : !n.online ? t('離線', 'Offline') : n.maintenance ? t('維護中', 'Maintenance') : t('工作槽佔用', 'Slot Occupied')}</small>
                  </div>
                  <span className={`gcc-grade-pill ${n.health_score >= 0.55 ? 'is-healthy' : n.health_score >= 0.2 ? 'is-watch' : 'is-hot'}`}>
                    {t('健康', 'Health')} {(n.health_score * 100).toFixed(0)}
                  </span>
                </div>
                <div className="gcc-host-summary-metrics">
                  <span>
                    {t('算力', 'Compute')}{' '}
                    <b>{n.compute_score != null ? (n.compute_score * 100).toFixed(0) : '—'}</b>
                    {n.observed_tps != null && (
                      <> · {n.observed_tps.toFixed(1)} tok/s</>
                    )}
                    {n.observed_ttft_ms != null && (
                      <> · TTFT {n.observed_ttft_ms.toFixed(0)}ms</>
                    )}
                    {n.observed_tps == null && n.observed_ttft_ms == null && n.primary_gpu_name && (
                      <> · {n.primary_gpu_name}</>
                    )}
                  </span>
                  <span>
                    {t('閒置度', 'Idle')}{' '}
                    <b>
                      {n.idle_score != null ? `${(n.idle_score * 100).toFixed(0)}%` : '—'} ({idleStateLabel(n.idle_state, t)})
                    </b>
                  </span>
                  {n.circuit_state === 'open' && (
                    <span className="gcc-sched-err">
                      {t('熔斷冷卻中', 'Circuit Open')} {Math.ceil(n.circuit_cooldown_remaining_s || 0)}s
                    </span>
                  )}
                  {n.circuit_state === 'half_open' && (
                    <span className="gcc-sched-warn">{t('熔斷半開探測', 'Circuit Half-Open')}</span>
                  )}
                </div>
                <div className="gcc-host-summary-metrics">
                  <span>VRAM <b>{n.vram_used_pct != null ? `${n.vram_used_pct.toFixed(0)}%` : '—'}</b></span>
                  <span>Util <b>{n.avg_util_pct != null ? `${n.avg_util_pct.toFixed(0)}%` : '—'}</b></span>
                  <span><Thermometer size={12} /> <b>{n.max_temp_c != null ? `${n.max_temp_c.toFixed(0)}°C` : '—'}</b></span>
                  {n.comfyui_running > 0 && <span className="gcc-sched-warn"><Fire size={12} /> ComfyUI {n.comfyui_running}</span>}
                  {n.vram_pressure_high && <span className="gcc-sched-warn">{t('冷載入暫緩', 'Cold loads deferred')}</span>}
                  {n.thermal_hard_blocked && <span className="gcc-sched-err">{t('硬溫控觸發', 'Thermal Guard')}</span>}
                </div>
                <div className="gcc-host-summary-metrics">
                  <span>{t('可用 RAM', 'Available RAM')} <b>{n.ram_available_gb != null ? `${n.ram_available_gb.toFixed(1)} GiB` : t('未回報', 'Unknown')}</b></span>
                  <span>Memory PSI <b>{n.memory_psi_some_avg10 != null ? `${n.memory_psi_some_avg10.toFixed(1)}%` : '—'}</b></span>
                  <span>
                    {t('可用磁碟', 'Free Disk')}{' '}
                    <b className={((n.disk_used_pct ?? 0) >= 92 || (n.disk_free_gb != null && n.disk_free_gb < 10)) ? 'gcc-sched-err' : ((n.disk_used_pct ?? 0) >= 85 || (n.disk_free_gb != null && n.disk_free_gb < 20)) ? 'gcc-sched-warn' : undefined}>
                      {n.disk_free_gb != null ? `${n.disk_free_gb.toFixed(1)} GiB` : t('未回報', 'Unknown')}
                      {n.disk_used_pct != null ? ` (${n.disk_used_pct.toFixed(0)}%)` : ''}
                    </b>
                  </span>
                </div>
                {(n.resource_guard_blockers || []).length > 0 && (
                  <p className="gcc-sched-err">{t('資源保護：自動調整或等待資源恢復', 'Resource guard: recovering or waiting for resources')} · {n.resource_guard_blockers.map(code => resourceGuardLabel(n, code, t, blockerLabel)).join(' · ')}</p>
                )}
                {n.resource_recovery_supported && <small>{t('支援自動釋放閒置模型；調整紀錄可在任務清單查看', 'Idle-model recovery supported; see Jobs for recovery actions')}</small>}
                {n.warm_models.length > 0 && (
                  <div className="gcc-sched-warm-row">
                    <span className="gcc-sched-warm-label"><Sparkle size={12} /> {t('熱命中常駐', 'Warm')}:</span>
                    {n.warm_models.map(m => <code key={m}>{m.replace(/^(ollama|lmstudio):/, '')}</code>)}
                  </div>
                )}
                {n.active_holders.length > 0 && (
                  <div className="gcc-sched-holder">
                    {n.active_holders.map(h => (
                      <button type="button" key={h.id} className="gcc-job-link" onClick={() => onOpenJob(h.id)}>
                        {t('執行中', 'Active')}: {h.source} · {h.name}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            ))}
          </div>
        ) : (
          <Empty icon={<DesktopTower size={24} />} title={t('尚無在線主機', 'No Registered Hosts')}>
            {t('連線本機或遠端 Agent 後會顯示即時健康評分。', 'Connect a host agent to view live routing health.')}
          </Empty>
        )}
      </article>

      <article className="gcc-mcp-card">
        <div className="gcc-panel-head">
          <h2><Scales size={18} /> {t('多服務公平', 'Fair-Share Monitor')}</h2>
          <span className="gcc-subtle">{fairnessWindowS}s</span>
        </div>
        {state.services.length ? (
          <div className="gcc-desktop-table">
            <table className="gcc-bill-table">
              <thead>
                <tr>
                  <th>{t('來源服務', 'Service')}</th>
                  <th>{t('權重', 'Weight')}</th>
                  <th>{t('執行 / 排隊', 'Active / Q')}</th>
                  <th>{t('近期耗時', 'Recent GPU')}</th>
                  <th>{t('公平壓力', 'Pressure')}</th>
                </tr>
              </thead>
              <tbody>
                {state.services.map(s => (
                  <tr key={s.source}>
                    <td><code>{s.source}</code></td>
                    <td>×{s.weight.toFixed(1)}</td>
                    <td>{s.active_jobs} / {s.queued_jobs}</td>
                    <td>{s.recent_compute_s.toFixed(0)}s</td>
                    <td>
                      <span className={`gcc-grade-pill ${s.fairness_pressure <= 0.35 ? 'is-healthy' : s.fairness_pressure <= 0.85 ? 'is-watch' : 'is-hot'}`}>
                        {s.fairness_pressure.toFixed(2)}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <Empty icon={<Scales size={24} />} title={t('目前無活躍服務紀錄', 'No Recent Service Traffic')}>
            {t('當多個外部服務送出請求後，這裡會即時追蹤各服務的公平佔比。', 'Per-service fairness metrics appear here once requests arrive.')}
          </Empty>
        )}
      </article>
    </div>

    {/* Live Queue Dispatch Plan */}
    <article className="gcc-mcp-card">
      <div className="gcc-panel-head">
        <h2><Queue size={18} /> {t('佇列派送順序', 'Queue Dispatch Plan')}</h2>
        <span className="gcc-subtle">{state.queue_plan.length} {t('筆', 'queued')}</span>
      </div>
      {state.queue_plan.length ? (
        <div className="gcc-desktop-table">
          <table className="gcc-bill-table">
            <thead>
              <tr>
                <th>#</th>
                <th>{t('任務 / 來源', 'Job / Source')}</th>
                <th>{t('模型 / SLA', 'Model / SLA')}</th>
                <th>{t('決策動作', 'Action')}</th>
                <th>{t('推薦主機', 'Recommended Host')}</th>
                <th>{t('動態評分拆解', 'Score Breakdown')}</th>
              </tr>
            </thead>
            <tbody>
              {state.queue_plan.map(item => (
                <tr key={item.job_id}>
                  <td><strong>{item.rank}</strong></td>
                  <td>
                    <button type="button" className="gcc-job-link" onClick={() => onOpenJob(item.job_id)}>{item.name}</button>
                    <div><code className="gcc-muted">{item.source}</code> · <small>{item.wait_seconds}s</small></div>
                  </td>
                  <td>
                    <div><code>{item.effective_model.replace(/^(ollama|lmstudio):/, '')}</code>{item.used_fallback && <span className="gcc-sched-pill is-fallback">FB</span>}</div>
                    <span className="gcc-sched-sla">{item.sla_class} · P{item.priority}</span>
                  </td>
                  <td>
                    <span className={`gcc-sched-pill ${actionBadgeClass(item.decision_action)}`}>{actionLabel(item.decision_action, t)}</span>
                  </td>
                  <td>
                    {item.recommended_node_name ? (
                      <div>
                        <strong>{item.recommended_node_name}</strong>
                        {item.warm_hit && <span className="gcc-sched-pill is-dispatch">{t('熱命中', 'Warm')}</span>}
                      </div>
                    ) : (
                      <span className="gcc-muted">{item.blockers.map(b => blockerLabel(b)).join(', ')}</span>
                    )}
                  </td>
                  <td>
                    <strong className="gcc-sched-score">{item.score.toFixed(2)}</strong>
                    <div className="gcc-sched-breakdown">
                      {Object.entries(item.breakdown)
                        .filter(([k, v]) => k !== 'total' && k !== 'node_fit' && Math.abs(Number(v)) >= 0.05)
                        .slice(0, 6)
                        .map(([k, v]) => (
                          <span key={k}>{breakdownKeyLabel(k, t)}: {Number(v) >= 0 ? `+${Number(v).toFixed(1)}` : Number(v).toFixed(1)}</span>
                        ))}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <Empty icon={<ShieldCheck size={24} />} title={t('佇列清空', 'Queue Empty')}>
          {t('目前沒有排隊等待分配的任務；可用下方模擬器試算任意請求的路由結果。', 'No queued jobs waiting. Use the simulator below to test routing behavior.')}
        </Empty>
      )}
    </article>
      </div>
    </details>
  );
}
