import React, { useEffect, useState } from 'react';
import { CaretDown, CircleNotch, Play } from '@phosphor-icons/react';
import { api, type Model, type SchedulerSimulationResult, type SlaClass } from '../api';
import { useI18n } from '../i18n';
import { actionBadgeClass, actionLabel, breakdownKeyLabel, cacheHitLabel, modelFitLabel, SLA_OPTIONS } from './schedulerLabels';
import { buildSimulationBody } from './schedulerPayload';

/** Track the simulator's model from the time the scheduler workspace opens. */
export function useSimulationModel(models: Model[]) {
  const llmModels = models.filter(m => !m.hidden && (!m.model_type || m.model_type === 'llm'));
  const [simModel, setSimModel] = useState(() => llmModels.find(m => m.available)?.id || llmModels[0]?.id || 'demo.progress');

  useEffect(() => {
    if (simModel === 'auto') return;
    if ((!simModel || !llmModels.some(m => m.id === simModel)) && llmModels.length > 0) {
      setSimModel(llmModels.find(m => m.available)?.id || llmModels[0].id);
    }
  }, [llmModels, simModel]);

  return { llmModels, simModel, setSimModel };
}

/** What-if dispatch simulator; reports failures through onError. */
export function DispatchSimulator({ llmModels, simModel, setSimModel, onError }: ReturnType<typeof useSimulationModel> & {
  onError: (message: string) => void;
}) {
  const { isZh, t, blockerLabel, apiErrorText } = useI18n();
  const [simSource, setSimSource] = useState('chat-api');
  const [simSla, setSimSla] = useState<SlaClass>('interactive');
  const [simPriority, setSimPriority] = useState('2');
  const [simTokens, setSimTokens] = useState('256');
  const [simDeadline, setSimDeadline] = useState('');
  const [simFallback, setSimFallback] = useState('');
  const [simSessionId, setSimSessionId] = useState('');
  const [simBusy, setSimBusy] = useState(false);
  const [simResult, setSimResult] = useState<SchedulerSimulationResult | null>(null);

  async function runSimulation(e: React.FormEvent) {
    e.preventDefault();
    if (!simModel) return;
    setSimBusy(true);
    onError('');
    try {
      const body = buildSimulationBody({
        model: simModel, source: simSource, sla: simSla, priority: simPriority, tokens: simTokens,
        deadline: simDeadline, fallback: simFallback, sessionId: simSessionId,
      });
      const res = await api<SchedulerSimulationResult>('/scheduler/simulate', 'POST', body);
      setSimResult(res);
    } catch (e) {
      onError(apiErrorText(e, t('模擬試算失敗', 'Simulation failed')));
    } finally {
      setSimBusy(false);
    }
  }

  return (
    <details className="gcc-accordion">
      <summary>
        <span className="gcc-accordion-title"><Play size={16} />{t('路由試算器', 'Dispatch Simulator')}</span>
        <span className="gcc-accordion-meta">{t('Dry-Run', 'Dry-Run')}<CaretDown size={15} className="gcc-accordion-chevron" /></span>
      </summary>
      <div className="gcc-accordion-body">
    <article className="gcc-mcp-card">
      <div className="gcc-panel-head">
        <h2><Play size={18} /> {t('路由試算器', 'Dispatch Simulator')}</h2>
      </div>
      <form className="gcc-sched-sim-form" onSubmit={e => void runSimulation(e)}>
        <label className="gcc-field">
          <span>{t('模型', 'Model')}</span>
          <select value={simModel} onChange={e => setSimModel(e.target.value)}>
            {llmModels.length > 0 && (
              <option value="auto">{t('auto（動態跨節點自動選機）', 'auto (Dynamic cross-host routing)')}</option>
            )}
            {llmModels.map(m => (
              <option key={m.id} value={m.id}>{m.display_name || m.id}</option>
            ))}
            {llmModels.length === 0 && <option value="demo.progress">demo.progress</option>}
          </select>
        </label>
        <label className="gcc-field">
          <span>{t('來源服務', 'Service Source')}</span>
          <input value={simSource} onChange={e => setSimSource(e.target.value)} maxLength={80} />
        </label>
        <label className="gcc-field">
          <span>{t('SLA 等級', 'SLA Class')}</span>
          <select value={simSla} onChange={e => setSimSla(e.target.value as SlaClass)}>
            {SLA_OPTIONS.map(o => <option key={o.value} value={o.value}>{isZh ? o.zh : o.en}</option>)}
          </select>
        </label>
        <label className="gcc-field">
          <span>{t('優先級 (0-10)', 'Priority')}</span>
          <input type="number" min={0} max={10} value={simPriority} onChange={e => setSimPriority(e.target.value)} />
        </label>
        <label className="gcc-field">
          <span>{t('預估 Tokens', 'Max Tokens')}</span>
          <input type="number" min={1} max={2048} value={simTokens} onChange={e => setSimTokens(e.target.value)} />
        </label>
        <label className="gcc-field">
          <span>{t('截止秒數（選填）', 'Deadline s (opt)')}</span>
          <input type="number" min={5} max={86400} placeholder="—" value={simDeadline} onChange={e => setSimDeadline(e.target.value)} />
        </label>
        <label className="gcc-field">
          <span>{t('備援模型（選填）', 'Fallback Model')}</span>
          <select value={simFallback} onChange={e => setSimFallback(e.target.value)}>
            <option value="">{t('不使用備援', 'None')}</option>
            {llmModels.filter(m => m.id !== simModel).map(m => (
              <option key={m.id} value={m.id}>{m.display_name || m.id}</option>
            ))}
          </select>
        </label>
        <label className="gcc-field">
          <span>{t('對話 Session ID（選填）', 'Session ID (opt)')}</span>
          <input value={simSessionId} onChange={e => setSimSessionId(e.target.value)} maxLength={128} placeholder="chat-001" />
        </label>
        <div className="gcc-sched-sim-submit">
          <button type="submit" className="gcc-button gcc-button--primary" disabled={simBusy || !simModel}>
            {simBusy ? <CircleNotch size={16} className="gcc-spin" /> : <Play size={16} />}
            {t('試算決策', 'Simulate')}
          </button>
        </div>
      </form>

      {simResult && (
        <div className="gcc-sched-sim-out">
          <div className="gcc-sched-sim-banner">
            <span className={`gcc-sched-pill ${actionBadgeClass(simResult.decision_action)}`}>{actionLabel(simResult.decision_action, t)}</span>
            <strong>{simResult.summary}</strong>
            {simResult.selected_score !== null && <code>Score {simResult.selected_score.toFixed(2)}</code>}
          </div>
          {simResult.candidates.length > 0 && (
            <div className="gcc-desktop-table">
              <table className="gcc-bill-table">
                <thead>
                  <tr>
                    <th>{t('候選主機', 'Candidate Host')}</th>
                    <th>{t('模型', 'Model')}</th>
                    <th>{t('狀態 / 阻擋', 'Status / Blockers')}</th>
                    <th>{t('算力 / 閒置 / 健康 / VRAM', 'Compute / Idle / Health / VRAM')}</th>
                    <th>{t('總評分與細項', 'Score & Breakdown')}</th>
                  </tr>
                </thead>
                <tbody>
                  {simResult.candidates.map(c => {
                    const fitText = !c.warm_hit ? modelFitLabel(c.model_fit, t) : null;
                    const cacheText = cacheHitLabel(c.cache_hit, t);
                    return (
                    <tr key={c.node_id} className={c.recommended ? 'is-recommended-row' : undefined}>
                      <td>
                        <strong>{c.node_name}</strong>
                        {c.recommended && <span className="gcc-sched-pill is-dispatch">{t('勝出', 'Winner')}</span>}
                        {c.warm_hit && <span className="gcc-sched-pill is-yield">{t('熱命中', 'Warm')}</span>}
                        {cacheText && <span className="gcc-sched-pill is-dispatch">{cacheText}</span>}
                        {fitText && <span className="gcc-sched-pill is-neutral">{fitText}</span>}
                      </td>
                      <td><code>{c.effective_model.replace(/^(ollama|lmstudio|vllm|llamacpp):/, '')}</code></td>
                      <td>{c.runnable ? t('可立即執行', 'Runnable') : c.blockers.map(b => blockerLabel(b)).join(', ')}</td>
                      <td>
                        {c.compute_score != null ? `${(c.compute_score * 100).toFixed(0)}` : '—'}
                        {c.observed_model_tps != null ? ` (${c.observed_model_tps.toFixed(0)}t/s)` : ''}
                        {c.observed_model_ttft_ms != null ? ` ${c.observed_model_ttft_ms.toFixed(0)}ms` : ''}
                        {' · '}
                        {c.idle_score != null ? `${(c.idle_score * 100).toFixed(0)}%` : '—'}
                        {' · '}
                        {(c.health_score * 100).toFixed(0)}
                        {' · '}
                        {c.vram_used_pct != null ? `${c.vram_used_pct}%` : '—'}
                      </td>
                      <td>
                        <strong className="gcc-sched-score">{c.score.toFixed(2)}</strong>
                        <div className="gcc-sched-breakdown">
                          {Object.entries(c.breakdown)
                            .filter(([k, v]) => k !== 'total' && k !== 'node_fit' && Math.abs(Number(v)) >= 0.05)
                            .map(([k, v]) => (
                              <span key={k}>{breakdownKeyLabel(k, t)}: {Number(v) >= 0 ? `+${Number(v).toFixed(1)}` : Number(v).toFixed(1)}</span>
                            ))}
                        </div>
                      </td>
                    </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </article>
      </div>
    </details>
  );
}
