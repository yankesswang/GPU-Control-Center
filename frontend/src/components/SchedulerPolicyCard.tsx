import { useState } from 'react';
import { ArrowDown, ArrowUp, CircleNotch, FloppyDisk, Plus, Scales, SlidersHorizontal, Trash } from '@phosphor-icons/react';
import { type HostPreferenceMode, type SchedulerPolicy, type SchedulerState } from '../api';
import { useI18n } from '../i18n';
import { MODE_ORDER, SCHEDULING_GOALS } from './schedulerLabels';
import { customHostOrder, moveHost, selectPolicyPreset, withSourceWeight } from './schedulerPayload';

const HOST_PREFERENCE_OPTIONS: { key: HostPreferenceMode; zh: string; en: string; descZh: string; descEn: string }[] = [
  { key: 'auto', zh: '不指定偏好', en: 'No preference', descZh: '不指定主機，完全依上方策略評分。', descEn: 'No host bias; the preset above decides.' },
  { key: 'local_first', zh: '偏好本機主機', en: 'Prefer local hosts', descZh: '替本機／區網主機加分，仍綜合其他條件選機。', descEn: 'Add a preference for local hosts alongside other scoring factors.' },
  { key: 'remote_first', zh: '偏好遠端主機', en: 'Prefer remote hosts', descZh: '替遠端主機加分，減少使用本機資源的機會。', descEn: 'Add a bonus for remote hosts to reduce use of local resources.' },
  { key: 'compute_first', zh: '偏好高算力主機', en: 'Prefer faster hosts', descZh: '依算力／實測速度排名額外加分，可與上方速度目標疊加。', descEn: 'Add a speed-ranked bonus, including on top of the speed goal above.' },
  { key: 'custom', zh: '自訂偏好排序', en: 'Custom preference ranking', descZh: '越上面的主機加分越多，不保證依序派工。', descEn: 'Higher-ranked hosts get a larger bonus; this is not a strict dispatch order.' },
];

/** Preset modes, host preference, tunable weights/guardrails and per-service fair-share weights for the draft policy. */
export function SchedulerPolicyCard({ state, draft, dirty, saving, onUpdate, onSave, onReset }: {
  state: SchedulerState;
  draft: SchedulerPolicy;
  dirty: boolean;
  saving: boolean;
  onUpdate: (patch: Partial<SchedulerPolicy>) => void;
  onSave: (policy: SchedulerPolicy) => void;
  onReset: () => void;
}) {
  const { isZh, t } = useI18n();
  const [newSvcName, setNewSvcName] = useState('');
  const [newSvcWeight, setNewSvcWeight] = useState('1.5');
  const presets = draft.presets || state.policy.presets;
  const hostMode: HostPreferenceMode = draft.host_preference ?? 'auto';
  const hostStrength = Number(draft.weight_host_preference ?? 3);
  const nodesById = new Map(state.nodes.map(n => [n.node_id, n]));
  const hostOrder = customHostOrder(draft.host_preference_order, state.nodes.map(n => n.node_id));

  function addSourceWeight() {
    const next = withSourceWeight(draft.source_weights, newSvcName, newSvcWeight);
    if (!next) return;
    onUpdate({ source_weights: next });
    setNewSvcName('');
    setNewSvcWeight('1.5');
  }

  function removeSourceWeight(key: string) {
    const next = { ...(draft.source_weights || {}) };
    delete next[key];
    onUpdate({ source_weights: next });
  }

  return (
    <article className="gcc-mcp-card">
      <div className="gcc-panel-head">
        <h2><SlidersHorizontal size={18} /> {t('排程策略', 'Scheduling Policy')}</h2>
        <span className="gcc-sched-save-state">{dirty ? t('有尚未儲存的變更', 'Unsaved changes') : t('目前設定已套用', 'Settings applied')}</span>
      </div>

      <section className="gcc-sched-step" aria-labelledby="gcc-sched-goal-title">
        <h3 id="gcc-sched-goal-title"><b aria-hidden="true">1</b>{t('選擇排程目標', 'Choose a scheduling goal')}</h3>
        <p>{t('先決定分配任務時要重視什麼。選擇後可繼續調整，儲存才會生效。', 'Choose what matters most when assigning work. Changes take effect only after saving.')}</p>
        <div className="gcc-sched-presets" role="group" aria-label={t('排程預設策略', 'Scheduler presets')}>
          {MODE_ORDER.map(modeKey => {
            const meta = SCHEDULING_GOALS[modeKey];
            const active = draft.mode === modeKey;
            return (
              <button
                key={modeKey}
                type="button"
                className={`gcc-sched-preset${active ? ' is-active' : ''}`}
                aria-pressed={active}
                disabled={saving}
                onClick={() => onUpdate(selectPolicyPreset(draft, modeKey, presets))}
              >
                <strong>{t(meta.zh, meta.en)}</strong>
                <span>{t(meta.descZh, meta.descEn)}</span>
              </button>
            );
          })}
        </div>

      </section>

      <section className="gcc-sched-step gcc-sched-hostpref" aria-labelledby="gcc-hostpref-title">
        <h3 id="gcc-hostpref-title"><b aria-hidden="true">2</b>{t('設定主機偏好', 'Set a host preference')}</h3>
        <p>{t(
          '在排程目標之外，替偏好的主機額外加分。其他主機仍可能因整體評分較高而接單；離線、忙碌或受保護的主機仍須符合派工條件。',
          'Add a host bonus on top of the scheduling goal. Another host can still win on total score. Availability and resource protections still apply.',
        )}</p>
        <div className="gcc-sched-presets gcc-sched-hostpref-modes" role="group" aria-label={t('主機偏好', 'Host preference')}>
          {HOST_PREFERENCE_OPTIONS.map(opt => {
            const active = hostMode === opt.key;
            return (
              <button
                key={opt.key}
                type="button"
                aria-pressed={active}
                className={`gcc-sched-preset${active ? ' is-active' : ''}`}
                disabled={saving}
                onClick={() => onUpdate(opt.key === 'custom'
                  ? { host_preference: opt.key, host_preference_order: hostOrder }
                  : { host_preference: opt.key })}
              >
                <strong>{isZh ? opt.zh : opt.en}</strong>
                <span>{isZh ? opt.descZh : opt.descEn}</span>
              </button>
            );
          })}
        </div>
        {hostMode !== 'auto' && (
          <label className="gcc-sched-slider">
            <div>
              <span>{t('偏好加分強度', 'Host preference weight')}</span>
              <code>{hostStrength.toFixed(1)}</code>
            </div>
            <input
              type="range"
              disabled={saving}
              min={0}
              max={10}
              step={0.5}
              value={hostStrength}
              onChange={e => onUpdate({ weight_host_preference: Number(e.target.value) })}
            />
            <small>{t('0 = 不加分；10 = 加分最強。數值越高，主機偏好對整體評分的影響越大。', '0 = no bonus; 10 = strongest bonus. Higher values give host preference more influence on the total score.')}</small>
          </label>
        )}
        {hostMode === 'custom' && (
          <ol className="gcc-sched-hostpref-order" aria-label={t('偏好加分排序', 'Host bonus ranking')}>
            {hostOrder.length === 0 && <li>{t('尚無主機，註冊主機後即可設定排序。', 'Register a host to set a preference ranking.')}</li>}
            {hostOrder.map((nodeId, idx) => {
              const node = nodesById.get(nodeId);
              const name = node?.name ?? nodeId;
              return (
                <li key={nodeId}>
                  <b>{idx + 1}</b>
                  <span>{name}</span>
                  <em>{node?.is_remote ? t('遠端', 'Remote') : t('本機', 'Local')}{node && !node.online ? ` · ${t('離線', 'Offline')}` : ''}</em>
                  <button type="button" className="gcc-icon-button" disabled={saving || idx === 0}
                    aria-label={t(`上移 ${name}`, `Move ${name} up`)} title={t('上移', 'Move up')}
                    onClick={() => onUpdate({ host_preference_order: moveHost(hostOrder, nodeId, -1) })}>
                    <ArrowUp size={14} aria-hidden="true" />
                  </button>
                  <button type="button" className="gcc-icon-button" disabled={saving || idx === hostOrder.length - 1}
                    aria-label={t(`下移 ${name}`, `Move ${name} down`)} title={t('下移', 'Move down')}
                    onClick={() => onUpdate({ host_preference_order: moveHost(hostOrder, nodeId, 1) })}>
                    <ArrowDown size={14} aria-hidden="true" />
                  </button>
                </li>
              );
            })}
          </ol>
        )}
      </section>

      <details className="gcc-disclosure">
        <summary><Scales size={17} /> {t('進階權重、護欄與服務公平權重設定', 'Advanced Weights, Guardrails & Per-Service Weights')}</summary>
        <fieldset className="gcc-sched-tuning" disabled={saving}>
          <div className="gcc-sched-weight-grid">
            {[
              { key: 'weight_warm_affinity', zh: '常駐模型熱命中權重', en: 'Warm Affinity' },
              { key: 'weight_cache_affinity', zh: 'KV-Cache / 對話黏著權重', en: 'KV-Cache / Session Sticky' },
              { key: 'weight_idle', zh: '節點閒置度權重', en: 'Node Idleness' },
              { key: 'weight_compute', zh: '算力與實測速度權重', en: 'Compute & Speed' },
              { key: 'weight_node_health', zh: 'GPU 溫控健康權重', en: 'Node Health' },
              { key: 'weight_fairness', zh: '多服務公平權重', en: 'Fair-Share Weight' },
              { key: 'weight_priority', zh: '優先級 & SLA 權重', en: 'Priority & SLA' },
              { key: 'weight_deadline', zh: '截止時間緊急度權重', en: 'Deadline Urgency' },
              { key: 'weight_aging', zh: '防餓死老化權重', en: 'Wait Aging' },
              { key: 'weight_sjf', zh: '短任務優先 (SJF)', en: 'Short-Job-First' },
            ].map(item => {
              const val = Number(draft[item.key as keyof SchedulerPolicy] ?? 1);
              return (
                <label className="gcc-sched-slider" key={item.key}>
                  <div>
                    <span>{isZh ? item.zh : item.en}</span>
                    <code>{val.toFixed(1)}</code>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={6}
                    step={0.1}
                    value={val}
                    onChange={e => onUpdate({ [item.key]: Number(e.target.value) } as Partial<SchedulerPolicy>)}
                  />
                </label>
              );
            })}
          </div>

          <div className="gcc-sched-guard-grid">
            <label className="gcc-field">
              <span>{t('單一服務最大排隊數（0=不限）', 'Max Queued per Source (0=∞)')}</span>
              <input
                type="number"
                min={0}
                max={500}
                value={draft.max_queued_per_source}
                onChange={e => onUpdate({ max_queued_per_source: Math.max(0, Number(e.target.value) || 0) })}
              />
            </label>
            <label className="gcc-field">
              <span>{t('公平統計時間窗（秒）', 'Fairness Window (s)')}</span>
              <input
                type="number"
                min={30}
                max={3600}
                value={draft.fairness_window_s}
                onChange={e => onUpdate({ fairness_window_s: Math.max(30, Number(e.target.value) || 300) })}
              />
            </label>
            <label className="gcc-field">
              <span>{t('多主機讓位窗口（秒）', 'Route Hold Window (s)')}</span>
              <input
                type="number"
                min={0}
                max={60}
                value={draft.route_reservation_s}
                onChange={e => onUpdate({ route_reservation_s: Math.max(0, Number(e.target.value) || 0) })}
              />
            </label>
            <label className="gcc-field">
              <span>{t('智慧讓位分差門檻', 'Routing Margin')}</span>
              <input
                type="number"
                min={0.1}
                max={20}
                step={0.1}
                value={draft.routing_margin}
                onChange={e => onUpdate({ routing_margin: Math.max(0.1, Number(e.target.value) || 1.0) })}
              />
            </label>
            <label className="gcc-field">
              <span>{t('連續失敗熔斷次數（0=停用）', 'Circuit Breaker Failures (0=off)')}</span>
              <input
                type="number"
                min={0}
                max={20}
                value={draft.circuit_breaker_threshold ?? 3}
                onChange={e => onUpdate({ circuit_breaker_threshold: Math.max(0, Number(e.target.value) || 0) })}
              />
            </label>
            <label className="gcc-field">
              <span>{t('熔斷冷卻秒數（秒）', 'Circuit Cooldown (s)')}</span>
              <input
                type="number"
                min={5}
                max={3600}
                value={draft.circuit_breaker_cooldown_s ?? 60}
                onChange={e => onUpdate({ circuit_breaker_cooldown_s: Math.max(5, Number(e.target.value) || 60) })}
              />
            </label>
            <label className="gcc-field">
              <span>{t('降分溫度軟門檻 (°C)', 'Thermal Soft Limit (°C)')}</span>
              <input
                type="number"
                min={50}
                max={95}
                value={draft.thermal_soft_c}
                onChange={e => onUpdate({ thermal_soft_c: Number(e.target.value) || 80 })}
              />
            </label>
            <label className="gcc-field">
              <span>{t('所有推論硬溫控 (°C)', 'Inference Thermal Hard Guard (°C)')}</span>
              <input
                type="number"
                min={55}
                max={100}
                value={draft.thermal_hard_c}
                onChange={e => onUpdate({ thermal_hard_c: Number(e.target.value) || 88 })}
              />
            </label>
            <label className="gcc-field">
              <span>{t('冷載入顯存警戒 (%)', 'VRAM Cold-Load Guard (%)')}</span>
              <input
                type="number"
                min={50}
                max={100}
                value={draft.vram_guard_pct}
                onChange={e => onUpdate({ vram_guard_pct: Number(e.target.value) || 94 })}
              />
            </label>
            <label className="gcc-field">
              <span>{t('RAM 使用率上限 (%)', 'RAM Usage Guard (%)')}</span>
              <input type="number" min={50} max={100} value={draft.ram_guard_pct}
                onChange={e => onUpdate({ ram_guard_pct: Number(e.target.value) })} />
            </label>
            <label className="gcc-field">
              <span>{t('保留可用 RAM (GiB)', 'Available RAM Reserve (GiB)')}</span>
              <input type="number" min={0} max={1024} step={0.5} value={draft.ram_min_available_gb}
                onChange={e => onUpdate({ ram_min_available_gb: Number(e.target.value) })} />
            </label>
            <label className="gcc-field">
              <span>{t('記憶體停滯 PSI 上限 (%，0 關閉)', 'Memory Stall PSI Guard (%, 0 disables)')}</span>
              <input type="number" min={0} max={100} value={draft.memory_psi_guard_pct}
                onChange={e => onUpdate({ memory_psi_guard_pct: Number(e.target.value) })} />
            </label>
            <label className="gcc-field">
              <span>{t('磁碟使用率上限 (%)', 'Disk Usage Guard (%)')}</span>
              <input type="number" min={50} max={100} value={draft.disk_guard_pct ?? 95}
                onChange={e => onUpdate({ disk_guard_pct: Number(e.target.value) })} />
            </label>
            <label className="gcc-field">
              <span>{t('保留可用磁碟 (GiB，0 關閉)', 'Min Free Disk Reserve (GiB, 0 disables)')}</span>
              <input type="number" min={0} max={2048} step={1} value={draft.disk_min_free_gb ?? 10}
                onChange={e => onUpdate({ disk_min_free_gb: Number(e.target.value) })} />
            </label>
            <label className="gcc-sched-checkbox">
              <input type="checkbox" checked={draft.protect_display_gpu}
                onChange={e => onUpdate({ protect_display_gpu: e.target.checked })} />
              <span>{t('桌面 GPU 高負載時暫緩新推論', 'Defer new inference while the display GPU is under pressure')}</span>
            </label>
            <label className="gcc-sched-checkbox">
              <input type="checkbox" checked={draft.auto_resource_recovery}
                onChange={e => onUpdate({ auto_resource_recovery: e.target.checked })} />
              <span>{t('資源不足時自動釋放閒置模型／快取', 'Automatically release idle models/cache under resource pressure')}</span>
            </label>
            <label className="gcc-field">
              <span>{t('ComfyUI 閒置卸載秒數（0 關閉，RAM ≥80% 或 Swap ≥70% 時提前回收）', 'ComfyUI idle unload (s, 0 disables, earlier at 80% RAM or 70% swap)')}</span>
              <input type="number" min={0} max={86400} value={draft.idle_cache_release_s ?? 300}
                onChange={e => onUpdate({ idle_cache_release_s: Number(e.target.value) })} />
            </label>
            <label className="gcc-field">
              <span>{t('自動調整前閒置時間 (秒)', 'Idle Time Before Recovery (s)')}</span>
              <input type="number" min={10} max={3600} value={draft.recovery_idle_s}
                onChange={e => onUpdate({ recovery_idle_s: Number(e.target.value) })} />
            </label>
            <label className="gcc-field">
              <span>{t('自動調整冷卻時間 (秒)', 'Recovery Cooldown (s)')}</span>
              <input type="number" min={10} max={3600} value={draft.recovery_cooldown_s}
                onChange={e => onUpdate({ recovery_cooldown_s: Number(e.target.value) })} />
            </label>
            <label className="gcc-sched-checkbox">
              <input
                type="checkbox"
                checked={draft.defer_batch_on_peak_tariff}
                onChange={e => onUpdate({ defer_batch_on_peak_tariff: e.target.checked })}
              />
              <span>{t('尖峰電價自動暫緩背景／批次任務', 'Defer background/batch jobs on peak tariff')}</span>
            </label>
          </div>

          <div className="gcc-sched-source-weights">
            <h3>{t('各服務公平權重加權（預設 1.0，越高配額越多）', 'Per-Service Fair-Share Weights (Default 1.0)')}</h3>
            <div className="gcc-sched-sw-add">
              <input
                value={newSvcName}
                onChange={e => setNewSvcName(e.target.value)}
                placeholder={t('服務名稱 (source)，例如 chat-api', 'Service source tag, e.g. chat-api')}
              />
              <input
                type="number"
                min={0.1}
                max={10}
                step={0.1}
                value={newSvcWeight}
                onChange={e => setNewSvcWeight(e.target.value)}
                style={{ width: 92 }}
              />
              <button type="button" className="gcc-button gcc-btn-sm" onClick={addSourceWeight}>
                <Plus size={14} /> {t('加入權重', 'Add')}
              </button>
            </div>
            {Object.keys(draft.source_weights || {}).length > 0 && (
              <div className="gcc-sched-sw-pills">
                {Object.entries(draft.source_weights).map(([src, w]) => (
                  <span className="gcc-sched-sw-pill" key={src}>
                    <code>{src}</code>
                    <b>×{w}</b>
                    <button type="button" aria-label={`Remove ${src}`} onClick={() => removeSourceWeight(src)}>
                      <Trash size={13} />
                    </button>
                  </span>
                ))}
              </div>
            )}
          </div>
        </fieldset>
      </details>
      <section className="gcc-sched-step gcc-sched-review" aria-labelledby="gcc-sched-review-title">
        <h3 id="gcc-sched-review-title"><b aria-hidden="true">3</b>{t('確認並儲存', 'Review and save')}</h3>
        <p>{t('本次設定：', 'Selected settings: ')}<strong>{t(SCHEDULING_GOALS[draft.mode].zh, SCHEDULING_GOALS[draft.mode].en)}</strong>
          {' · '}{HOST_PREFERENCE_OPTIONS.find(opt => opt.key === hostMode)?.[isZh ? 'zh' : 'en']}
          {hostMode !== 'auto' && hostStrength > 0 && t(`（加分強度 ${hostStrength.toFixed(1)}）`, ` (weight ${hostStrength.toFixed(1)})`)}
        </p>
        <p>{hostMode === 'auto' || hostStrength === 0
          ? t('依排程目標與資源保護條件選機，不額外套用主機偏好。', 'Hosts are selected by the scheduling goal and resource protections, without a host preference bonus.')
          : hostMode === 'custom' && hostOrder.length > 0
            ? t(`額外偏好「${nodesById.get(hostOrder[0])?.name ?? hostOrder[0]}」，其他主機仍可能因整體評分較高而接單。`, `Adds a preference for “${nodesById.get(hostOrder[0])?.name ?? hostOrder[0]}”; another host can still win on total score.`)
            : t('主機偏好會額外加分，最後依整體評分與可用狀態選機。', 'The host preference adds a bonus; total score and availability determine the selected host.')}</p>
        <div className="gcc-sched-save-row">
          <span className="gcc-sched-save-state" role="status">{dirty ? t('尚未套用，儲存後才會影響後續派工。', 'Not applied yet. Save to update subsequent dispatches.') : t('已儲存，後續派工使用目前設定。', 'Saved. Subsequent dispatches use these settings.')}</span>
          <div className="gcc-sched-actions">
            {dirty && <button type="button" className="gcc-button gcc-button--quiet gcc-btn-sm" disabled={saving} onClick={onReset}>{t('放棄變更', 'Discard changes')}</button>}
            <button type="button" className="gcc-button gcc-button--primary gcc-btn-sm" disabled={saving || !dirty} onClick={() => onSave(draft)}>
              {saving ? <CircleNotch size={15} className="gcc-spin" /> : <FloppyDisk size={15} />}
              {saving ? t('儲存中…', 'Saving…') : t('儲存並套用', 'Save and apply')}
            </button>
          </div>
        </div>
      </section>
    </article>
  );
}
