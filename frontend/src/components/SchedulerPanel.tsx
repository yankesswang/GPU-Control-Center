import { useCallback, useEffect, useRef, useState } from 'react';
import { Check, WarningCircle, X } from '@phosphor-icons/react';
import { api, type Model, type SchedulerDecisionItem, type SchedulerPolicy, type SchedulerState } from '../api';
import { useI18n } from '../i18n';
import { Skeleton } from './ui';
import { buildPolicyPayload } from './schedulerPayload';
import { DecisionLog } from './DecisionLog';
import { DispatchSimulator, useSimulationModel } from './DispatchSimulator';
import { SchedulerHealthSection } from './SchedulerHealthSection';
import { SchedulerPolicyCard } from './SchedulerPolicyCard';
import { SchedulerSummary } from './SchedulerSummary';

/** Scheduler workspace: loads policy/state/decisions, owns the draft policy and composes the section components. */
export function SchedulerPanel({
  models,
  onOpenJob,
}: {
  models: Model[];
  onOpenJob: (id: string) => void;
}) {
  const { t, translateApiText, apiErrorText } = useI18n();
  const [state, setState] = useState<SchedulerState | null>(null);
  const [draft, setDraft] = useState<SchedulerPolicy | null>(null);
  const [dirty, setDirty] = useState(false);
  // Refs, not state, so a poll that started before an edit or save never overwrites the operator's draft.
  const dirtyRef = useRef(false);
  const draftEpochRef = useRef(0);
  const [saving, setSaving] = useState(false);
  const [savedToast, setSavedToast] = useState('');
  const [error, setError] = useState('');
  const simulationModel = useSimulationModel(models);

  // Decision log filter
  const [actionFilter, setActionFilter] = useState<string>('all');
  const [decisions, setDecisions] = useState<SchedulerDecisionItem[]>([]);

  const load = useCallback(async () => {
    const startEpoch = draftEpochRef.current;
    try {
      const qs = actionFilter === 'all' ? '?limit=40' : `?limit=40&action=${encodeURIComponent(actionFilter)}`;
      const [st, decs] = await Promise.all([
        api<SchedulerState>('/scheduler/state?decision_limit=30'),
        api<SchedulerDecisionItem[]>(`/scheduler/decisions${qs}`),
      ]);
      setState(st);
      setDecisions(decs);
      setDraft(prev => (prev && (dirtyRef.current || draftEpochRef.current !== startEpoch) ? prev : st.policy));
      setError('');
    } catch (e) {
      setError(apiErrorText(e, t('無法載入排程狀態', 'Failed to load scheduler state')));
    }
  }, [actionFilter, t, translateApiText]);

  useEffect(() => {
    void load();
    const id = setInterval(() => void load(), 3000);
    return () => clearInterval(id);
  }, [load]);

  useEffect(() => {
    if (!savedToast) return;
    const id = setTimeout(() => setSavedToast(''), 2400);
    return () => clearTimeout(id);
  }, [savedToast]);

  async function savePolicy(nextPolicy: SchedulerPolicy, applyPreset = false) {
    setSaving(true);
    setError('');
    try {
      const updated = await api<SchedulerPolicy>('/scheduler/policy', 'PUT', buildPolicyPayload(nextPolicy, applyPreset));
      draftEpochRef.current += 1;
      dirtyRef.current = false;
      setDraft(updated);
      setDirty(false);
      setSavedToast(t('排程策略已即時生效', 'Scheduler policy applied live'));
      await load();
    } catch (e) {
      setError(apiErrorText(e, t('儲存策略失敗', 'Failed to update policy')));
    } finally {
      setSaving(false);
    }
  }

  function updateDraft(patch: Partial<SchedulerPolicy>) {
    draftEpochRef.current += 1;
    dirtyRef.current = true;
    setDraft(prev => (prev ? { ...prev, ...patch } : prev));
    setDirty(true);
  }

  if (!state || !draft) {
    return error ? (
      <div className="gcc-alert" role="alert">
        <WarningCircle size={20} />
        <p>{error}</p>
      </div>
    ) : (
      <Skeleton rows={5} />
    );
  }

  return (
    <section className="gcc-sched-workspace" aria-label={t('動態排程與路由控制中心', 'Dynamic Scheduler & Routing Center')}>
      {error && (
        <div className="gcc-alert" role="alert">
          <WarningCircle size={20} />
          <p>{error}</p>
          <button className="gcc-icon-button" aria-label={t('關閉錯誤', 'Dismiss')} onClick={() => setError('')}>
            <X size={18} />
          </button>
        </div>
      )}

      {savedToast && (
        <div className="gcc-sched-toast" role="status">
          <Check size={16} />
          <span>{savedToast}</span>
        </div>
      )}

      <SchedulerSummary state={state} draft={draft} />

      <SchedulerPolicyCard
        state={state}
        draft={draft}
        dirty={dirty}
        saving={saving}
        onUpdate={updateDraft}
        onSave={(policy, applyPreset) => void savePolicy(policy, applyPreset)}
        onReset={() => { draftEpochRef.current += 1; dirtyRef.current = false; setDraft(state.policy); setDirty(false); }}
      />

      <SchedulerHealthSection state={state} fairnessWindowS={draft.fairness_window_s} onOpenJob={onOpenJob} />

      <DispatchSimulator {...simulationModel} onError={setError} />

      <DecisionLog decisions={decisions} actionFilter={actionFilter} onFilter={setActionFilter} onOpenJob={onOpenJob} />
    </section>
  );
}
