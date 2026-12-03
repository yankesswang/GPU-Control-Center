import type { Model, Node, SlaClass } from '../api';
import { useI18n } from '../i18n';

/** Optional job name, source, priority, SLA, deadline, preferred host and fallback model. */
export function CreateJobSchedulingFields({ name, setName, source, setSource, priority, setPriority, slaClass, setSlaClass, deadlineSeconds, setDeadlineSeconds, preferredNodeId, setPreferredNodeId, fallbackModel, setFallbackModel, nodes, llmModels, model, isComfy, busy }: {
  name: string;
  setName: (value: string) => void;
  source: string;
  setSource: (value: string) => void;
  priority: string;
  setPriority: (value: string) => void;
  slaClass: SlaClass | '';
  setSlaClass: (value: SlaClass | '') => void;
  deadlineSeconds: string;
  setDeadlineSeconds: (value: string) => void;
  preferredNodeId: string;
  setPreferredNodeId: (value: string) => void;
  fallbackModel: string;
  setFallbackModel: (value: string) => void;
  nodes: Node[];
  llmModels: Model[];
  model: string;
  isComfy: boolean;
  busy: boolean;
}) {
  const { t } = useI18n();
  return (
    <details className="gcc-disclosure gcc-advanced">
      <summary>{t('進階排程與路由設定', 'Advanced Scheduling & Routing')}</summary>
      <div className="gcc-form-grid">
        <label className="gcc-field"><span>{t('任務名稱（選填）', 'Job Name (opt)')}</span><input value={name} onChange={e => setName(e.target.value)} placeholder={isComfy ? t('ComfyUI 影像生成', 'ComfyUI Image Generation') : t('文字推論', 'Text Inference')} maxLength={120} disabled={busy} /></label>
        <label className="gcc-field"><span>{t('來源應用', 'Source App')}</span><input value={source} onChange={e => setSource(e.target.value)} required maxLength={80} disabled={busy} /></label>
        <label className="gcc-field"><span>{t('優先級（0–10）', 'Priority (0–10)')}</span><input type="number" min={0} max={10} value={priority} onChange={e => setPriority(e.target.value)} required disabled={busy} /></label>
        <label className="gcc-field"><span>{t('SLA 等級', 'SLA Class')}</span><select value={slaClass} onChange={e => setSlaClass(e.target.value as SlaClass | '')} disabled={busy}><option value="">{t('標準 (預設)', 'Standard (Default)')}</option><option value="realtime">{t('即時 (realtime)', 'Realtime')}</option><option value="interactive">{t('互動 (interactive)', 'Interactive')}</option><option value="batch">{t('批次 (batch)', 'Batch')}</option><option value="background">{t('背景 (background)', 'Background')}</option></select></label>
        <label className="gcc-field"><span>{t('截止時間（秒，選填）', 'Deadline (s, optional)')}</span><input type="number" min={5} max={86400} placeholder="—" value={deadlineSeconds} onChange={e => setDeadlineSeconds(e.target.value)} disabled={busy} /></label>
        <label className="gcc-field"><span>{t('偏好主機（選填）', 'Preferred Host (opt)')}</span><select value={preferredNodeId} onChange={e => setPreferredNodeId(e.target.value)} disabled={busy}><option value="">{t('交由演算法自動挑選', 'Auto-select by algorithm')}</option>{nodes.map(n => <option key={n.id} value={n.id}>{n.name}</option>)}</select></label>
        {!isComfy && <label className="gcc-field"><span>{t('備援模型（選填）', 'Fallback Model (opt)')}</span><select value={fallbackModel} onChange={e => setFallbackModel(e.target.value)} disabled={busy}><option value="">{t('不降級', 'No fallback')}</option>{llmModels.filter(m => m.id !== model).map(m => <option key={m.id} value={m.id}>{m.display_name || m.name}</option>)}</select></label>}
      </div>
    </details>
  );
}
