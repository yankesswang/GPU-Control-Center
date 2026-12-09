import { FlowArrow, UploadSimple } from '@phosphor-icons/react';
import { useI18n } from '../i18n';
import type { ComfyGenForm } from './useCreateJobForm';

/** ComfyUI API-format workflow JSON and optional per-node overrides. */
export function CreateJobComfyWorkflowFields({ comfy, busy }: { comfy: ComfyGenForm; busy: boolean }) {
  const { t } = useI18n();
  const { comfyGen, updateComfy, handleWorkflowFile } = comfy;
  return (
    <div className="gcc-param-panel">
      <div className="gcc-param-panel-head">
        <div>
          <h3><FlowArrow size={15} />{t('ComfyUI API Workflow JSON', 'ComfyUI API Workflow JSON')}</h3>
          <p>{t('請使用 ComfyUI 的「Export (API)」格式貼上或匯入 JSON 檔案。', 'Paste or import a workflow exported in ComfyUI API Format.')}</p>
        </div>
        <label className="gcc-button gcc-button--quiet gcc-btn-sm gcc-file-btn">
          <UploadSimple size={14} />{t('匯入 JSON', 'Import JSON')}
          <input type="file" accept=".json,application/json" hidden disabled={busy} onChange={e => handleWorkflowFile(e.target.files?.[0] || null)} />
        </label>
      </div>
      <label className="gcc-field" style={{ marginBlock: 0 }}>
        <span>{t('Workflow JSON', 'Workflow JSON')} <small>{t('必填', 'Required')}</small></span>
        <textarea
          name="workflow"
          rows={8}
          className="gcc-mono-textarea"
          value={comfyGen.workflowJson}
          onChange={e => updateComfy('workflowJson', e.target.value)}
          required
          disabled={busy}
          placeholder={'{\n  "6": { "class_type": "KSampler", "inputs": { "seed": 42, "steps": 20, ... } }\n}'}
        />
      </label>
      <label className="gcc-field" style={{ marginBlock: 0 }}>
        <span>{t('節點參數覆寫 (Overrides JSON)', 'Node Overrides JSON')} <small>{t('選填', 'Optional')}</small></span>
        <textarea
          name="overrides"
          rows={3}
          className="gcc-mono-textarea"
          value={comfyGen.overridesJson}
          onChange={e => updateComfy('overridesJson', e.target.value)}
          disabled={busy}
          placeholder={'{"6": {"seed": 12345, "steps": 25, "cfg": 6.5}}'}
        />
      </label>
    </div>
  );
}
