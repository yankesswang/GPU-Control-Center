import { useState, type ReactNode } from 'react';
import { ArrowCounterClockwise, Check, PencilSimple, X } from '@phosphor-icons/react';
import { useI18n } from '../i18n';
import { resolveComfyModelInfo, type ModelNote } from './comfyModelInfo';

interface Props {
  file: string;
  folder: string;
  note?: ModelNote | null;
  extra?: ReactNode;
  disabled?: boolean;
  onSave?: (note: ModelNote | null) => void;
}

/** Summary + tag line under a ComfyUI model name, editable in place. */
export function ComfyModelNote({ file, folder, note, extra, disabled, onSave }: Props) {
  const { t } = useI18n();
  const info = resolveComfyModelInfo(file, folder, t, note);
  const [editing, setEditing] = useState(false);
  const [summary, setSummary] = useState('');
  const [tags, setTags] = useState('');

  const startEdit = () => {
    setSummary(info.summary ?? '');
    setTags(info.tags.map(tag => tag.label).join(', '));
    setEditing(true);
  };
  const save = () => {
    onSave?.({ summary: summary.trim(), tags: tags.split(/[,，、]/).map(s => s.trim()).filter(Boolean) });
    setEditing(false);
  };

  if (editing) {
    return <div className="gcc-comfy-note-editor" onClick={e => e.stopPropagation()} onDragStart={e => { e.preventDefault(); e.stopPropagation(); }}>
      <input
        className="gcc-comfy-note-input"
        value={summary}
        maxLength={120}
        autoFocus
        placeholder={t('用途說明，例如：文字 → 圖片', 'Summary, e.g. Text → image')}
        aria-label={t('用途說明', 'Summary')}
        onChange={e => setSummary(e.target.value)}
        onKeyDown={e => { if (e.key === 'Enter') save(); if (e.key === 'Escape') setEditing(false); }}
      />
      <input
        className="gcc-comfy-note-input"
        value={tags}
        placeholder={t('標籤，用逗號分隔', 'Tags, comma separated')}
        aria-label={t('標籤', 'Tags')}
        onChange={e => setTags(e.target.value)}
        onKeyDown={e => { if (e.key === 'Enter') save(); if (e.key === 'Escape') setEditing(false); }}
      />
      <div className="gcc-comfy-note-actions">
        <button type="button" className="gcc-button gcc-button--primary gcc-btn-sm" onClick={save}><Check size={13}/>{t('儲存', 'Save')}</button>
        {info.edited && <button type="button" className="gcc-button gcc-btn-sm" title={t('清除自訂內容，改回依檔名自動判斷', 'Clear overrides and use auto-detected info')} onClick={() => { onSave?.(null); setEditing(false); }}><ArrowCounterClockwise size={13}/>{t('還原自動', 'Reset')}</button>}
        <button type="button" className="gcc-button gcc-button--quiet gcc-btn-sm" onClick={() => setEditing(false)}><X size={13}/>{t('取消', 'Cancel')}</button>
      </div>
    </div>;
  }

  const empty = !info.summary && !info.tags.length;
  if (empty && !extra && !onSave) return null;
  return <div className="gcc-clean-row-sub gcc-comfy-info">
    {extra}
    {info.summary && <span className="gcc-comfy-info-summary">{info.summary}</span>}
    {info.tags.map(tag => <span key={tag.kind + tag.label} className={`gcc-comfy-tag is-${tag.kind}`} title={tag.hint}>{tag.label}</span>)}
    {onSave && <button
      type="button"
      className={`gcc-comfy-note-edit${empty ? ' is-empty' : ''}`}
      disabled={disabled}
      title={info.edited ? t('已自訂 · 點擊編輯說明與標籤', 'Customized · edit summary & tags') : t('編輯說明與標籤', 'Edit summary & tags')}
      aria-label={t('編輯說明與標籤', 'Edit summary & tags')}
      onClick={e => { e.stopPropagation(); startEdit(); }}
    >
      <PencilSimple size={12}/>{empty && t('加入說明', 'Add note')}{info.edited && !empty && <span className="gcc-comfy-note-dot" aria-hidden="true"/>}
    </button>}
  </div>;
}
