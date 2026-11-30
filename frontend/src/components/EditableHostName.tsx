import {useId, useState} from 'react';
import {Check, CircleNotch, PencilSimple, X} from '@phosphor-icons/react';
import {api, type Node} from '../api';
import {useI18n} from '../i18n';

export function EditableHostName({node, disabled = false, onNodeChange}: {
  node: Node;
  disabled?: boolean;
  onNodeChange?: (node: Node) => void;
}) {
  const {t} = useI18n();
  const errorId = useId();
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(node.name);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');

  async function save() {
    const name = draft.trim();
    if (saving || disabled || !name) return;
    if (name === node.name) { setEditing(false); return; }
    setSaving(true);
    setError('');
    try {
      const updated = await api<Node>(`/nodes/${encodeURIComponent(node.id)}/name`, 'PATCH', {name});
      onNodeChange?.(updated);
      setEditing(false);
    } catch {
      setError(t('無法儲存主機名稱，請重試。', 'Could not save the host name. Please retry.'));
    } finally {
      setSaving(false);
    }
  }

  if (!editing) return <button type="button" className="gcc-host-name-edit" disabled={disabled}
    title={t('點選編輯主機名稱', 'Click to edit host name')}
    aria-label={t(`編輯主機名稱：${node.name}`, `Edit host name: ${node.name}`)}
    onClick={() => { setDraft(node.name); setError(''); setEditing(true); }}>
    <span>{node.name}</span><PencilSimple size={14} aria-hidden="true"/>
  </button>;

  return <form className="gcc-host-name-form" aria-busy={saving}
    onSubmit={e => { e.preventDefault(); void save(); }}
    onKeyDown={e => { if (e.key === 'Escape' && !saving) { e.preventDefault(); setEditing(false); } }}>
    <div className="gcc-rename-form">
      <input autoFocus required maxLength={100} value={draft} disabled={saving || disabled}
        aria-label={t('主機名稱', 'Host name')} aria-invalid={!!error} aria-describedby={error ? errorId : undefined}
        onFocus={e => e.currentTarget.select()} onChange={e => { setDraft(e.target.value); setError(''); }}/>
      <button type="submit" className="gcc-icon-button gcc-rename-confirm" disabled={saving || disabled || !draft.trim()}
        aria-label={t('儲存名稱', 'Save name')} title={t('儲存名稱', 'Save name')}>
        {saving ? <CircleNotch size={14} className="gcc-spin"/> : <Check size={14}/>}</button>
      <button type="button" className="gcc-icon-button" disabled={saving}
        aria-label={t('取消編輯', 'Cancel edit')} title={t('取消', 'Cancel')} onClick={() => setEditing(false)}><X size={14}/></button>
    </div>
    {error && <span id={errorId} role="alert" className="gcc-field-help is-error">{error}</span>}
  </form>;
}
