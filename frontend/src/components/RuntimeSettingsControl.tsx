import {useEffect, useRef, useState} from 'react';
import {CircleNotch, Lightning, X} from '@phosphor-icons/react';
import {api, ApiError, type Node} from '../api';
import {useI18n} from '../i18n';

type AutostartRuntime = 'lmstudio' | 'ollama';
const RUNTIMES: {id: AutostartRuntime; label: string}[] = [
  {id: 'lmstudio', label: 'LM Studio'},
  {id: 'ollama', label: 'Ollama'},
];

function autostartStateText(node: Node, t: (zh: string, en: string) => string): string {
  const state = node.runtime_autostart_state;
  if (!state) return '';
  const name = state.runtime === 'ollama' ? 'Ollama' : 'LM Studio';
  switch (state.result) {
    case 'starting': return t(`正在啟動 ${name}…`, `Starting ${name}…`);
    case 'started': return t(`已自動啟動 ${name}`, `${name} was started automatically`);
    case 'not_installed': return t(`這台主機找不到 ${name}，請先安裝。`, `${name} is not installed on this host.`);
    case 'skipped': return t(`${name} 的位址不在本機，無法自動啟動。`, `${name} URL is not local; cannot start it.`);
    case 'failed': return t(`自動啟動 ${name} 失敗，稍後會再試。`, `Failed to start ${name}; will retry shortly.`);
    default: return '';
  }
}

export function RuntimeSettingsControl({node, busy, onNodeChange}: {node: Node; busy: boolean; onNodeChange?: (node: Node) => void}) {
  const {t} = useI18n();
  const [open, setOpen] = useState(false);
  if (node.mode === 'demo') return null;
  const label = t('模型服務設定', 'Model runtime settings');
  return <>
    <button type="button" className="gcc-icon-button" disabled={busy} aria-label={label} title={label}
      onClick={() => setOpen(true)}><Lightning size={16} aria-hidden="true"/></button>
    {open && <RuntimeSettingsDialog node={node} onNodeChange={onNodeChange} onClose={() => setOpen(false)}/>}
  </>;
}

function RuntimeSettingsDialog({node, onClose, onNodeChange}: {node: Node; onClose: () => void; onNodeChange?: (node: Node) => void}) {
  const {t} = useI18n();
  const ref = useRef<HTMLDialogElement>(null);
  const initialRuntime: AutostartRuntime = node.default_runtime === 'ollama' ? 'ollama' : 'lmstudio';
  const [runtime, setRuntime] = useState<AutostartRuntime>(initialRuntime);
  const [autostart, setAutostart] = useState(node.runtime_autostart !== false);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    const dialog = ref.current;
    dialog?.showModal();
    return () => dialog?.close();
  }, []);

  async function save() {
    setPending(true); setError('');
    try {
      const updated = await api<Node>(`/nodes/${encodeURIComponent(node.id)}/runtime-settings`, 'PATCH',
        {default_runtime: runtime, runtime_autostart: autostart});
      onNodeChange?.(updated);
      onClose();
    } catch (e) {
      setError(e instanceof ApiError ? e.message : t('儲存失敗，請稍後再試。', 'Save failed. Try again.'));
    } finally {
      setPending(false);
    }
  }

  const stateText = autostartStateText(node, t);
  const changed = runtime !== initialRuntime || autostart !== (node.runtime_autostart !== false);

  return <dialog ref={ref} className="gcc-dialog gcc-create-dialog gcc-ssh-dialog" aria-labelledby={`runtime-settings-${node.id}`}
    onCancel={e => { if (pending) e.preventDefault(); else onClose(); }}>
    <div className="gcc-dialog-head">
      <span><Lightning size={16}/>{t('模型服務設定', 'Model Runtime Settings')}</span>
      <button type="button" className="gcc-icon-button" aria-label={t('關閉', 'Close')} disabled={pending} onClick={onClose}><X size={20}/></button>
    </div>
    <div className="gcc-create-body gcc-ssh-body">
      <div className="gcc-ssh-title-row"><h2 id={`runtime-settings-${node.id}`}>{node.name}</h2></div>

      <div className="gcc-ssh-section">
        <div className="gcc-ssh-section-head"><span>{t('預設模型服務', 'Default runtime')}</span></div>
        <div className="gcc-ssh-segmented" role="radiogroup" aria-label={t('預設模型服務', 'Default runtime')}>
          {RUNTIMES.map(rt => <button key={rt.id} type="button" role="radio" aria-checked={runtime === rt.id}
            className={`gcc-ssh-seg-btn${runtime === rt.id ? ' is-active' : ''}`} disabled={pending}
            onClick={() => setRuntime(rt.id)}>{rt.label}</button>)}
        </div>
        <span className="gcc-field-help">{t('排程與模型管理會優先使用這個服務。', 'Scheduling and model management prefer this runtime.')}</span>
      </div>

      <div className="gcc-ssh-section">
        <label className="gcc-sched-checkbox">
          <input type="checkbox" checked={autostart} disabled={pending} onChange={e => setAutostart(e.target.checked)}/>
          <span>{t('沒開時自動啟動', 'Start it automatically when it is not running')}</span>
        </label>
        <span className="gcc-field-help">{node.connection_host
          ? t('遠端主機需已連上 SSH 硬體監測，系統會透過 SSH 啟動服務並開放給區網連線。', 'Remote hosts need SSH monitoring connected; the service is started over SSH and opened to the local network.')
          : t('本機 agent 會在偵測到服務沒開時直接啟動它。', 'The local agent starts the service when it detects it is not running.')}</span>
        {autostart && node.connection_host && !node.ssh_telemetry?.connected &&
          <span className="gcc-field-help is-error">{t('SSH 硬體監測未連線，目前無法自動啟動。', 'SSH monitoring is not connected, so autostart cannot run now.')}</span>}
        {stateText && <span role="status" className="gcc-field-help">{stateText}</span>}
      </div>

      {error && <p role="alert" className="gcc-field-help is-error">{error}</p>}
    </div>
    <div className="gcc-create-actions">
      <div>
        <button type="button" className="gcc-button" disabled={pending} onClick={onClose}>{t('取消', 'Cancel')}</button>
        <button type="button" className="gcc-button gcc-button--primary" disabled={pending || !changed} onClick={() => void save()}>
          {pending && <CircleNotch size={17} className="gcc-spin"/>}{t('儲存', 'Save')}
        </button>
      </div>
    </div>
  </dialog>;
}
