import {useEffect, useId, useRef, useState, type FormEvent} from 'react';
import {Check, CircleNotch, Copy, Cpu, Eye, EyeSlash, GearSix, Key, LockSimple, X} from '@phosphor-icons/react';
import {api, ApiError, type Node} from '../api';
import {useI18n} from '../i18n';

type LoginResult = {connected:true;node:Node};
type PublicKeyInfo = {public_key:string;fingerprint:string;key_type:string};
type KeyMode = 'install_key' | 'key';

export function sshErrorMessage(code:string|null|undefined, t:(zh:string,en:string)=>string) {
  switch (code) {
    case 'ssh_auth_failed': return t('遠端帳號或密碼錯誤，或遠端 SSH 未允許密碼登入。','Remote username or password is invalid, or SSH password login is disabled.');
    case 'ssh_key_auth_failed': return t('SSH 金鑰驗證失敗。請確認公鑰已貼進遠端 authorized_keys，或改用「自動配對」。','SSH key auth failed. Confirm the public key is in authorized_keys, or switch to Auto Pair.');
    case 'ssh_key_install_failed': return t('無法自動寫入遠端公鑰。請切到「手動貼公鑰」複製公鑰後再連線。','Could not install the public key automatically. Switch to Manual Key and paste it on the remote host.');
    case 'ssh_key_unavailable': return t('中央服務無法讀取或建立 SSH 金鑰，請檢查後端資料目錄權限。','Central server could not load or create its SSH keypair. Check backend volume permissions.');
    case 'ssh_host_key_mismatch': return t('遠端主機金鑰與信任紀錄不同，請核對 GCC_SSH_KNOWN_HOSTS。','Remote host key differs from GCC_SSH_KNOWN_HOSTS.');
    case 'ssh_host_key_unconfigured': return t('尚未在中央服務登記此位址與連接埠的 SSH 主機金鑰（GCC_SSH_KNOWN_HOSTS）。','No trusted host key configured in GCC_SSH_KNOWN_HOSTS for this address and port.');
    case 'ssh_platform_unsupported': return t('無法辨識遠端系統（僅支援 Linux、Windows、macOS）。','Unsupported remote platform (Linux, Windows, and macOS are supported).');
    case 'ssh_probe_failed': return t('無法讀取硬體資訊。Linux/macOS 需 Python 3，Windows 需 PowerShell 與 CIM 權限。','Cannot read hardware metrics. Linux/macOS require Python 3; Windows requires PowerShell and CIM.');
    case 'ssh_connection_failed': return t('無法連上 SSH，請檢查主機位址、連接埠、SSH 服務或防火牆。','Cannot reach SSH. Check host address, port, SSH service, and firewall.');
    default: return '';
  }
}

export function SSHTelemetryControl({node,busy,compact=false,onNodeChange}:{node:Node;busy:boolean;compact?:boolean;onNodeChange?:(node:Node)=>void}) {
  const {t} = useI18n();
  const [open,setOpen] = useState(false);
  if (!node.connection_host || node.mode === 'demo') return null;
  const ssh = node.ssh_telemetry;
  const isKey = Boolean(ssh?.auto_connect || ssh?.auth_mode === 'key');
  if (compact && ssh?.connected) {
    const tooltip = isKey
      ? t('遠端連線設定（SSH Key 自動連線中）','Remote connection settings (SSH key auto-connect active)')
      : t('遠端連線設定（SSH 監測中）','Remote connection settings (SSH monitoring active)');
    return <>
      <button type="button" className="gcc-icon-button" disabled={busy}
        aria-label={tooltip} title={tooltip}
        onClick={()=>setOpen(true)}><GearSix size={16} aria-hidden="true"/></button>
      {open && <SSHTelemetryDialog node={node} onNodeChange={onNodeChange} onClose={()=>setOpen(false)}/>}
    </>;
  }
  const label = ssh?.connected
    ? t('遠端連線設定','Remote Connection Settings')
    : ssh?.auto_connect
      ? t('管理 SSH Key','Manage SSH Key')
      : t('設定遠端連線','Set Up Remote Connection');
  return <>
    <button type="button" className="gcc-button gcc-button--quiet gcc-btn-sm" disabled={busy}
      title={t('設定 SSH Key 自動連線與硬體監測','Configure SSH key auto-connect and hardware monitoring')}
      onClick={()=>setOpen(true)}>{ssh?.connected ? <GearSix size={15}/> : isKey ? <Key size={15}/> : <Cpu size={15}/>}{label}</button>
    {open && <SSHTelemetryDialog node={node} onNodeChange={onNodeChange} onClose={()=>setOpen(false)}/>}
  </>;
}

export function SSHTelemetryDialog({node,onClose,onNodeChange}:{node:Node;onClose:()=>void;onNodeChange?:(node:Node)=>void}) {
  const {t} = useI18n();
  const ref = useRef<HTMLDialogElement>(null);
  const ssh = node.ssh_telemetry;
  const [mode,setMode] = useState<KeyMode>(ssh?.auto_connect ? 'key' : 'install_key');
  const [username,setUsername] = useState(ssh?.username || '');
  const [password,setPassword] = useState('');
  const [showPassword,setShowPassword] = useState(false);
  const passwordId = useId();
  const [port,setPort] = useState(String(ssh?.port || 22));
  const [operationPassword,setOperationPassword] = useState('');
  const [showOpPassword,setShowOpPassword] = useState(false);
  const opPasswordId = useId();
  const [pubKey,setPubKey] = useState<PublicKeyInfo | null>(null);
  const [copied,setCopied] = useState(false);
  const needsUnlock = Boolean(node.auth_required && !node.auth_unlocked);
  const [pending,setPending] = useState(false);
  const [error,setError] = useState('');

  useEffect(()=>{
    const dialog=ref.current;
    dialog?.showModal();
    let active = true;
    api<PublicKeyInfo>('/ssh-telemetry/public-key')
      .then(info=>{ if (active) setPubKey(info); })
      .catch(()=>{ /* Handled on submit if unavailable. */ });
    return ()=>{ active = false; dialog?.close(); };
  },[]);

  const validPort = /^\d+$/.test(port) && Number(port)>=1 && Number(port)<=65535;
  const needsRemotePassword = mode === 'install_key';
  const canSubmit = !pending && Boolean(username.trim()) && validPort
    && (!needsRemotePassword || Boolean(password))
    && (!needsUnlock || Boolean(operationPassword));

  function message(e:unknown) {
    if (e instanceof ApiError) {
      const mapped = sshErrorMessage(e.code, t);
      if (mapped) return mapped;
      if (e.status===429) return t('嘗試次數過多，請稍後再試。','Too many attempts. Try again later.');
      if (e.authRequired) return t('請先解鎖主機，再設定硬體監測。','Unlock this host before configuring hardware monitoring.');
      return e.message;
    }
    return t('連線逾時或中斷，請稍後重試。','Connection timed out or interrupted. Try again.');
  }

  async function copyPublicKey() {
    if (!pubKey?.public_key) return;
    try {
      await navigator.clipboard.writeText(pubKey.public_key);
      setCopied(true);
      window.setTimeout(()=>setCopied(false), 1800);
    } catch { /* Clipboard unavailable. */ }
  }

  async function connect(event:FormEvent) {
    event.preventDefault();
    if (!canSubmit) return;
    setShowPassword(false);
    setShowOpPassword(false);
    setPending(true);setError('');
    try {
      const body: Record<string, unknown> = {
        username: username.trim(),
        port: Number(port),
        auth_mode: mode,
        operation_password: needsUnlock ? operationPassword : null,
      };
      if (needsRemotePassword) body.password = password;
      const result = await api<LoginResult>(`/nodes/${encodeURIComponent(node.id)}/ssh-telemetry/connect`,'POST',body,30000);
      onNodeChange?.(result.node);
      setPassword('');
      setOperationPassword('');
      onClose();
    } catch(e) {setPassword('');setError(message(e));}
    finally {setPending(false);}
  }

  async function disconnect() {
    setPending(true);setError('');
    try {
      const updated = await api<Node>(`/nodes/${encodeURIComponent(node.id)}/ssh-telemetry`,'DELETE');
      onNodeChange?.(updated);
      onClose();
    }
    catch(e) {setError(message(e));}
    finally {setPending(false);}
  }

  const platformName = ssh?.platform ? {linux:'Linux', darwin:'macOS', windows:'Windows'}[ssh.platform] : null;
  const lastRetryError = !ssh?.connected && ssh?.auto_connect && ssh?.last_error
    ? sshErrorMessage(ssh.last_error, t)
    : '';

  return <dialog ref={ref} className="gcc-dialog gcc-create-dialog gcc-ssh-dialog" aria-labelledby="ssh-telemetry-title" onCancel={e=>{if(pending)e.preventDefault();else onClose();}}>
    <form onSubmit={event=>void connect(event)} autoComplete="off">
      <div className="gcc-dialog-head">
        <span><Key size={16}/>{t('SSH 硬體監測','SSH Hardware Monitoring')}</span>
        <button type="button" className="gcc-icon-button" aria-label={t('關閉','Close')} disabled={pending} onClick={onClose}><X size={20}/></button>
      </div>
      <div className="gcc-create-body gcc-ssh-body">
        <div className="gcc-ssh-title-row">
          <h2 id="ssh-telemetry-title">{node.name}</h2>
          <span className="gcc-ssh-host-pill">{node.connection_host}</span>
          {ssh?.connected && <span role="status" className="gcc-ssh-status-pill">
            {t('已連線','Connected')}{platformName ? ` · ${platformName}` : ''}
          </span>}
        </div>
        <p className="gcc-ssh-subtitle">{t('配對一次 SSH 金鑰後，系統會持續監測硬體並在重啟時自動重連。','Pair an SSH key once to monitor hardware continuously and reconnect automatically after restarts.')}</p>

        {lastRetryError && <div role="status" className="gcc-host-test-result is-error">
          <div><p>{t('自動重連失敗：','Auto-reconnect failed: ')}{lastRetryError}</p></div>
        </div>}

        <div className="gcc-ssh-segmented" role="tablist" aria-label={t('配對方式','Pairing method')}>
          <button type="button" role="tab" aria-selected={mode==='install_key'}
            className={`gcc-ssh-seg-btn${mode==='install_key' ? ' is-active' : ''}`}
            disabled={pending} onClick={()=>{setMode('install_key');setError('');}}>
            {t('自動配對（推薦）','Auto Pair')}
          </button>
          <button type="button" role="tab" aria-selected={mode==='key'}
            className={`gcc-ssh-seg-btn${mode==='key' ? ' is-active' : ''}`}
            disabled={pending} onClick={()=>{setMode('key');setPassword('');setError('');}}>
            {t('手動貼公鑰','Manual Key')}
          </button>
        </div>

        {mode === 'key' && <div className="gcc-ssh-section">
          <div className="gcc-ssh-section-head">
            <span>{t('步驟 1 · 複製公鑰到遠端主機','Step 1 · Add Public Key to Remote Host')}</span>
            {pubKey && <button type="button" className="gcc-button gcc-button--quiet gcc-btn-sm" onClick={()=>void copyPublicKey()}>
              {copied ? <Check size={14}/> : <Copy size={14}/>}
              {copied ? t('已複製','Copied') : t('複製公鑰','Copy')}
            </button>}
          </div>
          {pubKey
            ? <code className="gcc-ssh-pubkey-code">{pubKey.public_key}</code>
            : <p className="gcc-field-help">{t('讀取公鑰中…','Loading public key…')}</p>}
          <span className="gcc-field-help">{t('貼到遠端 ~/.ssh/authorized_keys（Windows 管理員為 C:\\ProgramData\\ssh\\administrators_authorized_keys）。','Add to ~/.ssh/authorized_keys on the remote host (or C:\\ProgramData\\ssh\\administrators_authorized_keys for Windows admins).')}</span>
        </div>}

        <div className="gcc-ssh-section">
          <div className="gcc-ssh-section-head">
            <span>{mode === 'key'
              ? t('步驟 2 · 遠端 SSH 帳號','Step 2 · Remote SSH Account')
              : t(`遠端電腦登入資訊（${node.connection_host}）`,`Remote Computer Login (${node.connection_host})`)}</span>
          </div>
          <div className="gcc-ssh-user-port">
            <label className="gcc-field">
              <span>{t('遠端帳號','Remote Username')}</span>
              <input autoFocus autoComplete="off" name="ssh_remote_username" placeholder={t('例如 emily','e.g. emily')}
                value={username} maxLength={128} disabled={pending} required onChange={e=>setUsername(e.target.value)}/>
            </label>
            <label className="gcc-field">
              <span>{t('Port','Port')}</span>
              <input inputMode="numeric" type="number" min={1} max={65535} value={port} disabled={pending} required onChange={e=>setPort(e.target.value)}/>
            </label>
          </div>
          {needsRemotePassword && <div className="gcc-field">
            <label htmlFor={passwordId}>{t('遠端密碼','Remote Password')} <small>{t('一次性，不儲存','one-time, never stored')}</small></label>
            <div className="gcc-password-wrap">
              <input id={passwordId} type={showPassword ? 'text' : 'password'} autoComplete="new-password" name="ssh_remote_password"
                value={password} maxLength={1024} disabled={pending} required onChange={e=>setPassword(e.target.value)}
                aria-describedby={passwordId + '-help'}/>
              <button type="button" className="gcc-icon-button gcc-password-toggle" disabled={pending}
                aria-label={showPassword ? t('隱藏密碼','Hide password') : t('顯示密碼','Show password')}
                aria-controls={passwordId} onClick={()=>setShowPassword(visible=>!visible)}>
                {showPassword ? <EyeSlash size={17}/> : <Eye size={17}/>}
              </button>
            </div>
            <span id={passwordId + '-help'} className="gcc-field-help">{t('僅用於本次自動寫入 SSH 公鑰，驗證成功後立即清除。','Used once to install the SSH public key, then discarded immediately.')}</span>
          </div>}
        </div>

        {needsUnlock && <div className="gcc-ssh-section gcc-ssh-unlock-section">
          <div className="gcc-ssh-section-head">
            <span><LockSimple size={14}/>{t('控制台主機解鎖','Console Host Unlock')}</span>
          </div>
          <div className="gcc-field">
            <label htmlFor={opPasswordId}>{t('主機操作密碼','Host Operation Password')}</label>
            <div className="gcc-password-wrap">
              <input id={opPasswordId} type={showOpPassword ? 'text' : 'password'} autoComplete="new-password" name="gcc_host_operation_password"
                placeholder={t('輸入在控制台設定的保護密碼','Enter console protection password')}
                value={operationPassword} maxLength={128} disabled={pending}
                required onChange={e=>setOperationPassword(e.target.value)}
                aria-describedby={opPasswordId + '-help'}/>
              <button type="button" className="gcc-icon-button gcc-password-toggle" disabled={pending}
                aria-label={showOpPassword ? t('隱藏密碼','Hide password') : t('顯示密碼','Show password')}
                aria-controls={opPasswordId} onClick={()=>setShowOpPassword(visible=>!visible)}>
                {showOpPassword ? <EyeSlash size={17}/> : <Eye size={17}/>}
              </button>
            </div>
            <span id={opPasswordId + '-help'} className="gcc-field-help">{t('與上方遠端電腦密碼不同；此主機在控制台已上鎖，須驗證才能修改監測設定。','Separate from the remote password; required because this host is locked in the console.')}</span>
          </div>
        </div>}

        {error && <p role="alert" className="gcc-field-help is-error">{error}</p>}
      </div>
      <div className="gcc-create-actions">
        {(ssh?.connected || ssh?.auto_connect) && !needsUnlock && <button type="button" className="gcc-button gcc-button--danger" disabled={pending} onClick={()=>void disconnect()}>
          {ssh?.auto_connect ? t('停用監測','Disable') : t('中斷監測','Disconnect')}
        </button>}
        <div>
          <button type="button" className="gcc-button" disabled={pending} onClick={onClose}>{t('取消','Cancel')}</button>
          <button type="submit" className="gcc-button gcc-button--primary" disabled={!canSubmit}>
            {pending && <CircleNotch size={17} className="gcc-spin"/>}
            {pending
              ? (mode==='install_key' ? t('配對中…','Pairing…') : t('連線中…','Connecting…'))
              : (mode==='install_key' ? t('開始配對並連線','Pair & Connect') : t('啟用自動連線','Enable Auto-Connect'))}
          </button>
        </div>
      </div>
    </form>
  </dialog>;
}
