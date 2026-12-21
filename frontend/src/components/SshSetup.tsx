import {HardwareSummary, RuntimeModels, type HardwareSample} from './RemoteInventory';
import type {Node,Job} from '../api';
import {useEffect, useRef, useState} from 'react';
import {ArrowClockwise, CircleNotch, Eye, EyeSlash, Fingerprint, CheckCircle, WarningCircle} from '@phosphor-icons/react';
type DiscoveryResult = {ok:boolean;services?:{provider:string}[];checks?:{provider:string;reason?:string}[]};
import {api, ApiError} from '../api';
import {useI18n} from '../i18n';
import {HostUnlockDialog} from './HostAuthDialogs';

type Unit = {id:string; name:string; scope:'user'|'system'|'app'; canStart?:boolean; canStop?:boolean; state:string};
type Inventory = {hardware?:HardwareSample;other_models?:Record<string,string[]>;local?:string[];models?:string[]; system:string; units:Unit[]; partial?:boolean; unsupported?:boolean};
type Props = {
  host?:{name:string;ip:string};
  onAdded:()=>Promise<void>;
  onCancel:()=>void;
};

export function SshSetup({onAdded, onCancel, host}: Props) {
  const {t,translateApiText} = useI18n();
  const [name,setName] = useState(host?.name || '');
  const [address,setAddress] = useState(host?.ip || '');
  const [username,setUsername] = useState('');
  const [password,setPassword] = useState('');
  const [remember,setRemember]=useState(false);
  const [canSave,setCanSave]=useState(false);
  const [saved,setSaved]=useState(false);
  const [visible,setVisible] = useState(false);
  const [key,setKey] = useState('');
  const [registration,setRegistration] = useState<{created:boolean;name:string}>();
  const [inventory,setInventory] = useState<Inventory>();
  const [discovery,setDiscovery] = useState<DiscoveryResult>();
  const [progress,setProgress] = useState('');
  const [error,setError] = useState('');
  const feedback = useRef<HTMLDivElement>(null);
  const mounted = useRef(false);
  const inFlight = useRef(false);
  const actionInFlight = useRef(false);
  const [unlockTarget, setUnlockTarget] = useState<{node:Node; pendingAction?:{label:string; run:()=>Promise<void>}} | null>(null);
  const [guardBlocked, setGuardBlocked] = useState(false);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      setPassword('');
      setVisible(false);
    };
  }, []);
  useEffect(() => {feedback.current?.scrollIntoView({block:'nearest'});}, [key,inventory,error,registration]);
  const ip = address.trim();
  const [live,setLive]=useState<Node>();
  const [pending,setPending]=useState(false);
  const busy = !!progress || pending;
  useEffect(()=>{
    if (!registration) return;
    let closed=false;
    async function refresh() {
      try {
        const nodes=await api<Node[]>('/nodes');
        if(!closed && mounted.current) {
          const node=nodes.find(n=>n.connection_host===ip);
          setLive(node);
          const services=(['lmstudio','ollama','comfyui','vllm','llamacpp','mlx'] as const)
            .filter(k=>node?.metrics[k]?.status==='online').map(provider=>({provider}));
          setDiscovery({ok:services.length>0,services});
        }
      } catch { if(!closed && mounted.current) setLive(undefined); }
    }
    void refresh();
    const timer=window.setInterval(refresh,2000);
    return ()=>{closed=true;window.clearInterval(timer);};
  },[registration,ip]);
  async function modelAction(model:string,action:'load'|'unload') {
    if(!live || busy || actionInFlight.current) return;
    const label = `${action === 'load' ? t('載入', 'Load') : t('卸載', 'Unload')} ${model}`;
    const runAction = async () => {
      if (!mounted.current || actionInFlight.current) return;
      actionInFlight.current = true;
      setPending(true);setError('');
      setProgress(action==='load'?t('載入中…','Loading…'):t('卸載中…','Unloading…'));
      try {
        const job=await api<Job>('/nodes/'+encodeURIComponent(live.id)+'/model-actions','POST',{model,action});
        for(let i=0;i<120 && mounted.current;i++){
          await new Promise(resolve=>setTimeout(resolve,1000));
          if (!mounted.current) return;
          const state=await api<Job>('/jobs/'+encodeURIComponent(job.id));
          if (!mounted.current) return;
          if(state.status==='completed') {await onAdded();return;}
          if(['failed','unknown','cancelled'].includes(state.status)) throw new Error(state.error || state.status);
        }
        if(mounted.current) setError(t('請至任務頁查看最新狀態。','Check the Jobs page for updates.'));
      }catch(e){
        if (!mounted.current) return;
        if (e instanceof ApiError && e.webAuthRequired) return;
        if (e instanceof ApiError && e.authRequired) {
          setUnlockTarget({node: live, pendingAction: {label, run: runAction}});
          return;
        }
        setError(e instanceof Error?translateApiText(e.message):t('操作失敗','Action failed'));
      }
      finally{
        actionInFlight.current = false;
        if (mounted.current) {setPending(false);setProgress('');}
      }
    };
    if (live.auth_required && !live.auth_unlocked) {
      setUnlockTarget({node: live, pendingAction: {label, run: runAction}});
      return;
    }
    await runAction();
  }
  const secure = window.isSecureContext;
  const valid = /^(10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)/.test(ip)
    && ip.split('.').length === 4 && ip.split('.').every(v=>/^(0|[1-9]\d{0,2})$/.test(v) && Number(v)<256);
  useEffect(()=>{
    let closed=false;
    setCanSave(false);setSaved(false);setRemember(false);setGuardBlocked(false);
    if(!secure || !valid) return;
    const timer=window.setTimeout(async()=>{
      try {
        const result=await api<{available:boolean;saved:boolean;error?:string}>('/connections/ssh/saved','POST',{ip});
        if(closed || !mounted.current) return;
        setCanSave(result.available);setRemember(result.available);
        if(result.saved && host){
          setSaved(true);
          if(result.error) setError(result.error);
          else void check(undefined,undefined,true);
        }
      } catch (e) {
        if (closed || !mounted.current) return;
        if (e instanceof ApiError && e.status === 403 && !e.authRequired && !e.webAuthRequired) {
          setGuardBlocked(true);
        }
      }
    },200);
    return ()=>{closed=true;window.clearTimeout(timer);};
  },[ip,secure,valid,host?.ip]);
  async function forget() {
    if(actionInFlight.current || !window.confirm(t('移除已儲存的密碼並中斷 SSH 連線？','Remove saved password and disconnect SSH?'))) return;
    actionInFlight.current = true;
    setPending(true);
    try {
      await api('/connections/ssh/forget','POST',{ip});
      if (!mounted.current) return;
      setSaved(false);setKey('');setPassword('');setRegistration(undefined);
      setInventory(undefined);setLive(undefined);setError('');setDiscovery(undefined);
    } catch(e){
      if (mounted.current) setError(e instanceof Error?translateApiText(e.message):t('移除失敗','Could not remove password'));
    }
    finally{
      actionInFlight.current = false;
      if (mounted.current) setPending(false);
    }
  }
  const userValid = /^[a-zA-Z_][a-zA-Z0-9_.-]{0,63}$/.test(username.trim());
  const states:Record<string,string> = {
    installed:t('已安裝','Installed'), listening:t('本機連接埠使用中','Local port in use'),
    deactivating:t('停止中','Stopping'), stop_failed:t('停止失敗','Stop failed'),
    active:t('執行中','Running'), activating:t('啟動中','Starting'),
    inactive:t('已停止','Stopped'), failed:t('啟動失敗','Failed'),
  };
  function reset() {setKey(''); setError('');}
  async function check(start?:string, stop?:string, useSaved=saved) {
    if (!secure || !mounted.current || inFlight.current) return;
    inFlight.current = true;
    setError('');
    try {
      if (!key && !useSaved) {
        setProgress(t('讀取主機指紋…','Reading host key…'));
        const result = await api<{fingerprint:string}>('/connections/ssh/key','POST',{ip});
        if (mounted.current) {setVisible(false); setKey(result.fingerprint);}
        return;
      }
      const submittedPassword = password;
      if (!useSaved && !submittedPassword) {
        setError(t('請輸入 SSH 密碼以繼續操作。','Enter your SSH password to continue.'));
        return;
      }
      const credentials = {ip, username:username.trim(), password:submittedPassword, fingerprint:key};
      // Clear plaintext password from React state immediately once captured for this submission.
      setPassword('');
      setVisible(false);

      if (!host && !registration) {
        setProgress(t('正在驗證並新增主機…','Verifying and adding host…'));
        const savedReg = await api<{created:boolean;name:string}>('/connections/ssh/register','POST',{...credentials,name:name.trim() || ip});
        if (!mounted.current) return;
        void onAdded();
        setRegistration(savedReg);
      }
      if (!mounted.current) return;
      setDiscovery(undefined);
      setProgress(stop ? t('正在停止服務…','Stopping…') : start ? t('正在啟動服務…','Starting service…') : t('正在辨識系統與服務…','Detecting OS and services…'));
      const scan=()=>api<Inventory>('/connections/ssh/resume','POST',{ip});
      const detected = useSaved ? await api<Inventory>('/connections/ssh/resume','POST',{ip,start,stop}) : await api<Inventory>('/connections/ssh/services','POST',{
        ...credentials, start, stop, link:true, remember,
      });
      if (!mounted.current) return;
      if(remember || useSaved){setSaved(true);}
      if (host && !registration) setRegistration({created:false,name:host.name});
      setInventory(detected);
      if (start || stop) {
        await new Promise(resolve=>setTimeout(resolve,1500));
        if (!mounted.current) return;
        const current = useSaved || remember ? await scan() : await api<Inventory>('/connections/ssh/services','POST',{...credentials,link:true});
        if (!mounted.current) return;
        setInventory(current);
        if (stop) {
          if (current.units.some(u=>u.id===stop && ['active','listening'].includes(u.state)))
            setError(t('服務仍在執行，請重新偵測。','Service still running. Refresh to verify.'));
          return;
        }
      }
      setProgress(t('正在同步模型清單…','Syncing model inventory…'));
      for(let i=0;i<(start?8:2);i++){
        if(!mounted.current) return;
        const nodes=await api<Node[]>('/nodes');
        const current=nodes.find(n=>n.connection_host===ip);
        if (!mounted.current) return;
        setLive(current);
        const services=(['lmstudio','ollama','comfyui','vllm','llamacpp','mlx'] as const)
          .filter(k=>current?.metrics[k]?.status==='online').map(provider=>({provider}));
        setDiscovery({ok:services.length>0,services});
        const target=start?.split('/').pop()?.replace(/\.service$/,'').toLowerCase();
        if(!target || services.some(s=>s.provider===target)) break;
        await new Promise(resolve=>setTimeout(resolve,1500));
        if(i===3 && mounted.current){
          const updated=useSaved || remember ? await scan() : await api<Inventory>('/connections/ssh/services','POST',{...credentials,link:true});
          if (mounted.current) setInventory(updated);
        }
      }
      if(mounted.current) void onAdded();
    } catch (e) {
      if (!mounted.current) return;
      if (e instanceof ApiError && e.webAuthRequired) return;
      if (e instanceof ApiError && e.status === 404) {
        setError(t('控制台找不到 SSH 功能，請更新並重新啟動中央 API。','SSH setup is unavailable. Update and restart the central API.'));
      } else if (e instanceof ApiError && e.status === 403 && !e.authRequired) {
        const isGuardMsg = /HTTPS|本機控制台|控制台操作|控制台登入/.test(e.message);
        setError(
          isGuardMsg
            ? t(
                'SSH 設定需透過本機 localhost，或於啟用 HTTPS 與控制台登入後使用；若在 Docker HTTP 環境部署，請改用「HTTP 連線」分頁新增主機。',
                'SSH Setup requires localhost, or HTTPS with Web Login enabled. For HTTP Docker deployments, switch to the HTTP Connection tab or enable HTTPS + Web Login.',
              )
            : translateApiText(e.message),
        );
      } else {
        setError(e instanceof Error ? translateApiText(e.message) : t('連線失敗','Connection failed'));
      }
    } finally {
      inFlight.current = false;
      if (mounted.current) setProgress('');
    }
  }
  const canSubmit = secure && valid && userValid && !!password && !busy && !registration;
  return <form autoComplete="off" className="gcc-ssh-form" onSubmit={event=>{event.preventDefault(); if (canSubmit) void check();}}>
    <div className="gcc-create-body">
      {saved && <div className="gcc-remember">
        <span>{t('已儲存密碼　自動重連','Password saved　Auto reconnect')}</span>
        <button type="button" className="gcc-button gcc-btn-sm" disabled={busy} onClick={()=>void forget()}>{t('忘記密碼','Forget password')}</button>
      </div>}
      {registration ? <div className="gcc-ssh-target">
        <CheckCircle size={20} weight="fill"/><strong>{registration.name===ip ? ip : registration.name+'　'+ip}</strong>
        <span>{registration.created ? t('主機已新增','Host added') : t('主機已存在','Already registered')}</span>
      </div> : saved ? <p role="status">{progress || ip}</p> : <>
        <label className="gcc-field">
          <span>{t('主機名稱（選填）','Host name (optional)')}</span>
          <input autoFocus={!host} readOnly={!!host} autoComplete="off" value={name} maxLength={100} disabled={busy}
            placeholder={t('輸入方便辨識的名稱','Enter a display name')}
            onChange={e=>{setName(e.target.value);setError('');}}/>
        </label>
        <label className="gcc-field">
          <span>{t('IP 位址','IP address')}</span>
          <div className="gcc-ssh-address">
            <input readOnly={!!host} value={address} disabled={busy} inputMode="decimal" spellCheck={false}
              autoComplete="off" placeholder={t('輸入區網 IPv4 位址','Enter a private IPv4 address')}
              onChange={e=>{setAddress(e.target.value);reset();}}/>
            <span>SSH　22</span>
          </div>
          {address && !valid && <small className="gcc-field-help is-error">{t('請輸入有效的區網 IPv4 位址。','Enter a valid private IPv4 address.')}</small>}
        </label>
        <label className="gcc-field"><span>{t('帳號','Username')}</span>
          <input autoFocus={!!host} value={username} disabled={busy} autoComplete="off" spellCheck={false} autoCapitalize="none"
            placeholder={t('遠端主機的使用者名稱','Remote username')}
            onChange={e=>{setUsername(e.target.value);setError('');}}/>
          {username && !userValid && <small className="gcc-field-help is-error">{t('請檢查帳號格式。','Check your username.')}</small>}
        </label>
        <div className="gcc-field"><label htmlFor="host-login-password">{t('密碼','Password')}</label>
          <div className="gcc-password-wrap">
            <input id="host-login-password" type={visible?'text':'password'} value={password} maxLength={1024} autoComplete="new-password" disabled={busy}
              placeholder={t('輸入 SSH 密碼','Enter SSH password')}
              onChange={e=>{setPassword(e.target.value);setError('');}}/>
            <button type="button" className="gcc-icon-button gcc-password-toggle" onClick={()=>setVisible(v=>!v)}
              aria-label={visible?t('隱藏密碼','Hide password'):t('顯示密碼','Show password')}>
              {visible?<EyeSlash size={18}/>:<Eye size={18}/>}
            </button>
          </div>
        </div>
        {canSave && !saved && <label className="gcc-remember">
          <input type="checkbox" checked={remember} disabled={busy} onChange={e=>setRemember(e.target.checked)}/>
          {t('儲存至 Mac 鑰匙圈並自動重連','Save to Mac Keychain and automatically reconnect')}
        </label>}
        {!remember && <p className="gcc-ssh-note">{t('僅本次登入，SSH 轉送限 30 分鐘。','One-time login with 30-minute forwarding.')}</p>}
        {key && <div className="gcc-ssh-key">
          <strong><Fingerprint size={17}/>{t('請與主機端核對指紋，相符後再確認。','Verify the host fingerprint before confirming.')}</strong>
          <code>{key}</code>
        </div>}
      </>}
      <div ref={feedback}>
        {registration && progress && <p className="gcc-ssh-note" role="status">{progress}</p>}
        {registration && discovery?.ok && <p className="gcc-ssh-note">{t('模型服務已連線','Connected services')}　{discovery.services?.map(s=>s.provider).join(', ')}</p>}
        {inventory && <section className="gcc-ssh-units">
          <header><span>{t('作業系統','Operating system')}</span><strong>{inventory.system}</strong></header>
          {inventory.hardware && <HardwareSummary sample={inventory.hardware}/>}
          {live && <RuntimeModels node={live} busy={busy} onAction={modelAction}/>}
          {!live?.metrics.lmstudio_snapshot && inventory.models && <details open className="gcc-snapshot">
            <summary>LM Studio　{t('磁碟模型','On disk')} ({inventory.models.length})</summary>
            <ul>{inventory.models.map(m=><li key={m}>{m}</li>)}</ul>
          </details>}
          {!inventory.units.length && !discovery?.ok && !busy && !error && <article role="status">
            <strong>{t('等待模型服務上線','Waiting for model services')}</strong>
            <p>{inventory.unsupported
              ? t('此系統需手動啟動模型服務。','Start the model server manually on this system.')
              : t('目前未找到可管理的服務。請確認安裝位置及帳號權限。','No managed service found. Check installation paths and permissions.')}</p>
          </article>}
          <header><strong>{t('已安裝應用與服務','Installed apps and services')}</strong></header>
          {inventory.units.map(unit=><div key={unit.id}>
            <span>{unit.name}<small>{unit.scope==='app' ? t('獨立安裝','Standalone') : unit.scope==='user' ? t('使用者','User') : t('系統','System')}　{states[unit.state] || unit.state}</small></span>
            {(unit.canStart ?? ['inactive','failed'].includes(unit.state)) && <button type="button" className="gcc-button" disabled={busy || !saved} title={!saved ? t('請先儲存登入以啟停遠端服務', 'Save login to start/stop remote services') : undefined} onClick={()=>void check(unit.id)}>{t('啟動','Start')}</button>}
            {(unit.canStop ?? (inventory.system.startsWith('Linux') && unit.state==='active')) && <button type="button" className="gcc-button" disabled={busy || !saved} title={!saved ? t('請先儲存登入以啟停遠端服務', 'Save login to start/stop remote services') : undefined} onClick={()=>{
              if (window.confirm(t(`停止 ${unit.name} 可能中斷現有工作，確定停止？`,`Stop ${unit.name}? This can interrupt active work.`))) void check(undefined,unit.id);
            }}>{t('停止','Stop')}</button>}
            {unit.scope==='app' && !unit.canStart && !unit.canStop && <small>{t('需設定啟動服務','Service setup needed')}</small>}
          </div>)}
          {inventory.partial && <p>{t('僅取得系統服務，請確認遠端可執行 Python 3。','Only system services detected. Check remote Python 3.')}</p>}
          {discovery && !busy && !discovery.ok && <>
            {!!inventory.units.length && !error && <p className="gcc-ssh-note">{inventory.units.some(u=>['inactive','failed'].includes(u.state))
              ? t('選擇要啟動的服務，啟動後會自動檢查連線。','Start a service to check connectivity automatically.')
              : t('請確認服務 API 已啟動且 SSH 允許轉送，再重新偵測。','Check the API and SSH forwarding, then refresh.')}</p>}
            {!!discovery.checks?.length && <details>
              <summary>{t('查看連線檢查結果','Connection details')}</summary>
              {discovery.checks.map(c=><p key={c.provider}><span>{c.provider}</span>{translateApiText(c.reason || '')}</p>)}
            </details>}
          </>}
        </section>}
        {guardBlocked && !error && <p className="gcc-host-test-result is-error" role="status">
          <WarningCircle size={19}/>{t(
            '目前連線環境不允許 SSH 設定（需為本機 localhost，或於 HTTPS + 控制台登入下使用）。建議改用「HTTP 連線」分頁新增主機。',
            'SSH Setup is unavailable in this HTTP environment (requires localhost, or HTTPS + Web Login). Use the HTTP Connection tab instead.',
          )}
        </p>}
        {(error || !secure) && <p className="gcc-host-test-result is-error" role="alert">
          <WarningCircle size={19}/>{error || t('請用 localhost 或 HTTPS 開啟控制台。','Open the console via localhost or HTTPS.')}
        </p>}
      </div>
    </div>
    <div className="gcc-create-actions">
      {registration || saved ? <>
        <button type="button" className="gcc-button gcc-button--quiet" disabled={busy} onClick={()=>void check()}>
          <ArrowClockwise size={16}/>{t('重新偵測','Retry discovery')}
        </button>
        <button type="button" className="gcc-button gcc-button--primary" onClick={onCancel}>{t('完成','Done')}</button>
      </> : <>
      <button type="button" className="gcc-button gcc-button--quiet" disabled={busy} onClick={onCancel}>
        {t('取消','Cancel')}
      </button>
      <button type="submit" className="gcc-button gcc-button--primary" disabled={!canSubmit} aria-live="polite">
        {busy && <CircleNotch size={16} className="gcc-spin"/>}
        {progress || (!key ? t('建立連線','Connect') : host ? t('確認並偵測應用','Confirm and detect apps') : t('確認並新增主機','Confirm and add host'))}
      </button>
      </>}
    </div>
    {unlockTarget && <HostUnlockDialog node={unlockTarget.node} pendingLabel={unlockTarget.pendingAction?.label} onClose={() => setUnlockTarget(null)} onUnlocked={async () => {
      const pendingUnlock = unlockTarget.pendingAction;
      setUnlockTarget(null);
      if (pendingUnlock) await pendingUnlock.run();
    }}/>}
  </form>;
}
