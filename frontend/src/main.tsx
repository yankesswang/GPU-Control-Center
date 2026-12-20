import React, {useCallback, useEffect, useRef, useState} from 'react';
import {createRoot} from 'react-dom/client';
import {
  Pulse, IconContext, ArrowClockwise, ArrowSquareOut, CloudCheck, CloudSlash, Check, CircleNotch, Copy, Cpu,
  DesktopTower, DownloadSimple, FlowArrow, Gauge, GitBranch, Image, Info, Lightning, ListBullets, PlugsConnected, Plus,
  Queue, SidebarSimple, SignOut, SlidersHorizontal, Stack, WarningCircle, X,
} from '@phosphor-icons/react';
import '@fontsource/barlow/400.css';
import '@fontsource/barlow/500.css';
import '@fontsource/barlow/600.css';
import '@fontsource/ibm-plex-mono/400.css';
import '@fontsource/ibm-plex-mono/500.css';
import '@fontsource-variable/noto-sans-tc';
import {
  api, ApiError, fetchWebAuthStatus, formatBytes, isLlmModel, logoutWebAuth, modelDisplayName, recordModelUsage,
  resolveJob, resolveSafeImageSrc, splitModelRef, syncModelObservations,
  WEB_AUTH_REQUIRED_EVENT,
  type ComfyLoadOptions, type GeneratedImageArtifact, type Job, type LmStudioLoadConfig, type Model, type Node, type Overview, type Explanation, type WebAuthStatus,
} from './api';
import {I18nProvider, useI18n} from './i18n';
import {HardwarePanel} from './components/HardwarePanel';
import {HardwareHistoryPanel} from './components/HardwareHistoryPanel';
import {EnergyPanel} from './components/EnergyPanel';
import {McpPanel} from './components/McpPanel';
import {SchedulerPanel} from './components/SchedulerPanel';
import {ModelControls} from './components/ModelControls';
import {ComfyPanel} from './components/ComfyPanel';
import {HostVramDropCard, ModelDragProvider} from './components/modelDrag';
import {AddHost} from './components/AddHost';
import {CreateJobDialog} from './components/CreateJobDialog';
import {formatLoadConfigSummary} from './components/LmStudioLoadDialog';
import {HostAuthControl, HostPasswordSettingsDialog, HostUnlockDialog} from './components/HostAuthDialogs';
import {JobsPanel, Progress} from './components/JobsPanel';
import {WebAuthGate} from './components/WebAuthGate';
import {Badge, Empty, HostStatusIcon, Skeleton, SubTabs} from './components/ui';
import './style.css';
import '../../tokens.css';
import './console.css';
import './system.css';
import './overview.css';

/** Total GPU memory used and installed on a host, from the agent's GPU list or the SSH hardware probe. */
function hostVram(node: Node): {used: number; total: number} | null {
  const gpus = node.metrics.gpus?.length ? node.metrics.gpus : (node.metrics.ssh_inventory?.hardware?.gpus || []);
  let used = 0, total = 0;
  for (const g of gpus) {
    if (g.memory_used_mb == null || g.memory_total_mb == null || !Number.isFinite(g.memory_used_mb) || !Number.isFinite(g.memory_total_mb)) return null;
    used += g.memory_used_mb; total += g.memory_total_mb;
  }
  return total > 0 ? {used, total} : null;
}

class ErrorBoundary extends React.Component<
  { children: React.ReactNode },
  { hasError: boolean; message: string }
> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false, message: '' };
  }

  static getDerivedStateFromError(error: Error) {
    return { hasError: true, message: error?.message || 'Unexpected rendering error' };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo) {
    console.error('Console UI error:', error, info);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="gcc gcc-error-boundary" role="alert">
          <div className="gcc-panel gcc-error-boundary-card">
            <div className="gcc-alert" style={{ marginBottom: 16 }}>
              <WarningCircle size={22} />
              <div>
                <strong>控制台畫面發生未預期錯誤 / Unexpected Console UI Error</strong>
                <p>{this.state.message}</p>
              </div>
            </div>
            <div className="gcc-error-boundary-actions">
              <button
                type="button"
                className="gcc-button"
                onClick={() => this.setState({ hasError: false, message: '' })}
              >
                <ArrowClockwise size={16} />
                重試渲染 / Retry
              </button>
              <button
                type="button"
                className="gcc-button gcc-button--primary"
                onClick={() => window.location.reload()}
              >
                重新整理頁面 / Reload Page
              </button>
            </div>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

const minSidebar = 192;
const maxSidebar = 360;
const clampSidebar = (width: number) => Math.max(minSidebar, Math.min(maxSidebar, Math.round(width)));

function App() {
  const [sidebarOpen, setSidebarOpen] = useState(() => localStorage.getItem('gcc.sidebar.open') !== 'false');
  const [sidebarWidth, setSidebarWidth] = useState(() => {
    const width = localStorage.getItem('gcc.sidebar.width.v2');
    if (width) return clampSidebar(Number(width) || 240);
    const saved = Number(localStorage.getItem('gcc.sidebar.width'));
    // Earlier versions also saved the untouched 216px default.
    return saved && saved !== 216 ? clampSidebar(saved) : 240;
  });
  const dragOffset = useRef(0);
  useEffect(() => {
    localStorage.setItem('gcc.sidebar.open', String(sidebarOpen));
  }, [sidebarOpen]);
  useEffect(() => {
    const timer = window.setTimeout(() => localStorage.setItem('gcc.sidebar.width.v2', String(sidebarWidth)), 150);
    return () => window.clearTimeout(timer);
  }, [sidebarWidth]);
  const { locale, setLocale, t, formatTime, formatNowClock, blockerLabel, translateApiText } = useI18n();
  const [webAuth, setWebAuth] = useState<WebAuthStatus | null>(null);
  const [authCheckError, setAuthCheckError] = useState('');
  const [signingOut, setSigningOut] = useState(false);
  const [page, setPage] = useState('overview');
  const [connectTab, setConnectTab] = useState<'hosts' | 'mcp'>('hosts');
  const [data, setData] = useState<{nodes:Node[]; jobs:Job[]; models:Model[]; overview:Overview} | null>(null);
  const [error,setError] = useState('');
  const [actionError,setActionError] = useState('');
  const [updated,setUpdated] = useState('');
  const [creating,setCreating] = useState(false);
  const [addingHost,setAddingHost] = useState(false);
  const [unlockTarget,setUnlockTarget] = useState<{node:Node; pendingAction?:{label:string; run:()=>Promise<void>}} | null>(null);
  const [passwordTarget,setPasswordTarget] = useState<Node | null>(null);
  const [selected,setSelected] = useState<string|null>(null);
  const [detail,setDetail] = useState<Job|null>(null);
  const [explanation,setExplanation] = useState<Explanation|null>(null);
  const [filter,setFilter] = useState('all');
  const [query,setQuery] = useState('');
  const [busy,setBusy] = useState(false);
  const [modelTabByNode, setModelTabByNode] = useState<Record<string, 'lmstudio' | 'ollama' | 'comfyui' | 'vllm' | 'llamacpp' | 'mlx'>>({});
  const [jobsTab, setJobsTab] = useState<'queue' | 'scheduler'>('queue');
  const [monitorTab, setMonitorTab] = useState<'history' | 'energy'>('history');
  const refreshing = useRef(false);

  const isAuthed = webAuth !== null && !authCheckError && (!webAuth.enabled || webAuth.authenticated);

  const checkWebAuth = useCallback(async (isActive?: () => boolean) => {
    setAuthCheckError('');
    try {
      const status = await fetchWebAuthStatus();
      if (!isActive || isActive()) {
        setWebAuth(status);
        setAuthCheckError('');
      }
    } catch (e) {
      if (!isActive || isActive()) {
        setWebAuth({ enabled: true, authenticated: false, username: null });
        setAuthCheckError(
          e instanceof Error
            ? translateApiText(e.message)
            : t('無法確認控制台驗證狀態，請重試連線。', 'Unable to verify console authentication status. Please retry.'),
        );
      }
    }
  }, [t, translateApiText]);

  useEffect(() => {
    let active = true;
    void checkWebAuth(() => active);
    return () => { active = false; };
  }, [checkWebAuth]);

  useEffect(() => {
    const onAuthRequired = () => {
      setWebAuth(prev => ({
        enabled: true,
        authenticated: false,
        username: prev?.username ?? null,
      }));
      setError('');
      setActionError('');
    };
    window.addEventListener(WEB_AUTH_REQUIRED_EVENT, onAuthRequired);
    return () => window.removeEventListener(WEB_AUTH_REQUIRED_EVENT, onAuthRequired);
  }, []);

  const pages = [
    {id:'overview', title:t('運算總覽', 'Overview'), short:t('總覽', 'Overview'), icon:Gauge},
    {id:'models', title:t('模型管理', 'Models'), short:t('模型', 'Models'), icon:Stack},
    {id:'jobs', title:t('任務與排程', 'Jobs'), short:t('任務', 'Jobs'), icon:Queue},
    {id:'monitor', title:t('監控與電費', 'Monitor'), short:t('監控', 'Monitor'), icon:Pulse},
    {id:'connect', title:t('主機與接入', 'Connect'), short:t('連線', 'Connect'), icon:PlugsConnected},
  ];

  const refresh = useCallback(async () => {
    if(refreshing.current) return;
    refreshing.current = true;
    try {
      const [nodes,jobs,models,overview] = await Promise.all([api<Node[]>('/nodes'),api<Job[]>('/jobs'),api<Model[]>('/models'),api<Overview>('/overview')]);
      syncModelObservations(nodes, jobs);
      setData({nodes,jobs,models,overview}); setError('');
      setUpdated(formatNowClock());
    } catch(e) {
      if (e instanceof ApiError && e.webAuthRequired) return;
      setError(e instanceof Error ? translateApiText(e.message) : t('無法連線到中央服務', 'Unable to connect to the central API'));
    }
    finally {refreshing.current = false;}
  },[formatNowClock, t, translateApiText]);
  useEffect(() => {
    if(!isAuthed) return;
    void refresh();
    const id=setInterval(() => void refresh(),2000);
    return () => clearInterval(id);
  },[isAuthed, refresh]);
  useEffect(() => {
    if(!selected || !isAuthed) {setDetail(null); setExplanation(null); return;}
    let current=true;
    setDetail(null); setExplanation(null);
    const load=async () => {
      try {
        const encodedId = encodeURIComponent(selected);
        const [result,why]=await Promise.all([api<Job>(`/jobs/${encodedId}`),api<Explanation>(`/jobs/${encodedId}/explain`)]);
        if(current) {setDetail(result);setExplanation(why);}
      } catch(e) {
        if (e instanceof ApiError && e.webAuthRequired) return;
        if(current) setActionError(e instanceof Error ? translateApiText(e.message) : t('讀取失敗', 'Failed to load job details'));
      }
    };
    void load();const id=setInterval(() => void load(),2000);
    return () => {current=false;clearInterval(id);};
  },[selected, isAuthed, t, translateApiText]);
  async function action(path:string,method='POST',body?:unknown) {
    setBusy(true);setActionError('');
    try {
      const result=await api<Job>(path,method,body);await refresh();
      const encodedSelected = selected ? encodeURIComponent(selected) : '';
      if(path.endsWith('/retry')) setSelected(result.id);
      else if(selected && (path.startsWith(`/jobs/${selected}/`) || path.startsWith(`/jobs/${encodedSelected}/`))) {
        setDetail(await api<Job>(`/jobs/${encodedSelected}`));
      }
    } catch(e) {
      if (e instanceof ApiError && e.webAuthRequired) return;
      setActionError(e instanceof Error ? translateApiText(e.message) : t('操作失敗', 'Action failed'));
    }
    finally {setBusy(false);}
  }
  async function handleSignOut() {
    if (signingOut) return;
    setSigningOut(true);
    try {
      const next = await logoutWebAuth();
      setData(null);
      setSelected(null);
      setError('');
      setActionError('');
      setWebAuth(next);
    } catch {
      setData(null);
      setSelected(null);
      setWebAuth({ enabled: true, authenticated: false, username: null });
    } finally {
      setSigningOut(false);
    }
  }
  const currentPage=pages.find(p => p.id===page)!;
  const counts=data?.overview.jobs || {};
  const availableModels=data?.models.filter(m => m.available).length || 0;
  const gpuCount=data?.nodes.reduce((sum,n) => sum+(n.metrics.gpus?.length || 0),0) || 0;
  const liveGpuWatts=data?.nodes.reduce((sum,n) => n.status==='offline' || n.mode==='demo' ? sum : sum+(n.metrics.gpus || []).reduce((gs,g) => gs+(g.power_w && Number.isFinite(g.power_w) ? g.power_w : 0),0),0) || 0;
  function navigate(id:string) {setPage(id);setSelected(null);setActionError('');}
  function openJob(id:string) {setSelected(id);setActionError('');}
  const describeModelAction = (node:Node, model:string, operation:'load'|'unload', gpuIndices?:number[]|null, replace?:boolean, loadConfig?:LmStudioLoadConfig|null, comfyOpts?:ComfyLoadOptions|null) => {
    if (model === 'comfyui:*' && operation === 'unload') {
      return t('釋放 ComfyUI 顯存快取', 'Clear ComfyUI VRAM cache');
    }
    const rawShort = splitModelRef(model).name;
    const display = modelDisplayName(node, model, rawShort);
    const gpuSuffix = gpuIndices?.length
      ? ` (${gpuIndices.map(i => `GPU ${String(i).padStart(2, '0')}`).join(', ')})`
      : '';
    const ctxSuffix = loadConfig?.context_length ? `　ctx ${loadConfig.context_length}` : '';
    const comfySuffix = comfyOpts?.weight_dtype && comfyOpts.weight_dtype !== 'default' ? `　${comfyOpts.weight_dtype}` : '';
    if (operation === 'unload') return t(`卸載 ${display}`, `Unload ${display}`);
    if (replace) return t(`切換載入 ${display}${gpuSuffix}${ctxSuffix}${comfySuffix}`, `Reload ${display}${gpuSuffix}${ctxSuffix}${comfySuffix}`);
    return t(`載入 ${display}${gpuSuffix}${ctxSuffix}${comfySuffix}`, `Load ${display}${gpuSuffix}${ctxSuffix}${comfySuffix}`);
  };
  const lockHost = (node:Node) => {
    void action(`/nodes/${encodeURIComponent(node.id)}/auth/lock`, 'POST');
  };
  const runHostProtectedAction = (
    node: Node,
    label: string,
    path: string,
    method: string,
    body?: unknown,
    preCheckLock = true,
  ) => {
    const runProtected = async () => {
      setBusy(true);
      setActionError('');
      try {
        await api(path, method, body);
        await refresh();
      } catch (e) {
        if (e instanceof ApiError && e.webAuthRequired) return;
        if (e instanceof ApiError && e.authRequired) {
          setUnlockTarget({ node, pendingAction: { label, run: runProtected } });
          return;
        }
        setActionError(e instanceof Error ? translateApiText(e.message) : t('操作失敗', 'Action failed'));
      } finally {
        setBusy(false);
      }
    };
    if (preCheckLock && node.auth_required && !node.auth_unlocked) {
      setUnlockTarget({ node, pendingAction: { label, run: runProtected } });
      return;
    }
    void runProtected();
  };
  const triggerModelAction = (node:Node, model:string, operation:'load'|'unload', gpuIndices?:number[]|null, replace?:boolean, loadConfig?:LmStudioLoadConfig|null, comfyOpts?:ComfyLoadOptions|null) => {
    const payload: Record<string, unknown> = {model, action: operation};
    if (gpuIndices !== undefined && gpuIndices !== null) payload.gpu_indices = gpuIndices;
    if (replace) payload.replace = true;
    if (loadConfig && Object.keys(loadConfig).length > 0) payload.load_config = loadConfig;
    if (comfyOpts?.weight_dtype) payload.weight_dtype = comfyOpts.weight_dtype;
    if (comfyOpts?.clip_type) payload.clip_type = comfyOpts.clip_type;
    if (comfyOpts?.clip_device) payload.clip_device = comfyOpts.clip_device;
    const label = describeModelAction(node, model, operation, gpuIndices, replace, loadConfig, comfyOpts);
    const runAction = async () => {
      setBusy(true); setActionError('');
      try {
        const createdJob = await api<Job>(`/nodes/${encodeURIComponent(node.id)}/model-actions`, 'POST', payload);
        if (operation === 'load') recordModelUsage(node.id, model, createdJob.id);
        await refresh();
      } catch (e) {
        if (e instanceof ApiError && e.webAuthRequired) return;
        if (e instanceof ApiError && e.authRequired) {
          setUnlockTarget({node, pendingAction: {label, run: runAction}});
          return;
        }
        setActionError(e instanceof Error ? translateApiText(e.message) : t('操作失敗', 'Action failed'));
      } finally {
        setBusy(false);
      }
    };
    if (node.auth_required && !node.auth_unlocked) {
      setUnlockTarget({node, pendingAction: {label, run: runAction}});
      return;
    }
    void runAction();
  };
  const renameModel = (node:Node, model:string, alias:string) => {
    runHostProtectedAction(
      node,
      t(`重新命名模型 ${splitModelRef(model).name}`, `Rename model ${splitModelRef(model).name}`),
      `/nodes/${encodeURIComponent(node.id)}/model-aliases`,
      'PATCH',
      {model, alias},
    );
  };
  const updateHiddenModels = (node:Node, hide:string[], unhide:string[]) => {
    runHostProtectedAction(
      node,
      t(`更新 ${node.name} 隱藏模型清單`, `Update hidden models on ${node.name}`),
      `/nodes/${encodeURIComponent(node.id)}/hidden-models`,
      'PATCH',
      {hide, unhide},
    );
  };
  const toggleMaintenance = (node:Node) => {
    runHostProtectedAction(
      node,
      node.maintenance ? t(`恢復 ${node.name} 接單`, `Resume scheduling on ${node.name}`) : t(`暫停 ${node.name} 接單`, `Pause scheduling on ${node.name}`),
      `/nodes/${encodeURIComponent(node.id)}/maintenance`,
      'PATCH',
      {enabled: !node.maintenance},
    );
  };
  const setDefaultRuntime = (node:Node, runtime:string, preCheckLock = true) => {
    runHostProtectedAction(
      node,
      t(`切換 ${node.name} 預設執行器為 ${runtime}`, `Switch ${node.name} default runtime to ${runtime}`),
      `/nodes/${encodeURIComponent(node.id)}/default-runtime`,
      'PATCH',
      {runtime},
      preCheckLock,
    );
  };
  const triggerResolveJob = async (job: Job, resolution: 'failed' | 'cancelled', reason?: string): Promise<boolean> => {
    const label = resolution === 'cancelled'
      ? t(`強制結案並取消 ${job.name}`, `Force resolve (cancelled): ${job.name}`)
      : t(`強制結案並標記失敗 ${job.name}`, `Force resolve (failed): ${job.name}`);
    const runResolve = async (): Promise<boolean> => {
      setBusy(true);
      setActionError('');
      try {
        const updated = await resolveJob(job.id, resolution, reason);
        await refresh();
        if (selected === job.id) setDetail(updated);
        return true;
      } catch (e) {
        if (e instanceof ApiError && e.webAuthRequired) return false;
        if (e instanceof ApiError && e.authRequired) {
          const targetNode = data?.nodes.find(n => n.id === job.node_id)
            || (job.node_id ? {
              id: job.node_id,
              name: job.node_id,
              mode: 'host',
              default_runtime: 'lmstudio',
              status: 'online',
              maintenance: false,
              last_seen: '',
              capabilities: [],
              metrics: {},
              auth_required: true,
              auth_unlocked: false,
            } as Node : null);
          if (targetNode) {
            setUnlockTarget({ node: targetNode, pendingAction: { label, run: async () => { await runResolve(); } } });
            return false;
          }
        }
        setActionError(e instanceof Error ? translateApiText(e.message) : t('強制結案失敗', 'Failed to resolve job'));
        return false;
      } finally {
        setBusy(false);
      }
    };
    return runResolve();
  };
  const jobProps={jobs:data?.jobs || [],filter,query,setFilter,setQuery,onOpen:openJob,onAll:() => {setJobsTab('queue');navigate('jobs');},onCreate:() => setCreating(true)};
  const runningCount = (counts.running || 0) + (counts.cancelling || 0);
  const activeJobs = (data?.jobs || []).filter(j => ['running', 'cancelling', 'unknown'].includes(j.status));
  const connectedNodes = (data?.nodes || []).filter(n => n.status !== 'offline').length;
  const maintenanceNodes = (data?.nodes || []).filter(n => n.maintenance && n.status !== 'offline').length;
  const comfyRunningCount = (data?.nodes || []).reduce((sum, n) => sum + (n.metrics.comfyui?.running?.length || 0), 0);

  if (webAuth === null) {
    return (
      <div
        className="gcc"
        data-locale={locale}
        style={{ minHeight: '100dvh', display: 'grid', placeItems: 'center' }}
        aria-label={t('正在載入控制台', 'Loading console')}
      >
        <CircleNotch size={26} className="gcc-spin" style={{ color: 'var(--color-accent)' }} />
      </div>
    );
  }

  if (authCheckError) {
    return (
      <div className="gcc gcc-auth-gate" data-locale={locale}>
        <section className="gcc-auth-card" role="alert">
          <div className="gcc-auth-head">
            <span className="gcc-brand-symbol"><Cpu size={22} weight="regular" /></span>
            <div>
              <strong>GPU Control Center</strong>
              <span>{t('控制台認證檢查失敗', 'Authentication Check Failed')}</span>
            </div>
          </div>
          <div className="gcc-alert" style={{ marginBlock: 16 }}>
            <WarningCircle size={20} />
            <div>
              <strong>{t('無法驗證登入狀態', 'Unable to verify authentication status')}</strong>
              <p>{authCheckError}</p>
            </div>
          </div>
          <button type="button" className="gcc-button gcc-button--primary" onClick={() => void checkWebAuth()}>
            <ArrowClockwise size={16} />
            {t('重新檢查', 'Retry')}
          </button>
        </section>
      </div>
    );
  }

  if (webAuth.enabled && !webAuth.authenticated) {
    return (
      <WebAuthGate
        initialUsername={webAuth.username || 'admin'}
        onAuthenticated={status => {
          setError('');
          setActionError('');
          setWebAuth(status);
        }}
      />
    );
  }

  const syncLabel = error ? t('連線中斷', 'Offline') : data ? t('同步中', 'Live') : t('連線中', 'Connecting');
  const SyncIcon = error ? CloudSlash : data ? CloudCheck : CircleNotch;
  const sidebarLabel = sidebarOpen ? t('收合側邊欄', 'Collapse sidebar') : t('展開側邊欄', 'Expand sidebar');
  return <ModelDragProvider jobs={data?.jobs || []} busy={busy} onModelAction={triggerModelAction}><div className="gcc gcc-shell" data-locale={locale} data-sidebar-open={sidebarOpen}
    style={{'--sidebar-width': sidebarWidth + 'px'} as React.CSSProperties}>
    <a className="gcc-skip" href="#main-content">{t('跳至主要內容', 'Skip to main content')}</a>
    <aside id="gcc-sidebar" className="gcc-sidebar" hidden={!sidebarOpen}>
      <a className="gcc-brand" href="#" onClick={e => {e.preventDefault();navigate('overview');}} aria-label={t('GPU Control Center 首頁', 'GPU Control Center Home')}><span className="gcc-brand-symbol"><Cpu size={22} weight="regular" /></span><span>GPU<span className="gcc-brand-name">Control Center</span></span></a>
      <nav className="gcc-nav" aria-label={t('主導覽', 'Primary navigation')}>
        {pages.map(p => (
          <button key={p.id} aria-current={page===p.id ? 'page' : undefined} className={`gcc-nav-link${page===p.id ? ' is-active' : ''}`} onClick={() => navigate(p.id)}>
            <p.icon size={19} />
            <span className="gcc-nav-full">{p.title}</span>
            <span className="gcc-nav-short">{p.short}</span>
            {p.id==='jobs' && !!(counts.queued || runningCount) && <b className="gcc-nav-count">{(counts.queued || 0) + runningCount}</b>}
          </button>
        ))}
      </nav>
      <div className="gcc-sidebar-fleet">
        <section className="gcc-sidebar-block" aria-label={t('執行中的任務', 'Running jobs')}>
          <span className="gcc-sidebar-label">{t('執行中', 'Running')}</span>
          {activeJobs.length ? activeJobs.slice(0, 2).map(j => (
            <button type="button" key={j.id} className="gcc-sidebar-job" onClick={() => openJob(j.id)}>
              <span title={j.name}>{j.name}</span>
              {j.progress > 0 && <strong>{Math.round(j.progress)}%</strong>}
            </button>
          )) : <p className="gcc-sidebar-idle">{data ? t('待命', 'Idle') : '—'}</p>}
          {activeJobs.length > 2 && <p className="gcc-sidebar-idle">{t(`另有 ${activeJobs.length - 2} 個`, `${activeJobs.length - 2} more`)}</p>}
          {(counts.queued || 0) > 0 && <p className="gcc-sidebar-idle">{t(`排隊 ${counts.queued}`, `${counts.queued} queued`)}</p>}
        </section>
        <section className="gcc-sidebar-block" aria-label={t('各主機顯存', 'VRAM by host')}>
          <span className="gcc-sidebar-label">{t('顯存', 'VRAM')}</span>
          {(data?.nodes || []).filter(n => n.mode !== 'demo').map(n => {
            const v = hostVram(n);
            return <div key={n.id} className="gcc-sidebar-host">
              <HostStatusIcon status={n.status} maintenance={n.maintenance} size={14}/>
              <span title={n.name}>{n.name.replace(/\.local$/i, '')}</span>
              <strong>{v ? `${(v.used / 1024).toFixed(1)} / ${Math.round(v.total / 1024)} GB` : '—'}</strong>
              {v && <i className="gcc-sidebar-meter" aria-hidden="true"><b style={{transform: `scaleX(${Math.min(1, v.used / v.total)})`}}/></i>}
            </div>;
          })}
        </section>
        {liveGpuWatts > 0 && <button type="button" className="gcc-sidebar-fleet-power" onClick={() => {setMonitorTab('energy');navigate('monitor');}}>
          <span><Lightning size={13} style={{verticalAlign:'-2px',marginInlineEnd:4}}/>{t('即時功耗', 'Power')}</span>
          <strong>{liveGpuWatts.toFixed(0)} W</strong>
        </button>}
      </div>
    </aside>
    {sidebarOpen && <div className="gcc-sidebar-resize" role="separator" tabIndex={0}
      aria-label={t('調整側邊欄寬度', 'Resize sidebar')} aria-controls="gcc-sidebar" aria-orientation="vertical"
      aria-valuemin={minSidebar} aria-valuemax={maxSidebar} aria-valuenow={sidebarWidth}
      onPointerDown={e => {
        if (!e.isPrimary || e.button !== 0) return;
        dragOffset.current = e.clientX - sidebarWidth;
        e.currentTarget.setPointerCapture(e.pointerId);
      }}
      onPointerMove={e => {
        if (e.currentTarget.hasPointerCapture(e.pointerId)) setSidebarWidth(clampSidebar(e.clientX - dragOffset.current));
      }}
      onKeyDown={e => {
        if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
        e.preventDefault();
        setSidebarWidth(clampSidebar(sidebarWidth + (e.key === 'ArrowLeft' ? -8 : 8)));
      }}
    />}
    <div className="gcc-work-area">
      <header className="gcc-topbar">
        <div className="gcc-breadcrumb">
          <button type="button" className="gcc-icon-button" aria-controls="gcc-sidebar" aria-expanded={sidebarOpen}
            aria-label={sidebarLabel} title={sidebarLabel} onClick={() => setSidebarOpen(open => !open)}>
            <SidebarSimple size={20} weight={sidebarOpen ? 'duotone' : 'regular'} />
          </button>
          <strong>{currentPage.title}</strong>
        </div>
        <div className="gcc-topbar-actions">
          <span role="status" title={syncLabel} className={`gcc-live${error ? ' is-offline' : data ? ' is-live' : ''}`}>
            <SyncIcon size={20} aria-hidden="true" className={!data && !error ? 'gcc-spin' : undefined} />
            <span className="sr-only">{syncLabel}</span>
          </span>
          <div className="gcc-lang-switch" role="group" aria-label={t('顯示語言', 'Display language')}>
            <button type="button" lang="zh-TW" className="gcc-lang-btn" aria-pressed={locale === 'zh-TW'} onClick={() => setLocale('zh-TW')}>繁中</button>
            <span aria-hidden="true">/</span>
            <button type="button" lang="en" className="gcc-lang-btn" aria-pressed={locale === 'en'} onClick={() => setLocale('en')}>EN</button>
          </div>
          {webAuth.enabled && webAuth.authenticated && (
            <button
              type="button"
              className="gcc-button gcc-button--quiet gcc-btn-sm"
              disabled={signingOut}
              title={webAuth.username ? t(`登出 (${webAuth.username})`, `Sign out (${webAuth.username})`) : t('登出', 'Sign out')}
              aria-label={t('登出控制台', 'Sign out of console')}
              onClick={() => void handleSignOut()}
            >
              {signingOut ? <CircleNotch size={15} className="gcc-spin" /> : <SignOut size={15} />}
              <span>{t('登出', 'Sign out')}</span>
            </button>
          )}
        </div>
      </header>
      <main id="main-content" className="gcc-content" tabIndex={-1}>
        <div className="gcc-page-head">
          <h1>{currentPage.title}</h1>
          <div className="gcc-page-actions">
            {(page === 'overview' || (page === 'connect' && connectTab === 'hosts')) && (
              <button
                className={page === 'overview' ? 'gcc-button' : 'gcc-button gcc-button--primary'}
                disabled={!data || !!error}
                onClick={() => setAddingHost(true)}
              >
                <DesktopTower size={18} />{t('新增裝置', 'Add Device')}
              </button>
            )}
            {(page==='overview' || page==='models' || page==='jobs') && <button className="gcc-button gcc-button--primary" onClick={() => setCreating(true)}><Plus size={18} />{t('開始推論', 'New Job')}</button>}
          </div>
        </div>
        {error && <div className="gcc-alert" role="alert"><WarningCircle size={20} /><div><strong>{t('暫時無法更新資料', 'Temporarily unable to refresh data')}</strong><p>{error} {data ? t('目前顯示最後一次收到的資料，正在自動重連。', 'Showing last received snapshot while reconnecting automatically.') : t('正在自動重連。', 'Reconnecting automatically.')}</p></div><button className="gcc-button gcc-button--quiet" onClick={() => void refresh()}>{t('重試', 'Retry')}</button></div>}
        {actionError && !selected && <div className="gcc-alert" role="alert"><WarningCircle size={20} /><p>{actionError}</p><button className="gcc-icon-button" aria-label={t('關閉錯誤訊息', 'Dismiss error')} onClick={() => setActionError('')}><X size={18} /></button></div>}
        {!data && !error && <Skeleton rows={5} />}
        {data && <>
          {page==='overview' && <>
            <section className="gcc-pulse-strip" aria-label={t('平台狀態', 'Platform status')}>
              <span className={`gcc-pulse-item${connectedNodes > 0 ? ' is-good' : ''}`}>
                <DesktopTower size={16}/>
                <strong>{connectedNodes}</strong>
                <span>{t('台主機已連線', connectedNodes === 1 ? 'host connected' : 'hosts connected')}</span>
                {maintenanceNodes > 0 && <span className="gcc-pulse-warn">{maintenanceNodes} {t('維護中', 'paused')}</span>}
              </span>
              <span className="gcc-pulse-sep" aria-hidden="true"/>
              <span className="gcc-pulse-item">
                <Cpu size={16}/>
                <strong>{gpuCount}</strong>
                <span>GPU</span>
              </span>
              <span className="gcc-pulse-sep" aria-hidden="true"/>
              <span className={`gcc-pulse-item${runningCount > 0 || comfyRunningCount > 0 ? ' is-active' : ''}`}>
                <Queue size={16}/>
                {runningCount > 0 ? (
                  <>
                    <strong>{runningCount}</strong>
                    <span>{t('個推論執行中', 'running')}</span>
                  </>
                ) : comfyRunningCount > 0 ? (
                  <span>{t(`ComfyUI 運作中 (${comfyRunningCount})`, `ComfyUI active (${comfyRunningCount})`)}</span>
                ) : (
                  <span>{t('目前待命中', 'Idle & ready')}</span>
                )}
                {(counts.queued || 0) > 0 && <span>{counts.queued} {t('排隊', 'queued')}</span>}
              </span>
            </section>
            {!!counts.unknown && <div className="gcc-alert" role="alert"><WarningCircle size={20} /><p>{t(`${counts.unknown} 個任務尚未確認停止，已保留原主機工作槽。`, `${counts.unknown} job(s) have unconfirmed termination; host execution slot remains reserved.`)}</p><button className="gcc-button gcc-button--quiet" onClick={() => {setJobsTab('queue');navigate('jobs');setFilter('unknown');}}>{t('查看任務', 'Inspect Jobs')}</button></div>}
            {activeJobs.length > 0 && <div className="gcc-running-banner" role="status">
              <div className="gcc-running-banner-left">
                <CircleNotch size={18} className="gcc-spin"/>
                <div>
                  <strong>{t('正在執行推論', 'Running Inference')}: {activeJobs[0].name}</strong>
                  <div><span>{splitModelRef(activeJobs[0].model).name}</span></div>
                </div>
              </div>
              <button type="button" className="gcc-button gcc-btn-sm" onClick={() => openJob(activeJobs[0].id)}>{t('查看輸出', 'Inspect')}</button>
            </div>}
            <HardwarePanel overviewMode nodes={data.nodes} jobs={data.jobs} onModelAction={triggerModelAction} onRename={renameModel} onHiddenChange={updateHiddenModels} onManageModels={(targetNode, tab) => { if (tab) setModelTabByNode(prev => ({ ...prev, [targetNode.id]: tab === 'comfyui' ? 'comfyui' : (targetNode.default_runtime || 'lmstudio') })); navigate('models'); }} onUnlockHost={node => setUnlockTarget({node})} onLockHost={lockHost} onManageHostPassword={node => setPasswordTarget(node)} onRefresh={refresh} busy={busy} onMaintenance={toggleMaintenance} />
            <JobsPanel {...jobProps} compact />
          </>}
          {page==='models' && <section className="gcc-model-workspace" aria-label={t('各主機模型與服務', 'Host models and services')}>
            {data.nodes.length ? data.nodes.map(node => {
              // SSH hosts report hardware through their inventory scan instead of an agent.
              const gpus = node.metrics.gpus?.length ? node.metrics.gpus : (node.metrics.ssh_inventory?.hardware?.gpus || []);
              const isUnified = gpus.some(g => g.unified_memory);
              const isMultiGpu = gpus.length > 1;
              const primaryGpu = gpus[0];
              const totalVramMb = gpus.reduce((s,g)=>s+(g.memory_total_mb ?? 0),0);
              const usedVramMb = gpus.reduce((s,g)=>s+(g.memory_used_mb ?? 0),0);
              const vramPct = totalVramMb > 0 ? Math.min(100, Math.max(0, (usedVramMb / totalVramMb) * 100)) : 0;
              const usedVramGb = totalVramMb > 0 ? (usedVramMb / 1024).toFixed(1) : null;
              const freeVramGb = totalVramMb > 0 ? Math.max(0, (totalVramMb - usedVramMb) / 1024).toFixed(1) : null;
              const totalVramGb = totalVramMb > 0 ? (totalVramMb / 1024).toFixed(0) : null;
              const lmsModels = node.metrics.lmstudio?.loaded_models || [];
              const ollamaModels = node.metrics.ollama?.loaded_models || [];
              const vllmModels = node.metrics.vllm?.loaded_models || [];
              const mlxModels = node.metrics.mlx?.loaded_models || [];
              const llamacppModels = node.metrics.llamacpp?.loaded_models || [];
              const hasVllm = node.metrics.vllm?.status === 'online' || (node.model_catalog || []).some(m => m.runtime === 'vllm');
              const hasMlx = node.metrics.mlx?.status === 'online' || (node.model_catalog || []).some(m => m.runtime === 'mlx');
              const hasLlamacpp = node.metrics.llamacpp?.status === 'online' || (node.model_catalog || []).some(m => m.runtime === 'llamacpp');
              const comfyActive = node.metrics.comfyui?.active_models || [];
              const defaultRt = (['ollama', 'lmstudio', 'vllm', 'llamacpp', 'mlx'].includes(node.default_runtime) ? node.default_runtime : 'lmstudio') as 'lmstudio' | 'ollama' | 'vllm' | 'llamacpp' | 'mlx';
              const activeRuntimeTab = modelTabByNode[node.id] || defaultRt;
              const handleRuntimeTab = (next: 'lmstudio' | 'ollama' | 'comfyui' | 'vllm' | 'llamacpp' | 'mlx') => {
                setModelTabByNode(prev => ({ ...prev, [node.id]: next }));
                if (next !== 'comfyui' && node.default_runtime !== next) {
                  setDefaultRuntime(node, next, false);
                }
              };
              const runtimePanel = activeRuntimeTab === 'comfyui' && node.mode !== 'demo' ? (
                <ComfyPanel node={node} jobs={data.jobs} busy={busy} onAction={triggerModelAction} onRename={renameModel} onHiddenChange={updateHiddenModels}/>
              ) : (
                <ModelControls node={node} providerOverride={activeRuntimeTab === 'comfyui' ? defaultRt : activeRuntimeTab} hideRuntimeSwitch jobs={data.jobs} busy={busy} onAction={triggerModelAction} onPreference={(n,runtime)=>setDefaultRuntime(n, runtime)} onRename={renameModel} onHiddenChange={updateHiddenModels} onUnlockHost={n => setUnlockTarget({node: n})} onRefresh={refresh}/>
              );
              // Tab badges match the overview: loaded/total, the model count, or Off when the runtime is down.
              const runtimeBadge = (provider: 'lmstudio' | 'ollama' | 'vllm' | 'llamacpp' | 'mlx' | 'comfyui') => {
                const online = node.status !== 'offline' && node.metrics[provider]?.status === 'online';
                const total = (node.model_catalog || []).filter(m => m.runtime === provider && !node.hidden_models?.includes(m.id)).length;
                const loaded = provider === 'comfyui' ? comfyActive.length : (node.metrics[provider]?.loaded_models?.length || 0);
                if (!online) return {badge: t('離線', 'Off'), badgeTone: 'warning' as const};
                return {badge: loaded ? `${loaded}/${total}` : total, badgeTone: loaded ? 'accent' as const : 'default' as const};
              };
              const runtimeTabs = node.mode !== 'demo' ? (
                <SubTabs
                  ariaLabel={t(`${node.name} 執行器`, `${node.name} runtime`)}
                  active={activeRuntimeTab}
                  onChange={handleRuntimeTab}
                  items={[
                    {
                      id: 'lmstudio',
                      label: 'LM Studio',
                      icon: <Stack size={15} />,
                      ...runtimeBadge('lmstudio'),
                    },
                    {
                      id: 'ollama',
                      label: 'Ollama',
                      icon: <Stack size={15} />,
                      ...runtimeBadge('ollama'),
                    },
                    ...(hasVllm ? [{
                      id: 'vllm' as const,
                      label: 'vLLM',
                      icon: <Stack size={15} />,
                      ...runtimeBadge('vllm'),
                    }] : []),
                    ...(hasMlx ? [{
                      id: 'mlx' as const,
                      label: 'MLX',
                      icon: <Stack size={15} />,
                      ...runtimeBadge('mlx'),
                    }] : []),
                    ...(hasLlamacpp ? [{
                      id: 'llamacpp' as const,
                      label: 'llama.cpp',
                      icon: <Stack size={15} />,
                      ...runtimeBadge('llamacpp'),
                    }] : []),
                    {
                      id: 'comfyui',
                      label: 'ComfyUI',
                      icon: <FlowArrow size={15} />,
                      ...runtimeBadge('comfyui'),
                    },
                  ]}
                />
              ) : null;

              return <article className={`gcc-model-host${isMultiGpu ? '' : ' is-single-gpu'}`} key={node.id}>
                <header className="gcc-model-hero">
                  <div className="gcc-model-hero-top">
                    <div className="gcc-host-name">
                      <HostStatusIcon status={node.status} maintenance={node.maintenance}/>
                      <div>
                        <h2>{node.name}</h2>
                        <p>{gpus.length} {t('張顯示卡', gpus.length === 1 ? 'GPU' : 'GPUs')}{primaryGpu && !isMultiGpu ? `　${primaryGpu.name.replace(/^NVIDIA\s+(GeForce\s+)?/i, '')}` : ''}</p>
                      </div>
                    </div>
                    <div className="gcc-model-host-stats">
                      <HostAuthControl node={node} busy={busy} onUnlock={n => setUnlockTarget({node: n})} onLock={lockHost} onManagePassword={n => setPasswordTarget(n)} />
                    </div>
                  </div>
                  {!isMultiGpu && primaryGpu && totalVramGb !== null && (
                    <div className="gcc-model-hero-vram">
                      <div className="gcc-model-vram-meta">
                        <span className="gcc-model-vram-gpu">
                          <code>GPU {String(primaryGpu.index ?? 0).padStart(2, '0')}</code>
                          <span>{isUnified ? t('統一記憶體', 'Unified memory') : t('顯存容量', 'VRAM')}</span>
                        </span>
                        <span className="gcc-model-vram-nums">
                          <strong>{usedVramGb} / {totalVramGb} GB</strong>
                          <span className={vramPct > 90 ? 'is-high' : ''}>{t(`可用 ${freeVramGb} GB`, `${freeVramGb} GB free`)}</span>
                        </span>
                      </div>
                      <div className="gcc-model-vram-track" role="meter" aria-label={t('顯存使用率', 'VRAM usage')} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(vramPct)}>
                        <span className={`gcc-model-vram-fill${vramPct > 90 ? ' is-high' : ''}`} style={{ width: `${vramPct}%` }} />
                      </div>
                      {(lmsModels.length > 0 || ollamaModels.length > 0 || vllmModels.length > 0 || llamacppModels.length > 0 || mlxModels.length > 0 || comfyActive.length > 0) && (
                        <div className="gcc-model-vram-occupants">
                          <span>{t('目前佔用：', 'In VRAM:')}</span>
                          {lmsModels.map((m, i) => <span className="gcc-vram-tag" key={`lms-${i}`}><i/><span>{modelDisplayName(node, `lmstudio:${m.name}`, m.name)}</span></span>)}
                          {ollamaModels.map((m, i) => <span className="gcc-vram-tag" key={`oll-${i}`}><i/><span>{modelDisplayName(node, `ollama:${m.name}`, m.name)}</span></span>)}
                          {vllmModels.map((m, i) => <span className="gcc-vram-tag" key={`vllm-${i}`}><i/><span>{modelDisplayName(node, `vllm:${m.name}`, m.name)}</span></span>)}
                          {llamacppModels.map((m, i) => <span className="gcc-vram-tag" key={`llama-${i}`}><i/><span>{modelDisplayName(node, `llamacpp:${m.name}`, m.name)}</span></span>)}
                          {mlxModels.map((m, i) => <span className="gcc-vram-tag" key={`mlx-${i}`}><i/><span>{modelDisplayName(node, `mlx:${m.name}`, m.name)}</span></span>)}
                          {comfyActive.slice(0, 2).map((m, i) => <span className="gcc-vram-tag is-comfy" key={`cfy-${i}`}><i/><span>{modelDisplayName(node, `comfyui:${m.name}`, m.name)}</span></span>)}
                          {comfyActive.length > 2 && <span className="gcc-vram-tag is-other">+{comfyActive.length - 2}</span>}
                        </div>
                      )}
                    </div>
                  )}
                </header>
                {isMultiGpu ? (
                  <div className="gcc-model-host-grid">
                    <div className="gcc-model-host-main">
                      {runtimeTabs}
                      {runtimePanel}
                    </div>
                    <aside className="gcc-model-host-aside" aria-label={t(`${node.name} 顯存與關聯服務`, `${node.name} VRAM and connected services`)}>
                      <HostVramDropCard node={node} jobs={data.jobs} busy={busy}/>
                    </aside>
                  </div>
                ) : (
                  <div className="gcc-model-host-main">
                    {runtimeTabs}
                    {runtimePanel}
                  </div>
                )}
              </article>;
            }) : <Empty icon={<Stack size={28}/>} title={t('等待主機連線', 'Waiting for Hosts')}>{t('啟動主機 Agent 後即可管理模型。', 'Start a host agent to manage models and runtimes.')}</Empty>}
          </section>}
          {page==='jobs' && <>
            <div className="gcc-section-tabs">
              <SubTabs
                ariaLabel={t('任務與排程分頁', 'Jobs and Scheduler views')}
                active={jobsTab}
                onChange={setJobsTab}
                items={[
                  { id: 'queue', label: t('任務紀錄', 'Job Queue'), icon: <Queue size={15} />, badge: (counts.queued || 0) + runningCount || null, badgeTone: 'warning' },
                  { id: 'scheduler', label: t('排程策略', 'Scheduler Policy'), icon: <SlidersHorizontal size={15} /> },
                ]}
              />
            </div>
            {jobsTab === 'queue' ? <JobsPanel {...jobProps} /> : <SchedulerPanel nodes={data.nodes} models={data.models} onOpenJob={openJob} />}
          </>}
          {page==='monitor' && <>
            <div className="gcc-section-tabs">
              <SubTabs
                ariaLabel={t('監控與電費分頁', 'Monitor and Energy views')}
                active={monitorTab}
                onChange={setMonitorTab}
                items={[
                  { id: 'history', label: t('硬體追蹤', 'Hardware History'), icon: <Pulse size={15} /> },
                  { id: 'energy', label: t('電費分析', 'Energy & Cost'), icon: <Lightning size={15} /> },
                ]}
              />
            </div>
            {monitorTab === 'history' ? <HardwareHistoryPanel nodes={data.nodes} /> : <EnergyPanel nodes={data.nodes} />}
          </>}
          {page==='connect' && <>
            <div className="gcc-section-tabs">
              <SubTabs
                ariaLabel={t('主機與接入分頁', 'Hosts and API/MCP Hub views')}
                active={connectTab}
                onChange={setConnectTab}
                items={[
                  { id: 'hosts', label: t('主機管理', 'Compute Hosts'), icon: <DesktopTower size={15} />, badge: data.nodes.length || null },
                  { id: 'mcp', label: t('API 與 MCP 接入', 'API & MCP Hub'), icon: <PlugsConnected size={15} /> },
                ]}
              />
            </div>
            {connectTab === 'hosts' ? <HardwarePanel nodes={data.nodes} jobs={data.jobs} onModelAction={triggerModelAction} onRename={renameModel} onHiddenChange={updateHiddenModels} onManageModels={(targetNode, tab) => { if (tab) setModelTabByNode(prev => ({ ...prev, [targetNode.id]: tab === 'comfyui' ? 'comfyui' : (targetNode.default_runtime || 'lmstudio') })); navigate('models'); }} onUnlockHost={node => setUnlockTarget({node})} onLockHost={lockHost} onManageHostPassword={node => setPasswordTarget(node)} onRefresh={refresh} busy={busy} onMaintenance={toggleMaintenance} /> : <McpPanel />}
          </>}
          <footer className="gcc-footer"><span>{t('中央排程，原生 Agent', 'Central scheduler, native agent')}</span><span>{error ? t('最後成功同步', 'Last sync') : t('最後同步', 'Synced')} <time>{updated}</time></span></footer>
        </>}
      </main>
    </div>
    {addingHost && <AddHost nodes={data?.nodes || []} onAdded={refresh} onClose={() => setAddingHost(false)}/>}
    {unlockTarget && <HostUnlockDialog node={unlockTarget.node} pendingLabel={unlockTarget.pendingAction?.label} onClose={() => setUnlockTarget(null)} onUnlocked={async () => {const pending = unlockTarget.pendingAction; setUnlockTarget(null); await refresh(); if (pending) await pending.run();}}/>}
    {passwordTarget && <HostPasswordSettingsDialog node={passwordTarget} onClose={() => setPasswordTarget(null)} onUpdated={refresh}/>}
    {creating && (() => {
      const comfyNodes = (data?.nodes || []).filter(n => n.capabilities.includes('comfyui.workflow') || n.metrics.comfyui?.status === 'online').map(n => n.id);
      const selectableModels: Model[] = (data?.models || [])
        .filter(m => !m.hidden && (
          !m.model_type
          || m.model_type === 'llm'
          || (m.runtime === 'comfyui' && ['checkpoint', 'diffusion', 'diffusion_gguf'].includes(m.model_type))
        ))
        .sort((a, b) => Number(b.runtime === data?.nodes[0]?.default_runtime) - Number(a.runtime === data?.nodes[0]?.default_runtime));
      if (comfyNodes.length > 0) {
        selectableModels.push({
          id: 'comfyui:workflow',
          name: 'Custom Workflow JSON',
          display_name: t('自訂 Workflow JSON', 'Custom Workflow JSON'),
          runtime: 'comfyui',
          model_type: 'workflow',
          description: t('執行自訂 ComfyUI API 格式工作流', 'Execute custom ComfyUI API workflow JSON'),
          capability: 'comfyui.workflow',
          available: true,
          nodes: comfyNodes,
        });
      }
      return <CreateJobDialog nodes={data?.nodes || []} models={selectableModels} onClose={() => setCreating(false)} onCreated={async id => {setCreating(false);openJob(id);await refresh();}} onModelAction={triggerModelAction} />;
    })()}
    {selected && <DetailPanel onClose={() => setSelected(null)}><div className="gcc-dialog-head"><span>{t('任務詳情', 'Job Details')}</span><button className="gcc-icon-button" aria-label={t('關閉任務詳情', 'Close job details')} onClick={() => setSelected(null)}><X size={21} /></button></div>{detail ? <JobDetails detail={detail} explanation={explanation} busy={busy} error={actionError} onAction={path => void action(path)} onResolveUnknown={triggerResolveJob} /> : actionError ? <div className="gcc-dialog-loading gcc-alert" role="alert">{actionError}</div> : <Skeleton rows={4} />}</DetailPanel>}
  </div></ModelDragProvider>;
}

function CopyButton({text,label}:{text:string;label?:string}) {
  const { t } = useI18n();
  const [copied,setCopied]=useState(false);
  const [failed,setFailed]=useState(false);
  useEffect(() => {if(!copied) return;const id=setTimeout(() => setCopied(false),2000);return () => clearTimeout(id);},[copied]);
  return <button className="gcc-button gcc-button--quiet" onClick={async () => {try {await navigator.clipboard.writeText(text);setCopied(true);setFailed(false);} catch {setFailed(true);}}}>{copied ? <Check size={16} /> : <Copy size={16} />}{copied ? t('已複製', 'Copied') : failed ? t('複製失敗，請手動選取', 'Copy failed — select manually') : (label || t('複製內容', 'Copy Output'))}</button>;
}

function JobDetails({detail,explanation,busy,error,onAction,onResolveUnknown}:{detail:Job;explanation:Explanation|null;busy:boolean;error:string;onAction:(path:string)=>void;onResolveUnknown:(job:Job,resolution:'failed'|'cancelled',reason?:string)=>Promise<boolean>}) {
  const { t, formatTime, blockerLabel, translateApiText } = useI18n();
  const [resolveChoice, setResolveChoice] = useState<'failed' | 'cancelled' | null>(null);
  const [resolveConfirmed, setResolveConfirmed] = useState(false);
  const [resolveReason, setResolveReason] = useState('');
  useEffect(() => {
    setResolveChoice(null);
    setResolveConfirmed(false);
    setResolveReason('');
  }, [detail.id, detail.status]);
  const control=!!detail.parameters.model_action;
  const isImageJob = !control && (
    detail.model.startsWith('comfyui:')
    || detail.parameters.task_type === 'image_generate'
    || detail.parameters.task_type === 'comfy_workflow'
  );
  const real=!control && !isImageJob && isLlmModel(detail.model);
  const output=detail.runtime_state.text || (typeof detail.result?.text==='string' ? detail.result.text : '');
  const thinking=detail.runtime_state.thinking || (typeof detail.result?.thinking==='string' ? detail.result.thinking : '');
  const generatedImages: GeneratedImageArtifact[] = isImageJob && Array.isArray(detail.result?.images)
    ? (detail.result.images as GeneratedImageArtifact[])
    : [];
  const imageSeed = typeof detail.result?.seed === 'number'
    ? detail.result.seed
    : (typeof detail.parameters.seed === 'number' ? detail.parameters.seed : null);
  const imageDurationMs = typeof detail.result?.total_duration_ms === 'number' ? detail.result.total_duration_ms : null;
  const isCustomWorkflow = detail.parameters.task_type === 'comfy_workflow' || detail.result?.task_type === 'comfy_workflow';
  const inferenceParamTags: string[] = [];
  if (real) {
    const p = detail.parameters;
    if (typeof p.max_tokens === 'number') inferenceParamTags.push(`max ${p.max_tokens}`);
    if (typeof p.temperature === 'number') inferenceParamTags.push(`temp ${p.temperature}`);
    if (typeof p.top_p === 'number') inferenceParamTags.push(`top_p ${p.top_p}`);
    if (typeof p.top_k === 'number') inferenceParamTags.push(`top_k ${p.top_k}`);
    if (typeof p.min_p === 'number') inferenceParamTags.push(`min_p ${p.min_p}`);
    if (typeof p.repeat_penalty === 'number') inferenceParamTags.push(`rep ${p.repeat_penalty}`);
    if (typeof p.presence_penalty === 'number') inferenceParamTags.push(`pres ${p.presence_penalty}`);
    if (typeof p.frequency_penalty === 'number') inferenceParamTags.push(`freq ${p.frequency_penalty}`);
    if (typeof p.num_ctx === 'number') inferenceParamTags.push(`ctx ${p.num_ctx}`);
    if (typeof p.seed === 'number') inferenceParamTags.push(`seed ${p.seed}`);
    if (p.reasoning_effort) inferenceParamTags.push(`reasoning ${p.reasoning_effort}`);
    if (typeof p.think === 'boolean') inferenceParamTags.push(p.think ? 'think on' : 'think off');
    if (Array.isArray(p.stop) && p.stop.length) inferenceParamTags.push(`stop(${p.stop.length})`);
    else if (typeof p.stop === 'string' && p.stop) inferenceParamTags.push('stop(1)');
  }
  if (isImageJob) {
    const p = detail.parameters;
    if (typeof p.width === 'number' && typeof p.height === 'number') inferenceParamTags.push(`${p.width}×${p.height}`);
    if (typeof p.steps === 'number') inferenceParamTags.push(`steps ${p.steps}`);
    if (typeof p.cfg === 'number') inferenceParamTags.push(`cfg ${p.cfg}`);
    if (p.sampler_name) inferenceParamTags.push(p.sampler_name);
    if (p.scheduler) inferenceParamTags.push(p.scheduler);
    if (typeof p.denoise === 'number' && p.denoise < 1) inferenceParamTags.push(`denoise ${p.denoise}`);
    if (typeof p.batch_size === 'number' && p.batch_size > 1) inferenceParamTags.push(`batch ${p.batch_size}`);
    if (typeof p.seed === 'number') inferenceParamTags.push(`seed ${p.seed}`);
    if (p.weight_dtype && p.weight_dtype !== 'default') inferenceParamTags.push(p.weight_dtype);
    if (p.clip_name) inferenceParamTags.push(`CLIP ${p.clip_name}`);
    if (p.vae_name) inferenceParamTags.push(`VAE ${p.vae_name}`);
    if (p.lora_name) inferenceParamTags.push(`LoRA ${p.lora_name}`);
    if (typeof p.gpu_index === 'number') inferenceParamTags.push(`GPU ${p.gpu_index}`);
  }
  const loadConfigTags = control ? [
    ...formatLoadConfigSummary(detail.parameters.load_config),
    ...(detail.parameters.weight_dtype ? [detail.parameters.weight_dtype] : []),
    ...(detail.parameters.clip_type ? [`clip:${detail.parameters.clip_type}`] : []),
    ...(detail.parameters.clip_device ? [`dev:${detail.parameters.clip_device}`] : []),
  ] : [];
  return <>
    <div className="gcc-detail-title"><div><h2 id="detail-title">{detail.name}</h2><p><code>{detail.id.slice(0,8)}</code><span>{t(`來自 ${detail.source}`, `from ${detail.source}`)}</span></p></div><Badge value={detail.status} /></div>
    {error && <div className="gcc-detail-error gcc-alert" role="alert"><WarningCircle size={20} /><p>{error}</p></div>}
    <div className="gcc-detail-grid"><div className="gcc-detail-main">
      {real && <>{thinking && <details className="gcc-disclosure gcc-thinking-box"><summary><SlidersHorizontal size={16} />{t('思考過程 (Reasoning)', 'Reasoning / Thinking')}</summary><div className="gcc-thinking-content">{thinking}</div></details>}<section className="gcc-output-section"><div className="gcc-output-head"><h3>{t('生成內容', 'Generated Output')}</h3>{output && <CopyButton text={output} />}</div><div className={`gcc-output${output ? '' : ' is-empty'}`} aria-label={t('生成內容', 'Generated output')}>{output || (detail.status==='queued' ? t('等待中央派送後開始生成。', 'Waiting for central dispatch to begin generation.') : detail.status==='cancelled' ? t('任務已取消。', 'Job was cancelled.') : detail.status==='failed' ? t('本次推論未產生內容。', 'No output was generated for this run.') : t('模型準備中，文字會顯示在這裡。', 'Preparing model — generated text will stream here.'))}</div><div className="gcc-output-meta"><Progress job={detail} />{typeof detail.result?.tokens_per_second==='number' && <span>{detail.result.tokens_per_second.toFixed(1)} tokens/s</span>}</div></section>{(detail.parameters.system_prompt || detail.parameters.prompt) && <section className="gcc-prompt-section">{detail.parameters.system_prompt && <><h3>{t('系統提示詞', 'System Prompt')}</h3><p>{detail.parameters.system_prompt}</p></>}{detail.parameters.prompt && <><h3 className={detail.parameters.system_prompt ? 'gcc-prompt-subhead' : undefined}>{t('提示詞', 'Prompt')}</h3><p>{detail.parameters.prompt}</p></>}</section>}</>}
      {isImageJob && <>
        <section className="gcc-output-section">
          <div className="gcc-output-head">
            <h3 className="gcc-output-title-icon"><Image size={17} /> {t('生成圖片', 'Generated Images')}</h3>
            <div className="gcc-image-badge-row">
              {isCustomWorkflow && <span className="gcc-scope-pill gcc-scope-pill--mcp">{t('自訂 Workflow', 'Custom Workflow')}</span>}
              {typeof detail.parameters.width === 'number' && typeof detail.parameters.height === 'number' && (
                <span className="gcc-scope-pill">{detail.parameters.width} × {detail.parameters.height}</span>
              )}
              {imageSeed !== null && <span className="gcc-scope-pill">Seed {imageSeed}</span>}
              {imageDurationMs !== null && <span className="gcc-scope-pill">{(imageDurationMs / 1000).toFixed(1)}s</span>}
            </div>
          </div>
          {generatedImages.length > 0 ? (
            <div className="gcc-image-grid">
              {generatedImages.map((img, idx) => {
                const src = resolveSafeImageSrc(img);
                const dims = img.width && img.height ? `${img.width} × ${img.height}` : null;
                return (
                  <figure className="gcc-image-card" key={img.artifact_id || `${img.filename}-${idx}`}>
                    {src ? (
                      <a className="gcc-image-preview" href={src} target="_blank" rel="noreferrer" title={t('在新分頁檢視原圖', 'Open full image in new tab')}>
                        <img src={src} alt={img.filename || `${detail.name} #${idx + 1}`} loading="lazy" />
                      </a>
                    ) : (
                      <div className="gcc-image-preview is-placeholder"><Image size={28} /></div>
                    )}
                    <figcaption className="gcc-image-meta">
                      <div className="gcc-image-meta-info">
                        <strong title={img.filename}>{img.filename}</strong>
                        <span>
                          {[dims, img.size_bytes ? formatBytes(img.size_bytes) : null].filter(Boolean).join('　') || img.mime_type}
                        </span>
                      </div>
                      {src && (
                        <div className="gcc-image-meta-actions">
                          <a className="gcc-icon-button" href={src} target="_blank" rel="noreferrer" title={t('檢視原圖', 'Open full size')} aria-label={t('檢視原圖', 'Open full size')}>
                            <ArrowSquareOut size={16} />
                          </a>
                          <a className="gcc-button gcc-button--quiet gcc-btn-sm" href={src} download={img.filename || `image-${idx + 1}.png`}>
                            <DownloadSimple size={14} /> {t('下載', 'Download')}
                          </a>
                        </div>
                      )}
                    </figcaption>
                  </figure>
                );
              })}
            </div>
          ) : (
            <div className="gcc-output is-empty" aria-label={t('生成圖片狀態', 'Generated image status')}>
              {detail.status === 'queued'
                ? t('等待中央派送後由 ComfyUI 開始生圖。', 'Waiting for central dispatch to start ComfyUI image generation.')
                : detail.status === 'cancelled'
                ? t('生圖任務已取消。', 'Image generation job was cancelled.')
                : detail.status === 'failed'
                ? t('本次生圖未產出圖片。', 'No images were produced for this run.')
                : t('ComfyUI 執行中，完成後圖片會顯示在這裡。', 'Running in ComfyUI — generated images will appear here upon completion.')}
            </div>
          )}
          <div className="gcc-output-meta">
            <Progress job={detail} />
            {(detail.result?.prompt_id || detail.runtime_state.prompt_id) && (
              <span>Prompt ID: <code>{String(detail.result?.prompt_id || detail.runtime_state.prompt_id).slice(0, 12)}</code></span>
            )}
          </div>
        </section>
        {(detail.parameters.prompt || detail.parameters.negative_prompt) && (
          <section className="gcc-prompt-section">
            {detail.parameters.prompt && <>
              <h3>{t('正向提示詞', 'Prompt')}</h3>
              <p>{detail.parameters.prompt}</p>
            </>}
            {detail.parameters.negative_prompt && <>
              <h3 className="gcc-prompt-subhead">{t('負向提示詞', 'Negative Prompt')}</h3>
              <p>{detail.parameters.negative_prompt}</p>
            </>}
          </section>
        )}
      </>}
      {control && <div className="gcc-inline-note"><Stack size={22}/><div><h3>{t('模型操作', 'Model Control Operation')}</h3><p>{detail.name}</p><Progress job={detail}/><p>{t('由指定主機執行，不會產生文字內容。操作送出後需等待執行器確認。', 'Executed on the target host without text generation. Awaiting runtime confirmation.')}</p></div></div>}
      {!real && !control && !isImageJob && <div className="gcc-inline-note"><Info size={18} /><p>{t('這是模擬工作，沒有執行 AI 推論。', 'This is a simulated job — no AI inference was executed.')}</p></div>}
      <details className="gcc-disclosure" open={['queued','unknown','cancelling','failed'].includes(detail.status)}><summary><ListBullets size={18} />{t('排程說明', 'Scheduling Explanation')}</summary><div>{explanation ? <><p>{explanation.summary}</p>{explanation.queue_rank !== null && <p className="gcc-muted">{t(`目前排序 ${explanation.queue_rank} / ${explanation.queue_size}　策略 ${explanation.policy_mode || 'dynamic'}　SLA ${explanation.sla_class || 'standard'}`, `Queue rank ${explanation.queue_rank} / ${explanation.queue_size}　Policy ${explanation.policy_mode || 'dynamic'}　SLA ${explanation.sla_class || 'standard'}`)}</p>}{detail.status==='queued' && explanation.candidates.map(n => <div className="gcc-candidate" key={n.node_id}><div className="gcc-sched-cand-head"><strong>{n.name}</strong>{n.recommended && <span className="gcc-sched-pill is-dispatch">{t('推薦主機', 'Recommended')}</span>}{n.warm_hit && <span className="gcc-sched-pill is-yield">{t('熱命中', 'Warm')}</span>}{n.score !== undefined && <code className="gcc-muted">Score {n.score.toFixed(2)}</code>}</div><p>{n.ready ? t('可接單，等待 Agent 輪詢', 'Ready — awaiting agent poll') : n.blockers.map(b => blockerLabel(b)).join(t('、', ', '))}</p>{n.score_breakdown && <div className="gcc-sched-breakdown">{Object.entries(n.score_breakdown).filter(([k,v])=>k!=='total' && Math.abs(v)>=0.05).map(([k,v])=><span key={k}>{k}: {v>=0?`+${v.toFixed(1)}`:v.toFixed(1)}</span>)}</div>}{n.holders.map(h => <p className="gcc-muted" key={h.id}>{t(`目前持有者：${h.source}　${h.name}`, `Current holder: ${h.source}　${h.name}`)}</p>)}</div>)}</> : <p className="gcc-muted">{t('正在讀取排程狀態…', 'Loading scheduler state…')}</p>}</div></details>
      <details className="gcc-disclosure"><summary><Pulse size={18} />{t('執行紀錄', 'Execution Timeline')} <span>{detail.events?.length || 0}</span></summary><ol className="gcc-timeline">{detail.events?.map(e => <li key={e.id}><time dateTime={e.created_at}>{formatTime(e.created_at)}</time><p>{translateApiText(e.message)}</p></li>)}</ol></details>
      {detail.result && <details className="gcc-disclosure gcc-raw"><summary><GitBranch size={18} />{t('原始回應', 'Raw Response')}</summary><pre>{JSON.stringify(detail.result,null,2)}</pre></details>}
    </div><aside className="gcc-detail-aside"><h3>{t('執行資訊', 'Execution Info')}</h3><dl><dt>{t('模型', 'Model')}</dt><dd>{splitModelRef(detail.model).name}</dd>{detail.parameters.original_model && <><dt>{t('原請求模型', 'Original Model')}</dt><dd>{splitModelRef(detail.parameters.original_model).name}</dd></>}<dt>{t('來源應用', 'Source')}</dt><dd>{detail.source}</dd>{detail.parameters.sla_class && <><dt>SLA</dt><dd>{detail.parameters.sla_class}</dd></>}<dt>{t('執行主機', 'Host')}</dt><dd>{detail.node_id || t('等待分配', 'Pending assignment')}</dd>{detail.parameters.gpu_indices?.length ? <><dt>{t('指定 GPU', 'Target GPU')}</dt><dd>{detail.parameters.gpu_indices.map(i=>`GPU ${String(i).padStart(2,'0')}`).join(', ')}</dd></> : null}{inferenceParamTags.length > 0 && <><dt>{t('推論參數', 'Parameters')}</dt><dd className="gcc-param-pills">{inferenceParamTags.map(tag => <code key={tag}>{tag}</code>)}</dd></>}{loadConfigTags.length > 0 && <><dt>{t('載入參數', 'Load Config')}</dt><dd className="gcc-param-pills">{loadConfigTags.map(tag => <code key={tag}>{tag}</code>)}</dd></>}<dt>{t('優先級', 'Priority')}</dt><dd>{detail.priority}</dd>{detail.parameters.deadline_seconds ? <><dt>{t('截止秒數', 'Deadline')}</dt><dd>{detail.parameters.deadline_seconds}s</dd></> : null}<dt>{t('建立時間', 'Created')}</dt><dd>{formatTime(detail.created_at)}</dd>{detail.finished_at && <><dt>{t('完成時間', 'Finished')}</dt><dd>{formatTime(detail.finished_at)}</dd></>}</dl>
      {detail.error && <div className="gcc-alert"><WarningCircle size={18} /><p>{translateApiText(detail.error)}</p></div>}
      {(['queued','running'].includes(detail.status) && (!control || detail.status==='queued')) && <button className="gcc-button gcc-button--danger" disabled={busy} onClick={() => onAction(`/jobs/${encodeURIComponent(detail.id)}/cancel`)}>{busy ? <CircleNotch size={17} className="gcc-spin" /> : <X size={17} />}{t('取消任務', 'Cancel Job')}</button>}
      {detail.status === 'unknown' && (
        <section className="gcc-resolve-box" aria-label={t('強制結案並釋放工作槽', 'Resolve and release slot')}>
          <strong>{t('狀態未確認，強制結案', 'Unconfirmed state, force resolve')}</strong>
          <p className="gcc-muted">
            {t(
              '此任務租約已逾時且狀態未確認，目前仍佔用主機工作槽。請先確認遠端程序已停止，再選擇結案狀態以釋放槽位。',
              'Job lease expired with unconfirmed status and is still holding the host execution slot. Confirm the remote process is stopped before resolving.',
            )}
          </p>
          {resolveChoice === null ? (
            <div className="gcc-resolve-actions">
              <button
                type="button"
                className="gcc-button gcc-button--danger"
                disabled={busy}
                onClick={() => { setResolveChoice('failed'); setResolveConfirmed(false); }}
              >
                {t('標記失敗並釋放槽位', 'Mark Failed & Release')}
              </button>
              <button
                type="button"
                className="gcc-button"
                disabled={busy}
                onClick={() => { setResolveChoice('cancelled'); setResolveConfirmed(false); }}
              >
                {t('標記取消並釋放槽位', 'Mark Cancelled & Release')}
              </button>
            </div>
          ) : (
            <div className="gcc-resolve-confirm">
              <p className="gcc-resolve-confirm-title">
                {resolveChoice === 'failed'
                  ? t('二次確認：強制標記為「失敗」並釋放工作槽', 'Secondary Confirmation: Mark as Failed & Release Slot')
                  : t('二次確認：強制標記為「已取消」並釋放工作槽', 'Secondary Confirmation: Mark as Cancelled & Release Slot')}
              </p>
              <label className="gcc-resolve-check">
                <input
                  type="checkbox"
                  checked={resolveConfirmed}
                  disabled={busy}
                  onChange={e => setResolveConfirmed(e.target.checked)}
                />
                <span>{t('我已確認遠端主機上的該程序已停止或不再執行', 'I confirm the remote process for this job has stopped')}</span>
              </label>
              <label className="gcc-field" style={{ marginBlock: 8 }}>
                <span>{t('結案備註（選填）', 'Resolution Reason (Optional)')}</span>
                <input
                  type="text"
                  maxLength={500}
                  disabled={busy}
                  value={resolveReason}
                  onChange={e => setResolveReason(e.target.value)}
                  placeholder={t('例如：遠端 worker 重啟，已確認程序結束', 'e.g. Verified worker exited on host')}
                />
              </label>
              <div className="gcc-resolve-actions">
                <button
                  type="button"
                  className="gcc-button gcc-button--quiet"
                  disabled={busy}
                  onClick={() => { setResolveChoice(null); setResolveConfirmed(false); }}
                >
                  {t('返回', 'Back')}
                </button>
                <button
                  type="button"
                  className="gcc-button gcc-button--danger"
                  disabled={busy || !resolveConfirmed}
                  onClick={async () => {
                    const ok = await onResolveUnknown(detail, resolveChoice, resolveReason);
                    if (ok) {
                      setResolveChoice(null);
                      setResolveConfirmed(false);
                      setResolveReason('');
                    }
                  }}
                >
                  {busy && <CircleNotch size={16} className="gcc-spin" />}
                  {t('確認強制結案', 'Confirm Force Resolve')}
                </button>
              </div>
            </div>
          )}
        </section>
      )}
      {!control && ['failed','cancelled'].includes(detail.status) && <button className="gcc-button" disabled={busy} onClick={() => onAction(`/jobs/${encodeURIComponent(detail.id)}/retry`)}><ArrowClockwise size={17} />{t('建立重試任務', 'Retry Job')}</button>}
      {detail.status==='cancelling' && <p className="gcc-cancel-note" role="status">{t('已請求取消，等待本次生成結束並確認停止。', 'Cancellation requested — awaiting confirmation of stop.')}</p>}
      {real && <p className="gcc-detail-note"><Info size={16} />{t('生成長度不固定。完成後會回報實際 token 數。', 'Output length varies by model; actual token count is reported upon completion.')}</p>}
    </aside></div>
  </>;
}

function DetailPanel({onClose,children}:{onClose:()=>void;children:React.ReactNode}) {
  const ref=useRef<HTMLDialogElement>(null);
  useEffect(() => {const dialog=ref.current;dialog?.showModal();return () => dialog?.close();},[]);
  return <dialog ref={ref} className="gcc-dialog gcc-detail-dialog" aria-labelledby="detail-title" onCancel={onClose} onClick={e => {if(e.target===e.currentTarget) {const box=e.currentTarget.getBoundingClientRect();if(e.clientX<box.left || e.clientX>box.right || e.clientY<box.top || e.clientY>box.bottom) onClose();}}}>{children}</dialog>;
}

createRoot(document.getElementById('root')!).render(<React.StrictMode><ErrorBoundary><I18nProvider><IconContext.Provider value={{weight:"regular", "aria-hidden":true}}><App/></IconContext.Provider></I18nProvider></ErrorBoundary></React.StrictMode>);
