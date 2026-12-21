import React, {useCallback, useEffect, useRef, useState} from 'react';
import {createRoot} from 'react-dom/client';
import {
  Pulse, IconContext, ArrowClockwise, ArrowRight, ArrowSquareOut, BookOpen, Check, CircleNotch, Copy, Cpu,
  DesktopTower, DownloadSimple, FlowArrow, Gauge, GitBranch, HardDrive, Image, Info, Lightning, List, ListBullets, PlugsConnected, Plus,
  Factory, Queue, SignOut, SlidersHorizontal, Stack, WarningCircle, X,
} from '@phosphor-icons/react';
import '@fontsource/barlow/400.css';
import '@fontsource/barlow/500.css';
import '@fontsource/barlow/600.css';
import '@fontsource/ibm-plex-mono/400.css';
import '@fontsource-variable/noto-sans-tc';
import {
  api, ApiError, fetchWebAuthStatus, formatBytes, logoutWebAuth, modelDisplayName, recordModelUsage, resolveJob, syncModelObservations,
  WEB_AUTH_REQUIRED_EVENT,
  type ComfyLoadOptions, type GeneratedImageArtifact, type Job, type LmStudioLoadConfig, type Model, type Node, type Overview, type Explanation, type WebAuthStatus,
} from './api';
import {I18nProvider, useI18n} from './i18n';
import {HardwarePanel} from './components/HardwarePanel';
import {HardwareHistoryPanel} from './components/HardwareHistoryPanel';
import {EnergyPanel} from './components/EnergyPanel';
import {McpPanel} from './components/McpPanel';
import {SchedulerPanel} from './components/SchedulerPanel';
import {FactoryFloor} from './components/FactoryFloor';
import {ModelControls} from './components/ModelControls';
import {ComfyPanel} from './components/ComfyPanel';
import {HostVramDropCard, ModelDragProvider} from './components/modelDrag';
import {AddHost} from './components/AddHost';
import {CreateJobDialog} from './components/CreateJobDialog';
import {formatLoadConfigSummary} from './components/LmStudioLoadDialog';
import {MtpDownloadDialog} from './components/MtpDownloadDialog';
import {MtpNoticeContext, SystemNotifications, type LiveSystemNotice} from './components/SystemNotifications';
import {addMtpNotice, importantSystemJobs, markMtpNoticesRead, parseMtpNotices, SYSTEM_NOTICES_KEY, type MtpNoticeDetails} from './components/systemNotifications';
import {missingLmStudioMtpFromJob, type MtpPrerequisite} from './components/mtpDownload';
import {HostAuthControl, HostPasswordSettingsDialog, HostUnlockDialog} from './components/HostAuthDialogs';
import {JobsPanel, Progress} from './components/JobsPanel';
import {assessNodeDisk, formatDiskSize} from './components/diskStatus';
import {WebAuthGate} from './components/WebAuthGate';
import {Badge, Empty, Skeleton, SubTabs} from './components/ui';
import './style.css';
import '../../tokens.css';
import './console.css';
import './remote-hosts.css';
import './connect.css';
import './components/model-workspace.css';

const HOST_ORDER_KEY = 'gcc:host-display-order';
const SIDEBAR_DESKTOP = '(min-width: 75rem)';

function readHostOrder(): string[] {
  try {
    const saved: unknown = JSON.parse(localStorage.getItem(HOST_ORDER_KEY) ?? '[]');
    return Array.isArray(saved) ? saved.filter((id): id is string => typeof id === 'string') : [];
  } catch {
    return [];
  }
}

function sortHosts(nodes: Node[], order: string[]): Node[] {
  const positions = new Map(order.map((id, index) => [id, index]));
  return [...nodes].sort((a, b) => {
    const aPosition = positions.get(a.id);
    const bPosition = positions.get(b.id);
    if (aPosition !== undefined && bPosition !== undefined) return aPosition - bPosition;
    if (aPosition !== undefined) return -1;
    if (bPosition !== undefined) return 1;
    const group = (node: Node) => node.mode === 'demo' ? 2 : node.connection_host ? 1 : 0;
    return group(a) - group(b);
  });
}

function App() {
  const { locale, setLocale, t, formatTime, formatNowClock, blockerLabel, translateApiText, apiErrorText } = useI18n();
  const [webAuth, setWebAuth] = useState<WebAuthStatus | null>(null);
  const [signingOut, setSigningOut] = useState(false);
  const [page, setPage] = useState(location.hash.startsWith('#jobs/') ? 'jobs' : 'overview');
  const [desktopSidebar, setDesktopSidebar] = useState(() => window.matchMedia(SIDEBAR_DESKTOP).matches);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const sidebarDialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const desktop = window.matchMedia(SIDEBAR_DESKTOP);
    const resize = () => {
      if (desktop.matches) {
        sidebarDialog.current?.close();
        setSidebarOpen(false);
      }
      setDesktopSidebar(desktop.matches);
    };
    desktop.addEventListener('change', resize);
    resize();
    return () => desktop.removeEventListener('change', resize);
  }, []);
  const [data, setData] = useState<{nodes:Node[]; jobs:Job[]; models:Model[]; overview:Overview} | null>(null);
  const [error,setError] = useState('');
  const [actionError,setActionError] = useState('');
  const [updated,setUpdated] = useState('');
  const [creating,setCreating] = useState(false);
  const [mtpDownload, setMtpDownload] = useState<{hostId?: string; hostName: string; prerequisite: MtpPrerequisite} | null>(null);
  const pendingMtpLoads = useRef(new Map<string, {hostId: string; hostName: string}>());
  const [mtpNotices, setMtpNotices] = useState(() => {
    try {
      return parseMtpNotices(sessionStorage.getItem(SYSTEM_NOTICES_KEY));
    } catch {
      return [];
    }
  });
  const publishMtpNotice = useCallback((notice: MtpNoticeDetails) => {
    const date = new Date().toISOString();
    setMtpNotices(previous => addMtpNotice(previous, notice, date));
  }, []);
  useEffect(() => {
    try { sessionStorage.setItem(SYSTEM_NOTICES_KEY, JSON.stringify(mtpNotices)); }
    catch { /* Notifications still work when browser storage is blocked. */ }
  }, [mtpNotices]);

  useEffect(() => {
    if (!data || mtpDownload) return;
    for (const job of data.jobs) {
      const host = pendingMtpLoads.current.get(job.id);
      if (host === undefined || !['completed', 'failed', 'cancelled'].includes(job.status)) continue;
      pendingMtpLoads.current.delete(job.id);
      const prerequisite = missingLmStudioMtpFromJob(job);
      if (prerequisite) {
        setMtpDownload({...host, prerequisite});
        break;
      }
    }
  }, [data, mtpDownload]);
  const [addingHost,setAddingHost] = useState(false);
  const [unlockTarget,setUnlockTarget] = useState<{node:Node; pendingAction?:{label:string; run:()=>Promise<void>}} | null>(null);
  const [passwordTarget,setPasswordTarget] = useState<Node | null>(null);
  const [selected,setSelected] = useState<string|null>(() => /^#jobs\/[0-9a-f-]{36}$/i.test(location.hash) ? location.hash.slice(6) : null);
  const [detail,setDetail] = useState<Job|null>(null);
  const [explanation,setExplanation] = useState<Explanation|null>(null);
  const [filter,setFilter] = useState('all');
  const [query,setQuery] = useState('');
  const [busy,setBusy] = useState(false);
  const [modelTabByNode, setModelTabByNode] = useState<Record<string, 'lmstudio' | 'ollama' | 'comfyui' | 'vllm' | 'llamacpp' | 'mlx'>>({});
  const [modelHostId, setModelHostId] = useState<string|null>(null);
  // The dispatch floor is the first tab; a #jobs/<id> link still opens the job list with its detail.
  const [jobsTab, setJobsTab] = useState<'queue' | 'floor' | 'scheduler'>(location.hash.startsWith('#jobs/') ? 'queue' : 'floor');
  const [monitorTab, setMonitorTab] = useState<'history' | 'energy'>('history');
  const [hostOrder, setHostOrder] = useState(readHostOrder);
  const [hostOrderNotice, setHostOrderNotice] = useState('');
  const orderedHosts = sortHosts(data?.nodes ?? [], hostOrder);
  const activeModelHost = orderedHosts.find(node=>node.id===modelHostId) || orderedHosts[0];

  useEffect(() => {
    try {
      localStorage.setItem(HOST_ORDER_KEY, JSON.stringify(hostOrder));
    } catch { /* The current tab still keeps the order. */ }
  }, [hostOrder]);

  function moveHost(node: Node, direction: -1 | 1) {
    const index = orderedHosts.findIndex(host => host.id === node.id);
    const destination = index + direction;
    if (index < 0 || destination < 0 || destination >= orderedHosts.length) return;
    const ids = orderedHosts.map(host => host.id);
    [ids[index], ids[destination]] = [ids[destination], ids[index]];
    setHostOrder(ids);
    setHostOrderNotice(t(`${node.name} 已移至第 ${destination + 1} 位`, `${node.name} moved to position ${destination + 1}`));
  }

  const refreshing = useRef(false);
  const nodeRevision = useRef(0);

  function updateHost(node: Node) {
    nodeRevision.current++;
    setData(prev => prev && {...prev, nodes: prev.nodes.map(host => host.id === node.id ? node : host)});
  }

  function removeHost(nodeId: string) {
    nodeRevision.current++;
    setData(prev => prev && {...prev, nodes: prev.nodes.filter(host => host.id !== nodeId)});
  }

  function unlockHardwareHost(node: Node) {
    setUnlockTarget({node});
  }

  async function finishHostUnlock(expiresAt: string | null) {
    const target = unlockTarget;
    setUnlockTarget(null);
    if (target) {
      const current = data?.nodes.find(node => node.id === target.node.id) ?? target.node;
      const unlocked = {...current, auth_unlocked: Boolean(expiresAt), auth_unlock_expires_at: expiresAt};
      updateHost(unlocked);
    }
    await refresh();
    if (target?.pendingAction) await target.pendingAction.run();
  }

  const isAuthed = webAuth !== null && (!webAuth.enabled || webAuth.authenticated);

  useEffect(() => {
    if (webAuth?.enabled && !webAuth.authenticated) {
      setMtpNotices([]);
      setMtpDownload(null);
      pendingMtpLoads.current.clear();
    }
  }, [webAuth]);

  useEffect(() => {
    let active = true;
    void (async () => {
      try {
        const status = await fetchWebAuthStatus();
        if (active) setWebAuth(status);
      } catch {
        if (active) setWebAuth({ enabled: false, authenticated: true, username: null });
      }
    })();
    return () => { active = false; };
  }, []);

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
    {id:'overview', title:t('運算總覽', 'Overview'), icon:Gauge},
    {id:'jobs', title:t('任務與排程', 'Jobs'), icon:Queue},
    {id:'monitor', title:t('監控與電費', 'Monitor'), icon:Pulse},
    {id:'connect', title:t('API 與 MCP', 'API & MCP'), icon:PlugsConnected},
    {id:'models', title:t('模型管理', 'Models'), icon:Stack},
  ];

  const refresh = useCallback(async () => {
    if(refreshing.current) return;
    refreshing.current = true;
    const revision = nodeRevision.current;
    try {
      const [nodes,jobs,models,overview] = await Promise.all([api<Node[]>('/nodes'),api<Job[]>('/jobs?view=summary'),api<Model[]>('/models'),api<Overview>('/overview')]);
      syncModelObservations(nodes, jobs);
      const nodesChanged = revision !== nodeRevision.current;
      setData(prev => ({nodes: nodesChanged && prev ? prev.nodes : nodes, jobs, models, overview})); setError('');
      setUpdated(formatNowClock());
    } catch(e) {
      if (e instanceof ApiError && e.webAuthRequired) return;
      setError(apiErrorText(e, t('無法連線到中央服務', 'Unable to connect to the central API')));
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
        const [result,why]=await Promise.all([api<Job>(`/jobs/${selected}`),api<Explanation>(`/jobs/${selected}/explain`)]);
        if(current) {setDetail(result);setExplanation(why);}
      } catch(e) {
        if (e instanceof ApiError && e.webAuthRequired) return;
        if(current) setActionError(apiErrorText(e, t('讀取失敗', 'Failed to load job details')));
      }
    };
    void load();const id=setInterval(() => void load(),2000);
    return () => {current=false;clearInterval(id);};
  },[selected, isAuthed, t, translateApiText]);
  async function action(path:string,method='POST',body?:unknown) {
    setBusy(true);setActionError('');
    try {
      const result=await api<Job>(path,method,body);await refresh();
      if(path.endsWith('/retry')) setSelected(result.id);
      else if(selected && path.startsWith(`/jobs/${selected}/`)) setDetail(await api<Job>(`/jobs/${selected}`));
    } catch(e) {
      if (e instanceof ApiError && e.webAuthRequired) return;
      setActionError(apiErrorText(e, t('操作失敗', 'Action failed')));
    }
    finally {setBusy(false);}
  }
  // Operator close-out of an unknown job (failed or cancelled, with a reason); a locked host asks for its password first.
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
        const targetNode = job.node_id ? data?.nodes.find(n => n.id === job.node_id) : undefined;
        if (e instanceof ApiError && e.authRequired && targetNode) {
          setUnlockTarget({ node: targetNode, pendingAction: { label, run: async () => { await runResolve(); } } });
          return false;
        }
        setActionError(apiErrorText(e, t('強制結案失敗', 'Failed to resolve job')));
        return false;
      } finally {
        setBusy(false);
      }
    };
    return runResolve();
  };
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
  const readyModels = (data?.models || []).filter(m => m.available && !m.hidden && m.id !== 'demo.progress').length;
  const loadedModels = (data?.nodes || []).reduce((sum, n) => {
    if (n.status === 'offline' || n.mode === 'demo') return sum;
    return sum
      + new Set((n.metrics.lmstudio?.loaded_models || []).map(m => m.name)).size
      + (n.metrics.ollama?.loaded_models?.length || 0)
      + (n.metrics.vllm?.loaded_models?.length || 0)
      + (n.metrics.llamacpp?.loaded_models?.length || 0)
      + (n.metrics.comfyui?.status === 'online' ? (n.metrics.comfyui.active_models?.length || 0) : 0);
  }, 0);
  const gpuCount=data?.nodes.reduce((sum,n) => sum+(n.metrics.gpus?.length || 0),0) || 0;
  function navigate(id:string) {
    sidebarDialog.current?.close();
    setPage(id);
    setSelected(null);
    setActionError('');
  }
  function openJob(id:string) {setSelected(id);setActionError('');}
  const describeModelAction = (node:Node, model:string, operation:'load'|'unload', gpuIndices?:number[]|null, replace?:boolean, loadConfig?:LmStudioLoadConfig|null, comfyOpts?:ComfyLoadOptions|null) => {
    if (model === 'comfyui:*' && operation === 'unload') {
      return t('釋放 ComfyUI 顯存快取', 'Clear ComfyUI VRAM cache');
    }
    const rawShort = model.includes(':') ? model.split(':', 2)[1] : model;
    const display = modelDisplayName(node, model, rawShort);
    const gpuSuffix = gpuIndices?.length
      ? ` (${gpuIndices.map(i => `GPU ${String(i).padStart(2, '0')}`).join(', ')})`
      : '';
    const ctxSuffix = loadConfig?.context_length ? ` · ctx ${loadConfig.context_length}` : '';
    const comfySuffix = comfyOpts?.weight_dtype && comfyOpts.weight_dtype !== 'default' ? ` · ${comfyOpts.weight_dtype}` : '';
    if (operation === 'unload') return t(`卸載 ${display}`, `Unload ${display}`);
    if (replace) return t(`切換載入 ${display}${gpuSuffix}${ctxSuffix}${comfySuffix}`, `Reload ${display}${gpuSuffix}${ctxSuffix}${comfySuffix}`);
    return t(`載入 ${display}${gpuSuffix}${ctxSuffix}${comfySuffix}`, `Load ${display}${gpuSuffix}${ctxSuffix}${comfySuffix}`);
  };
  const lockHost = (node:Node) => {
    void action(`/nodes/${node.id}/auth/lock`, 'POST');
  };
  const triggerModelAction = (node:Node, model:string, operation:'load'|'unload', gpuIndices?:number[]|null, replace?:boolean, loadConfig?:LmStudioLoadConfig|null, comfyOpts?:ComfyLoadOptions|null) => {
    if (busy) return;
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
        const createdJob = await api<Job>(`/nodes/${node.id}/model-actions`, 'POST', payload);
        if (operation === 'load') recordModelUsage(node.id, model, createdJob.id);
        if (operation === 'load' && model.startsWith('lmstudio:') && (loadConfig?.mtp_draft_tokens ?? 0) > 0) {
          pendingMtpLoads.current.set(createdJob.id, {hostId: node.id, hostName: node.name});
        }
        await refresh();
      } catch (e) {
        if (e instanceof ApiError && e.webAuthRequired) return;
        if (e instanceof ApiError && e.authRequired) {
          setUnlockTarget({node, pendingAction: {label, run: runAction}});
          return;
        }
        setActionError(apiErrorText(e, t('操作失敗', 'Action failed')));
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
  const toggleMaintenance = (node:Node) => {
    const enabled = !node.maintenance;
    const label = enabled ? t('停止接單', 'Pause scheduling') : t('恢復接單', 'Resume scheduling');
    const run = async () => {
      setBusy(true); setActionError('');
      try {
        await api<Node>(`/nodes/${node.id}/maintenance`, 'PATCH', {enabled});
        await refresh();
      } catch (e) {
        if (e instanceof ApiError && e.webAuthRequired) return;
        if (e instanceof ApiError && e.authRequired) {
          setUnlockTarget({node, pendingAction: {label, run}});
          return;
        }
        setActionError(apiErrorText(e, t('操作失敗', 'Action failed')));
      } finally {
        setBusy(false);
      }
    };
    if (node.auth_required && !node.auth_unlocked) {
      setUnlockTarget({node, pendingAction: {label, run}});
      return;
    }
    void run();
  };
  const toggleGpuReserved = (node:Node, gpuIndex:number) => {
    const current = node.reserved_gpus || [];
    const reserving = !current.includes(gpuIndex);
    const gpuIndices = reserving ? [...current, gpuIndex] : current.filter(i => i !== gpuIndex);
    const label = reserving ? t(`保留 GPU ${gpuIndex} 自用`, `Reserve GPU ${gpuIndex}`) : t(`釋出 GPU ${gpuIndex}`, `Release GPU ${gpuIndex}`);
    const run = async () => {
      setBusy(true); setActionError('');
      try {
        await api<Node>(`/nodes/${node.id}/reserved-gpus`, 'PATCH', {gpu_indices: gpuIndices});
        await refresh();
      } catch (e) {
        if (e instanceof ApiError && e.webAuthRequired) return;
        if (e instanceof ApiError && e.authRequired) {
          setUnlockTarget({node, pendingAction: {label, run}});
          return;
        }
        setActionError(apiErrorText(e, t('操作失敗', 'Action failed')));
      } finally {
        setBusy(false);
      }
    };
    if (node.auth_required && !node.auth_unlocked) {
      setUnlockTarget({node, pendingAction: {label, run}});
      return;
    }
    void run();
  };
  const renameModel = (node:Node, model:string, alias:string) => {
    void action(`/nodes/${node.id}/model-aliases`, 'PATCH', {model, alias});
  };
  const updateModelNote = (node:Node, model:string, note:{summary?:string;tags?:string[]}|null) => {
    void action(`/nodes/${node.id}/model-notes`, 'PATCH', note ? {model, ...note} : {model, reset:true});
  };
  const updateHiddenModels = (node:Node, hide:string[], unhide:string[]) => {
    void action(`/nodes/${node.id}/hidden-models`, 'PATCH', {hide, unhide});
  };
  const jobProps={jobs:data?.jobs || [],filter,query,setFilter,setQuery,onOpen:openJob,onAll:() => {setJobsTab('queue');navigate('jobs');},onCreate:() => setCreating(true)};
  const runningCount = (counts.running || 0) + (counts.cancelling || 0);
  const activeJobs = (data?.jobs || []).filter(j => ['running', 'cancelling', 'unknown'].includes(j.status));
  const connectedNodes = (data?.nodes || []).filter(n => n.status !== 'offline').length;
  const maintenanceNodes = (data?.nodes || []).filter(n => n.maintenance && n.status !== 'offline').length;
  const comfyRunningCount = (data?.nodes || []).reduce((sum, n) => sum + (n.metrics.comfyui?.running?.length || 0), 0);
  const hostDiskReports = (data?.nodes || [])
    .filter(n => n.status !== 'offline' && n.mode !== 'demo')
    .map(node => ({ node, disk: assessNodeDisk(node) }))
    .filter(item => item.disk.percent != null || item.disk.freeBytes != null || item.disk.level !== 'ok');
  const diskAlerts = hostDiskReports
    .filter(item => item.disk.level !== 'ok')
    .sort((a, b) => (a.disk.level === 'critical' ? 0 : 1) - (b.disk.level === 'critical' ? 0 : 1) || (b.disk.percent ?? 0) - (a.disk.percent ?? 0));
  const worstDiskReport = hostDiskReports
    .slice()
    .sort((a, b) => {
      const rank = (l: string) => l === 'critical' ? 2 : l === 'warning' ? 1 : 0;
      return rank(b.disk.level) - rank(a.disk.level) || (b.disk.percent ?? 0) - (a.disk.percent ?? 0);
    })[0] || null;
  const hasCriticalDisk = diskAlerts.some(item => item.disk.level === 'critical');

  const systemNotices: LiveSystemNotice[] = [];
  if (error) systemNotices.push({
    id: 'connection', kind: 'connection', level: 'critical',
    title: t('中央服務連線異常', 'Central API connection issue'), detail: error,
    onOpen: () => { void refresh(); },
  });
  for (const node of data?.nodes ?? []) {
    if (node.mode !== 'host' || node.status !== 'offline') continue;
    systemNotices.push({
      id: `offline:${node.id}`, kind: 'host', level: 'warning',
      title: t('主機離線', 'Host offline'), detail: node.name,
      onOpen: () => { setModelHostId(node.id); navigate('models'); },
    });
  }
  for (const {node, disk} of diskAlerts) {
    systemNotices.push({
      id: `disk:${node.id}:${disk.level}`, kind: 'disk', level: disk.level === 'critical' ? 'critical' : 'warning',
      title: disk.level === 'critical' ? t('磁碟空間緊急', 'Critical disk alert') : t('磁碟空間警告', 'Disk space warning'),
      detail: disk.secondaryAlertVolume ? `${node.name} · ${disk.secondaryAlertVolume.mount}` : node.name,
      onOpen: () => { setMonitorTab('history'); navigate('monitor'); },
    });
  }
  for (const job of importantSystemJobs(data?.jobs ?? [], Date.now())) {
    const unconfirmed = job.status === 'unknown';
    systemNotices.push({
      id: `job:${job.id}:${job.status}`, kind: 'job', level: unconfirmed ? 'critical' : 'warning',
      title: unconfirmed ? t('任務狀態待確認', 'Job state unconfirmed') : t('任務執行失敗', 'Job failed'),
      detail: job.name,
      onOpen: () => openJob(job.id),
    });
  }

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

  const sidebar = <aside className="gcc-sidebar">
    <div className="gcc-sidebar-heading">
      <a className="gcc-brand" href="#" onClick={e => {e.preventDefault();navigate('overview');}} aria-label={t('GPU Control Center 首頁', 'GPU Control Center Home')}><span className="gcc-brand-symbol"><Cpu size={22} weight="regular" /></span><span>GPU<span className="gcc-brand-name">Control Center</span></span></a>
      {!desktopSidebar && <button type="button" className="gcc-icon-button gcc-sidebar-close"
        aria-label={t('關閉導覽', 'Close navigation')} onClick={() => sidebarDialog.current?.close()}><X size={22} /></button>}
    </div>
      <nav className="gcc-nav" aria-label={t('主導覽', 'Primary navigation')}>
        {pages.map(p => (
          <button key={p.id} aria-current={page===p.id ? 'page' : undefined} className={`gcc-nav-link${page===p.id ? ' is-active' : ''}`} onClick={() => navigate(p.id)}>
            <p.icon size={19} />
            <span>{p.title}</span>
            {p.id==='jobs' && !!(counts.queued || runningCount) && <b className="gcc-nav-count">{(counts.queued || 0) + runningCount}</b>}
          </button>
        ))}
      </nav>
      {/* Host and GPU counts live in the overview summary strip; this card keeps what no page header shows. */}
      <div className="gcc-sidebar-fleet">
        <button
          type="button"
          className="gcc-sidebar-fleet-row gcc-sidebar-fleet-link"
          onClick={() => navigate('models')}
          title={t(`目前 ${loadedModels} 個模型已載入顯存，共 ${readyModels} 個模型就緒可呼叫`, `${loadedModels} loaded in VRAM, ${readyModels} ready to run`)}
        >
          <span>{t('模型狀態', 'Models')}</span>
          <strong>
            {data ? (
              <>
                <span className={loadedModels > 0 ? 'gcc-sidebar-fleet-loaded' : undefined}>{loadedModels} {t('載入', 'on')}</span>
                {' · '}
                {readyModels} {t('就緒', 'ready')}
              </>
            ) : '—'}
          </strong>
        </button>
        {worstDiskReport && (
          <button
            type="button"
            className="gcc-sidebar-fleet-row gcc-sidebar-fleet-link"
            onClick={() => { setMonitorTab('history'); navigate('monitor'); }}
            title={t(
              `主機 ${worstDiskReport.node.name} 系統磁碟使用率 ${worstDiskReport.disk.percent != null ? `${worstDiskReport.disk.percent.toFixed(0)}%` : '—'}（剩餘 ${formatDiskSize(worstDiskReport.disk.freeBytes)}）`,
              `Host ${worstDiskReport.node.name} disk ${worstDiskReport.disk.percent != null ? `${worstDiskReport.disk.percent.toFixed(0)}%` : '—'} (${formatDiskSize(worstDiskReport.disk.freeBytes)} free)`,
            )}
          >
            <span>{t('磁碟空間', 'Disk')}</span>
            <strong className={worstDiskReport.disk.level === 'critical' ? 'gcc-sidebar-fleet-crit' : worstDiskReport.disk.level === 'warning' ? 'gcc-sidebar-fleet-warn' : undefined}>
              {worstDiskReport.disk.percent != null ? `${Math.round(worstDiskReport.disk.percent)}%` : '—'}
              {worstDiskReport.disk.freeBytes != null ? ` · ${formatDiskSize(worstDiskReport.disk.freeBytes)}` : ''}
            </strong>
          </button>
        )}
      </div>
    </aside>;

  return <MtpNoticeContext.Provider value={publishMtpNotice}><ModelDragProvider jobs={data?.jobs || []} busy={busy} onModelAction={triggerModelAction}><div className="gcc gcc-shell" data-locale={locale}>
    <a className="gcc-skip" href="#main-content">{t('跳至主要內容', 'Skip to main content')}</a>
    {desktopSidebar ? sidebar : (
      <dialog id="gcc-sidebar-drawer" className="gcc-sidebar-drawer" ref={sidebarDialog}
        aria-label={t('側邊導覽', 'Sidebar navigation')} onClose={() => setSidebarOpen(false)}
        onClick={event => { if (event.target === event.currentTarget) event.currentTarget.close(); }}>
        {sidebar}
      </dialog>
    )}
    <div className="gcc-work-area">
      <header className="gcc-topbar">
        <div className="gcc-breadcrumb">
          {!desktopSidebar && <button type="button" className="gcc-button gcc-sidebar-toggle"
            aria-label={t('開啟導覽', 'Open navigation')} aria-haspopup="dialog"
            aria-controls="gcc-sidebar-drawer" aria-expanded={sidebarOpen}
            onClick={() => { sidebarDialog.current?.showModal(); setSidebarOpen(true); }}>
            <List size={22} weight="bold" aria-hidden="true" /><span>{t('導覽', 'Menu')}</span>
          </button>}
          {/* On desktop the page heading below already names the page; the sticky bar keeps it
              only on narrow screens, where the navigation is folded away. */}
          {!desktopSidebar && <strong>{currentPage.title}</strong>}
        </div>
        <div className="gcc-topbar-actions">
          <div className="gcc-lang-switch" role="group" aria-label={t('切換顯示語言', 'Switch display language')}>
            <button type="button" className={`gcc-lang-btn${locale === 'zh-TW' ? ' is-active' : ''}`} aria-pressed={locale === 'zh-TW'} onClick={() => setLocale('zh-TW')}>繁中</button>
            <button type="button" className={`gcc-lang-btn${locale === 'en' ? ' is-active' : ''}`} aria-pressed={locale === 'en'} onClick={() => setLocale('en')}>EN</button>
          </div>
          <a className="gcc-doc-link" href="/docs" target="_blank" rel="noreferrer"><BookOpen size={17} /><span>{t('API 文件', 'API Docs')}</span></a>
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
          <SystemNotifications active={systemNotices} history={mtpNotices}
            onMarkRead={id => setMtpNotices(previous => markMtpNoticesRead(previous, id))}
            onOpenMtp={({hostName, prerequisite}) => setMtpDownload({hostName, prerequisite})} />
        </div>
      </header>
      <main id="main-content" className="gcc-content" tabIndex={-1}>
        <div className="gcc-page-head">
          <h1>{currentPage.title}</h1>
          <div className="gcc-page-actions">
            {page==='overview' && <button className="gcc-button" disabled={!data || !!error} onClick={() => setAddingHost(true)}><Plus size={18}/>{t('新增主機', 'Add Host')}</button>}
            {(page==='overview' || page==='models' || page==='jobs') && <button className="gcc-button gcc-button--primary" onClick={() => setCreating(true)}><Plus size={18} />{t('開始推論', 'New Job')}</button>}
          </div>
        </div>
        {error && <div className="gcc-alert" role="alert"><WarningCircle size={20} /><div><strong>{t('暫時無法更新資料', 'Temporarily unable to refresh data')}</strong><p>{error} {data ? t('目前顯示最後一次收到的資料，正在自動重連。', 'Showing last received snapshot while reconnecting automatically.') : t('正在自動重連。', 'Reconnecting automatically.')}</p></div><button className="gcc-button gcc-button--quiet" onClick={() => void refresh()}>{t('重試', 'Retry')}</button></div>}
        {actionError && !selected && <div className="gcc-alert gcc-floating-alert" role="alert"><WarningCircle size={20} /><p>{actionError}</p><button className="gcc-icon-button" aria-label={t('關閉錯誤訊息', 'Dismiss error')} onClick={() => setActionError('')}><X size={18} /></button></div>}
        {!data && !error && <Skeleton rows={5} />}
        {data && <>
          {page==='overview' && <>
            <section className="gcc-pulse-strip" aria-label={t('平台狀態', 'Platform status')}>
              <span className={`gcc-pulse-item${connectedNodes > 0 ? ' is-good' : ''}`}>
                <DesktopTower size={16}/>
                <strong>{connectedNodes}</strong>
                <span>{t('台主機已連線', connectedNodes === 1 ? 'host connected' : 'hosts connected')}</span>
                {maintenanceNodes > 0 && <span className="gcc-pulse-warn">· {maintenanceNodes} {t('維護中', 'paused')}</span>}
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
                {(counts.queued || 0) > 0 && <span>· {counts.queued} {t('排隊', 'queued')}</span>}
              </span>
            </section>
            {diskAlerts.length > 0 && (
              <div className={`gcc-alert${hasCriticalDisk ? '' : ' gcc-alert--warning'}`} role="alert">
                <HardDrive size={20} />
                <div>
                  <strong>
                    {hasCriticalDisk
                      ? t('磁碟空間危急：主機有卡死風險', 'Critical Disk Space Alert: Host Freeze Risk')
                      : t('磁碟空間偏低提醒', 'Low Disk Space Warning')}
                  </strong>
                  <p>
                    {diskAlerts.map(({ node, disk }) => {
                      const pct = disk.percent != null ? `${disk.percent.toFixed(1)}%` : '—';
                      const free = disk.freeBytes != null ? t(`僅剩 ${formatDiskSize(disk.freeBytes)}`, `${formatDiskSize(disk.freeBytes)} free`) : '';
                      const extra = disk.secondaryAlertVolume
                        ? ` · ${disk.secondaryAlertVolume.mount} ${disk.secondaryAlertVolume.percent?.toFixed(0)}%`
                        : '';
                      return `${node.name} (${pct}${free ? `，${free}` : ''}${extra})`;
                    }).join(' · ')}
                    {hasCriticalDisk
                      ? t('。點選下方主機的「系統磁碟」卡片可立即清理模型，排程器亦已啟動磁碟保護。', '. Click a host’s System Disk card below to delete unused models; scheduler disk guard is active.')
                      : t('。建議提早清理不再使用的模型或系統暫存檔。', '. Consider clearing unused models or temporary files proactively.')}
                  </p>
                </div>
                <button type="button" className="gcc-button gcc-button--quiet" onClick={() => { setMonitorTab('history'); navigate('monitor'); }}>
                  {t('查看硬體監控', 'Inspect Monitor')}
                </button>
              </div>
            )}
            {!!counts.unknown && <div className="gcc-alert" role="alert"><WarningCircle size={20} /><p>{t(`${counts.unknown} 個任務尚未確認停止，已保留原主機工作槽。`, `${counts.unknown} job(s) have unconfirmed termination; host execution slot remains reserved.`)}</p><button className="gcc-button gcc-button--quiet" onClick={() => {setJobsTab('queue');navigate('jobs');setFilter('unknown');}}>{t('查看任務', 'Inspect Jobs')}</button></div>}
            {activeJobs.length > 0 && <div className="gcc-running-banner" role="status">
              <div className="gcc-running-banner-left">
                <CircleNotch size={18} className="gcc-spin"/>
                <div>
                  <strong>{t('正在執行推論', 'Running Inference')}: {activeJobs[0].name}</strong>
                  <div><span>{activeJobs[0].model.replace(/^(ollama|lmstudio|comfyui|vllm|llamacpp):/,'')}</span></div>
                </div>
              </div>
              <button type="button" className="gcc-button gcc-btn-sm" onClick={() => openJob(activeJobs[0].id)}>{t('查看輸出', 'Inspect')}<ArrowRight size={13}/></button>
            </div>}
            <HardwarePanel nodes={orderedHosts} onMoveHost={moveHost} orderNotice={hostOrderNotice} jobs={data.jobs} onModelAction={triggerModelAction} onRename={renameModel} onHiddenChange={updateHiddenModels} onManageModels={(tab, node) => { if (node) setModelHostId(node.id); if (tab && node) setModelTabByNode(prev => ({ ...prev, [node.id]: tab === 'comfyui' ? 'comfyui' : (node.default_runtime || 'lmstudio') })); navigate('models'); }} onUnlockHost={unlockHardwareHost} onNodeChange={updateHost} onNodeRemoved={removeHost} onLockHost={lockHost} onManageHostPassword={node => setPasswordTarget(node)} busy={busy} onMaintenance={toggleMaintenance} onToggleGpuReserved={toggleGpuReserved} onRefresh={refresh} />
            <JobsPanel {...jobProps} compact />
          </>}
          {page==='models' && <section className="gcc-model-workspace gcc-model-library" aria-label={t('模型庫', 'Model library')}>
            <div className="gcc-library-host-picker" role="group" aria-label={t('選擇模型所在主機','Select model host')}>
              <span className="gcc-library-picker-label">{t('主機','Host')}</span>
              {orderedHosts.map(host=><button type="button" key={host.id} aria-pressed={activeModelHost?.id===host.id} onClick={()=>setModelHostId(host.id)}>
                <span className={`gcc-runtime-dot${host.status==='online' ? ' is-online' : ''}`} aria-hidden="true"/>
                <strong>{host.name}</strong><span>{host.model_catalog?.length || 0} {t('模型','models')}</span>
              </button>)}
            </div>
            {activeModelHost ? [activeModelHost].map(node => {
              const gpus = node.metrics.gpus || [];
              const lmsModels = node.metrics.lmstudio?.loaded_models || [];
              const ollamaModels = node.metrics.ollama?.loaded_models || [];
              const vllmModels = node.metrics.vllm?.loaded_models || [];
              const llamacppModels = node.metrics.llamacpp?.loaded_models || [];
              const hasVllm = node.metrics.vllm?.status === 'online' || (node.model_catalog || []).some(m => m.runtime === 'vllm');
              const hasLlamacpp = node.metrics.llamacpp?.status === 'online' || (node.model_catalog || []).some(m => m.runtime === 'llamacpp');
              const comfyActive = node.metrics.comfyui?.active_models || [];
              const comfyActiveCount = comfyActive.length + (node.metrics.comfyui?.running?.length || 0);
              const defaultRt = (['ollama', 'lmstudio', 'vllm', 'llamacpp', 'mlx'].includes(node.default_runtime) ? node.default_runtime : 'lmstudio') as 'lmstudio' | 'ollama' | 'vllm' | 'llamacpp' | 'mlx';
              const activeRuntimeTab = modelTabByNode[node.id] || defaultRt;
              const handleRuntimeTab = (next: 'lmstudio' | 'ollama' | 'comfyui' | 'vllm' | 'llamacpp' | 'mlx') => {
                // Browsing a runtime tab must not change the host's default; that is an explicit setting.
                setModelTabByNode(prev => ({ ...prev, [node.id]: next }));
              };
              const runtimePanel = activeRuntimeTab === 'comfyui' && node.mode !== 'demo' ? (
                <ComfyPanel node={node} jobs={data.jobs} busy={busy} onAction={triggerModelAction} onRename={renameModel} onHiddenChange={updateHiddenModels} onNoteChange={updateModelNote}/>
              ) : (
                <ModelControls node={node} providerOverride={activeRuntimeTab === 'comfyui' ? defaultRt : activeRuntimeTab} hideRuntimeSwitch jobs={data.jobs} busy={busy} onAction={triggerModelAction} onPreference={(n,runtime)=>void action(`/nodes/${n.id}/default-runtime`,'PATCH',{runtime})} onRename={renameModel} onHiddenChange={updateHiddenModels} onUnlockHost={n => setUnlockTarget({node: n})}/>
              );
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
                      // Replicas of one model on several GPUs count once.
                      badge: lmsModels.length > 0 ? new Set(lmsModels.map(m => m.name)).size : null,
                      badgeTone: 'accent',
                    },
                    {
                      id: 'ollama',
                      label: 'Ollama',
                      icon: <Stack size={15} />,
                      badge: ollamaModels.length > 0 ? ollamaModels.length : null,
                      badgeTone: 'accent',
                    },
                    ...(hasVllm ? [{
                      id: 'vllm' as const,
                      label: 'vLLM',
                      icon: <Stack size={15} />,
                      badge: vllmModels.length > 0 ? vllmModels.length : (node.metrics.vllm?.status === 'online' ? t('在線', 'ON') : null),
                      badgeTone: 'accent' as const,
                    }] : []),
                    ...(hasLlamacpp ? [{
                      id: 'llamacpp' as const,
                      label: 'llama.cpp',
                      icon: <Stack size={15} />,
                      badge: llamacppModels.length > 0 ? llamacppModels.length : (node.metrics.llamacpp?.status === 'online' ? t('在線', 'ON') : null),
                      badgeTone: 'accent' as const,
                    }] : []),
                    {
                      id: 'comfyui',
                      label: 'ComfyUI',
                      icon: <FlowArrow size={15} />,
                      badge: node.metrics.comfyui?.status === 'online' && comfyActiveCount > 0 ? comfyActiveCount : null,
                      badgeTone: (node.metrics.comfyui?.running?.length || 0) > 0 ? 'warning' : 'accent',
                    },
                  ]}
                />
              ) : null;

              return <article className="gcc-model-host gcc-library-content" key={node.id}>
                <header className="gcc-library-context">
                  <div className="gcc-library-context-info"><DesktopTower size={16}/><span>{node.connection_host ? t('遠端主機','Remote host') : t('本機主機','Local host')}</span><span>{gpus.length} GPU</span>{node.maintenance && <Badge value="maintenance"/>}</div>
                  <HostAuthControl node={node} busy={busy} onUnlock={n => setUnlockTarget({node: n})} onLock={lockHost} onManagePassword={n => setPasswordTarget(n)} />
                </header>
                {runtimeTabs}
                {gpus.length > 0 && node.mode!=='demo' && <details className="gcc-library-gpus">
                  <summary><Cpu size={16}/><span>{t('GPU 狀態與拖曳載入','GPU status & drag to load')}</span><span className="gcc-library-gpu-summary">{gpus.map((gpu,index)=>`GPU ${gpu.index ?? index} · ${gpu.memory_total_mb != null && gpu.memory_used_mb != null ? `${Math.max(0,(gpu.memory_total_mb-gpu.memory_used_mb)/1024).toFixed(1)} GB ${t('可用','free')}` : '—'}`).join(' / ')}</span><ArrowRight size={14}/></summary>
                  <HostVramDropCard node={node} jobs={data.jobs} busy={busy}/>
                </details>}
                <div className="gcc-model-host-main">{runtimePanel}</div>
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
                  { id: 'floor', label: t('派工現場', 'Dispatch Floor'), icon: <Factory size={15} /> },
                  { id: 'queue', label: t('任務紀錄', 'Job Queue'), icon: <Queue size={15} />, badge: (counts.queued || 0) + runningCount || null, badgeTone: 'warning' },
                  { id: 'scheduler', label: t('排程策略', 'Scheduler Policy'), icon: <SlidersHorizontal size={15} /> },
                ]}
              />
            </div>
            {jobsTab === 'queue' ? <JobsPanel {...jobProps} /> : jobsTab === 'floor' ? <FactoryFloor jobs={data.jobs} hosts={data.nodes} onOpenJob={openJob} /> : <SchedulerPanel models={data.models} onOpenJob={openJob} />}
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
          {page==='connect' && <div className="gcc-connect-workspace"><McpPanel /></div>}
          <footer className="gcc-footer"><span>{error ? t('最後成功同步', 'Last sync') : t('最後同步', 'Synced')} <time>{updated}</time></span></footer>
        </>}
      </main>
    </div>
    {addingHost && <AddHost nodes={data?.nodes || []} onAdded={refresh} onClose={() => setAddingHost(false)}/>}
    {unlockTarget && <HostUnlockDialog node={unlockTarget.node} pendingLabel={unlockTarget.pendingAction?.label} onClose={() => setUnlockTarget(null)} onUnlocked={finishHostUnlock}/>}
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
    {mtpDownload && <MtpDownloadDialog {...mtpDownload} onClose={() => setMtpDownload(null)} />}
    {selected && <DetailPanel onClose={() => setSelected(null)}><div className="gcc-dialog-head"><span>{t('任務詳情', 'Job Details')}</span><button className="gcc-icon-button" aria-label={t('關閉任務詳情', 'Close job details')} onClick={() => setSelected(null)}><X size={21} /></button></div>{detail ? <JobDetails detail={detail} explanation={explanation} busy={busy} error={actionError} onAction={path => void action(path)} onResolveUnknown={triggerResolveJob} /> : actionError ? <div className="gcc-dialog-loading gcc-alert" role="alert">{actionError}</div> : <Skeleton rows={4} />}</DetailPanel>}
  </div></ModelDragProvider></MtpNoticeContext.Provider>;
}

function CopyButton({text,label}:{text:string;label?:string}) {
  const { t } = useI18n();
  const [copied,setCopied]=useState(false);
  const [failed,setFailed]=useState(false);
  useEffect(() => {if(!copied) return;const id=setTimeout(() => setCopied(false),2000);return () => clearTimeout(id);},[copied]);
  return <button className="gcc-button gcc-button--quiet" onClick={async () => {try {await navigator.clipboard.writeText(text);setCopied(true);setFailed(false);} catch {setFailed(true);}}}>{copied ? <Check size={16} /> : <Copy size={16} />}{copied ? t('已複製', 'Copied') : failed ? t('複製失敗，請手動選取', 'Copy failed — select manually') : (label || t('複製內容', 'Copy Output'))}</button>;
}

function JobDetails({detail,explanation,busy,error,onAction,onResolveUnknown}:{detail:Job;explanation:Explanation|null;busy:boolean;error:string;onAction:(path:string)=>void;onResolveUnknown?:(job:Job,resolution:'failed'|'cancelled',reason?:string)=>Promise<boolean>}) {
  const { t, formatTime, blockerLabel, translateApiText, apiErrorText } = useI18n();
  const control=!!detail.parameters.model_action;
  const [resolveChoice, setResolveChoice] = useState<'failed'|'cancelled'|null>(null);
  const [resolveConfirmed, setResolveConfirmed] = useState(false);
  const [resolveReason, setResolveReason] = useState('');
  const isImageJob = !control && (
    detail.model.startsWith('comfyui:')
    || detail.model.startsWith('dkol:')
    || detail.parameters.task_type === 'image_generate'
    || detail.parameters.task_type === 'comfy_workflow'
  );
  const real=!control && !isImageJob && (detail.model.startsWith('ollama:') || detail.model.startsWith('lmstudio:'));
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
    if (typeof p.draft_num_predict === 'number') inferenceParamTags.push(`draft ${p.draft_num_predict}`);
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
      {real && <>{thinking && <details className="gcc-disclosure gcc-thinking-box"><summary><SlidersHorizontal size={16} />{t('思考過程 (Reasoning)', 'Reasoning / Thinking')}</summary><div className="gcc-thinking-content">{thinking}</div></details>}<section className="gcc-output-section"><div className="gcc-output-head"><h3>{t('生成內容', 'Generated Output')}</h3>{output && <CopyButton text={output} />}</div><div className={`gcc-output${output ? '' : ' is-empty'}`} aria-label={t('生成內容', 'Generated output')}>{output || (detail.status==='queued' ? t('等待中央派送後開始生成。', 'Waiting for central dispatch to begin generation.') : detail.status==='cancelled' ? t('任務已取消。', 'Job was cancelled.') : detail.status==='failed' ? t('本次推論未產生內容。', 'No output was generated for this run.') : t('模型準備中，文字會顯示在這裡。', 'Preparing model — generated text will stream here.'))}</div><div className="gcc-output-meta"><Progress job={detail} />{typeof detail.result?.tokens_per_second==='number' && <span>{detail.result.tokens_per_second.toFixed(1)} tokens/s</span>}{typeof detail.result?.cached_tokens==='number' && detail.result.cached_tokens > 0 && <span>KV Cache {detail.result.cached_tokens} tok{typeof detail.result?.cache_hit_ratio==='number' ? ` (${Math.round(detail.result.cache_hit_ratio * 100)}%)` : ''}</span>}</div></section>{(detail.parameters.system_prompt || detail.parameters.prompt) && <section className="gcc-prompt-section">{detail.parameters.system_prompt && <><h3>{t('系統提示詞', 'System Prompt')}</h3><p>{detail.parameters.system_prompt}</p></>}{detail.parameters.prompt && <><h3 className={detail.parameters.system_prompt ? 'gcc-prompt-subhead' : undefined}>{t('提示詞', 'Prompt')}</h3><p>{detail.parameters.prompt}</p></>}</section>}</>}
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
                const src = img.url || (img.b64_json ? `data:${img.mime_type || 'image/png'};base64,${img.b64_json}` : '');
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
                          {[dims, img.size_bytes ? formatBytes(img.size_bytes) : null].filter(Boolean).join(' · ') || img.mime_type}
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
                ? t('等待 GCC 派送至具備所需模型的主機。', 'Waiting for GCC to dispatch to a compatible host.')
                : detail.status === 'cancelled'
                ? t('生圖任務已取消。', 'Image generation job was cancelled.')
                : detail.status === 'failed'
                ? t('本次生圖未產出圖片。', 'No images were produced for this run.')
                : detail.status === 'unknown'
                ? t('執行狀態待確認，尚未確認生成已停止。', 'Execution is unconfirmed; termination has not been confirmed.')
                : (detail.runtime_state.message || t('圖片生成中，完成後會顯示在這裡。', 'Generating images — results will appear here upon completion.'))}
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
      <details className="gcc-disclosure" open={['queued','unknown','cancelling','failed'].includes(detail.status)}><summary><ListBullets size={18} />{t('排程說明', 'Scheduling Explanation')}</summary><div>{explanation ? <><p>{explanation.summary}</p>{explanation.queue_rank !== null && <p className="gcc-muted">{t(`目前排序 ${explanation.queue_rank} / ${explanation.queue_size} · 策略 ${explanation.policy_mode || 'dynamic'} · SLA ${explanation.sla_class || 'standard'}`, `Queue rank ${explanation.queue_rank} / ${explanation.queue_size} · Policy ${explanation.policy_mode || 'dynamic'} · SLA ${explanation.sla_class || 'standard'}`)}</p>}{detail.status==='queued' && explanation.candidates.map(n => <div className="gcc-candidate" key={n.node_id}><div className="gcc-sched-cand-head"><strong>{n.name}</strong>{n.recommended && <span className="gcc-sched-pill is-dispatch">{t('推薦主機', 'Recommended')}</span>}{n.warm_hit && <span className="gcc-sched-pill is-yield">{t('熱命中', 'Warm')}</span>}{n.score !== undefined && <code className="gcc-muted">Score {n.score.toFixed(2)}</code>}</div><p>{n.ready ? t('可接單，等待 Agent 輪詢', 'Ready — awaiting agent poll') : n.blockers.map(b => blockerLabel(b)).join(t('、', ', '))}</p>{n.score_breakdown && <div className="gcc-sched-breakdown">{Object.entries(n.score_breakdown).filter(([k,v])=>k!=='total' && Math.abs(v)>=0.05).map(([k,v])=><span key={k}>{k}: {v>=0?`+${v.toFixed(1)}`:v.toFixed(1)}</span>)}</div>}{n.holders.map(h => <p className="gcc-muted" key={h.id}>{t(`目前持有者：${h.source} · ${h.name}`, `Current holder: ${h.source} · ${h.name}`)}</p>)}</div>)}</> : <p className="gcc-muted">{t('正在讀取排程狀態…', 'Loading scheduler state…')}</p>}</div></details>
      <details className="gcc-disclosure"><summary><Pulse size={18} />{t('執行紀錄', 'Execution Timeline')} <span>{detail.events?.length || 0}</span></summary><ol className="gcc-timeline">{detail.events?.map(e => <li key={e.id}><time dateTime={e.created_at}>{formatTime(e.created_at)}</time><p>{translateApiText(e.message)}</p></li>)}</ol></details>
      {detail.result && <details className="gcc-disclosure gcc-raw"><summary><GitBranch size={18} />{t('原始回應', 'Raw Response')}</summary><pre>{JSON.stringify(detail.result,null,2)}</pre></details>}
    </div><aside className="gcc-detail-aside"><h3>{t('執行資訊', 'Execution Info')}</h3><dl><dt>{t('模型', 'Model')}</dt><dd>{detail.model.replace(/^(ollama|lmstudio|comfyui):/,'')}</dd>{detail.parameters.original_model && <><dt>{t('原請求模型', 'Original Model')}</dt><dd>{detail.parameters.original_model.replace(/^(ollama|lmstudio|comfyui):/,'')}</dd></>}<dt>{t('來源應用', 'Source')}</dt><dd>{detail.source}</dd>{detail.parameters.sla_class && <><dt>SLA</dt><dd>{detail.parameters.sla_class}</dd></>}<dt>{t('執行主機', 'Host')}</dt><dd>{detail.node_id || t('等待分配', 'Pending assignment')}</dd>{detail.parameters.gpu_indices?.length ? <><dt>{t('指定 GPU', 'Target GPU')}</dt><dd>{detail.parameters.gpu_indices.map(i=>`GPU ${String(i).padStart(2,'0')}`).join(', ')}</dd></> : null}{inferenceParamTags.length > 0 && <><dt>{t('推論參數', 'Parameters')}</dt><dd className="gcc-param-pills">{inferenceParamTags.map(tag => <code key={tag}>{tag}</code>)}</dd></>}{loadConfigTags.length > 0 && <><dt>{t('載入參數', 'Load Config')}</dt><dd className="gcc-param-pills">{loadConfigTags.map(tag => <code key={tag}>{tag}</code>)}</dd></>}<dt>{t('優先級', 'Priority')}</dt><dd>{detail.priority}</dd>{detail.parameters.deadline_seconds ? <><dt>{t('截止秒數', 'Deadline')}</dt><dd>{detail.parameters.deadline_seconds}s</dd></> : null}<dt>{t('建立時間', 'Created')}</dt><dd>{formatTime(detail.created_at)}</dd>{detail.finished_at && <><dt>{t('完成時間', 'Finished')}</dt><dd>{formatTime(detail.finished_at)}</dd></>}</dl>
      {detail.error && <div className="gcc-alert"><WarningCircle size={18} /><p>{translateApiText(detail.error)}</p></div>}
      {(['queued','running','unknown'].includes(detail.status) && (!control || detail.status==='queued')) && <button className="gcc-button gcc-button--danger" disabled={busy} onClick={() => onAction(`/jobs/${detail.id}/cancel`)}>{busy ? <CircleNotch size={17} className="gcc-spin" /> : <X size={17} />}{t('取消任務', 'Cancel Job')}</button>}
      {detail.status === 'unknown' && onResolveUnknown && (
        <section className="gcc-resolve-box" aria-label={t('強制結案並釋放工作槽', 'Resolve and release slot')}>
          <strong>{t('狀態未確認，強制結案', 'Unconfirmed state, force resolve')}</strong>
          <p className="gcc-muted">{t('確認遠端程序已停止後，選擇結案狀態並留下原因；會寫入任務紀錄與主機事件。', 'Once the remote process has stopped, pick the final state and a reason; it is recorded on the job and the host event log.')}</p>
          {resolveChoice === null ? (
            <div className="gcc-resolve-actions">
              <button type="button" className="gcc-button gcc-button--danger" disabled={busy} onClick={() => { setResolveChoice('failed'); setResolveConfirmed(false); }}>
                {t('標記失敗並釋放槽位', 'Mark failed and release')}
              </button>
              <button type="button" className="gcc-button" disabled={busy} onClick={() => { setResolveChoice('cancelled'); setResolveConfirmed(false); }}>
                {t('標記取消並釋放槽位', 'Mark cancelled and release')}
              </button>
            </div>
          ) : (
            <div className="gcc-resolve-confirm">
              <p className="gcc-resolve-confirm-title">{resolveChoice === 'failed'
                ? t('強制標記為「失敗」並釋放工作槽', 'Mark as failed and release the slot')
                : t('強制標記為「已取消」並釋放工作槽', 'Mark as cancelled and release the slot')}</p>
              <label className="gcc-resolve-check">
                <input type="checkbox" checked={resolveConfirmed} disabled={busy} onChange={e => setResolveConfirmed(e.target.checked)} />
                <span>{t('我已確認遠端主機上的該程序已停止或不再執行', 'I confirm the remote process for this job has stopped')}</span>
              </label>
              <label className="gcc-field">
                <span>{t('結案備註（選填）', 'Reason (optional)')}</span>
                <input type="text" maxLength={500} disabled={busy} value={resolveReason} onChange={e => setResolveReason(e.target.value)} placeholder={t('例如：遠端 worker 重啟，已確認程序結束', 'e.g. Verified the worker exited on the host')} />
              </label>
              <div className="gcc-resolve-actions">
                <button type="button" className="gcc-button gcc-button--quiet" disabled={busy} onClick={() => { setResolveChoice(null); setResolveConfirmed(false); }}>{t('返回', 'Back')}</button>
                <button type="button" className="gcc-button gcc-button--danger" disabled={busy || !resolveConfirmed} onClick={async () => {
                  if (await onResolveUnknown(detail, resolveChoice, resolveReason)) { setResolveChoice(null); setResolveConfirmed(false); setResolveReason(''); }
                }}>
                  {busy && <CircleNotch size={16} className="gcc-spin" />}
                  {t('確認強制結案', 'Confirm force resolve')}
                </button>
              </div>
            </div>
          )}
        </section>
      )}
      {!control && ['failed','cancelled'].includes(detail.status) && <button className="gcc-button" disabled={busy} onClick={() => onAction(`/jobs/${detail.id}/retry`)}><ArrowClockwise size={17} />{t('建立重試任務', 'Retry Job')}</button>}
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

createRoot(document.getElementById('root')!).render(<React.StrictMode><I18nProvider><IconContext.Provider value={{weight:"regular", "aria-hidden":true}}><App/></IconContext.Provider></I18nProvider></React.StrictMode>);
