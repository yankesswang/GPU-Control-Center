import { Component, Suspense, lazy, useCallback, useEffect, useMemo, useState, type ReactNode } from 'react';
import { Gear, Hammer, HardHat, HourglassMedium, Package, Prohibit, Question, Trash } from '@phosphor-icons/react';
import { api, type Job, type Node, type SchedulerState } from '../api';
import { useI18n } from '../i18n';
import { Skeleton } from './ui';
import { crateBlocked, sourceHue } from './factoryModel';
import { FactoryHostBoard } from './FactoryHostBoard';
import { FactoryScene2D } from './FactoryScene2D';

// three.js is only downloaded when this tab is opened.
const FactoryScene3D = lazy(() => import('./FactoryScene3D').then(m => ({ default: m.FactoryScene3D })));
import './factory-floor.css';

/*
 * "Dispatch floor" tab: a factory diorama where each job is a worker.
 * Queued workers line up in front of the host the scheduler recommends, walk along the
 * aisles when the recommendation changes, work at a GPU bay while holding the slot, and
 * leave through the door (completed) or to the scrap bin (failed). All state is read from
 * the central /scheduler/state API every 3 s; the scene only animates between snapshots.
 */

const SCRAP_WINDOW_MS = 30 * 60 * 1000;

// Three.js requires WebGL 2. Skip loading it when the browser cannot create a context.
function webgl2Available(): boolean {
  try {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2', { powerPreference: 'high-performance' });
    if (!gl || gl.isContextLost()) return false;
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return true;
  } catch {
    return false;
  }
}

class SceneBoundary extends Component<{ fallback: ReactNode; children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }
  componentDidCatch(error: unknown) { console.error('Dispatch floor 3D scene failed', error); }
  render() { return this.state.failed ? this.props.fallback : this.props.children; }
}

export function FactoryFloor({ jobs, hosts = [], onOpenJob }: { jobs: Job[]; hosts?: Node[]; onOpenJob: (id: string) => void }) {
  const { t, statusLabel, apiErrorText, formatClock } = useI18n();
  const [state, setState] = useState<SchedulerState | null>(null);
  const [error, setError] = useState('');
  const [show3D, setShow3D] = useState(webgl2Available);
  const switchTo2D = useCallback(() => setShow3D(false), []);

  const load = useCallback(async () => {
    try {
      setState(await api<SchedulerState>('/scheduler/state?decision_limit=12', 'GET', undefined, 20000));
      setError('');
    } catch (e) {
      setError(apiErrorText(e, t('無法載入排程狀態', 'Failed to load scheduler state')));
    }
  }, [apiErrorText, t]);

  // Poll sequentially: the next request starts only after the previous one returns, and the gap
  // stretches when the API is slow, so a busy API never accumulates overlapping requests.
  useEffect(() => {
    let stopped = false;
    let timer = 0;
    const tick = async () => {
      if (stopped) return;
      if (document.hidden) { timer = window.setTimeout(tick, 3000); return; }
      const started = performance.now();
      await load();
      if (stopped) return;
      const took = performance.now() - started;
      timer = window.setTimeout(tick, Math.min(15000, Math.max(3000, took * 2)));
    };
    void tick();
    return () => { stopped = true; clearTimeout(timer); };
  }, [load]);

  const scrap = useMemo(() => {
    const cutoff = Date.now() - SCRAP_WINDOW_MS;
    return jobs
      .filter(j => j.status === 'failed' && j.finished_at && new Date(j.finished_at).getTime() >= cutoff)
      .sort((a, b) => (b.finished_at || '').localeCompare(a.finished_at || ''))
      .slice(0, 12);
  }, [jobs]);

  if (!state) return error ? <p className="gcc-error" role="alert">{error}</p> : <Skeleton rows={4} />;

  const queue = state.queue_plan;
  const workers = state.nodes.flatMap(n => n.active_holders);
  const stuckWorkers = workers.filter(w => w.status === 'unknown').length;
  const blocked = queue.filter(crateBlocked).length;
  const ready = queue.filter(q => (q.decision_action === 'dispatch_ready' || q.decision_action === 'fallback_ready') && !crateBlocked(q)).length;
  const waiting = queue.length - ready - blocked;
  const sources = Array.from(new Set([...queue.map(q => q.source), ...workers.map(w => w.source)]));
  const scene = { nodes: state.nodes, queue, jobs, hosts, onOpenJob };
  const fallback = <FactoryScene2D {...scene} />;

  return (
    <div className="gcc-ff">
      {/* The floor scene leads the tab; the counts and host board below explain it. */}
      {show3D ? (
        <SceneBoundary fallback={fallback}>
          <Suspense fallback={<div className="gcc-f3 is-loading"><Skeleton rows={3} /></div>}>
            <FactoryScene3D {...scene} onContextLost={switchTo2D} />
          </Suspense>
        </SceneBoundary>
      ) : fallback}

      <div className="gcc-ff-summary" role="status">
        <span className="gcc-ff-stat is-total" title={t('所有還沒開始執行的任務（含派工受阻）', 'All jobs not started yet, including blocked ones')}>
          <HourglassMedium size={17} weight="bold" />{t('排隊總數', 'Total queued')} <b>{queue.length}</b>
          {queue.length > 0 && <small>{t(`一般等候 ${waiting} · 可派 ${ready}`, `${waiting} waiting · ${ready} ready`)}</small>}
        </span>
        <span className="gcc-ff-stat is-running"><Gear size={15} weight="bold" />{t('工作中', 'Working')} <b>{workers.length - stuckWorkers}</b></span>
        <span className={`gcc-ff-stat is-blocked${blocked ? ' has-value' : ''}`}><Prohibit size={15} weight="bold" />{t('派工受阻', 'Blocked')} <b>{blocked}</b></span>
        <span className={`gcc-ff-stat is-stuck${stuckWorkers ? ' has-value' : ''}`}><Question size={15} weight="bold" />{t('未確認', 'Unconfirmed')} <b>{stuckWorkers}</b></span>
        <span className="gcc-ff-stat">{t('上線主機', 'Hosts online')} <b>{state.cluster.online_nodes}/{state.cluster.total_nodes}</b></span>
        <span className="gcc-ff-legend">
          {sources.map(s => <span key={s} style={{ '--crate-hue': sourceHue(s) } as React.CSSProperties}><HardHat size={17} weight="fill" aria-hidden="true" />{s}</span>)}
        </span>
        <span className="gcc-ff-clock">{formatClock(state.generated_at)}</span>
      </div>
      {error && <p className="gcc-error" role="alert">{error}</p>}

      <FactoryHostBoard nodes={state.nodes} queue={queue} onOpenJob={onOpenJob} />

      <FloorLegend />

      <div className="gcc-ff-bottom">
        <section className="gcc-ff-scrap" aria-label={t('廢料區：30 分鐘內失敗', 'Scrap: failed in last 30 min')}>
          <h3>{t('廢料區・30 分鐘內失敗', 'Scrap yard · failed (30 min)')}</h3>
          {scrap.length ? (
            <ul>{scrap.map(j => (
              <li key={j.id}><button type="button" onClick={() => onOpenJob(j.id)} title={j.error || ''}>
                <span>{j.finished_at ? formatClock(j.finished_at) : ''}</span><b>{j.name}</b><em>{j.error || statusLabel(j.status)}</em>
              </button></li>
            ))}</ul>
          ) : <p className="gcc-ff-empty">{t('沒有失敗任務', 'No failures')}</p>}
        </section>
        <section className="gcc-ff-ticker" aria-label={t('最近派工決策', 'Recent dispatch decisions')}>
          <h3>{t('派工紀錄', 'Dispatch log')}</h3>
          <ul>{state.recent_decisions.map(d => (
            <li key={d.id} className={`is-${d.action}`}>
              <span>{formatClock(d.recorded_at)}</span><b>{d.action}</b><em>{d.selected_node_name || '—'}</em><small title={d.reason}>{d.job_name || d.reason}</small>
            </li>
          ))}</ul>
        </section>
      </div>
    </div>
  );
}

function FloorLegend() {
  const { t } = useI18n();
  const [open, setOpen] = useState<string | null>(null);
  const items = [
    {
      id: 'load',
      icon: <><i className="gcc-ff-tile" />GPU <i className="gcc-ff-strip" />VRAM</>,
      label: <span className="gcc-ff-loadbar">0%<i />100%</span>,
      hint: t('機櫃頂端每格是一張 GPU，色塊顯示使用率，後方細條顯示顯存用量。', 'Each roof tile shows one GPU’s load. The thin bar behind it shows VRAM usage.'),
    },
    {
      id: 'queue', icon: <b className="gcc-f3-ticket">1</b>, label: t('排隊', 'Queued'),
      hint: t('數字是主機前的排隊順序，安全帽顏色對應上方的來源服務。', 'Numbers show queue position at each host. Hat colors match the services above.'),
    },
    {
      id: 'running', icon: <Hammer size={17} weight="fill" />, label: t('執行中', 'Running'),
      hint: t('工人敲打機櫃、冒出火花時，任務正在執行。', 'Hammering and sparks mean the job is running.'),
    },
    {
      id: 'blocked', icon: <b className="gcc-f3-ticket is-blocked">!</b>, label: t('受阻', 'Blocked'),
      hint: t('坐下的工人或紅色號碼牌表示暫時無法派工。', 'A seated worker or red ticket means dispatch is blocked.'),
    },
    {
      id: 'unknown', icon: <b className="gcc-f3-ticket">?</b>, label: t('未確認', 'Unknown'),
      hint: t('尚未確認執行狀態，仍占用工作槽。', 'The job still holds its slot while its status is unconfirmed.'),
    },
    {
      id: 'done', icon: <Package size={17} weight="duotone" />, label: t('完成', 'Done'),
      hint: t('工人抱著箱子離開，表示任務完成。', 'Workers carry a box out when a job finishes.'),
    },
    {
      id: 'failed', icon: <Trash size={17} weight="duotone" />, label: t('失敗', 'Failed'),
      hint: t('任務失敗時，工人變灰並走向廢料區。', 'Workers turn grey and head to the scrap yard when a job fails.'),
    },
  ];
  return (
    <div className="gcc-ff-key" role="group" aria-label={t('場景圖例', 'Scene legend')}
      onKeyDown={event => { if (event.key === 'Escape') setOpen(null); }}>
      {items.map(({ id, icon, label, hint }) => (
        <button key={id} type="button" className={`is-${id}`} title={hint}
          aria-expanded={open === id} onClick={() => setOpen(open === id ? null : id)}>
          <span aria-hidden={id !== 'load'}>{icon}</span>{label}
        </button>
      ))}
      {open && <div role="status">{items.find(item => item.id === open)?.hint}</div>}
    </div>
  );
}
