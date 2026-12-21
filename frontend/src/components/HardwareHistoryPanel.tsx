import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Bell,
  CaretDown,
  Check,
  CheckCircle,
  CircleNotch,
  Cpu,
  DesktopTower,
  DownloadSimple,
  Fan,
  Fire,
  Gauge,
  HardDrives,
  Heartbeat,
  Info,
  Memory,
  Plus,
  Pulse,
  ShieldCheck,
  Sparkle,
  Thermometer,
  Trash,
  WarningCircle,
  X,
} from '@phosphor-icons/react';
import {
  api,
  type HardwareRange,
  type HardwareAnalytics,
  type Node,
} from '../api';
import { useI18n } from '../i18n';
import {
  HardwareTelemetryChart,
  ThermalLoadCurveChart,
  type TelemetryChartMode,
} from './HardwareHistoryCharts';
import { Empty, Skeleton } from './ui';

const RANGES: { id: HardwareRange; zh: string; en: string }[] = [
  { id: '15m', zh: '即時 15 分鐘', en: 'Live 15m' },
  { id: '1h', zh: '1 小時', en: '1H' },
  { id: '24h', zh: '24 小時', en: '24H' },
  { id: '7d', zh: '7天', en: '7D' },
  { id: '30d', zh: '30天', en: '30D' },
  { id: 'all', zh: '全部', en: 'All' },
];

export function HardwareHistoryPanel({ nodes }: { nodes: Node[] }) {
  const { t, isZh, formatTime } = useI18n();
  const [range, setRange] = useState<HardwareRange>('15m');
  const [hwTab, setHwTab] = useState<'gpu' | 'cpu'>('gpu');
  const [nodeFilter, setNodeFilter] = useState('');
  const [gpuFilter, setGpuFilter] = useState('');
  const [includeSimulated, setIncludeSimulated] = useState(false);
  const [gpuChartMode, setGpuChartMode] = useState<'devices' | 'thermal' | 'compute'>('devices');
  const [sevFilter, setSevFilter] = useState<'all' | 'critical' | 'warning' | 'info'>('all');
  const [analytics, setAnalytics] = useState<HardwareAnalytics | null>(null);
  const [error, setError] = useState('');
  const [addingNote, setAddingNote] = useState(false);
  const [busyEventId, setBusyEventId] = useState<string | null>(null);
  const loadingRef = useRef(false);
  const pendingRef = useRef(false);
  const requestSeqRef = useRef(0);
  const mountedRef = useRef(false);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const hasDemoNodes = nodes.some(n => n.mode === 'demo' || n.metrics?.simulated);

  const loadAnalytics = useCallback(async (force = false) => {
    if (loadingRef.current) {
      if (force) {
        requestSeqRef.current += 1;
        pendingRef.current = true;
      }
      return;
    }
    loadingRef.current = true;
    const seq = ++requestSeqRef.current;
    try {
      const qs = new URLSearchParams({ range });
      if (nodeFilter) qs.set('node_id', nodeFilter);
      if (gpuFilter !== '') qs.set('gpu_index', gpuFilter);
      if (includeSimulated) qs.set('include_simulated', 'true');
      const res = await api<HardwareAnalytics>(`/hardware/analytics?${qs.toString()}`);
      if (!mountedRef.current || seq !== requestSeqRef.current) return;
      setAnalytics(res);
      setError('');
    } catch (e) {
      if (!mountedRef.current || seq !== requestSeqRef.current) return;
      setError(e instanceof Error ? e.message : t('無法載入硬體追蹤資料', 'Failed to load hardware analytics'));
    } finally {
      loadingRef.current = false;
      if (pendingRef.current && mountedRef.current) {
        pendingRef.current = false;
        void loadAnalyticsRef.current(true);
      }
    }
  }, [range, nodeFilter, gpuFilter, includeSimulated, t]);

  const loadAnalyticsRef = useRef(loadAnalytics);
  loadAnalyticsRef.current = loadAnalytics;

  useEffect(() => {
    void loadAnalytics(true);
    const id = setInterval(() => void loadAnalytics(false), 5000);
    return () => clearInterval(id);
  }, [loadAnalytics]);

  const exportUrl = (target: 'timeseries' | 'gpus' | 'events') => {
    const qs = new URLSearchParams({ target, range });
    if (nodeFilter) qs.set('node_id', nodeFilter);
    if (gpuFilter !== '') qs.set('gpu_index', gpuFilter);
    if (includeSimulated) qs.set('include_simulated', 'true');
    return `/api/hardware/export?${qs.toString()}`;
  };

  const toggleAck = async (eventId: string, acknowledged: boolean) => {
    setBusyEventId(eventId);
    try {
      await api(`/hardware/events/${encodeURIComponent(eventId)}/ack`, 'PATCH', { acknowledged });
      await loadAnalytics(true);
    } catch (e) {
      setError(e instanceof Error ? e.message : t('更新失敗', 'Update failed'));
    } finally {
      setBusyEventId(null);
    }
  };

  const ackAll = async () => {
    setBusyEventId('__all__');
    try {
      const qs = nodeFilter ? `?node_id=${encodeURIComponent(nodeFilter)}` : '';
      await api(`/hardware/events/ack-all${qs}`, 'POST');
      await loadAnalytics(true);
    } catch (e) {
      setError(e instanceof Error ? e.message : t('操作失敗', 'Action failed'));
    } finally {
      setBusyEventId(null);
    }
  };

  const deleteEvent = async (eventId: string) => {
    setBusyEventId(eventId);
    try {
      await api(`/hardware/events/${encodeURIComponent(eventId)}`, 'DELETE');
      await loadAnalytics(true);
    } catch (e) {
      setError(e instanceof Error ? e.message : t('刪除失敗', 'Delete failed'));
    } finally {
      setBusyEventId(null);
    }
  };

  const eventTypeLabel = (et: string) => {
    switch (et) {
      case 'high_temp': return t('高溫警戒', 'High Temp');
      case 'vram_pressure': return t('顯存壓力', 'VRAM Pressure');
      case 'high_power': return t('功耗觸頂', 'Power Cap');
      case 'cpu_pressure': return t('CPU 高載', 'CPU Pressure');
      case 'ram_pressure': return t('RAM 壓力', 'RAM Pressure');
      case 'disk_pressure': return t('磁碟空間警戒', 'Disk Space');
      case 'disk_inode_pressure': return t('Inode 警戒', 'Inode Pressure');
      case 'disk_volume_pressure': return t('磁碟分割區警戒', 'Volume Space');
      case 'node_recovered': return t('主機復線', 'Host Recovered');
      case 'maintenance_on': return t('進入維護', 'Maintenance On');
      case 'maintenance_off': return t('解除維護', 'Maintenance Off');
      case 'manual_note': return t('維運備註', 'Ops Note');
      default: return et;
    }
  };

  const gpuStatusFor = (
    tempC: number | null | undefined,
    vramPct: number | null | undefined,
  ): { label: string; tone: 'is-accent' | 'is-warn' | 'is-error'; detail: string } => {
    const tWarn = analytics?.thresholds.gpu_temp_warn_c ?? 76;
    const tCrit = analytics?.thresholds.gpu_temp_crit_c ?? 83;
    const vWarn = analytics?.thresholds.gpu_vram_warn_pct ?? 88;
    const vCrit = analytics?.thresholds.gpu_vram_crit_pct ?? 95;
    const hot = tempC != null && tempC >= tWarn;
    const vramFull = vramPct != null && vramPct >= vWarn;
    const crit = (tempC != null && tempC >= tCrit) || (vramPct != null && vramPct >= vCrit);

    if (hot && vramFull) {
      return {
        label: t('高溫且顯存滿載', 'Hot, VRAM full'),
        tone: 'is-error',
        detail: `${tempC!.toFixed(0)}°C　VRAM ${vramPct!.toFixed(0)}%`,
      };
    }
    if (hot) {
      return {
        label: t('高溫', 'High Temp'),
        tone: crit ? 'is-error' : 'is-warn',
        detail: `${tempC!.toFixed(0)}°C (≥${tWarn}°C)`,
      };
    }
    if (vramFull) {
      return {
        label: t('顯存滿載', 'VRAM Full'),
        tone: crit ? 'is-error' : 'is-warn',
        detail: `VRAM ${vramPct!.toFixed(0)}% (≥${vWarn}%)`,
      };
    }
    return {
      label: t('正常', 'Normal'),
      tone: 'is-accent',
      detail: t('溫度與顯存正常', 'Temp & VRAM OK'),
    };
  };

  if (!analytics && !error) {
    return <Skeleton rows={6} />;
  }

  const sum = analytics?.summary;
  const filteredEvents = (analytics?.events || []).filter(e => sevFilter === 'all' || e.severity === sevFilter);
  const unackedTotal = (sum?.unacked_critical || 0) + (sum?.unacked_warning || 0);
  const hostProfiles = analytics?.host_profiles || [];
  const gpuProfiles = analytics?.gpu_profiles || [];
  const macSensors = analytics?.sensor_series_meta?.filter(sensor => sensor.name === 'PMU tdie') ?? [];
  const liveTemps = gpuProfiles.map(g => g.live?.temperature_c).filter((v): v is number => v != null);
  const liveVramPcts = gpuProfiles
    .map(g => (g.live?.memory_used_mb != null && g.live?.memory_total_mb ? (g.live.memory_used_mb / g.live.memory_total_mb) * 100 : null))
    .filter((v): v is number => v != null);
  const effectiveTempC = liveTemps.length ? Math.max(...liveTemps) : sum?.thermal.p95_c;
  const effectiveVramPct = liveVramPcts.length ? Math.max(...liveVramPcts) : sum?.vram.p95_pct;
  const gpuStatus = gpuStatusFor(effectiveTempC, effectiveVramPct);
  const cpuTemps = hostProfiles.map(h => h.avg_cpu_temp_c).filter((v): v is number => v != null);
  const maxCpuTemps = hostProfiles.map(h => h.max_cpu_temp_c).filter((v): v is number => v != null);
  const avgCpuTemp = cpuTemps.length ? cpuTemps.reduce((a, b) => a + b, 0) / cpuTemps.length : null;
  const maxCpuTemp = maxCpuTemps.length ? Math.max(...maxCpuTemps) : null;
  const primaryHost = hostProfiles[0] || null;
  const chartMode: TelemetryChartMode = hwTab === 'cpu' ? 'system' : gpuChartMode;

  return (
    <section className="gcc-energy" aria-label={t('硬體歷史狀態追蹤與後台診斷', 'Hardware Status History and Diagnostics')}>
      {/* Control Toolbar: GPU / CPU switcher + Range pills */}
      <div className="gcc-energy-toolbar">
        <div className="gcc-energy-toolbar-left">
          <div className="gcc-chart-mode-switch" role="tablist" aria-label={t('選擇追蹤硬體', 'Select hardware type')}>
            <button
              type="button"
              role="tab"
              aria-selected={hwTab === 'gpu'}
              className={hwTab === 'gpu' ? 'is-active' : ''}
              onClick={() => setHwTab('gpu')}
            >
              <Pulse size={15} />
              GPU
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={hwTab === 'cpu'}
              className={hwTab === 'cpu' ? 'is-active' : ''}
              onClick={() => setHwTab('cpu')}
            >
              <Cpu size={15} />
              CPU
            </button>
          </div>
          <div className="gcc-range-group" role="group" aria-label={t('追蹤時間區間', 'Tracking time range')}>
            {RANGES.map(r => (
              <button
                key={r.id}
                type="button"
                className={`gcc-range-btn${range === r.id ? ' is-active' : ''}`}
                aria-pressed={range === r.id}
                onClick={() => setRange(r.id)}
              >
                {isZh ? r.zh : r.en}
              </button>
            ))}
          </div>
          {(analytics?.available_nodes?.length || 0) > 1 && (
            <label className="gcc-energy-node-select">
              <span className="sr-only">{t('篩選主機', 'Filter host')}</span>
              <select value={nodeFilter} onChange={e => setNodeFilter(e.target.value)}>
                <option value="">{t('全部主機', 'All Hosts')}</option>
                {(analytics?.available_nodes || []).map(n => (
                  <option key={n.id} value={n.id}>{n.name}</option>
                ))}
              </select>
            </label>
          )}
          {hwTab === 'gpu' && (analytics?.available_gpu_indices?.length || 0) > 1 && (
            <label className="gcc-energy-node-select">
              <span className="sr-only">{t('篩選顯示卡', 'Filter GPU')}</span>
              <select value={gpuFilter} onChange={e => setGpuFilter(e.target.value)}>
                <option value="">{t('全部 GPU', 'All GPUs')}</option>
                {(analytics?.available_gpu_indices || []).map(idx => (
                  <option key={idx} value={String(idx)}>GPU {String(idx).padStart(2, '0')}</option>
                ))}
              </select>
            </label>
          )}
          {hasDemoNodes && (
            <label className="gcc-energy-sim-toggle">
              <input
                type="checkbox"
                checked={includeSimulated}
                onChange={e => setIncludeSimulated(e.target.checked)}
              />
              <span>{t('含模擬主機', 'Include simulated')}</span>
            </label>
          )}
        </div>
        <div className="gcc-energy-toolbar-right">
          <a className="gcc-button" href={exportUrl('timeseries')} download>
            <DownloadSimple size={16} />
            {t('匯出遙測 CSV', 'Export CSV')}
          </a>
          <button
            type="button"
            className="gcc-button"
            onClick={() => setAddingNote(true)}
          >
            <Plus size={16} />
            {t('新增維運紀錄', 'Add Ops Log')}
          </button>
        </div>
      </div>

      {error && (
        <div className="gcc-alert" role="alert">
          <WarningCircle size={19} />
          <p>{error}</p>
          <button type="button" className="gcc-button gcc-button--quiet" onClick={() => void loadAnalytics(true)}>
            {t('重試', 'Retry')}
          </button>
        </div>
      )}

      {analytics && sum && (
        <>
          {sum.has_simulated && (
            <div className="gcc-energy-sim-banner">
              <Info size={16} />
              <span>{t('目前包含模擬主機（Simulated）的遙測紀錄；正式硬體健康追蹤建議關閉「含模擬主機」。', 'Simulated demo telemetry is included. Uncheck "Include simulated" for real hardware tracking.')}</span>
            </div>
          )}

          {hwTab === 'gpu' ? (
            <>
              {/* GPU 4-Card KPI Strip */}
              <div className="gcc-energy-kpis">
                <article className="gcc-kpi-card is-warn">
                  <div className="gcc-kpi-head">
                    <span><Thermometer size={15} />{t('GPU 溫度', 'GPU Temp')}</span>
                    {sum.thermal.max_c != null && <code>{t('最高', 'Max')} {sum.thermal.max_c.toFixed(0)}°C</code>}
                  </div>
                  <div className="gcc-kpi-val">
                    <strong>{sum.thermal.mean_c != null ? sum.thermal.mean_c.toFixed(0) : '—'}</strong>
                    <span>°C</span>
                  </div>
                  <p className="gcc-kpi-sub">
                    {sum.thermal.hot_pct > 0 ? `${t('高溫佔比', 'Hot')} ${sum.thermal.hot_pct}%` : t('溫度穩定', 'Thermal stable')}
                  </p>
                </article>

                <article className="gcc-kpi-card is-accent">
                  <div className="gcc-kpi-head">
                    <span><Gauge size={15} />{t('GPU 負載', 'GPU Load')}</span>
                  </div>
                  <div className="gcc-kpi-val">
                    <strong>{sum.utilization.mean_pct != null ? sum.utilization.mean_pct.toFixed(0) : '—'}</strong>
                    <span>%</span>
                  </div>
                  <p className="gcc-kpi-sub">
                    {t('忙碌', 'Busy')} {sum.utilization.heavy_pct.toFixed(0)}%　{t('待機', 'Idle')} {sum.utilization.idle_pct.toFixed(0)}%
                  </p>
                </article>

                <article className="gcc-kpi-card is-info">
                  <div className="gcc-kpi-head">
                    <span><Memory size={15} />{t('顯存使用', 'VRAM')}</span>
                    {sum.vram.max_pct != null && (
                      <code className={sum.vram.max_pct >= 88 ? 'is-over' : ''}>
                        {t('最高', 'Max')} {sum.vram.max_pct.toFixed(0)}%
                      </code>
                    )}
                  </div>
                  <div className="gcc-kpi-val">
                    <strong>{sum.vram.mean_pct != null ? sum.vram.mean_pct.toFixed(0) : '—'}</strong>
                    <span>%</span>
                  </div>
                  <p className="gcc-kpi-sub">
                    {sum.vram.mean_gb != null ? `${sum.vram.mean_gb.toFixed(1)} GB` : '—'}
                  </p>
                </article>

                <article className={`gcc-kpi-card ${gpuStatus.tone}`}>
                  <div className="gcc-kpi-head">
                    <span><ShieldCheck size={15} />{t('GPU 狀態', 'GPU Status')}</span>
                  </div>
                  <div className="gcc-kpi-val">
                    <strong>{gpuStatus.label}</strong>
                  </div>
                  <p className="gcc-kpi-sub">{gpuStatus.detail}</p>
                </article>
              </div>

              {/* GPU Telemetry Chart */}
              <section className="gcc-panel gcc-energy-card">
                <div className="gcc-panel-head">
                  <h2>{analytics.range === '15m' ? t('硬體即時監控', 'Live Hardware') : t('硬體歷史走勢', 'Hardware Timeline')}</h2>
                  <div className="gcc-chart-mode-switch" style={{ flexWrap: 'wrap', maxWidth: '100%' }} role="group" aria-label={t('切換 GPU 指標', 'Switch GPU metric')}>
                    <button type="button" aria-pressed={gpuChartMode === 'devices'} className={gpuChartMode === 'devices' ? 'is-active' : ''} onClick={() => setGpuChartMode('devices')}>
                      <Thermometer size={15} />
                      {t('各硬體溫度', 'By device')}
                    </button>
                    <button type="button" aria-pressed={gpuChartMode === 'thermal'} className={gpuChartMode === 'thermal' ? 'is-active' : ''} onClick={() => setGpuChartMode('thermal')}>
                      {t('GPU 均溫 / 最高溫', 'GPU Average / Peak')}
                    </button>
                    <button type="button" aria-pressed={gpuChartMode === 'compute'} className={gpuChartMode === 'compute' ? 'is-active' : ''} onClick={() => setGpuChartMode('compute')}>
                      <Pulse size={15} />
                      {t('負載 / 顯存', 'Load & VRAM')}
                    </button>
                  </div>
                </div>
                <div className="gcc-energy-card-body">
                  <p className="gcc-muted">
                    {analytics.bucket_seconds < 60
                      ? t(`每 ${analytics.bucket_seconds} 秒一點`, `One point per ${analytics.bucket_seconds}s`)
                      : t(`每 ${analytics.bucket_seconds / 60} 分鐘一點`, `One point per ${analytics.bucket_seconds / 60} min`)}
                    {t(' · 每 5 秒更新', ' · Refreshes every 5s')}
                    {chartMode === 'devices' && macSensors.length > 0 &&
                      t(' · Mac 顯示 PMU tdie 每次最高讀值的時段平均', ' · Mac shows the average of each scan’s highest PMU tdie reading')}
                  </p>
                  <HardwareTelemetryChart
                    points={analytics.timeseries}
                    gpuMeta={analytics.gpu_series_meta.map(gpu => {
                      const profile = gpuProfiles.find(g => g.node_id === gpu.node_id && g.gpu_index === gpu.gpu_index);
                      return profile ? { ...gpu, full_label: `${gpu.full_label} · ${profile.gpu_name}` } : gpu;
                    })}
                    sensorMeta={macSensors}
                    mode={chartMode}
                    tempWarnC={analytics.thresholds.gpu_temp_warn_c}
                    tempCritC={analytics.thresholds.gpu_temp_crit_c}
                  />
                </div>
              </section>

              {/* GPU Scorecards & Thermal Response */}
              <details className="gcc-accordion">
                <summary>
                  <span className="gcc-accordion-title"><ShieldCheck size={16} />{t('散熱曲線與 GPU 健康卡', 'Thermal Curve & GPU Scorecards')}</span>
                  <span className="gcc-accordion-meta">{analytics.gpu_profiles.length} GPU<CaretDown size={15} className="gcc-accordion-chevron" /></span>
                </summary>
                <div className="gcc-accordion-body">
                  <div className="gcc-energy-two-col">
                    <section className="gcc-panel gcc-energy-card">
                      <div className="gcc-panel-head">
                        <h2>{t('散熱回應曲線', 'Thermal Response')}</h2>
                      </div>
                      <div className="gcc-energy-card-body">
                        <ThermalLoadCurveChart bins={analytics.thermal_curve} />
                        <div className="gcc-hw-bands">
                          <div className="gcc-hw-band-row">
                            <div className="gcc-hw-band-head">
                              <span>{t('溫度分布', 'Thermal Zones')}</span>
                              <small>
                                &lt;60°C {sum.thermal.cool_pct}%　60–75°C {sum.thermal.warm_pct}%　≥75°C {sum.thermal.hot_pct}%
                              </small>
                            </div>
                            <div className="gcc-stacked-bar">
                              <span className="is-cool" style={{ width: `${sum.thermal.cool_pct}%` }} />
                              <span className="is-warm" style={{ width: `${sum.thermal.warm_pct}%` }} />
                              <span className="is-hot" style={{ width: `${sum.thermal.hot_pct}%` }} />
                            </div>
                          </div>
                          <div className="gcc-hw-band-row">
                            <div className="gcc-hw-band-head">
                              <span>{t('負載分布', 'Load Zones')}</span>
                              <small>
                                {t('待機', 'Idle')} {sum.utilization.idle_pct}%　{t('中載', 'Mid')} {sum.utilization.moderate_pct}%　{t('高載', 'High')} {sum.utilization.heavy_pct}%
                              </small>
                            </div>
                            <div className="gcc-stacked-bar">
                              <span className="is-idle" style={{ width: `${sum.utilization.idle_pct}%` }} />
                              <span className="is-info" style={{ width: `${sum.utilization.moderate_pct}%` }} />
                              <span className="is-cool" style={{ width: `${sum.utilization.heavy_pct}%` }} />
                            </div>
                          </div>
                        </div>
                      </div>
                    </section>

                    <section className="gcc-panel gcc-energy-card">
                      <div className="gcc-panel-head">
                        <h2>{t('顯示卡健康卡', 'GPU Scorecards')}</h2>
                        <a className="gcc-button gcc-button--quiet gcc-btn-sm" href={exportUrl('gpus')} download>
                          <DownloadSimple size={15} />
                          CSV
                        </a>
                      </div>
                      <div className="gcc-energy-card-body">
                        {analytics.gpu_profiles.length > 0 ? (
                          <div className="gcc-gpu-scorecards">
                            {analytics.gpu_profiles.map(g => {
                              const liveVram = g.live?.memory_used_mb != null && g.live?.memory_total_mb
                                ? (g.live.memory_used_mb / g.live.memory_total_mb) * 100
                                : null;
                              const cardStatus = gpuStatusFor(g.live?.temperature_c ?? g.p95_temp_c, liveVram ?? g.p95_vram_pct);
                              const pillClass = cardStatus.tone === 'is-error' ? 'is-hot' : cardStatus.tone === 'is-warn' ? 'is-watch' : 'is-healthy';
                              return (
                              <article key={`${g.node_id}-${g.gpu_index}`} className={`gcc-gpu-scorecard ${pillClass}`}>
                                <header className="gcc-gpu-scorecard-head">
                                  <div>
                                    <span className="gcc-gpu-scorecard-sub">{g.node_name}　GPU {String(g.gpu_index).padStart(2, '0')}</span>
                                    <h3>{g.gpu_name}</h3>
                                  </div>
                                  <span className={`gcc-grade-pill ${pillClass}`}>{cardStatus.label}</span>
                                </header>
                                {g.live && (
                                  <div className="gcc-gpu-live-strip">
                                    <span><Thermometer size={13} /> {g.live.temperature_c != null ? `${g.live.temperature_c.toFixed(0)}°C` : '—'}</span>
                                    <span><Fan size={13} /> {g.live.fan_speed_pct != null ? `${g.live.fan_speed_pct.toFixed(0)}%` : '—'}</span>
                                    <span>{g.live.clock_sm_mhz != null ? `${Math.round(g.live.clock_sm_mhz)} MHz` : '—'}</span>
                                    <span>{g.live.power_w != null ? `${g.live.power_w.toFixed(0)}W` : '—'}{g.live.power_limit_w ? `/${Math.round(g.live.power_limit_w)}W` : ''}</span>
                                    {g.live.pstate && <code>{g.live.pstate}</code>}
                                  </div>
                                )}
                                <div className="gcc-gpu-stat-grid">
                                  <div>
                                    <span>{t('溫度 均/峰', 'Temp avg/max')}</span>
                                    <strong>{g.avg_temp_c ?? '—'}° / {g.max_temp_c ?? '—'}°C</strong>
                                  </div>
                                  <div>
                                    <span>{t('負載 均/峰', 'Load avg/max')}</span>
                                    <strong>{g.avg_util ?? '—'}% / {g.max_util ?? '—'}%</strong>
                                  </div>
                                  <div>
                                    <span>{t('顯存 均/峰', 'VRAM avg/max')}</span>
                                    <strong>{g.avg_vram_pct ?? '—'}% / {g.max_vram_pct ?? '—'}%</strong>
                                  </div>
                                  <div>
                                    <span>{t('風扇 / 時脈', 'Fan / Clock')}</span>
                                    <strong>{g.avg_fan_pct != null ? `${g.avg_fan_pct.toFixed(0)}%` : '—'}　{g.avg_clock_mhz != null ? `${Math.round(g.avg_clock_mhz)} MHz` : '—'}</strong>
                                  </div>
                                </div>
                              </article>
                              );
                            })}
                          </div>
                        ) : (
                          <Empty icon={<Pulse size={24} />} title={t('尚無顯示卡歷史資料', 'No GPU history')}>
                            {t('Agent 回報後自動建立。', 'Appears once telemetry arrives.')}
                          </Empty>
                        )}
                      </div>
                    </section>
                  </div>
                </div>
              </details>
            </>
          ) : (
            <>
              {/* CPU / Host 4-Card KPI Strip */}
              <div className="gcc-energy-kpis">
                <article className="gcc-kpi-card is-info">
                  <div className="gcc-kpi-head">
                    <span><Cpu size={15} />{t('CPU 使用率', 'CPU Usage')}</span>
                    {sum.host.cpu_max_pct != null && <code>{t('最高', 'Max')} {sum.host.cpu_max_pct.toFixed(0)}%</code>}
                  </div>
                  <div className="gcc-kpi-val">
                    <strong>{sum.host.cpu_mean_pct != null ? sum.host.cpu_mean_pct.toFixed(0) : '—'}</strong>
                    <span>%</span>
                  </div>
                  <p className="gcc-kpi-sub">
                    {primaryHost?.live?.cpu_percent != null
                      ? `${t('即時', 'Live')} ${primaryHost.live.cpu_percent.toFixed(0)}%`
                      : t('區間平均', 'Period avg')}
                  </p>
                </article>

                <article className="gcc-kpi-card is-purple">
                  <div className="gcc-kpi-head">
                    <span><Memory size={15} />{t('系統記憶體 (RAM)', 'System RAM')}</span>
                    {sum.host.ram_max_pct != null && <code>{t('最高', 'Max')} {sum.host.ram_max_pct.toFixed(0)}%</code>}
                  </div>
                  <div className="gcc-kpi-val">
                    <strong>{sum.host.ram_mean_pct != null ? sum.host.ram_mean_pct.toFixed(0) : '—'}</strong>
                    <span>%</span>
                  </div>
                  <p className="gcc-kpi-sub">
                    {primaryHost?.live?.ram_used_gb != null && primaryHost?.live?.ram_total_gb != null
                      ? `${primaryHost.live.ram_used_gb.toFixed(1)} / ${primaryHost.live.ram_total_gb.toFixed(0)} GB`
                      : t('區間平均', 'Period avg')}
                  </p>
                </article>

                <article className="gcc-kpi-card is-warn">
                  <div className="gcc-kpi-head">
                    <span><Thermometer size={15} />{t('CPU 溫度', 'CPU Temp')}</span>
                    {maxCpuTemp != null && <code>{t('最高', 'Max')} {maxCpuTemp.toFixed(0)}°C</code>}
                  </div>
                  <div className="gcc-kpi-val">
                    <strong>{avgCpuTemp != null ? avgCpuTemp.toFixed(0) : '—'}</strong>
                    <span>{avgCpuTemp != null ? '°C' : ''}</span>
                  </div>
                  <p className="gcc-kpi-sub">
                    {primaryHost?.live?.cpu_temp_c != null
                      ? `${t('即時', 'Live')} ${primaryHost.live.cpu_temp_c.toFixed(0)}°C`
                      : t('依主機感測器回報', 'Sensor dependent')}
                  </p>
                </article>

                {(() => {
                  const diskPct = primaryHost?.live?.disk_percent ?? primaryHost?.latest_disk_pct ?? sum.host.disk_latest_pct ?? null;
                  const diskFreeGb = primaryHost?.live?.disk_free_gb ?? primaryHost?.latest_disk_free_gb ?? sum.host.disk_min_free_gb ?? null;
                  const diskWarnPct = analytics.thresholds.host_disk_warn_pct ?? 85;
                  const diskCritPct = analytics.thresholds.host_disk_crit_pct ?? 92;
                  const diskWarnFree = analytics.thresholds.host_disk_warn_free_gb ?? 20;
                  const diskCritFree = analytics.thresholds.host_disk_crit_free_gb ?? 10;
                  const diskCrit = (diskPct != null && diskPct >= diskCritPct) || (diskFreeGb != null && diskFreeGb < diskCritFree);
                  const diskWarn = (diskPct != null && diskPct >= diskWarnPct) || (diskFreeGb != null && diskFreeGb < diskWarnFree);
                  const diskTone = diskCrit ? 'is-error' : diskWarn ? 'is-warn' : 'is-accent';
                  return (
                    <article className={`gcc-kpi-card ${diskTone}`}>
                      <div className="gcc-kpi-head">
                        <span><HardDrives size={15} />{t('系統磁碟', 'System Disk')}</span>
                        {primaryHost?.max_disk_pct != null
                          ? <code>{t('峰值', 'Peak')} {primaryHost.max_disk_pct.toFixed(0)}%</code>
                          : (primaryHost?.avg_load_1m != null && <code>Load {primaryHost.avg_load_1m}</code>)}
                      </div>
                      <div className="gcc-kpi-val">
                        <strong>{diskPct != null ? diskPct.toFixed(1) : '—'}</strong>
                        <span>{diskPct != null ? '%' : ''}</span>
                      </div>
                      <p className="gcc-kpi-sub">
                        {diskFreeGb != null
                          ? t(`可用 ${diskFreeGb.toFixed(1)} GiB`, `${diskFreeGb.toFixed(1)} GiB free`)
                          : t('磁碟空間使用率', 'Disk usage')}
                        {primaryHost?.avg_load_1m != null ? ` · Load ${primaryHost.avg_load_1m}` : ''}
                      </p>
                    </article>
                  );
                })()}
              </div>

              {/* CPU, RAM & Disk Timeline Chart */}
              <section className="gcc-panel gcc-energy-card">
                <div className="gcc-panel-head">
                  <h2>{t('CPU、記憶體與磁碟走勢', 'CPU, RAM & Disk Timeline')}</h2>
                </div>
                <div className="gcc-energy-card-body">
                  <HardwareTelemetryChart
                    points={analytics.timeseries}
                    gpuMeta={analytics.gpu_series_meta}
                    mode="system"
                    tempWarnC={analytics.thresholds.gpu_temp_warn_c}
                    tempCritC={analytics.thresholds.gpu_temp_crit_c}
                  />
                </div>
              </section>

              {/* Host CPU / RAM Summary List */}
              {hostProfiles.length > 0 && (
                <section className="gcc-panel gcc-energy-card">
                  <div className="gcc-panel-head">
                    <h2>{t('主機系統摘要', 'Host System Summary')}</h2>
                  </div>
                  <div className="gcc-energy-card-body">
                    <div className="gcc-host-summary-list">
                      {hostProfiles.map(h => (
                        <div key={h.node_id} className="gcc-host-summary-card">
                          <div className="gcc-host-summary-top">
                            <strong><DesktopTower size={15} /> {h.node_name}</strong>
                            <code>{h.hours.toFixed(1)}h</code>
                          </div>
                          <div className="gcc-host-summary-metrics">
                            <span>CPU <b>{h.avg_cpu_pct ?? '—'}% / {h.max_cpu_pct ?? '—'}%</b></span>
                            <span>RAM <b>{h.avg_ram_pct ?? '—'}% / {h.max_ram_pct ?? '—'}%</b></span>
                            {h.avg_cpu_temp_c != null && <span>{t('CPU 溫度', 'CPU Temp')} <b>{h.avg_cpu_temp_c}°C</b></span>}
                            {(h.live?.disk_percent ?? h.latest_disk_pct) != null && (() => {
                              const dp = h.live?.disk_percent ?? h.latest_disk_pct!;
                              const df = h.live?.disk_free_gb ?? h.latest_disk_free_gb ?? null;
                              const isCrit = dp >= (analytics.thresholds.host_disk_crit_pct ?? 92) || (df != null && df < (analytics.thresholds.host_disk_crit_free_gb ?? 10));
                              const isWarn = dp >= (analytics.thresholds.host_disk_warn_pct ?? 85) || (df != null && df < (analytics.thresholds.host_disk_warn_free_gb ?? 20));
                              return (
                                <span className={isCrit ? 'gcc-sched-err' : isWarn ? 'gcc-sched-warn' : undefined}>
                                  <HardDrives size={12} /> <b>{dp.toFixed(1)}%</b>
                                  {df != null ? ` (${df.toFixed(1)} GiB)` : ''}
                                </span>
                              );
                            })()}
                            {h.avg_load_1m != null && <span>Load <b>{h.avg_load_1m}</b></span>}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                </section>
              )}
            </>
          )}

          {/* Backend Anomaly & Ops Audit Log */}
          <details className="gcc-accordion" open={unackedTotal > 0}>
            <summary>
              <span className="gcc-accordion-title"><Bell size={16} />{t('異常與維運日誌', 'Alerts & Ops Log')}</span>
              <span className="gcc-accordion-meta">{unackedTotal > 0 ? t(`${unackedTotal} 待處理`, `${unackedTotal} open`) : `${analytics.events.length} ${t('筆', 'events')}`}<CaretDown size={15} className="gcc-accordion-chevron" /></span>
            </summary>
            <div className="gcc-accordion-body">
          <section className="gcc-panel gcc-energy-card">
            <div className="gcc-panel-head gcc-panel-head--actions">
              {/* The accordion summary above already titles this log. */}
              <h2 className="gcc-sr-only">{t('異常與維運日誌', 'Alerts & Ops Log')}</h2>
              <div className="gcc-energy-card-actions">
                <div className="gcc-range-group" role="group" aria-label={t('篩選事件等級', 'Filter severity')}>
                  {(['all', 'critical', 'warning', 'info'] as const).map(sev => (
                    <button
                      key={sev}
                      type="button"
                      className={`gcc-range-btn${sevFilter === sev ? ' is-active' : ''}`}
                      onClick={() => setSevFilter(sev)}
                    >
                      {sev === 'all' ? t('全部', 'All') : sev === 'critical' ? t('危急', 'Crit') : sev === 'warning' ? t('警戒', 'Warn') : t('資訊', 'Info')}
                    </button>
                  ))}
                </div>
                {unackedTotal > 0 && (
                  <button
                    type="button"
                    className="gcc-button gcc-btn-sm"
                    disabled={busyEventId === '__all__'}
                    onClick={() => void ackAll()}
                  >
                    <Check size={14} />
                    {t('全部已讀', 'Ack All')}
                  </button>
                )}
                <a className="gcc-button gcc-button--quiet gcc-btn-sm" href={exportUrl('events')} download>
                  <DownloadSimple size={15} />
                  CSV
                </a>
              </div>
            </div>
            <div className="gcc-energy-card-body">
              {filteredEvents.length > 0 ? (
                <div className="gcc-bill-table-wrap">
                  <table className="gcc-bill-table">
                    <thead>
                      <tr>
                        <th>{t('時間', 'Timestamp')}</th>
                        <th>{t('等級 / 類型', 'Severity / Type')}</th>
                        <th>{t('主機 / 裝置', 'Host / Device')}</th>
                        <th>{t('事件內容', 'Details')}</th>
                        <th>{t('狀態', 'Status')}</th>
                        <th aria-label={t('操作', 'Actions')} />
                      </tr>
                    </thead>
                    <tbody>
                      {filteredEvents.map(ev => (
                        <tr key={ev.id} className={ev.acknowledged ? 'is-acked-row' : ''}>
                          <td className="gcc-mono-cell">{formatTime(ev.recorded_at)}</td>
                          <td>
                            <div className="gcc-ev-badges">
                              <span className={`gcc-sev-pill is-${ev.severity}`}>
                                {ev.severity === 'critical' ? t('危急', 'Critical') : ev.severity === 'warning' ? t('警戒', 'Warning') : t('資訊', 'Info')}
                              </span>
                              <span className="gcc-badge">{eventTypeLabel(ev.event_type)}</span>
                            </div>
                          </td>
                          <td className="gcc-mono-cell">
                            <strong>{ev.node_name}</strong>
                            {ev.gpu_index !== null && <small>GPU {String(ev.gpu_index).padStart(2, '0')}</small>}
                          </td>
                          <td>
                            {/* The device column already names the GPU; drop the repeated "GPU 03 (model)" prefix. */}
                            <span>{ev.gpu_index !== null ? ev.message.replace(/^GPU\s*\d+\s*\([^)]*\)\s*/, '') : ev.message}</span>
                            {ev.metric_value !== null && ev.threshold !== null && (
                              <small className="gcc-mono-sub">
                                {ev.metric_name}: {ev.metric_value} (threshold {ev.threshold})
                              </small>
                            )}
                          </td>
                          <td>
                            <span className={`gcc-badge ${ev.acknowledged ? 'gcc-badge--completed' : 'gcc-badge--queued'}`}>
                              {ev.acknowledged ? t('已確認', 'Acked') : t('待處理', 'Open')}
                            </span>
                          </td>
                          <td className="gcc-bill-actions">
                            <button
                              type="button"
                              className="gcc-icon-button"
                              title={ev.acknowledged ? t('標記為未處理', 'Mark open') : t('標記已處理', 'Acknowledge')}
                              aria-label={ev.acknowledged ? t('標記為未處理', 'Mark open') : t('標記已處理', 'Acknowledge')}
                              disabled={busyEventId === ev.id}
                              onClick={() => void toggleAck(ev.id, !ev.acknowledged)}
                            >
                              <Check size={15} />
                            </button>
                            <button
                              type="button"
                              className="gcc-icon-button gcc-icon-danger"
                              title={t('刪除紀錄', 'Delete event')}
                              aria-label={t('刪除紀錄', 'Delete event')}
                              disabled={busyEventId === ev.id}
                              onClick={() => void deleteEvent(ev.id)}
                            >
                              {busyEventId === ev.id ? <CircleNotch size={15} className="gcc-spin" /> : <Trash size={15} />}
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <Empty
                  icon={<Bell size={26} />}
                  title={t('目前沒有符合條件的硬體事件', 'No hardware events match this filter')}
                  action={
                    <button type="button" className="gcc-button gcc-button--primary" onClick={() => setAddingNote(true)}>
                      <Plus size={16} />
                      {t('新增硬體維運備註', 'Add Ops Log Entry')}
                    </button>
                  }
                >
                  {t(
                    '當出現高溫（≥76°C）、顯存滿載（≥88%）或手動登錄硬體保養／驅動更新時，皆會自動留存於此追蹤日誌。',
                    'Thermal alerts (≥76°C), VRAM pressure (≥88%), maintenance toggles, and manual ops notes appear here.',
                  )}
                </Empty>
              )}
            </div>
          </section>
            </div>
          </details>
        </>
      )}

      {addingNote && (
        <HardwareOpsNoteDialog
          nodes={analytics?.available_nodes || nodes.map(n => ({ id: n.id, name: n.name }))}
          gpuIndices={analytics?.available_gpu_indices || [0, 1]}
          onClose={() => setAddingNote(false)}
          onSaved={async () => {
            setAddingNote(false);
            await loadAnalytics(true);
          }}
        />
      )}
    </section>
  );
}

function HardwareOpsNoteDialog({
  nodes,
  gpuIndices,
  onClose,
  onSaved,
}: {
  nodes: { id: string; name: string }[];
  gpuIndices: number[];
  onClose: () => void;
  onSaved: () => Promise<void>;
}) {
  const { t } = useI18n();
  const ref = useRef<HTMLDialogElement>(null);
  const [nodeId, setNodeId] = useState(nodes[0]?.id || 'local-host');
  const [gpuIndex, setGpuIndex] = useState('');
  const [severity, setSeverity] = useState<'info' | 'warning' | 'critical'>('info');
  const [message, setMessage] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    const d = ref.current;
    d?.showModal();
    return () => d?.close();
  }, []);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError('');
    try {
      await api('/hardware/events', 'POST', {
        node_id: nodeId,
        gpu_index: gpuIndex === '' ? null : Number(gpuIndex),
        severity,
        event_type: 'manual_note',
        message: message.trim(),
      });
      await onSaved();
    } catch (err) {
      setError(err instanceof Error ? err.message : t('儲存失敗', 'Failed to save log entry'));
      setBusy(false);
    }
  };

  return (
    <dialog ref={ref} className="gcc-dialog gcc-create-dialog" aria-labelledby="hw-note-title" onCancel={e => { if (busy) e.preventDefault(); else onClose(); }}>
      <form onSubmit={e => void submit(e)}>
        <div className="gcc-dialog-head">
          <span><Pulse size={17} />{t('新增硬體維運紀錄', 'Add Hardware Ops Log')}</span>
          <button type="button" className="gcc-icon-button" aria-label={t('關閉', 'Close')} onClick={onClose} disabled={busy}><X size={20} /></button>
        </div>
        <div className="gcc-create-body">
          <h2 id="hw-note-title">{t('記錄硬體變更、保養或異常備註', 'Log Hardware Service or Observation')}</h2>
          <p className="gcc-create-description">
            {t('留存驅動版本更新、清灰換散熱膏、電源限制調整或異常排查紀錄，方便日後對照溫度與負載曲線。', 'Record driver upgrades, thermal maintenance, power-limit changes, or incident notes for historical correlation.')}
          </p>

          <div className="gcc-form-grid">
            <label className="gcc-field">
              <span>{t('目標主機', 'Host')}</span>
              {nodes.length > 0 ? (
                <select value={nodeId} onChange={e => setNodeId(e.target.value)} required>
                  {nodes.map(n => <option key={n.id} value={n.id}>{n.name}</option>)}
                </select>
              ) : (
                <input value={nodeId} onChange={e => setNodeId(e.target.value)} required maxLength={100} />
              )}
            </label>
            <label className="gcc-field">
              <span>{t('關聯顯示卡 (選填)', 'GPU (Optional)')}</span>
              <select value={gpuIndex} onChange={e => setGpuIndex(e.target.value)}>
                <option value="">{t('整機主機', 'Host-wide')}</option>
                {gpuIndices.map(i => <option key={i} value={String(i)}>GPU {String(i).padStart(2, '0')}</option>)}
              </select>
            </label>
          </div>

          <label className="gcc-field">
            <span>{t('事件等級', 'Severity')}</span>
            <select value={severity} onChange={e => setSeverity(e.target.value as 'info' | 'warning' | 'critical')}>
              <option value="info">{t('資訊（保養／變更紀錄）', 'Info (Maintenance / Change)')}</option>
              <option value="warning">{t('警戒（需持續觀察）', 'Warning (Watch)')}</option>
              <option value="critical">{t('危急（故障／高溫異常）', 'Critical (Incident)')}</option>
            </select>
          </label>

          <label className="gcc-field">
            <span>{t('紀錄內容', 'Log Message')} <small>{t('必填', 'Required')}</small></span>
            <textarea
              rows={4}
              value={message}
              onChange={e => setMessage(e.target.value)}
              required
              maxLength={1000}
              autoFocus
              placeholder={t('例如：將 RTX 4090 GPU 00 功耗上限調整為 380W，並更新 NVIDIA 驅動至 570.124。', 'e.g., Capped RTX 4090 GPU 00 power limit to 380W and updated driver to 570.124.')}
            />
          </label>

          {error && <div className="gcc-alert" role="alert"><WarningCircle size={18} /><p>{error}</p></div>}
        </div>
        <div className="gcc-create-actions">
          <span>{t('將即時寫入後台硬體審計日誌', 'Persisted to backend hardware audit log')}</span>
          <div>
            <button type="button" className="gcc-button" onClick={onClose} disabled={busy}>{t('取消', 'Cancel')}</button>
            <button type="submit" className="gcc-button gcc-button--primary" disabled={busy || !message.trim()}>
              {busy ? <CircleNotch size={16} className="gcc-spin" /> : <CheckCircle size={16} />}
              {t('儲存紀錄', 'Save Log')}
            </button>
          </div>
        </div>
      </form>
    </dialog>
  );
}
