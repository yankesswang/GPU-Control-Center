import { useCallback, useEffect, useRef, useState } from 'react';
import { CaretDown, ChartBar, ChartLineUp, Coins, Cpu, DownloadSimple, Gauge, GearSix, Info, Lightning, SlidersHorizontal, WarningCircle } from '@phosphor-icons/react';
import { api, type EnergyAnalytics, type EnergyRange, type Node } from '../api';
import { useI18n } from '../i18n';
import { PowerCostTrendChart, ProportionalBar, formatKwh, formatMoney } from './EnergyCharts';
import { Empty, Skeleton } from './ui';
import { TariffSettingsDialog } from './TariffSettingsDialog';

const RANGES: { id: EnergyRange; zh: string; en: string; labelZh: string; labelEn: string }[] = [
  { id: '24h', zh: '今天', en: '24H', labelZh: '近 24 小時電費', labelEn: 'Last 24h Cost' },
  { id: '7d', zh: '7天', en: '7D', labelZh: '近 7 天電費', labelEn: 'Last 7d Cost' },
  { id: '30d', zh: '30天', en: '30D', labelZh: '近 30 天電費', labelEn: 'Last 30d Cost' },
  { id: 'all', zh: '全部', en: 'All', labelZh: '累計電費', labelEn: 'Total Recorded' },
];

export function EnergyPanel({ nodes }: { nodes: Node[] }) {
  const { t, isZh } = useI18n();
  const [range, setRange] = useState<EnergyRange>('24h');
  const [nodeFilter, setNodeFilter] = useState<string>('');
  const [includeSimulated, setIncludeSimulated] = useState(false);
  const [chartMode, setChartMode] = useState<'cost' | 'power'>('cost');
  const [rankTab, setRankTab] = useState<'gpu' | 'model' | 'host'>('gpu');
  const [analytics, setAnalytics] = useState<EnergyAnalytics | null>(null);
  const [error, setError] = useState('');
  const [editingTariff, setEditingTariff] = useState(false);
  const [focusCloudRates, setFocusCloudRates] = useState(false);
  const loadingRef = useRef(false);
  // A forced reload during an in-flight request runs once that request ends; stale responses are dropped.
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
  const activeRangeMeta = RANGES.find(r => r.id === range) || RANGES[0];

  const loadAnalytics = useCallback(async (force = false) => {
    if (loadingRef.current) {
      if (force) {
        requestSeqRef.current += 1;
        pendingRef.current = true;
      }
      return;
    }
    const seq = ++requestSeqRef.current;
    loadingRef.current = true;
    try {
      const qs = new URLSearchParams({ range });
      if (nodeFilter) qs.set('node_id', nodeFilter);
      if (includeSimulated) qs.set('include_simulated', 'true');
      // Uncached long ranges scan every completed job; the API caches answers, so only the first load is slow.
      const res = await api<EnergyAnalytics>(`/energy/analytics?${qs.toString()}`, 'GET', undefined, 90000);
      if (!mountedRef.current || seq !== requestSeqRef.current) return;
      setAnalytics(res);
      setError('');
    } catch (e) {
      if (!mountedRef.current || seq !== requestSeqRef.current) return;
      setError(e instanceof Error ? e.message : t('無法載入電費資料', 'Failed to load energy data'));
    } finally {
      loadingRef.current = false;
      if (pendingRef.current && mountedRef.current) {
        pendingRef.current = false;
        void loadAnalyticsRef.current(true);
      }
    }
  }, [range, nodeFilter, includeSimulated, t]);
  const loadAnalyticsRef = useRef(loadAnalytics);
  loadAnalyticsRef.current = loadAnalytics;

  useEffect(() => {
    void loadAnalytics(true);
    const id = setInterval(() => void loadAnalytics(false), 5000);
    return () => clearInterval(id);
  }, [loadAnalytics]);

  const exportUrl = (target: 'timeseries' | 'gpu') => {
    const qs = new URLSearchParams({ target, range });
    if (nodeFilter) qs.set('node_id', nodeFilter);
    if (includeSimulated) qs.set('include_simulated', 'true');
    return `/api/energy/export?${qs.toString()}`;
  };

  const tierLabel = (tier: string, tierIndex?: number | null) => {
    if (tier === 'peak') return t('尖峰', 'Peak');
    if (tier === 'mid_peak') return t('半尖峰', 'Mid-Peak');
    if (tier === 'off_peak') return t('離峰', 'Off-Peak');
    if (tier === 'tiered') {
      return tierIndex ? t(`第 ${tierIndex} 級`, `Tier ${tierIndex}`) : t('累進', 'Tiered');
    }
    return t('固定', 'Flat');
  };

  if (!analytics && !error) {
    return <Skeleton rows={5} />;
  }

  const cur = analytics?.tariff.currency || 'TWD';
  const sum = analytics?.summary;
  const live = analytics?.live;
  const tariff = analytics?.tariff;
  const savings = analytics?.cloud_savings;
  const formatCompactTokens = (n: number) =>
    n >= 1_000_000 ? `${(n / 1_000_000).toFixed(2)}M` : n >= 1_000 ? `${(n / 1_000).toFixed(1)}k` : `${n}`;

  const availableNodes = analytics?.available_nodes || [];
  const showHostPicker = availableNodes.length > 1;
  const showHostTab = (analytics?.node_breakdown?.length || 0) > 1;
  const effectiveRankTab = rankTab === 'host' && !showHostTab ? 'gpu' : rankTab;

  const periodTitle = (() => {
    if (!sum) return isZh ? activeRangeMeta.labelZh : activeRangeMeta.labelEn;
    if (range === '24h' && sum.observed_hours < 20) {
      const hText = sum.observed_hours >= 1
        ? `${sum.observed_hours.toFixed(1)} ${t('小時', 'h')}`
        : `${Math.max(1, Math.round(sum.observed_hours * 60))} ${t('分鐘', 'm')}`;
      return t(`已記錄 ${hText}`, `Logged ${hText}`);
    }
    return isZh ? activeRangeMeta.labelZh : activeRangeMeta.labelEn;
  })();

  const nonGpuWatts = live ? Math.max(0, live.total_power_w - live.gpu_power_w) : 0;
  const liveTotal = live ? Math.max(0, live.total_power_w) : 0;
  const liveGpuPct = liveTotal > 0 && live ? (live.gpu_power_w / liveTotal) * 100 : 0;
  const liveKwhPerHour = liveTotal / 1000;
  const touVsFlatDiff = sum ? sum.flat_equivalent_cost - sum.tou_equivalent_cost : 0;
  const maxCompareCost = sum ? Math.max(sum.tou_equivalent_cost, sum.flat_equivalent_cost, 0.01) : 1;

  return (
    <section className="gcc-energy" aria-label={t('電費分析', 'Electricity Cost')}>
      {/* 1. Simple Single-Row Toolbar */}
      <div className="gcc-energy-toolbar">
        <div className="gcc-energy-toolbar-left">
          <div className="gcc-range-group" role="group" aria-label={t('時間區間', 'Time range')}>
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
          {showHostPicker && (
            <label className="gcc-energy-node-select">
              <span className="sr-only">{t('篩選主機', 'Filter host')}</span>
              <select value={nodeFilter} onChange={e => setNodeFilter(e.target.value)}>
                <option value="">{t('全部主機', 'All Hosts')}</option>
                {availableNodes.map(n => (
                  <option key={n.id} value={n.id}>{n.name}</option>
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
              <span>{t('含模擬主機', 'Simulated')}</span>
            </label>
          )}
        </div>
        <div className="gcc-energy-toolbar-right">
          <button type="button" className="gcc-button gcc-button--primary" onClick={() => setEditingTariff(true)}>
            <SlidersHorizontal size={16} />
            {t('電價設定', 'Rates')}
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

      {analytics && sum && live && tariff && (
        <>
          {sum.has_simulated && (
            <div className="gcc-energy-sim-banner">
              <Info size={16} />
              <span>{t('目前包含模擬主機數據（僅供測試）', 'Includes simulated demo telemetry')}</span>
            </div>
          )}

          {/* 2. Hero 3-Card Focus Row */}
          <div className="gcc-energy-kpis gcc-energy-kpis--3">
            <article className="gcc-kpi-card is-hero is-accent">
              <div className="gcc-kpi-head">
                <span><Gauge size={15} />{t('預估每月電費', 'Est. Monthly Bill')}</span>
                {sum.forecast.budget_utilization_pct !== null ? (
                  <code className={sum.forecast.budget_utilization_pct > 100 ? 'is-over' : ''}>
                    {t('預算', 'Budget')} {sum.forecast.budget_utilization_pct.toFixed(0)}%
                  </code>
                ) : (
                  <button type="button" className="gcc-kpi-mini-link" onClick={() => setEditingTariff(true)}>
                    + {t('設預算', 'Set budget')}
                  </button>
                )}
              </div>
              <div className="gcc-kpi-val">
                <strong>{formatMoney(sum.forecast.projected_30d_cost, cur, 0)}</strong>
                <span>/ {t('月', 'mo')}</span>
              </div>
              {sum.forecast.monthly_budget ? (
                <div className="gcc-budget-bar-wrap">
                  <div className="gcc-budget-bar">
                    <span
                      className={sum.forecast.budget_utilization_pct && sum.forecast.budget_utilization_pct > 100 ? 'is-over' : ''}
                      style={{ width: `${Math.min(100, sum.forecast.budget_utilization_pct || 0)}%` }}
                    />
                  </div>
                  <small>
                    {t('大約每天', 'About')} {formatMoney(sum.forecast.daily_avg_cost, cur, 0)} · {t('上限', 'Cap')} {formatMoney(sum.forecast.monthly_budget, cur, 0)}
                  </small>
                </div>
              ) : (
                <p className="gcc-kpi-sub">
                  {t('大約每天', 'About')} {formatMoney(sum.forecast.daily_avg_cost, cur, 0)} · {formatKwh(sum.forecast.projected_30d_kwh, isZh)}
                </p>
              )}
            </article>

            <article className="gcc-kpi-card is-info">
              <div className="gcc-kpi-head">
                <span><Lightning size={15} />{t('現在耗電速度', 'Current Rate')}</span>
                <code>{live.total_power_w.toFixed(0)} W</code>
              </div>
              <div className="gcc-kpi-val">
                <strong>{formatMoney(live.cost_per_hour, cur, 2)}</strong>
                <span>/ {t('小時', 'hr')}</span>
              </div>
              <div className="gcc-live-split-bar" role="img" aria-label={t('顯示卡與主機耗電比例', 'GPU vs host power')}>
                {liveTotal > 0 ? (
                  <>
                    <span style={{ width: `${liveGpuPct}%`, background: 'var(--color-accent)' }} />
                    <span style={{ width: `${Math.max(0, 100 - liveGpuPct)}%`, background: 'var(--color-info)' }} />
                  </>
                ) : (
                  <span style={{ width: '100%', background: 'var(--color-rule)' }} />
                )}
              </div>
              <p className="gcc-kpi-sub gcc-kpi-split-legend">
                <span><i style={{ background: 'var(--color-accent)' }} />GPU {live.gpu_power_w.toFixed(0)}W</span>
                {nonGpuWatts >= 1 && (
                  <span><i style={{ background: 'var(--color-info)' }} />{t('主機', 'Host')} {nonGpuWatts.toFixed(0)}W</span>
                )}
              </p>
            </article>

            <article className="gcc-kpi-card is-warn">
              <div className="gcc-kpi-head">
                <span><ChartBar size={15} />{periodTitle}</span>
                <span className={`gcc-tier-pill is-${live.current_tier}`}>
                  {tierLabel(live.current_tier, live.current_tier_index)} {live.current_rate.toFixed(2)} {isZh ? '元/度' : `${cur}/kWh`}
                </span>
              </div>
              <div className="gcc-kpi-val">
                <strong>{formatMoney(sum.total_cost, cur, 2)}</strong>
              </div>
              <p className="gcc-kpi-sub">
                {t('共使用', 'Used')} {formatKwh(sum.total_kwh, isZh)}
              </p>
            </article>
          </div>

          {/* 2b. Self-Hosted ROI: Cloud API Equivalent vs. Electricity */}
          {savings && (
            <section className="gcc-panel gcc-roi-card" aria-label={t('自架省錢試算', 'Cloud API Savings vs Electricity')}>
              <div className="gcc-roi-head">
                <div className="gcc-roi-title">
                  <Coins size={17} />
                  <div>
                    <h2>{t('自架 GPU vs. 雲端 API 成本估算', 'Local Electricity vs. Cloud API Equivalent')}</h2>
                    <p>
                      {savings.total_workloads > 0 ? (
                        <>
                          {savings.total_workloads} {t('次完成任務', 'completed jobs')}
                          {savings.total_tokens > 0 && ` · ${formatCompactTokens(savings.total_tokens)} ${t('LLM tokens', 'LLM tokens')}`}
                          {savings.embedding_tokens > 0 && ` · ${formatCompactTokens(savings.embedding_tokens)} ${t('embed tokens', 'embed tokens')}`}
                          {savings.images_generated > 0 && ` · ${savings.images_generated} ${t('張生圖', 'images')}`}
                        </>
                      ) : (
                        t('完成本機 LLM、Embedding 或 ComfyUI 任務後，會自動對比等效雲端 API 費用。', 'Automatically compares completed local LLM, embedding, and ComfyUI runs against reference cloud API rates.')
                      )}
                    </p>
                  </div>
                </div>
                {savings.total_workloads > 0 && savings.roi_multiple !== null && savings.roi_multiple >= 1.1 && (
                  <span className="gcc-roi-badge">
                    {savings.roi_multiple.toFixed(1)}× {t('更省', 'cheaper')}
                  </span>
                )}
              </div>

              {savings.total_workloads > 0 && (
                <div className="gcc-roi-grid">
                  <div className="gcc-roi-metric">
                    <span>{t('等效雲端 API 費用（估）', 'Est. Cloud API Equivalent')}</span>
                    <strong>{formatMoney(savings.cloud_equivalent_cost, cur, 2)}</strong>
                    <small>
                      {t('對照', 'vs')} {isZh ? savings.reference_name_zh : savings.reference_name_en}
                      {' · '}${savings.reference_rates_usd.llm_input_per_1m}/${savings.reference_rates_usd.llm_output_per_1m} {t('每百萬 tokens', 'per 1M tok')}
                      {' · '}${savings.reference_rates_usd.image_each}/{t('張', 'img')}
                      {' '}
                      <button type="button" className="gcc-kpi-mini-link" onClick={() => { setFocusCloudRates(true); setEditingTariff(true); }}>
                        {t('調整', 'Adjust')}
                      </button>
                    </small>
                  </div>
                  <div className="gcc-roi-metric">
                    <span>{t('區間實測電費', 'Measured Electricity')}</span>
                    <strong>{formatMoney(savings.electricity_cost, cur, 2)}</strong>
                    <small>{formatKwh(sum.total_kwh, isZh)} · {t('含主機待機與 PUE', 'incl. host idle & PUE')}</small>
                  </div>
                  <div className={`gcc-roi-metric ${savings.net_savings >= 0 ? 'is-positive' : 'is-negative'}`}>
                    <span>{savings.net_savings >= 0 ? t('預估淨省下', 'Est. Net Savings') : t('待機電費高於用量', 'Idle Power Exceeds API Equiv.')}</span>
                    <strong>
                      {savings.net_savings >= 0 ? '+' : ''}
                      {formatMoney(savings.net_savings, cur, 2)}
                    </strong>
                    <small>
                      {savings.savings_pct !== null
                        ? (savings.net_savings >= 0
                            ? t(`相較雲端節省 ${savings.savings_pct.toFixed(1)}%`, `${savings.savings_pct.toFixed(1)}% below reference cloud rates`)
                            : t('增加推論量或降低待機功耗即可回本', 'Higher utilization or lower idle power flips net positive'))
                        : t('以參考費率估算', 'Estimated at reference rates')}
                    </small>
                  </div>
                </div>
              )}
            </section>
          )}

          {/* 3. Main Cost / Watts Chart */}
          <section className="gcc-panel gcc-energy-card">
            <div className="gcc-panel-head">
              <h2>{chartMode === 'cost' ? t('電費走勢', 'Electricity Cost') : t('耗電瓦數', 'Power Usage')}</h2>
              <div className="gcc-chart-mode-switch" role="group" aria-label={t('切換檢視', 'Switch view')}>
                <button
                  type="button"
                  className={chartMode === 'cost' ? 'is-active' : ''}
                  onClick={() => setChartMode('cost')}
                >
                  <ChartBar size={15} />
                  {t('看電費', 'Cost')}
                </button>
                <button
                  type="button"
                  className={chartMode === 'power' ? 'is-active' : ''}
                  onClick={() => setChartMode('power')}
                >
                  <ChartLineUp size={15} />
                  {t('看瓦數', 'Watts')}
                </button>
              </div>
            </div>
            <div className="gcc-energy-card-body">
              <PowerCostTrendChart
                points={analytics.timeseries}
                currency={cur}
                mode={chartMode}
              />
            </div>
          </section>

          {/* 4. Two Clean Cards: Where It Went + How It's Calculated */}
          <div className="gcc-energy-two-col">
            <section className="gcc-panel gcc-energy-card">
              <div className="gcc-panel-head">
                <h2>{t('電費花在哪裡', 'Where It Went')}</h2>
                <div className="gcc-chart-mode-switch" role="tablist" aria-label={t('切換分類', 'Category')}>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={effectiveRankTab === 'gpu'}
                    className={effectiveRankTab === 'gpu' ? 'is-active' : ''}
                    onClick={() => setRankTab('gpu')}
                  >
                    {t('顯示卡', 'GPU')}
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={effectiveRankTab === 'model'}
                    className={effectiveRankTab === 'model' ? 'is-active' : ''}
                    onClick={() => setRankTab('model')}
                  >
                    {t('模型', 'Model')}
                  </button>
                  {showHostTab && (
                    <button
                      type="button"
                      role="tab"
                      aria-selected={effectiveRankTab === 'host'}
                      className={effectiveRankTab === 'host' ? 'is-active' : ''}
                      onClick={() => setRankTab('host')}
                    >
                      {t('主機', 'Host')}
                    </button>
                  )}
                </div>
              </div>

              <div className="gcc-energy-card-body">
                {effectiveRankTab === 'gpu' && (
                  analytics.gpu_breakdown.length ? (
                    <div className="gcc-gpu-cost-list">
                      {analytics.gpu_breakdown.map(g => {
                        const idleShare = g.cost > 0 ? Math.min(100, (g.idle_cost / g.cost) * 100) : 0;
                        const activeShare = Math.max(0, 100 - idleShare);
                        return (
                          <div key={`${g.node_id}-${g.gpu_index}`} className="gcc-gpu-cost-row">
                            <div className="gcc-gpu-cost-head">
                              <div>
                                <strong>{g.gpu_name.replace(/^NVIDIA\s+(GeForce\s+)?/i, '')}</strong>
                                <small>
                                  {t('平均', 'Avg')} {g.avg_w.toFixed(0)}W
                                  {g.avg_temperature_c !== null && ` · ${g.avg_temperature_c.toFixed(0)}°C`}
                                  {g.idle_pct >= 20 && ` · ${t('待機', 'Idle')} ${g.idle_pct.toFixed(0)}%`}
                                </small>
                              </div>
                              <div className="gcc-gpu-cost-right">
                                <strong>{formatMoney(g.cost, cur, 2)}</strong>
                                <small>{formatKwh(g.kwh, isZh)}</small>
                              </div>
                            </div>
                            <div className="gcc-dual-bar">
                              <span className="is-active" style={{ width: `${(g.share_pct * activeShare) / 100}%` }} />
                              <span className="is-idle" style={{ width: `${(g.share_pct * idleShare) / 100}%` }} />
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  ) : (
                    <Empty icon={<Lightning size={22} />} title={t('尚無耗電資料', 'No GPU data yet')}>
                      {t('顯示卡開始回報後會顯示在此。', 'Appears once GPU telemetry arrives.')}
                    </Empty>
                  )
                )}

                {effectiveRankTab === 'model' && (
                  analytics.model_breakdown.length ? (
                    <div className="gcc-model-cost-list">
                      {analytics.model_breakdown.map(m => (
                        <div key={m.model} className={`gcc-model-cost-row${m.is_idle ? ' is-idle' : ''}`}>
                          <div className="gcc-gpu-cost-head">
                            <div>
                              <strong>{m.is_idle ? t('待機中（未執行模型）', 'Idle (No Active Model)') : m.model}</strong>
                              <small>
                                {m.hours.toFixed(1)} {t('小時', 'h')} · {m.avg_w.toFixed(0)}W
                                {m.job_count > 0 && ` · ${m.job_count} ${t('次推論', 'runs')}`}
                              </small>
                            </div>
                            <div className="gcc-gpu-cost-right">
                              <strong>{formatMoney(m.cost, cur, 2)}</strong>
                              <small>{formatKwh(m.kwh, isZh)}</small>
                            </div>
                          </div>
                          <div className={`gcc-share-bar ${m.is_idle ? 'is-idle-bar' : 'is-model'}`}>
                            <span style={{ width: `${Math.max(2, m.share_pct)}%` }} />
                          </div>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <Empty icon={<ChartBar size={22} />} title={t('尚無模型耗電資料', 'No model data yet')}>
                      {t('執行推論後會統計各模型電費。', 'Appears after inference jobs run.')}
                    </Empty>
                  )
                )}

                {effectiveRankTab === 'host' && showHostTab && (
                  <div className="gcc-gpu-cost-list">
                    {analytics.node_breakdown.map(n => (
                      <div key={n.node_id} className="gcc-gpu-cost-row">
                        <div className="gcc-gpu-cost-head">
                          <div>
                            <strong><Cpu size={13} style={{ verticalAlign: '-2px', marginInlineEnd: 5 }} />{n.node_name}</strong>
                            <small>{t('平均', 'Avg')} {n.avg_w.toFixed(0)}W · {n.hours.toFixed(1)} {t('小時', 'h')}</small>
                          </div>
                          <div className="gcc-gpu-cost-right">
                            <strong>{formatMoney(n.cost, cur, 2)}</strong>
                            <small>{formatKwh(n.kwh, isZh)}</small>
                          </div>
                        </div>
                        <div className="gcc-share-bar">
                          <span style={{ width: `${Math.max(2, n.share_pct)}%` }} />
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </section>

            {/* Transparent Live Calculation Card */}
            <section className="gcc-panel gcc-energy-card">
              <div className="gcc-panel-head">
                <h2>{t('電費怎麼算', 'How It’s Calculated')}</h2>
                <button
                  type="button"
                  className="gcc-button gcc-button--quiet gcc-btn-sm"
                  onClick={() => setEditingTariff(true)}
                >
                  <GearSix size={14} />
                  {t('調整', 'Edit')}
                </button>
              </div>
              <div className="gcc-energy-card-body">
                <div className="gcc-calc-list">
                  <div className="gcc-calc-row">
                    <div>
                      <span>{t('1. 整機瓦數', '1. System Watts')}</span>
                      <small>
                        (GPU {live.gpu_power_w.toFixed(0)}W + {t('主機', 'Host')} {live.host_overhead_w.toFixed(0)}W) × {tariff.pue_factor.toFixed(2)}
                      </small>
                    </div>
                    <strong>{live.total_power_w.toFixed(0)} W</strong>
                  </div>

                  <div className="gcc-calc-row">
                    <div>
                      <span>{t('2. 目前電價', '2. Active Rate')}</span>
                      <small>
                        {tariff.tariff_mode === 'flat'
                          ? t('固定每度電價', 'Flat rate')
                          : tariff.tariff_mode === 'tiered'
                            ? t(
                                `累進${live.current_tier_index ? `第 ${live.current_tier_index} 級` : ''}${tariff.use_seasonal_rates ? (live.is_summer ? '（夏月）' : '（非夏月）') : ''}${sum.current_cycle_kwh != null ? ` · 本期累計 ${sum.current_cycle_kwh.toFixed(1)} 度` : ''}`,
                                `Tiered${live.current_tier_index ? ` #${live.current_tier_index}` : ''}${tariff.use_seasonal_rates ? (live.is_summer ? ' (Summer)' : ' (Non-Summer)') : ''}${sum.current_cycle_kwh != null ? ` · ${sum.current_cycle_kwh.toFixed(1)} kWh cycle` : ''}`,
                              )
                            : t(
                                `${tierLabel(live.current_tier)}時段${tariff.use_seasonal_rates ? (live.is_summer ? '（夏月）' : '（非夏月）') : ''} · 每 4 秒採樣`,
                                `${tierLabel(live.current_tier)} tier${tariff.use_seasonal_rates ? (live.is_summer ? ' (Summer)' : ' (Non-Summer)') : ''} · 4s sampling`,
                              )}
                        {tariff.tax_rate_pct > 0 && ` · +${tariff.tax_rate_pct}% ${t('稅', 'tax')}`}
                      </small>
                    </div>
                    <strong>{live.current_rate.toFixed(2)} {isZh ? '元/度' : `${cur}/kWh`}</strong>
                  </div>

                  <div className="gcc-calc-row">
                    <div>
                      <span>{t('3. 每小時花費', '3. Hourly Cost')}</span>
                      <small>
                        {liveKwhPerHour.toFixed(3)} {t('度', 'kWh')} × {live.current_rate.toFixed(2)}
                        {tariff.tax_rate_pct > 0 ? ` × ${(1 + tariff.tax_rate_pct / 100).toFixed(2)}` : ''}
                      </small>
                    </div>
                    <strong>{formatMoney(live.cost_per_hour, cur, 2)}/{t('時', 'h')}</strong>
                  </div>

                  <div className="gcc-calc-row is-accent">
                    <div>
                      <span>{t('4. 預估月電費', '4. Monthly Est.')}</span>
                      <small>
                        {t('目前日均', 'Daily avg')} {formatMoney(sum.forecast.daily_avg_cost, cur, 1)} × 30 {t('天', 'days')}
                        {tariff.fixed_monthly_charge > 0 && ` · ${t('含月基本費', 'incl. base')} ${formatMoney(tariff.fixed_monthly_charge, cur, 0)}`}
                      </small>
                    </div>
                    <strong>{formatMoney(sum.forecast.projected_30d_cost, cur, 0)}/{t('月', 'mo')}</strong>
                  </div>
                </div>
              </div>
            </section>
          </div>

          {/* 5. Quiet Optional Disclosure for Power Users */}
          <details className="gcc-quiet-more">
            <summary>
              <span>{t('進階細節與匯出 CSV', 'More Details & CSV Export')}</span>
              <CaretDown size={14} className="gcc-accordion-chevron" />
            </summary>
            <div className="gcc-quiet-more-body">
              <div className="gcc-energy-two-col">
                <ProportionalBar
                  title={
                    (sum.mid_peak_cost || 0) > 0
                      ? t('尖峰 / 半尖峰 / 離峰電費', 'Peak / Mid-Peak / Off-Peak')
                      : t('尖峰 / 離峰電費', 'Peak / Off-Peak')
                  }
                  totalLabel={formatMoney(sum.total_cost, cur, 2)}
                  emptyText={t('尚無資料', 'No data')}
                  segments={[
                    {
                      id: 'peak',
                      label: t('尖峰', 'Peak'),
                      value: sum.peak_cost,
                      detail: formatMoney(sum.peak_cost, cur, 2),
                      color: 'var(--color-warning)',
                    },
                    ...((sum.mid_peak_cost || 0) > 0
                      ? [{
                          id: 'mid_peak',
                          label: t('半尖峰', 'Mid-Peak'),
                          value: sum.mid_peak_cost || 0,
                          detail: formatMoney(sum.mid_peak_cost || 0, cur, 2),
                          color: 'var(--color-purple)',
                        }]
                      : []),
                    {
                      id: 'off_peak',
                      label: t('離峰', 'Off-Peak'),
                      value: sum.off_peak_cost,
                      detail: formatMoney(sum.off_peak_cost, cur, 2),
                      color: 'var(--color-accent)',
                    },
                  ]}
                />

                <div className="gcc-compare-bars">
                  <div className="gcc-prop-head">
                    <span className="gcc-prop-title">{t('時間電價 vs 固定電價', 'TOU vs Flat Plan')}</span>
                    {sum.sample_count > 0 && Math.abs(touVsFlatDiff) >= 0.01 && (
                      <span className={`gcc-verdict-chip ${touVsFlatDiff > 0 ? 'is-tou' : 'is-flat'}`}>
                        {touVsFlatDiff > 0
                          ? t(`時間電價省 ${formatMoney(touVsFlatDiff, cur, 2)}`, `TOU -${formatMoney(touVsFlatDiff, cur, 2)}`)
                          : t(`固定電價省 ${formatMoney(Math.abs(touVsFlatDiff), cur, 2)}`, `Flat -${formatMoney(Math.abs(touVsFlatDiff), cur, 2)}`)}
                      </span>
                    )}
                  </div>
                  <div className={`gcc-compare-row${tariff.tariff_mode !== 'flat' ? ' is-active' : ''}`}>
                    <div className="gcc-compare-row-top">
                      <span>{t('時間電價', 'Time-of-Use')}</span>
                      <strong>{formatMoney(sum.tou_equivalent_cost, cur, 2)}</strong>
                    </div>
                    <div className="gcc-compare-track">
                      <span style={{ width: `${Math.max(4, (sum.tou_equivalent_cost / maxCompareCost) * 100)}%`, background: 'var(--color-accent)' }} />
                    </div>
                  </div>
                  <div className={`gcc-compare-row${tariff.tariff_mode === 'flat' ? ' is-active' : ''}`}>
                    <div className="gcc-compare-row-top">
                      <span>{t('固定電價', 'Flat Rate')}</span>
                      <strong>{formatMoney(sum.flat_equivalent_cost, cur, 2)}</strong>
                    </div>
                    <div className="gcc-compare-track">
                      <span style={{ width: `${Math.max(4, (sum.flat_equivalent_cost / maxCompareCost) * 100)}%`, background: 'var(--color-info)' }} />
                    </div>
                  </div>
                </div>
              </div>

              <div className="gcc-quiet-export-row">
                <a className="gcc-button gcc-button--quiet gcc-btn-sm" href={exportUrl('timeseries')} download>
                  <DownloadSimple size={14} /> {t('匯出用電紀錄 CSV', 'Usage CSV')}
                </a>
                <a className="gcc-button gcc-button--quiet gcc-btn-sm" href={exportUrl('gpu')} download>
                  <DownloadSimple size={14} /> {t('匯出顯示卡 CSV', 'GPU CSV')}
                </a>
              </div>
            </div>
          </details>
        </>
      )}

      {editingTariff && tariff && (
        <TariffSettingsDialog
          initial={tariff}
          focusCloudRates={focusCloudRates}
          onClose={() => { setEditingTariff(false); setFocusCloudRates(false); }}
          onSaved={async () => {
            setEditingTariff(false);
            setFocusCloudRates(false);
            await loadAnalytics(true);
          }}
        />
      )}
    </section>
  );
}
