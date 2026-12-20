import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  CaretDown,
  ChartBar,
  ChartLineUp,
  CheckCircle,
  CircleNotch,
  Clock,
  Cpu,
  DownloadSimple,
  Gauge,
  GearSix,
  Globe,
  Info,
  Lightning,
  Plus,
  SlidersHorizontal,
  Trash,
  WarningCircle,
  X,
} from '@phosphor-icons/react';
import {
  api,
  type EnergyAnalytics,
  type EnergyRange,
  type Node,
  type TariffMode,
  type TariffPreset,
  type TariffSetting,
  type TieredRateBracket,
  type TouSchedule,
  type TouWindow,
} from '../api';
import { useI18n } from '../i18n';
import {
  PowerCostTrendChart,
  ProportionalBar,
  formatKwh,
  formatMoney,
} from './EnergyCharts';
import { Empty, Skeleton } from './ui';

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
  const activeRangeMeta = RANGES.find(r => r.id === range) || RANGES[0];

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
      if (includeSimulated) qs.set('include_simulated', 'true');
      const res = await api<EnergyAnalytics>(`/energy/analytics?${qs.toString()}`);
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
          <button type="button" className="gcc-button" onClick={() => setEditingTariff(true)}>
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
                    {t('大約每天', 'About')} {formatMoney(sum.forecast.daily_avg_cost, cur, 0)}　{t('上限', 'Cap')} {formatMoney(sum.forecast.monthly_budget, cur, 0)}
                  </small>
                </div>
              ) : (
                <p className="gcc-kpi-sub">
                  {t('大約每天', 'About')} {formatMoney(sum.forecast.daily_avg_cost, cur, 0)}　{formatKwh(sum.forecast.projected_30d_kwh, isZh)}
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
                                  {g.avg_temperature_c !== null && `　${g.avg_temperature_c.toFixed(0)}°C`}
                                  {g.idle_pct >= 20 && `　${t('待機', 'Idle')} ${g.idle_pct.toFixed(0)}%`}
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
                                {m.hours.toFixed(1)} {t('小時', 'h')}　{m.avg_w.toFixed(0)}W
                                {m.job_count > 0 && `　${m.job_count} ${t('次推論', 'runs')}`}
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
                            <small>{t('平均', 'Avg')} {n.avg_w.toFixed(0)}W　{n.hours.toFixed(1)} {t('小時', 'h')}</small>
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
                                `累進${live.current_tier_index ? `第 ${live.current_tier_index} 級` : ''}${tariff.use_seasonal_rates ? (live.is_summer ? '（夏月）' : '（非夏月）') : ''}${sum.current_cycle_kwh != null ? `　本期累計 ${sum.current_cycle_kwh.toFixed(1)} 度` : ''}`,
                                `Tiered${live.current_tier_index ? ` #${live.current_tier_index}` : ''}${tariff.use_seasonal_rates ? (live.is_summer ? ' (Summer)' : ' (Non-Summer)') : ''}${sum.current_cycle_kwh != null ? `　${sum.current_cycle_kwh.toFixed(1)} kWh cycle` : ''}`,
                              )
                            : t(
                                `${tierLabel(live.current_tier)}時段${tariff.use_seasonal_rates ? (live.is_summer ? '（夏月）' : '（非夏月）') : ''}　每 4 秒採樣`,
                                `${tierLabel(live.current_tier)} tier${tariff.use_seasonal_rates ? (live.is_summer ? ' (Summer)' : ' (Non-Summer)') : ''}　4s sampling`,
                              )}
                        {tariff.tax_rate_pct > 0 && `　+${tariff.tax_rate_pct}% ${t('稅', 'tax')}`}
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
                        {tariff.fixed_monthly_charge > 0 && `　${t('含月基本費', 'incl. base')} ${formatMoney(tariff.fixed_monthly_charge, cur, 0)}`}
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
          onClose={() => setEditingTariff(false)}
          onSaved={async () => {
            setEditingTariff(false);
            await loadAnalytics(true);
          }}
        />
      )}
    </section>
  );
}

const CURRENCY_OPTIONS: { code: string; label: string }[] = [
  { code: 'TWD', label: 'TWD (NT$)' },
  { code: 'USD', label: 'USD ($)' },
  { code: 'EUR', label: 'EUR (€)' },
  { code: 'GBP', label: 'GBP (£)' },
  { code: 'JPY', label: 'JPY (¥)' },
  { code: 'CNY', label: 'CNY (¥)' },
  { code: 'KRW', label: 'KRW (₩)' },
  { code: 'CAD', label: 'CAD (CA$)' },
  { code: 'AUD', label: 'AUD (A$)' },
  { code: 'SGD', label: 'SGD (S$)' },
  { code: 'HKD', label: 'HKD (HK$)' },
  { code: 'CHF', label: 'CHF' },
  { code: 'INR', label: 'INR (₹)' },
  { code: 'MYR', label: 'MYR (RM)' },
  { code: 'THB', label: 'THB (฿)' },
  { code: 'VND', label: 'VND (₫)' },
];

const EMPTY_SCHEDULE: TouSchedule = { weekday: [], saturday: [], sunday: [] };

const DEFAULT_TIERS: TieredRateBracket[] = [
  { up_to_kwh: 120, rate: 1.68, non_summer_rate: 1.68 },
  { up_to_kwh: 330, rate: 2.45, non_summer_rate: 2.16 },
  { up_to_kwh: 500, rate: 3.7, non_summer_rate: 3.03 },
  { up_to_kwh: 700, rate: 5.04, non_summer_rate: 4.14 },
  { up_to_kwh: 1000, rate: 6.24, non_summer_rate: 5.07 },
  { up_to_kwh: null, rate: 8.46, non_summer_rate: 6.63 },
];

function cloneSchedule(src?: TouSchedule | null): TouSchedule {
  if (!src) return { weekday: [], saturday: [], sunday: [] };
  return {
    weekday: (src.weekday || []).map(w => ({ ...w })),
    saturday: (src.saturday || []).map(w => ({ ...w })),
    sunday: (src.sunday || []).map(w => ({ ...w })),
  };
}

function getBrowserTzOffsetHours(): number {
  const offset = -new Date().getTimezoneOffset() / 60;
  return Math.round(offset * 2) / 2;
}

function formatUtcOffset(hours: number): string {
  const sign = hours >= 0 ? '+' : '';
  return `UTC${sign}${hours}`;
}

function hourTierForWindows(hour: number, windows: TouWindow[]): 'peak' | 'mid_peak' | 'off_peak' {
  const rank = { off_peak: 0, mid_peak: 1, peak: 2 };
  let best: 'peak' | 'mid_peak' | 'off_peak' = 'off_peak';
  for (const w of windows) {
    const inside = w.start < w.end ? (hour >= w.start && hour < w.end) : (w.start !== w.end && (hour >= w.start || hour < w.end));
    if (inside && rank[w.tier] > rank[best]) best = w.tier;
  }
  return best;
}

function TouDayStrip({ windows }: { windows: TouWindow[] }) {
  const { t } = useI18n();
  return (
    <div className="gcc-tou-strip" aria-label={t('24 小時時段預覽', '24h schedule preview')}>
      {Array.from({ length: 24 }, (_, h) => {
        const tier = hourTierForWindows(h, windows);
        const label = tier === 'peak' ? t('尖峰', 'Peak') : tier === 'mid_peak' ? t('半尖峰', 'Mid-Peak') : t('離峰', 'Off-Peak');
        return (
          <span
            key={h}
            className={`is-${tier}`}
            title={`${String(h).padStart(2, '0')}:00–${String(h + 1).padStart(2, '0')}:00　${label}`}
          />
        );
      })}
    </div>
  );
}

function TouScheduleEditor({
  title,
  schedule,
  onChange,
}: {
  title?: string;
  schedule: TouSchedule;
  onChange: (next: TouSchedule) => void;
}) {
  const { t } = useI18n();
  const [dayTab, setDayTab] = useState<'weekday' | 'saturday' | 'sunday'>('weekday');
  const windows = schedule[dayTab] || [];

  const updateWindows = (nextWindows: TouWindow[]) => {
    onChange({ ...schedule, [dayTab]: nextWindows });
  };

  return (
    <div className="gcc-tariff-subcard">
      {title && <div className="gcc-tariff-subcard-title">{title}</div>}
      <div className="gcc-tariff-subcard-head">
        <div className="gcc-chart-mode-switch" role="tablist">
          {([
            ['weekday', t('平日 (一–五)', 'Weekdays')],
            ['saturday', t('週六', 'Saturday')],
            ['sunday', t('週日', 'Sunday')],
          ] as const).map(([key, label]) => (
            <button
              key={key}
              type="button"
              role="tab"
              aria-selected={dayTab === key}
              className={dayTab === key ? 'is-active' : ''}
              onClick={() => setDayTab(key)}
            >
              {label}
            </button>
          ))}
        </div>
        <button
          type="button"
          className="gcc-button gcc-button--quiet gcc-btn-sm"
          onClick={() => updateWindows([...windows, { start: 16, end: 22, tier: 'peak' }])}
        >
          <Plus size={13} />
          {t('新增時段', 'Add Window')}
        </button>
      </div>

      <TouDayStrip windows={windows} />
      <div className="gcc-tou-strip-ticks">
        <span>00:00</span><span>06:00</span><span>12:00</span><span>18:00</span><span>24:00</span>
      </div>

      {windows.length === 0 ? (
        <p className="gcc-tariff-empty-note">{t('未設定時段：全天自動以離峰計費。', 'No windows configured: all 24 hours are billed as Off-Peak.')}</p>
      ) : (
        <div className="gcc-tariff-rows">
          {windows.map((w, idx) => (
            <div key={idx} className="gcc-tariff-window-row">
              <label>
                <span>{t('開始', 'Start')}</span>
                <input
                  type="number"
                  min={0}
                  max={23}
                  value={w.start}
                  onChange={e => {
                    const next = [...windows];
                    next[idx] = { ...w, start: Math.max(0, Math.min(23, Number(e.target.value))) };
                    updateWindows(next);
                  }}
                />
              </label>
              <label>
                <span>{t('結束', 'End')}</span>
                <input
                  type="number"
                  min={1}
                  max={24}
                  value={w.end}
                  onChange={e => {
                    const next = [...windows];
                    next[idx] = { ...w, end: Math.max(1, Math.min(24, Number(e.target.value))) };
                    updateWindows(next);
                  }}
                />
              </label>
              <label>
                <span>{t('時段等級', 'Tier')}</span>
                <select
                  value={w.tier}
                  onChange={e => {
                    const next = [...windows];
                    next[idx] = { ...w, tier: e.target.value as TouWindow['tier'] };
                    updateWindows(next);
                  }}
                >
                  <option value="peak">{t('尖峰 (Peak)', 'Peak')}</option>
                  <option value="mid_peak">{t('半尖峰 (Mid-Peak)', 'Mid-Peak')}</option>
                  <option value="off_peak">{t('離峰 (Off-Peak)', 'Off-Peak')}</option>
                </select>
              </label>
              <button
                type="button"
                className="gcc-icon-button gcc-icon-danger"
                aria-label={t('刪除時段', 'Remove window')}
                onClick={() => updateWindows(windows.filter((_, i) => i !== idx))}
              >
                <Trash size={15} />
              </button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function TariffSettingsDialog({
  initial,
  onClose,
  onSaved,
}: {
  initial: TariffSetting;
  onClose: () => void;
  onSaved: () => Promise<void>;
}) {
  const { t, isZh } = useI18n();
  const ref = useRef<HTMLDialogElement>(null);
  const browserTz = useMemo(() => getBrowserTzOffsetHours(), []);

  const [form, setForm] = useState<TariffSetting>(() => ({
    ...initial,
    use_seasonal_rates: initial.use_seasonal_rates ?? (initial.tariff_mode === 'tou_tw'),
    mid_peak_rate: initial.mid_peak_rate ?? initial.peak_rate,
    non_summer_mid_peak_rate: initial.non_summer_mid_peak_rate ?? initial.non_summer_peak_rate,
    tou_schedule: cloneSchedule(initial.tou_schedule),
    non_summer_tou_schedule: initial.non_summer_tou_schedule ? cloneSchedule(initial.non_summer_tou_schedule) : null,
    billing_cycle_months: initial.billing_cycle_months === 2 ? 2 : 1,
    tiered_baseline_kwh: initial.tiered_baseline_kwh ?? 0,
    tiered_rates: (initial.tiered_rates && initial.tiered_rates.length > 0)
      ? initial.tiered_rates.map(r => ({ ...r }))
      : DEFAULT_TIERS.map(r => ({ ...r })),
    fixed_monthly_charge: initial.fixed_monthly_charge ?? 0,
    tax_rate_pct: initial.tax_rate_pct ?? 0,
    summer_months: [...(initial.summer_months || [6, 7, 8, 9])],
  }));
  const [presets, setPresets] = useState<TariffPreset[]>([]);
  const [selectedPreset, setSelectedPreset] = useState('');
  const [syncTzOnPreset, setSyncTzOnPreset] = useState(true);
  const [customCurrency, setCustomCurrency] = useState(
    !CURRENCY_OPTIONS.some(c => c.code === initial.currency)
  );
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    const d = ref.current;
    d?.showModal();
    return () => d?.close();
  }, []);

  useEffect(() => {
    let active = true;
    api<{ presets: TariffPreset[] }>('/energy/presets')
      .then(res => {
        if (active && Array.isArray(res.presets)) setPresets(res.presets);
      })
      .catch(() => {});
    return () => { active = false; };
  }, []);

  const applyPreset = (preset: TariffPreset) => {
    setSelectedPreset(preset.id);
    const s = preset.settings;
    setForm(f => {
      const next: TariffSetting = {
        ...f,
        ...s,
        tou_schedule: s.tou_schedule ? cloneSchedule(s.tou_schedule) : f.tou_schedule,
        non_summer_tou_schedule:
          s.non_summer_tou_schedule !== undefined
            ? (s.non_summer_tou_schedule ? cloneSchedule(s.non_summer_tou_schedule) : null)
            : f.non_summer_tou_schedule,
        tiered_rates: s.tiered_rates ? s.tiered_rates.map(r => ({ ...r })) : f.tiered_rates,
        summer_months: s.summer_months ? [...s.summer_months] : f.summer_months,
      };
      if (syncTzOnPreset) {
        next.timezone_offset_hours = browserTz;
      } else if (s.timezone_offset_hours === undefined) {
        next.timezone_offset_hours = browserTz;
      }
      return next;
    });
    if (s.currency) {
      setCustomCurrency(!CURRENCY_OPTIONS.some(c => c.code === s.currency));
    }
  };

  const toggleSummerMonth = (month: number) => {
    setForm(f => {
      const exists = f.summer_months.includes(month);
      const next = exists
        ? f.summer_months.filter(m => m !== month)
        : [...f.summer_months, month].sort((a, b) => a - b);
      return { ...f, summer_months: next };
    });
  };

  const updateTierRow = (idx: number, patch: Partial<TieredRateBracket>) => {
    setForm(f => {
      const next = f.tiered_rates.map((r, i) => (i === idx ? { ...r, ...patch } : r));
      return { ...f, tiered_rates: next };
    });
  };

  const addTierRow = () => {
    setForm(f => {
      const bounded = f.tiered_rates.filter(r => r.up_to_kwh !== null);
      const unbounded = f.tiered_rates.find(r => r.up_to_kwh === null);
      const lastCap = bounded.length ? Number(bounded[bounded.length - 1].up_to_kwh || 100) : 0;
      const lastRate = bounded.length ? bounded[bounded.length - 1].rate : f.flat_rate;
      const newRow: TieredRateBracket = {
        up_to_kwh: lastCap + 200,
        rate: Number((lastRate * 1.15).toFixed(2)),
        non_summer_rate: Number((lastRate * 1.05).toFixed(2)),
      };
      const next = [...bounded, newRow, ...(unbounded ? [unbounded] : [])];
      return { ...f, tiered_rates: next };
    });
  };

  const removeTierRow = (idx: number) => {
    setForm(f => {
      if (f.tiered_rates.length <= 1) return f;
      return { ...f, tiered_rates: f.tiered_rates.filter((_, i) => i !== idx) };
    });
  };

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError('');
    try {
      const payload = {
        currency: form.currency.trim().toUpperCase(),
        tariff_mode: form.tariff_mode,
        use_seasonal_rates: Boolean(form.use_seasonal_rates),
        flat_rate: Number(form.flat_rate),
        peak_rate: Number(form.peak_rate),
        mid_peak_rate: Number(form.mid_peak_rate),
        off_peak_rate: Number(form.off_peak_rate),
        non_summer_peak_rate: Number(form.non_summer_peak_rate),
        non_summer_mid_peak_rate: Number(form.non_summer_mid_peak_rate),
        non_summer_off_peak_rate: Number(form.non_summer_off_peak_rate),
        peak_start_hour: Number(form.peak_start_hour),
        peak_end_hour: Number(form.peak_end_hour),
        weekend_off_peak: Boolean(form.weekend_off_peak),
        tou_schedule: form.tou_schedule,
        non_summer_tou_schedule: form.non_summer_tou_schedule,
        billing_cycle_months: form.billing_cycle_months,
        tiered_baseline_kwh: Number(form.tiered_baseline_kwh || 0),
        tiered_rates: form.tiered_rates.map(r => ({
          up_to_kwh: r.up_to_kwh === null || String(r.up_to_kwh) === '' ? null : Number(r.up_to_kwh),
          rate: Number(r.rate),
          non_summer_rate: r.non_summer_rate == null || String(r.non_summer_rate) === '' ? Number(r.rate) : Number(r.non_summer_rate),
        })),
        fixed_monthly_charge: Number(form.fixed_monthly_charge || 0),
        tax_rate_pct: Number(form.tax_rate_pct || 0),
        summer_months: form.summer_months,
        timezone_offset_hours: Number(form.timezone_offset_hours),
        pue_factor: Number(form.pue_factor),
        base_host_watts: Number(form.base_host_watts),
        co2_kg_per_kwh: Number(form.co2_kg_per_kwh),
        monthly_budget: form.monthly_budget != null && String(form.monthly_budget) !== '' ? Number(form.monthly_budget) : null,
      };
      await api('/energy/tariff', 'PUT', payload);
      await onSaved();
    } catch (err) {
      setError(err instanceof Error ? err.message : t('儲存失敗', 'Failed to save'));
      setBusy(false);
    }
  };

  const isTwoTierTou = form.tariff_mode === 'tou_tw' || form.tariff_mode === 'tou_custom';
  const isThreeTierTou = form.tariff_mode === 'tou_3tier';
  const isTiered = form.tariff_mode === 'tiered';
  const supportsSeasonal = form.tariff_mode !== 'flat';
  const activePresetObj = presets.find(p => p.id === selectedPreset);

  return (
    <dialog ref={ref} className="gcc-dialog gcc-create-dialog is-wide" aria-labelledby="tariff-title" onCancel={e => { if (busy) e.preventDefault(); else onClose(); }}>
      <form onSubmit={e => void submit(e)}>
        <div className="gcc-dialog-head">
          <span><GearSix size={17} />{t('電價與計費方式設定', 'Electricity Tariff & Billing')}</span>
          <button type="button" className="gcc-icon-button" aria-label={t('關閉', 'Close')} onClick={onClose} disabled={busy}><X size={20} /></button>
        </div>
        <div className="gcc-create-body">
          <h2 id="tariff-title">{t('自訂你的電費計價方式', 'Configure Your Electricity Tariff')}</h2>

          {/* Regional Preset Picker */}
          <div className="gcc-preset-box">
            <div className="gcc-preset-box-head">
              <span><Globe size={14} />{t('快速套用地區電價範本', 'Regional Tariff Presets')}</span>
              <label className="gcc-preset-tz-opt">
                <input
                  type="checkbox"
                  checked={syncTzOnPreset}
                  onChange={e => setSyncTzOnPreset(e.target.checked)}
                />
                <span>{t(`套用時同步本機時區 (${formatUtcOffset(browserTz)})`, `Sync browser TZ (${formatUtcOffset(browserTz)})`)}</span>
              </label>
            </div>
            <div className="gcc-preset-picker-row">
              <select
                value={selectedPreset}
                onChange={e => {
                  const found = presets.find(p => p.id === e.target.value);
                  if (found) applyPreset(found);
                }}
              >
                <option value="">{t('— 選擇各國／台灣常用電價範本一鍵填入 —', '— Select a regional preset to populate rates —')}</option>
                {presets.map(p => (
                  <option key={p.id} value={p.id}>
                    {isZh ? p.name_zh : p.name_en}
                  </option>
                ))}
              </select>
            </div>
            {activePresetObj && (
              <p className="gcc-preset-desc">{isZh ? activePresetObj.description_zh : activePresetObj.description_en}</p>
            )}
          </div>

          {/* Core Plan & Currency */}
          <div className="gcc-form-grid">
            <label className="gcc-field">
              <span>{t('計費方式', 'Pricing Model')}</span>
              <select
                value={form.tariff_mode}
                onChange={e => {
                  const nextMode = e.target.value as TariffMode;
                  setForm(f => ({
                    ...f,
                    tariff_mode: nextMode,
                    use_seasonal_rates: nextMode === 'tou_tw' ? true : nextMode === 'flat' ? false : f.use_seasonal_rates,
                  }));
                }}
              >
                <option value="flat">{t('固定單一電價 (Flat Rate)', 'Flat Rate (Single Price)')}</option>
                <option value="tiered">{t('累進級距電價 (Tiered / Progressive)', 'Progressive Tiered (Block Rate)')}</option>
                <option value="tou_tw">{t('二段式時間電價（台電標準 / 季節）', '2-Tier Seasonal TOU (Taipower)')}</option>
                <option value="tou_custom">{t('自訂二段式尖離峰 (Custom 2-Tier TOU)', 'Custom 2-Tier TOU')}</option>
                <option value="tou_3tier">{t('三段式多時段電價 (Peak / Mid / Off-Peak)', '3-Tier Multi-Window TOU')}</option>
              </select>
            </label>

            <label className="gcc-field">
              <span>{t('幣別', 'Currency')}</span>
              {customCurrency ? (
                <div className="gcc-inline-input-row">
                  <input
                    type="text"
                    maxLength={3}
                    value={form.currency}
                    placeholder="USD"
                    onChange={e => setForm({ ...form, currency: e.target.value.toUpperCase() })}
                    required
                  />
                  <button type="button" className="gcc-button gcc-btn-sm" onClick={() => { setCustomCurrency(false); if (!CURRENCY_OPTIONS.some(c => c.code === form.currency)) setForm({ ...form, currency: 'USD' }); }}>
                    {t('清單', 'List')}
                  </button>
                </div>
              ) : (
                <select
                  value={CURRENCY_OPTIONS.some(c => c.code === form.currency) ? form.currency : '__custom__'}
                  onChange={e => {
                    if (e.target.value === '__custom__') {
                      setCustomCurrency(true);
                    } else {
                      setForm({ ...form, currency: e.target.value });
                    }
                  }}
                >
                  {CURRENCY_OPTIONS.map(c => (
                    <option key={c.code} value={c.code}>{c.label}</option>
                  ))}
                  <option value="__custom__">{t('其他 ISO 3 碼幣別…', 'Other ISO 3-letter code…')}</option>
                </select>
              )}
            </label>
          </div>

          {/* Flat Rate Section */}
          {form.tariff_mode === 'flat' && (
            <div className="gcc-form-grid">
              <label className="gcc-field">
                <span>{t('每度固定電價', 'Flat Rate')} <small>{form.currency}/{t('度', 'kWh')}</small></span>
                <input type="number" step="0.001" min={0} max={1000} value={form.flat_rate} onChange={e => setForm({ ...form, flat_rate: Number(e.target.value) })} required />
              </label>
              <label className="gcc-field">
                <span>{t('每月電費預算（選填）', 'Monthly Budget (Optional)')} <small>{form.currency}</small></span>
                <input type="number" step="10" min={0} value={form.monthly_budget ?? ''} placeholder={t('例如 3000', 'e.g. 100')} onChange={e => setForm({ ...form, monthly_budget: e.target.value === '' ? null : Number(e.target.value) })} />
              </label>
            </div>
          )}

          {/* Seasonal Toggle & Summer Month Picker (for Tiered / TOU modes) */}
          {supportsSeasonal && (
            <div className="gcc-tariff-seasonal-box">
              <label className="gcc-energy-checkbox">
                <input
                  type="checkbox"
                  checked={form.use_seasonal_rates}
                  onChange={e => setForm({ ...form, use_seasonal_rates: e.target.checked })}
                />
                <span>{t('區分夏月與非夏月電價', 'Separate Summer & Non-Summer rates')}</span>
              </label>
              {form.use_seasonal_rates && (
                <div className="gcc-month-picker">
                  <small>{t('夏月月份（點選切換）：', 'Summer months:')}</small>
                  <div className="gcc-month-chips">
                    {[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12].map(m => {
                      const active = form.summer_months.includes(m);
                      return (
                        <button
                          key={m}
                          type="button"
                          className={`gcc-month-chip${active ? ' is-active' : ''}`}
                          aria-pressed={active}
                          onClick={() => toggleSummerMonth(m)}
                        >
                          {isZh ? `${m}月` : ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'][m - 1]}
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Progressive Tiered Mode */}
          {isTiered && (
            <div className="gcc-tariff-section">
              <div className="gcc-form-grid">
                <label className="gcc-field">
                  <span>{t('計費週期', 'Billing Cycle')}</span>
                  <select
                    value={form.billing_cycle_months}
                    onChange={e => setForm({ ...form, billing_cycle_months: Number(e.target.value) as 1 | 2 })}
                  >
                    <option value={1}>{t('單月計費（每月重置級距）', 'Monthly (resets every month)')}</option>
                    <option value={2}>{t('雙月計費（級距度數 × 2，如台電）', 'Bi-monthly (thresholds × 2, e.g. Taipower)')}</option>
                  </select>
                </label>
                <label className="gcc-field">
                  <span>{t('其他家電基準度數（選填）', 'Household Baseline kWh/mo')} <small>{t('度/月', 'kWh/mo')}</small></span>
                  <input
                    type="number"
                    step="10"
                    min={0}
                    max={100000}
                    value={form.tiered_baseline_kwh}
                    onChange={e => setForm({ ...form, tiered_baseline_kwh: Number(e.target.value) })}
                  />
                </label>
              </div>

              <div className="gcc-tariff-subcard">
                <div className="gcc-tariff-subcard-head">
                  <span className="gcc-tariff-subcard-title">{t('累進級距費率表（每月度數上限）', 'Progressive Brackets (Monthly kWh Cap)')}</span>
                  <button type="button" className="gcc-button gcc-button--quiet gcc-btn-sm" onClick={addTierRow}>
                    <Plus size={13} />
                    {t('新增級距', 'Add Tier')}
                  </button>
                </div>
                <div className="gcc-tier-table-head">
                  <span>{t('每月上限度數（留空＝以上）', 'Monthly Cap (blank = ∞)')}</span>
                  <span>{form.use_seasonal_rates ? t('夏月單價', 'Summer Rate') : t('單價', 'Rate')} <small>{form.currency}</small></span>
                  {form.use_seasonal_rates && <span>{t('非夏月單價', 'Non-Summer')} <small>{form.currency}</small></span>}
                  <span />
                </div>
                <div className="gcc-tariff-rows">
                  {form.tiered_rates.map((row, idx) => (
                    <div key={idx} className={`gcc-tier-row${form.use_seasonal_rates ? ' has-seasonal' : ''}`}>
                      <input
                        type="number"
                        step="1"
                        min={1}
                        placeholder={t('無上限 (∞)', 'No cap (∞)')}
                        value={row.up_to_kwh ?? ''}
                        onChange={e => updateTierRow(idx, { up_to_kwh: e.target.value === '' ? null : Number(e.target.value) })}
                      />
                      <input
                        type="number"
                        step="0.001"
                        min={0}
                        value={row.rate}
                        onChange={e => updateTierRow(idx, { rate: Number(e.target.value) })}
                        required
                      />
                      {form.use_seasonal_rates && (
                        <input
                          type="number"
                          step="0.001"
                          min={0}
                          value={row.non_summer_rate ?? row.rate}
                          onChange={e => updateTierRow(idx, { non_summer_rate: Number(e.target.value) })}
                          required
                        />
                      )}
                      <button
                        type="button"
                        className="gcc-icon-button gcc-icon-danger"
                        aria-label={t('刪除級距', 'Remove tier')}
                        disabled={form.tiered_rates.length <= 1}
                        onClick={() => removeTierRow(idx)}
                      >
                        <Trash size={15} />
                      </button>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}

          {/* 2-Tier TOU Mode */}
          {isTwoTierTou && (
            <div className="gcc-tariff-section">
              <div className="gcc-form-grid">
                <label className="gcc-field">
                  <span>{form.use_seasonal_rates ? t('夏月尖峰', 'Summer Peak') : t('尖峰電價', 'Peak Rate')} <small>{form.currency}/{t('度', 'kWh')}</small></span>
                  <input type="number" step="0.001" min={0} value={form.peak_rate} onChange={e => setForm({ ...form, peak_rate: Number(e.target.value) })} required />
                </label>
                <label className="gcc-field">
                  <span>{form.use_seasonal_rates ? t('夏月離峰', 'Summer Off-Peak') : t('離峰電價', 'Off-Peak Rate')} <small>{form.currency}/{t('度', 'kWh')}</small></span>
                  <input type="number" step="0.001" min={0} value={form.off_peak_rate} onChange={e => setForm({ ...form, off_peak_rate: Number(e.target.value) })} required />
                </label>
              </div>
              {form.use_seasonal_rates && (
                <div className="gcc-form-grid">
                  <label className="gcc-field">
                    <span>{t('非夏月尖峰', 'Non-Summer Peak')} <small>{form.currency}/{t('度', 'kWh')}</small></span>
                    <input type="number" step="0.001" min={0} value={form.non_summer_peak_rate} onChange={e => setForm({ ...form, non_summer_peak_rate: Number(e.target.value) })} required />
                  </label>
                  <label className="gcc-field">
                    <span>{t('非夏月離峰', 'Non-Summer Off-Peak')} <small>{form.currency}/{t('度', 'kWh')}</small></span>
                    <input type="number" step="0.001" min={0} value={form.non_summer_off_peak_rate} onChange={e => setForm({ ...form, non_summer_off_peak_rate: Number(e.target.value) })} required />
                  </label>
                </div>
              )}
              <div className="gcc-form-grid">
                <label className="gcc-field">
                  <span>{t('尖峰開始（時）', 'Peak Start Hour')}</span>
                  <input type="number" min={0} max={23} value={form.peak_start_hour} onChange={e => setForm({ ...form, peak_start_hour: Number(e.target.value) })} required />
                </label>
                <label className="gcc-field">
                  <span>{t('尖峰結束（時）', 'Peak End Hour')}</span>
                  <input type="number" min={1} max={24} value={form.peak_end_hour} onChange={e => setForm({ ...form, peak_end_hour: Number(e.target.value) })} required />
                </label>
              </div>
              <label className="gcc-energy-checkbox">
                <input type="checkbox" checked={form.weekend_off_peak} onChange={e => setForm({ ...form, weekend_off_peak: e.target.checked })} />
                <span>{t('週末全天算離峰', 'All-day off-peak on weekends')}</span>
              </label>
            </div>
          )}

          {/* 3-Tier Multi-Window TOU Mode */}
          {isThreeTierTou && (
            <div className="gcc-tariff-section">
              <div className="gcc-form-grid gcc-form-grid--3">
                <label className="gcc-field">
                  <span>{form.use_seasonal_rates ? t('夏月尖峰', 'Summer Peak') : t('尖峰', 'Peak')}</span>
                  <input type="number" step="0.001" min={0} value={form.peak_rate} onChange={e => setForm({ ...form, peak_rate: Number(e.target.value) })} required />
                </label>
                <label className="gcc-field">
                  <span>{form.use_seasonal_rates ? t('夏月半尖峰', 'Summer Mid-Peak') : t('半尖峰', 'Mid-Peak')}</span>
                  <input type="number" step="0.001" min={0} value={form.mid_peak_rate} onChange={e => setForm({ ...form, mid_peak_rate: Number(e.target.value) })} required />
                </label>
                <label className="gcc-field">
                  <span>{form.use_seasonal_rates ? t('夏月離峰', 'Summer Off-Peak') : t('離峰', 'Off-Peak')}</span>
                  <input type="number" step="0.001" min={0} value={form.off_peak_rate} onChange={e => setForm({ ...form, off_peak_rate: Number(e.target.value) })} required />
                </label>
              </div>
              {form.use_seasonal_rates && (
                <div className="gcc-form-grid gcc-form-grid--3">
                  <label className="gcc-field">
                    <span>{t('非夏月尖峰', 'Non-Summer Peak')}</span>
                    <input type="number" step="0.001" min={0} value={form.non_summer_peak_rate} onChange={e => setForm({ ...form, non_summer_peak_rate: Number(e.target.value) })} required />
                  </label>
                  <label className="gcc-field">
                    <span>{t('非夏月半尖峰', 'Non-Summer Mid')}</span>
                    <input type="number" step="0.001" min={0} value={form.non_summer_mid_peak_rate} onChange={e => setForm({ ...form, non_summer_mid_peak_rate: Number(e.target.value) })} required />
                  </label>
                  <label className="gcc-field">
                    <span>{t('非夏月離峰', 'Non-Summer Off')}</span>
                    <input type="number" step="0.001" min={0} value={form.non_summer_off_peak_rate} onChange={e => setForm({ ...form, non_summer_off_peak_rate: Number(e.target.value) })} required />
                  </label>
                </div>
              )}

              <TouScheduleEditor
                title={form.use_seasonal_rates ? t('夏月時段表（未設定時段自動為離峰）', 'Summer Schedule (unlisted hours = Off-Peak)') : t('每日時段表（未設定時段自動為離峰）', 'Daily Schedule (unlisted hours = Off-Peak)')}
                schedule={form.tou_schedule}
                onChange={next => setForm({ ...form, tou_schedule: next })}
              />

              {form.use_seasonal_rates && (
                <>
                  <label className="gcc-energy-checkbox">
                    <input
                      type="checkbox"
                      checked={form.non_summer_tou_schedule !== null}
                      onChange={e =>
                        setForm({
                          ...form,
                          non_summer_tou_schedule: e.target.checked
                            ? cloneSchedule(form.tou_schedule || EMPTY_SCHEDULE)
                            : null,
                        })
                      }
                    />
                    <span>{t('非夏月使用不同時段表（如台電三段式非夏月時段）', 'Use a separate schedule for Non-Summer months')}</span>
                  </label>
                  {form.non_summer_tou_schedule !== null && (
                    <TouScheduleEditor
                      title={t('非夏月時段表', 'Non-Summer Schedule')}
                      schedule={form.non_summer_tou_schedule}
                      onChange={next => setForm({ ...form, non_summer_tou_schedule: next })}
                    />
                  )}
                </>
              )}
            </div>
          )}

          {/* Billing Extras: Fixed Charge, Tax, Budget, Timezone */}
          <div className="gcc-dialog-section-label">{t('基本費、稅率與時區', 'Standing Charge, Tax & Timezone')}</div>
          <div className="gcc-form-grid">
            <label className="gcc-field">
              <span>{t('固定月基本費', 'Fixed Monthly Charge')} <small>{form.currency}/{t('月', 'mo')}</small></span>
              <input type="number" step="0.5" min={0} max={1000000} value={form.fixed_monthly_charge} onChange={e => setForm({ ...form, fixed_monthly_charge: Number(e.target.value) })} />
            </label>
            <label className="gcc-field">
              <span>{t('稅率 / 附加費 (VAT)', 'Tax / Surcharge')} <small>%</small></span>
              <input type="number" step="0.1" min={0} max={100} value={form.tax_rate_pct} onChange={e => setForm({ ...form, tax_rate_pct: Number(e.target.value) })} />
            </label>
          </div>
          <div className="gcc-form-grid">
            {form.tariff_mode !== 'flat' && (
              <label className="gcc-field">
                <span>{t('每月電費預算（選填）', 'Monthly Budget (Optional)')} <small>{form.currency}</small></span>
                <input type="number" step="10" min={0} value={form.monthly_budget ?? ''} placeholder={t('例如 3000', 'e.g. 100')} onChange={e => setForm({ ...form, monthly_budget: e.target.value === '' ? null : Number(e.target.value) })} />
              </label>
            )}
            <label className="gcc-field">
              <span>{t('計費時區 (UTC±)', 'Billing Timezone')}</span>
              <div className="gcc-inline-input-row">
                <input type="number" step="0.5" min={-12} max={14} value={form.timezone_offset_hours} onChange={e => setForm({ ...form, timezone_offset_hours: Number(e.target.value) })} required />
                <button
                  type="button"
                  className="gcc-button gcc-btn-sm"
                  title={t('帶入目前瀏覽器時區', 'Sync with browser timezone')}
                  onClick={() => setForm({ ...form, timezone_offset_hours: browserTz })}
                >
                  <Clock size={13} />
                  {formatUtcOffset(browserTz)}
                </button>
              </div>
            </label>
          </div>

          <details className="gcc-disclosure" style={{ marginTop: 12 }}>
            <summary>{t('進階：主機基礎功耗、電源損耗與對照固定電價', 'Advanced: Host Overhead, PSU & Comparison Rate')}</summary>
            <div style={{ paddingTop: 10 }}>
              <div className="gcc-form-grid">
                <label className="gcc-field">
                  <span>{t('主機基礎瓦數（不含 GPU）', 'Base Host Watts')} <small>W</small></span>
                  <input type="number" step="5" min={0} max={5000} value={form.base_host_watts} onChange={e => setForm({ ...form, base_host_watts: Number(e.target.value) })} required />
                </label>
                <label className="gcc-field">
                  <span>{t('電源損耗係數 (PUE)', 'PSU Factor')}</span>
                  <input type="number" step="0.01" min={1} max={3} value={form.pue_factor} onChange={e => setForm({ ...form, pue_factor: Number(e.target.value) })} required />
                </label>
              </div>
              <div className="gcc-form-grid">
                <label className="gcc-field">
                  <span>{t('排碳係數', 'CO₂ kg/kWh')}</span>
                  <input type="number" step="0.001" min={0} max={5} value={form.co2_kg_per_kwh} onChange={e => setForm({ ...form, co2_kg_per_kwh: Number(e.target.value) })} required />
                </label>
                {form.tariff_mode !== 'flat' && (
                  <label className="gcc-field">
                    <span>{t('對照用固定電價', 'Reference Flat Rate')} <small>{form.currency}/{t('度', 'kWh')}</small></span>
                    <input type="number" step="0.001" min={0} max={1000} value={form.flat_rate} onChange={e => setForm({ ...form, flat_rate: Number(e.target.value) })} required />
                  </label>
                )}
              </div>
            </div>
          </details>

          {error && <div className="gcc-alert" role="alert"><WarningCircle size={18} /><p>{error}</p></div>}
        </div>
        <div className="gcc-create-actions">
          <span />
          <div>
            <button type="button" className="gcc-button" onClick={onClose} disabled={busy}>{t('取消', 'Cancel')}</button>
            <button type="submit" className="gcc-button gcc-button--primary" disabled={busy}>
              {busy ? <CircleNotch size={16} className="gcc-spin" /> : <CheckCircle size={16} />}
              {t('儲存', 'Save')}
            </button>
          </div>
        </div>
      </form>
    </dialog>
  );
}
