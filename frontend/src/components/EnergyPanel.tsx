import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  CaretDown,
  ChartBar,
  ChartLineUp,
  CheckCircle,
  CircleNotch,
  Cpu,
  DownloadSimple,
  Gauge,
  GearSix,
  Info,
  Lightning,
  SlidersHorizontal,
  WarningCircle,
  X,
} from '@phosphor-icons/react';
import {
  api,
  type CurrencyCode,
  type EnergyAnalytics,
  type EnergyRange,
  type Node,
  type TariffMode,
  type TariffSetting,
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

  const hasDemoNodes = nodes.some(n => n.mode === 'demo' || n.metrics?.simulated);
  const activeRangeMeta = RANGES.find(r => r.id === range) || RANGES[0];

  const loadAnalytics = useCallback(async () => {
    if (loadingRef.current) return;
    loadingRef.current = true;
    try {
      const qs = new URLSearchParams({ range });
      if (nodeFilter) qs.set('node_id', nodeFilter);
      if (includeSimulated) qs.set('include_simulated', 'true');
      const res = await api<EnergyAnalytics>(`/energy/analytics?${qs.toString()}`);
      setAnalytics(res);
      setError('');
    } catch (e) {
      setError(e instanceof Error ? e.message : t('無法載入電費資料', 'Failed to load energy data'));
    } finally {
      loadingRef.current = false;
    }
  }, [range, nodeFilter, includeSimulated, t]);

  useEffect(() => {
    void loadAnalytics();
    const id = setInterval(() => void loadAnalytics(), 5000);
    return () => clearInterval(id);
  }, [loadAnalytics]);

  const exportUrl = (target: 'timeseries' | 'gpu') => {
    const qs = new URLSearchParams({ target, range });
    if (nodeFilter) qs.set('node_id', nodeFilter);
    if (includeSimulated) qs.set('include_simulated', 'true');
    return `/api/energy/export?${qs.toString()}`;
  };

  const tierLabel = (tier: string) => {
    if (tier === 'peak') return t('尖峰', 'Peak');
    if (tier === 'off_peak') return t('離峰', 'Off-Peak');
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
          <button type="button" className="gcc-button gcc-button--quiet" onClick={() => void loadAnalytics()}>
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
                  {tierLabel(live.current_tier)} {live.current_rate.toFixed(2)} {isZh ? '元/度' : `${cur}/kWh`}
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
                          : t(`${tierLabel(live.current_tier)}時段（每 4 秒採樣計費）`, `${tierLabel(live.current_tier)} tier (4s sampling)`)}
                      </small>
                    </div>
                    <strong>{live.current_rate.toFixed(2)} {isZh ? '元/度' : `${cur}/kWh`}</strong>
                  </div>

                  <div className="gcc-calc-row">
                    <div>
                      <span>{t('3. 每小時花費', '3. Hourly Cost')}</span>
                      <small>{liveKwhPerHour.toFixed(3)} {t('度', 'kWh')} × {live.current_rate.toFixed(2)}</small>
                    </div>
                    <strong>{formatMoney(live.cost_per_hour, cur, 2)}/{t('時', 'h')}</strong>
                  </div>

                  <div className="gcc-calc-row is-accent">
                    <div>
                      <span>{t('4. 預估月電費', '4. Monthly Est.')}</span>
                      <small>{t('目前日均', 'Daily avg')} {formatMoney(sum.forecast.daily_avg_cost, cur, 1)} × 30 {t('天', 'days')}</small>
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
                  title={t('尖峰 / 離峰電費', 'Peak / Off-Peak')}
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
            await loadAnalytics();
          }}
        />
      )}
    </section>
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
  const { t } = useI18n();
  const ref = useRef<HTMLDialogElement>(null);
  const [form, setForm] = useState<TariffSetting>({ ...initial });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    const d = ref.current;
    d?.showModal();
    return () => d?.close();
  }, []);

  const applyPreset = (preset: 'tw_tou' | 'tw_flat' | 'us_flat') => {
    if (preset === 'tw_tou') {
      setForm(f => ({
        ...f,
        currency: 'TWD',
        tariff_mode: 'tou_tw',
        flat_rate: 3.85,
        peak_rate: 5.06,
        off_peak_rate: 2.06,
        non_summer_peak_rate: 4.86,
        non_summer_off_peak_rate: 1.99,
        peak_start_hour: 9,
        peak_end_hour: 24,
        weekend_off_peak: true,
        summer_months: [6, 7, 8, 9],
        timezone_offset_hours: 8,
        co2_kg_per_kwh: 0.494,
      }));
    } else if (preset === 'tw_flat') {
      setForm(f => ({
        ...f,
        currency: 'TWD',
        tariff_mode: 'flat',
        flat_rate: 3.85,
        timezone_offset_hours: 8,
        co2_kg_per_kwh: 0.494,
      }));
    } else {
      setForm(f => ({
        ...f,
        currency: 'USD',
        tariff_mode: 'flat',
        flat_rate: 0.16,
        co2_kg_per_kwh: 0.386,
      }));
    }
  };

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError('');
    try {
      const payload = {
        currency: form.currency,
        tariff_mode: form.tariff_mode,
        flat_rate: Number(form.flat_rate),
        peak_rate: Number(form.peak_rate),
        off_peak_rate: Number(form.off_peak_rate),
        non_summer_peak_rate: Number(form.non_summer_peak_rate),
        non_summer_off_peak_rate: Number(form.non_summer_off_peak_rate),
        peak_start_hour: Number(form.peak_start_hour),
        peak_end_hour: Number(form.peak_end_hour),
        weekend_off_peak: Boolean(form.weekend_off_peak),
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

  return (
    <dialog ref={ref} className="gcc-dialog gcc-create-dialog" aria-labelledby="tariff-title" onCancel={e => { if (busy) e.preventDefault(); else onClose(); }}>
      <form onSubmit={e => void submit(e)}>
        <div className="gcc-dialog-head">
          <span><GearSix size={17} />{t('電價設定', 'Electricity Rates')}</span>
          <button type="button" className="gcc-icon-button" aria-label={t('關閉', 'Close')} onClick={onClose} disabled={busy}><X size={20} /></button>
        </div>
        <div className="gcc-create-body">
          <h2 id="tariff-title">{t('設定你的電價', 'Set Your Electricity Rate')}</h2>

          <div className="gcc-preset-row">
            <span>{t('常用範本：', 'Presets:')}</span>
            <button type="button" className="gcc-button gcc-btn-sm" onClick={() => applyPreset('tw_tou')}>{t('台電時間電價', 'Taipower TOU')}</button>
            <button type="button" className="gcc-button gcc-btn-sm" onClick={() => applyPreset('tw_flat')}>{t('台電固定 3.85 元', 'Taipower Flat')}</button>
            <button type="button" className="gcc-button gcc-btn-sm" onClick={() => applyPreset('us_flat')}>US $0.16</button>
          </div>

          <div className="gcc-form-grid">
            <label className="gcc-field">
              <span>{t('計費方式', 'Plan')}</span>
              <select value={form.tariff_mode} onChange={e => setForm({ ...form, tariff_mode: e.target.value as TariffMode })}>
                <option value="tou_tw">{t('台電時間電價', 'Taiwan TOU')}</option>
                <option value="tou_custom">{t('自訂尖離峰', 'Custom TOU')}</option>
                <option value="flat">{t('固定每度電價', 'Flat Rate')}</option>
              </select>
            </label>
            <label className="gcc-field">
              <span>{t('幣別', 'Currency')}</span>
              <select value={form.currency} onChange={e => setForm({ ...form, currency: e.target.value as CurrencyCode })}>
                <option value="TWD">TWD (NT$)</option>
                <option value="USD">USD ($)</option>
                <option value="EUR">EUR (€)</option>
                <option value="JPY">JPY (¥)</option>
                <option value="CNY">CNY (¥)</option>
              </select>
            </label>
          </div>

          <div className="gcc-form-grid">
            <label className="gcc-field">
              <span>{t('固定電價', 'Flat Rate')} <small>{form.currency}/{t('度', 'kWh')}</small></span>
              <input type="number" step="0.01" min={0} max={1000} value={form.flat_rate} onChange={e => setForm({ ...form, flat_rate: Number(e.target.value) })} required />
            </label>
            <label className="gcc-field">
              <span>{t('每月電費預算（選填）', 'Monthly Budget')} <small>{form.currency}</small></span>
              <input type="number" step="50" min={0} value={form.monthly_budget ?? ''} placeholder={t('例如 3000', 'e.g. 100')} onChange={e => setForm({ ...form, monthly_budget: e.target.value === '' ? null : Number(e.target.value) })} />
            </label>
          </div>

          {form.tariff_mode !== 'flat' && (
            <>
              <div className="gcc-form-grid">
                <label className="gcc-field">
                  <span>{form.tariff_mode === 'tou_tw' ? t('夏月尖峰', 'Summer Peak') : t('尖峰電價', 'Peak')}</span>
                  <input type="number" step="0.01" min={0} value={form.peak_rate} onChange={e => setForm({ ...form, peak_rate: Number(e.target.value) })} required />
                </label>
                <label className="gcc-field">
                  <span>{form.tariff_mode === 'tou_tw' ? t('夏月離峰', 'Summer Off-Peak') : t('離峰電價', 'Off-Peak')}</span>
                  <input type="number" step="0.01" min={0} value={form.off_peak_rate} onChange={e => setForm({ ...form, off_peak_rate: Number(e.target.value) })} required />
                </label>
              </div>
              {form.tariff_mode === 'tou_tw' && (
                <div className="gcc-form-grid">
                  <label className="gcc-field">
                    <span>{t('非夏月尖峰', 'Non-Summer Peak')}</span>
                    <input type="number" step="0.01" min={0} value={form.non_summer_peak_rate} onChange={e => setForm({ ...form, non_summer_peak_rate: Number(e.target.value) })} required />
                  </label>
                  <label className="gcc-field">
                    <span>{t('非夏月離峰', 'Non-Summer Off-Peak')}</span>
                    <input type="number" step="0.01" min={0} value={form.non_summer_off_peak_rate} onChange={e => setForm({ ...form, non_summer_off_peak_rate: Number(e.target.value) })} required />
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
            </>
          )}

          <details className="gcc-disclosure" style={{ marginTop: 12 }}>
            <summary>{t('進階：主機基礎功耗與電源損耗', 'Advanced: Host Overhead & PSU')}</summary>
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
                <label className="gcc-field">
                  <span>{t('時區 (UTC±)', 'Timezone')}</span>
                  <input type="number" step="0.5" min={-12} max={14} value={form.timezone_offset_hours} onChange={e => setForm({ ...form, timezone_offset_hours: Number(e.target.value) })} required />
                </label>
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
