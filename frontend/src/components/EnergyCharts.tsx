import { useMemo, useState } from 'react';
import {
  type CurrencyCode,
  type EnergyTimeseriesPoint,
} from '../api';
import { useI18n } from '../i18n';

const CURRENCY_PREFIX: Record<CurrencyCode | string, string> = {
  TWD: 'NT$',
  USD: '$',
  EUR: '€',
  GBP: '£',
  JPY: '¥',
  CNY: '¥',
  KRW: '₩',
  CAD: 'CA$',
  AUD: 'A$',
  SGD: 'S$',
  HKD: 'HK$',
  CHF: 'CHF ',
  INR: '₹',
  MYR: 'RM ',
  THB: '฿',
  VND: '₫',
};

export function formatMoney(amount: number, currency: string, decimals = 2): string {
  const prefix = CURRENCY_PREFIX[currency] || `${currency} `;
  if (!Number.isFinite(amount)) return `${prefix}0`;
  const abs = Math.abs(amount);
  const d = abs >= 1000 ? Math.min(decimals, 0) : abs >= 100 ? Math.min(decimals, 1) : decimals;
  return `${amount < 0 ? '-' : ''}${prefix}${abs.toLocaleString('en-US', {
    minimumFractionDigits: d,
    maximumFractionDigits: d,
  })}`;
}

export function formatKwh(kwh: number, zhUnit = false): string {
  if (!Number.isFinite(kwh)) return zhUnit ? '0 度' : '0.00 kWh';
  const num = kwh >= 100 ? kwh.toFixed(1) : kwh >= 1 ? kwh.toFixed(2) : kwh.toFixed(2);
  return zhUnit ? `${num} 度` : `${num} kWh`;
}

export interface ProportionalSegment {
  id: string;
  label: string;
  value: number;
  detail: string;
  color: string;
}

export function ProportionalBar({
  title,
  totalLabel,
  segments,
  emptyText,
}: {
  title: string;
  totalLabel: string;
  segments: ProportionalSegment[];
  emptyText: string;
}) {
  const total = segments.reduce((acc, s) => acc + Math.max(0, s.value), 0);

  return (
    <div className="gcc-prop-block">
      <div className="gcc-prop-head">
        <span className="gcc-prop-title">{title}</span>
        <strong className="gcc-prop-total">{totalLabel}</strong>
      </div>
      {total > 0 ? (
        <>
          <div className="gcc-prop-track" role="img" aria-label={title}>
            {segments.map(seg => {
              const pct = (Math.max(0, seg.value) / total) * 100;
              if (pct < 0.3) return null;
              return (
                <span
                  key={seg.id}
                  style={{ width: `${pct}%`, background: seg.color }}
                  title={`${seg.label}: ${pct.toFixed(0)}% (${seg.detail})`}
                />
              );
            })}
          </div>
          <div className="gcc-prop-legend">
            {segments.map(seg => {
              const pct = (Math.max(0, seg.value) / total) * 100;
              return (
                <div key={seg.id} className="gcc-prop-item">
                  <span className="gcc-prop-item-head">
                    <i style={{ background: seg.color }} />
                    <span>{seg.label}</span>
                    <b>{pct.toFixed(0)}%</b>
                  </span>
                  <small>{seg.detail}</small>
                </div>
              );
            })}
          </div>
        </>
      ) : (
        <div className="gcc-prop-empty">{emptyText}</div>
      )}
    </div>
  );
}

interface TrendProps {
  points: EnergyTimeseriesPoint[];
  currency: string;
  mode: 'power' | 'cost';
}

export function PowerCostTrendChart({ points, currency, mode }: TrendProps) {
  const { t, isZh } = useI18n();
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const W = 820;
  const H = 228;
  const pad = { top: 16, right: 16, bottom: 30, left: 58 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const { maxY, ticks } = useMemo(() => {
    if (!points.length) return { maxY: 100, ticks: [0, 50, 100] };
    const rawMax =
      mode === 'power'
        ? Math.max(...points.map(p => Math.max(p.avg_total_w, p.avg_gpu_w)), 50)
        : Math.max(...points.map(p => p.cost), 0.01);
    const niceMax = niceCeiling(rawMax * 1.15);
    return {
      maxY: niceMax,
      ticks: [0, 0.5, 1].map(f => niceMax * f),
    };
  }, [points, mode]);

  if (!points.length) {
    return (
      <div className="gcc-chart-empty">
        <p>{t('這段時間還沒有用電紀錄。', 'No usage recorded in this period yet.')}</p>
      </div>
    );
  }

  const n = points.length;
  const xFor = (i: number) =>
    n === 1 ? pad.left + plotW / 2 : pad.left + (i / (n - 1)) * plotW;
  const yFor = (val: number) =>
    pad.top + plotH - Math.min(1, Math.max(0, val / (maxY || 1))) * plotH;

  const totalLine = points.map((p, i) => `${i === 0 ? 'M' : 'L'}${xFor(i).toFixed(1)},${yFor(p.avg_total_w).toFixed(1)}`).join(' ');
  const gpuLine = points.map((p, i) => `${i === 0 ? 'M' : 'L'}${xFor(i).toFixed(1)},${yFor(p.avg_gpu_w).toFixed(1)}`).join(' ');
  const areaPath =
    n > 1
      ? `${totalLine} L${xFor(n - 1).toFixed(1)},${(pad.top + plotH).toFixed(1)} L${xFor(0).toFixed(1)},${(pad.top + plotH).toFixed(1)} Z`
      : '';

  const barStep = plotW / Math.max(1, n);
  const barW = Math.max(6, Math.min(32, barStep * 0.66));
  const labelStride = Math.max(1, Math.ceil(n / 6));

  const hovered = hoverIdx !== null && points[hoverIdx] ? points[hoverIdx] : null;
  const activeX =
    hoverIdx !== null
      ? mode === 'cost' && n > 1
        ? pad.left + (hoverIdx + 0.5) * barStep
        : xFor(hoverIdx)
      : 0;
  const tooltipLeftPct = (activeX / W) * 100;
  const flipLeft = tooltipLeftPct > 62;

  const hasPeak = points.some(p => p.tariff_tier === 'peak');
  const hasMidPeak = points.some(p => p.tariff_tier === 'mid_peak');
  const hasOffPeak = points.some(p => p.tariff_tier === 'off_peak');
  const hasTiered = points.some(p => p.tariff_tier === 'tiered');
  const hasFlat = points.some(p => p.tariff_tier === 'flat');

  const tierText = (tier: string) => {
    if (tier === 'peak') return t('尖峰', 'Peak');
    if (tier === 'mid_peak') return t('半尖峰', 'Mid-Peak');
    if (tier === 'off_peak') return t('離峰', 'Off-Peak');
    if (tier === 'tiered') return t('累進', 'Tiered');
    return t('固定', 'Flat');
  };

  return (
    <div className="gcc-chart-wrap">
      <div className="gcc-chart-stage" onMouseLeave={() => setHoverIdx(null)}>
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="gcc-energy-svg"
          role="img"
          aria-label={mode === 'power' ? t('耗電瓦數走勢', 'Power trend') : t('電費走勢', 'Electricity cost trend')}
        >
          <defs>
            <linearGradient id="gccPowerArea" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="var(--color-accent)" stopOpacity="0.26" />
              <stop offset="100%" stopColor="var(--color-accent)" stopOpacity="0.02" />
            </linearGradient>
          </defs>

          {ticks.map((tv, idx) => {
            const y = yFor(tv);
            return (
              <g key={idx}>
                <line x1={pad.left} x2={W - pad.right} y1={y} y2={y} className="gcc-chart-grid" />
                <text x={pad.left - 8} y={y + 4} textAnchor="end" className="gcc-chart-axis-text">
                  {mode === 'power' ? `${Math.round(tv)}W` : formatMoney(tv, currency, tv < 1 ? 2 : 1)}
                </text>
              </g>
            );
          })}

          {hovered && hoverIdx !== null && (
            <rect
              x={
                n === 1
                  ? pad.left
                  : mode === 'cost'
                    ? pad.left + hoverIdx * barStep
                    : Math.max(pad.left, activeX - barStep / 2)
              }
              y={pad.top}
              width={n === 1 ? plotW : barStep}
              height={plotH}
              fill="var(--color-ink)"
              fillOpacity="0.045"
              rx="4"
            />
          )}

          {mode === 'power' ? (
            <>
              {areaPath && <path d={areaPath} fill="url(#gccPowerArea)" />}
              {n > 1 ? (
                <>
                  <path d={gpuLine} fill="none" stroke="var(--color-info)" strokeWidth="1.75" strokeDasharray="4 3" />
                  <path d={totalLine} fill="none" stroke="var(--color-accent)" strokeWidth="2.4" strokeLinejoin="round" />
                </>
              ) : (
                <>
                  <circle cx={xFor(0)} cy={yFor(points[0].avg_total_w)} r="5" fill="var(--color-accent)" />
                  <circle cx={xFor(0)} cy={yFor(points[0].avg_gpu_w)} r="4" fill="var(--color-info)" />
                </>
              )}
            </>
          ) : (
            points.map((p, i) => {
              const cx = n === 1 ? pad.left + plotW / 2 : pad.left + (i + 0.5) * barStep;
              const y = yFor(p.cost);
              const h = Math.max(3, pad.top + plotH - y);
              const fill =
                p.tariff_tier === 'peak'
                  ? 'var(--color-warning)'
                  : p.tariff_tier === 'mid_peak'
                    ? 'var(--color-purple)'
                    : p.tariff_tier === 'off_peak'
                      ? 'var(--color-accent)'
                      : 'var(--color-info)';
              return (
                <rect
                  key={`bar-${i}`}
                  x={cx - barW / 2}
                  y={y}
                  width={barW}
                  height={h}
                  rx="4"
                  fill={fill}
                  fillOpacity={hoverIdx === null || hoverIdx === i ? 0.92 : 0.34}
                />
              );
            })
          )}

          {points.map((p, i) => {
            if (i % labelStride !== 0 && i !== n - 1) return null;
            const x = mode === 'cost' && n > 1 ? pad.left + (i + 0.5) * barStep : xFor(i);
            return (
              <text key={`xl-${i}`} x={x} y={H - 8} textAnchor="middle" className="gcc-chart-axis-text">
                {p.label}
              </text>
            );
          })}

          {hovered && hoverIdx !== null && mode === 'power' && (
            <g>
              <line
                x1={activeX}
                x2={activeX}
                y1={pad.top}
                y2={pad.top + plotH}
                stroke="var(--color-ink-2)"
                strokeWidth="1"
                strokeDasharray="3 3"
                opacity="0.55"
              />
              <circle cx={activeX} cy={yFor(hovered.avg_total_w)} r="5" fill="var(--color-accent)" stroke="var(--color-paper-2)" strokeWidth="2" />
              <circle cx={activeX} cy={yFor(hovered.avg_gpu_w)} r="3.8" fill="var(--color-info)" stroke="var(--color-paper-2)" strokeWidth="1.5" />
            </g>
          )}

          {points.map((_, i) => {
            const x0 = n === 1 ? pad.left : mode === 'cost' ? pad.left + i * barStep : Math.max(pad.left, xFor(i) - barStep / 2);
            const w = n === 1 ? plotW : barStep;
            return (
              <rect
                key={`hit-${i}`}
                x={x0}
                y={pad.top}
                width={Math.max(4, w)}
                height={plotH}
                fill="transparent"
                style={{ cursor: 'crosshair' }}
                onMouseEnter={() => setHoverIdx(i)}
                onClick={() => setHoverIdx(i)}
              />
            );
          })}
        </svg>

        {hovered && hoverIdx !== null && (
          <div
            className={`gcc-float-tooltip${flipLeft ? ' is-flip' : ''}`}
            style={{ left: `${Math.min(92, Math.max(8, tooltipLeftPct))}%` }}
            role="status"
          >
            <div className="gcc-float-tooltip-head">
              <strong>{hovered.label}</strong>
              <span className={`gcc-tier-pill is-${hovered.tariff_tier}`}>{tierText(hovered.tariff_tier)}</span>
            </div>
            <div className="gcc-float-tooltip-rows">
              <div className="is-cost">
                <span>{t('電費', 'Cost')}</span>
                <strong>{formatMoney(hovered.cost, currency, 2)}</strong>
              </div>
              <div>
                <span>{t('用電', 'Energy')}</span>
                <b>{formatKwh(hovered.kwh, isZh)}</b>
              </div>
              <div>
                <span>{t('整機瓦數', 'Total')}</span>
                <b>{hovered.avg_total_w.toFixed(0)} W</b>
              </div>
              <div>
                <span>GPU</span>
                <b>{hovered.avg_gpu_w.toFixed(0)} W</b>
              </div>
            </div>
          </div>
        )}
      </div>

      <div className="gcc-chart-footer">
        <div className="gcc-chart-legend">
          {mode === 'power' ? (
            <>
              <span><i style={{ background: 'var(--color-accent)' }} />{t('整機耗電', 'Total')}</span>
              <span><i style={{ background: 'var(--color-info)' }} />{t('顯示卡', 'GPU')}</span>
            </>
          ) : (
            <>
              {hasPeak && <span><i style={{ background: 'var(--color-warning)' }} />{t('尖峰電費', 'Peak')}</span>}
              {hasMidPeak && <span><i style={{ background: 'var(--color-purple)' }} />{t('半尖峰電費', 'Mid-Peak')}</span>}
              {hasOffPeak && <span><i style={{ background: 'var(--color-accent)' }} />{t('離峰電費', 'Off-Peak')}</span>}
              {hasTiered && <span><i style={{ background: 'var(--color-info)' }} />{t('累進電費', 'Tiered')}</span>}
              {hasFlat && <span><i style={{ background: 'var(--color-info)' }} />{t('固定電費', 'Flat')}</span>}
            </>
          )}
        </div>
      </div>
    </div>
  );
}

function niceCeiling(value: number): number {
  if (value <= 0 || !Number.isFinite(value)) return 10;
  const exp = Math.floor(Math.log10(value));
  const base = Math.pow(10, exp);
  const norm = value / base;
  const mult = norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 2.5 ? 2.5 : norm <= 5 ? 5 : 10;
  return mult * base;
}
