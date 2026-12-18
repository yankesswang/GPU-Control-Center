import React, { useEffect, useMemo, useRef, useState } from 'react';
import { CheckCircle, CircleNotch, Clock, Coins, GearSix, Globe, Plus, Trash, WarningCircle, X } from '@phosphor-icons/react';
import { api, type CloudRefPreset, type TariffMode, type TariffPreset, type TariffSetting, type TieredRateBracket, type TouSchedule, type TouWindow } from '../api';
import { useI18n } from '../i18n';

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
            title={`${String(h).padStart(2, '0')}:00–${String(h + 1).padStart(2, '0')}:00 · ${label}`}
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

type CloudRateField = 'cloud_ref_input_usd_per_1m' | 'cloud_ref_output_usd_per_1m' | 'cloud_ref_embed_usd_per_1m' | 'cloud_ref_image_usd_each';

const CLOUD_PRESET_RATES: [CloudRateField, keyof CloudRefPreset][] = [
  ['cloud_ref_input_usd_per_1m', 'input_usd_per_1m'],
  ['cloud_ref_output_usd_per_1m', 'output_usd_per_1m'],
  ['cloud_ref_embed_usd_per_1m', 'embed_usd_per_1m'],
  ['cloud_ref_image_usd_each', 'image_usd_each'],
];

export function TariffSettingsDialog({
  initial,
  onClose,
  onSaved,
  focusCloudRates = false,
}: {
  initial: TariffSetting;
  onClose: () => void;
  onSaved: () => Promise<void>;
  /** Open the dialog with the cloud API reference section expanded and in view. */
  focusCloudRates?: boolean;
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
  const [cloudPresets, setCloudPresets] = useState<CloudRefPreset[]>([]);
  const cloudSectionRef = useRef<HTMLDetailsElement>(null);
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
    api<{ presets: TariffPreset[]; cloud_presets?: CloudRefPreset[] }>('/energy/presets')
      .then(res => {
        if (active && Array.isArray(res.presets)) setPresets(res.presets);
        if (active && Array.isArray(res.cloud_presets)) setCloudPresets(res.cloud_presets);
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

  useEffect(() => {
    if (focusCloudRates) cloudSectionRef.current?.scrollIntoView({ block: 'center' });
  }, [focusCloudRates]);

  const applyCloudPreset = (id: string) => {
    const preset = cloudPresets.find(p => p.id === id);
    setForm(f => {
      if (!preset) return { ...f, cloud_ref_preset: 'custom' };
      const next: TariffSetting = { ...f, cloud_ref_preset: preset.id };
      for (const [field, key] of CLOUD_PRESET_RATES) next[field] = Number(preset[key]);
      return next;
    });
  };

  // Editing a rate by hand leaves the preset: the estimate is then labelled custom.
  const setCloudRate = (field: CloudRateField, value: number) => {
    setForm(f => ({ ...f, [field]: value, cloud_ref_preset: 'custom' }));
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
        cloud_ref_preset: form.cloud_ref_preset || 'custom',
        cloud_ref_input_usd_per_1m: Number(form.cloud_ref_input_usd_per_1m || 0),
        cloud_ref_output_usd_per_1m: Number(form.cloud_ref_output_usd_per_1m || 0),
        cloud_ref_embed_usd_per_1m: Number(form.cloud_ref_embed_usd_per_1m || 0),
        cloud_ref_image_usd_each: Number(form.cloud_ref_image_usd_each || 0),
        cloud_ref_fx_rate: form.cloud_ref_fx_rate != null && String(form.cloud_ref_fx_rate) !== '' && Number(form.cloud_ref_fx_rate) > 0
          ? Number(form.cloud_ref_fx_rate)
          : null,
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
  const activeCloudPreset = cloudPresets.find(p => p.id === form.cloud_ref_preset);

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

          <details ref={cloudSectionRef} className="gcc-disclosure" style={{ marginTop: 12 }} open={focusCloudRates}>
            <summary><Coins size={13} /> {t('雲端 API 比較基準（自架省錢試算）', 'Cloud API Reference Rates (Savings Estimate)')}</summary>
            <div style={{ paddingTop: 10 }}>
              <div className="gcc-preset-picker-row">
                <select value={activeCloudPreset ? activeCloudPreset.id : 'custom'} onChange={e => applyCloudPreset(e.target.value)}>
                  {cloudPresets.map(p => (
                    <option key={p.id} value={p.id}>
                      {isZh ? p.name_zh : p.name_en}{' — '}${p.input_usd_per_1m} / ${p.output_usd_per_1m} {t('每百萬 tokens', 'per 1M tok')}
                    </option>
                  ))}
                  <option value="custom">{t('自訂價格', 'Custom rates')}</option>
                </select>
              </div>
              <p className="gcc-preset-desc">
                {activeCloudPreset
                  ? `${isZh ? activeCloudPreset.description_zh : activeCloudPreset.description_en} · ${t('官方定價，查核於', 'official list price, checked')} ${activeCloudPreset.checked}`
                  : t('使用下方自訂價格。選擇範本會覆蓋這些數值。', 'Using the rates below. Picking a preset overwrites them.')}
              </p>
              <div className="gcc-form-grid">
                <label className="gcc-field">
                  <span>{t('LLM 輸入', 'LLM input')} <small>USD / 1M tokens</small></span>
                  <input type="number" step="0.01" min={0} max={10000} value={form.cloud_ref_input_usd_per_1m} onChange={e => setCloudRate('cloud_ref_input_usd_per_1m', Number(e.target.value))} required />
                </label>
                <label className="gcc-field">
                  <span>{t('LLM 輸出', 'LLM output')} <small>USD / 1M tokens</small></span>
                  <input type="number" step="0.01" min={0} max={10000} value={form.cloud_ref_output_usd_per_1m} onChange={e => setCloudRate('cloud_ref_output_usd_per_1m', Number(e.target.value))} required />
                </label>
              </div>
              <div className="gcc-form-grid">
                <label className="gcc-field">
                  <span>Embedding <small>USD / 1M tokens</small></span>
                  <input type="number" step="0.001" min={0} max={10000} value={form.cloud_ref_embed_usd_per_1m} onChange={e => setCloudRate('cloud_ref_embed_usd_per_1m', Number(e.target.value))} required />
                </label>
                <label className="gcc-field">
                  <span>{t('生圖', 'Image')} <small>{t('USD / 張', 'USD / image')}</small></span>
                  <input type="number" step="0.001" min={0} max={100} value={form.cloud_ref_image_usd_each} onChange={e => setCloudRate('cloud_ref_image_usd_each', Number(e.target.value))} required />
                </label>
              </div>
              <div className="gcc-form-grid">
                <label className="gcc-field">
                  <span>{t('匯率', 'Exchange rate')} <small>{form.currency} / USD</small></span>
                  <input
                    type="number"
                    step="0.01"
                    min={0}
                    value={form.cloud_ref_fx_rate ?? ''}
                    placeholder={t('留空使用內建匯率', 'Blank uses the built-in rate')}
                    onChange={e => setForm({ ...form, cloud_ref_fx_rate: e.target.value === '' ? null : Number(e.target.value) })}
                  />
                  <span className="gcc-field-help">{t('雲端價格以美元計，換算成電價幣別後再與電費比較。', 'Cloud prices are in USD and converted to the tariff currency before comparing with electricity.')}</span>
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
