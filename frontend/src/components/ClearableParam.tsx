import type { ReactNode } from 'react';
import { X } from '@phosphor-icons/react';
import { useI18n } from '../i18n';

/**
 * An optional numeric sampling parameter: a slider plus a number box, blank meaning "runtime default".
 * The slider shows `range[3]` while blank; the clear button only appears when a value is set.
 */
export function ClearableParam({ label, value, clearLabel, onChange, range, input, busy }: {
  label: ReactNode;
  value: string;
  clearLabel: string;
  onChange: (value: string) => void;
  /** [min, max, step, value shown while blank] for the slider */
  range: [number, number, number, number];
  /** [min, max, step] for the number box */
  input: [number, number, number];
  busy: boolean;
}) {
  const { t } = useI18n();
  const [rangeMin, rangeMax, rangeStep, rangeFallback] = range;
  const [inputMin, inputMax, inputStep] = input;
  return (
    <div className="gcc-param-control">
      <div className="gcc-param-head">
        <span>{label}</span>
        <span className="gcc-param-val-wrap">
          <strong className="gcc-param-val">{value || t('預設', 'Default')}</strong>
          {value && <button type="button" className="gcc-param-clear" aria-label={clearLabel} onClick={() => onChange('')} disabled={busy}><X size={12} /></button>}
        </span>
      </div>
      <div className="gcc-range-row">
        <input type="range" min={rangeMin} max={rangeMax} step={rangeStep} value={value === '' ? rangeFallback : Number(value)} onChange={e => onChange(e.target.value)} disabled={busy} />
        <input type="number" min={inputMin} max={inputMax} step={inputStep} placeholder={t('預設', 'Auto')} value={value} onChange={e => onChange(e.target.value)} disabled={busy} className="gcc-param-num" />
      </div>
    </div>
  );
}
