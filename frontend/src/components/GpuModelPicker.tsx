import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { ArrowsLeftRight, CaretDown, CircleNotch, DownloadSimple, MagnifyingGlass, Star, X } from '@phosphor-icons/react';
import { MODEL_CATEGORIES, modelCategoryLabel, type ModelCategory } from '../modelCategory';
import { useI18n } from '../i18n';
import type { ComfyModelInfo } from './comfyModelInfo';

export type PickerProvider = 'lmstudio' | 'ollama' | 'comfyui';
export type PickerCategory = ModelCategory | 'comfyui';

export const PICKER_CATEGORY_ORDER: readonly PickerCategory[] = [
  ...MODEL_CATEGORIES.filter(c => c !== 'other'),
  'comfyui',
  'other',
];

export function pickerCategoryLabel(category: PickerCategory): string {
  if (category === 'comfyui') return 'ComfyUI';
  return modelCategoryLabel(category);
}

export interface GpuPickerOption {
  id: string;
  name: string;
  displayName: string;
  provider: PickerProvider;
  providerLabel: string;
  category: PickerCategory;
  modelType?: string;
  vramText?: string | null;
  isLoaded: boolean;
  loadedLabel?: string | null;
  alreadyHere?: boolean;
  canPin?: boolean;
  isReassign?: boolean;
  disabled?: boolean;
  isFavorite?: boolean;
  useCount?: number;
  lastUsedAt?: string;
  comfyInfo?: ComfyModelInfo;
}

interface Props {
  options: GpuPickerOption[];
  triggerLabel: string;
  triggerHint?: string;
  loadingLabel?: string | null;
  disabled?: boolean;
  ariaLabel: string;
  onLoad: (option: GpuPickerOption) => void;
}

type CategoryFilter = 'all' | PickerCategory;

function sortByUsage(a: GpuPickerOption, b: GpuPickerOption): number {
  const af = a.isFavorite ? 0 : 1;
  const bf = b.isFavorite ? 0 : 1;
  if (af !== bf) return af - bf;
  const useDiff = (b.useCount || 0) - (a.useCount || 0);
  if (useDiff !== 0) return useDiff;
  const lastDiff = (b.lastUsedAt || '').localeCompare(a.lastUsedAt || '');
  if (lastDiff !== 0) return lastDiff;
  return a.displayName.localeCompare(b.displayName);
}

export function GpuModelPicker({
  options,
  triggerLabel,
  triggerHint,
  loadingLabel = null,
  disabled = false,
  ariaLabel,
  onLoad,
}: Props) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const [frozenOrder, setFrozenOrder] = useState<string[] | null>(null);
  const [query, setQuery] = useState('');
  const [categoryFilter, setCategoryFilter] = useState<CategoryFilter>('all');
  const [highlightIndex, setHighlightIndex] = useState(0);
  const [menuStyle, setMenuStyle] = useState<React.CSSProperties>({});

  const triggerRef = useRef<HTMLButtonElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);
  const searchRef = useRef<HTMLInputElement>(null);

  const availableCategories = useMemo(() => {
    return PICKER_CATEGORY_ORDER
      .map(cat => ({
        id: cat,
        label: pickerCategoryLabel(cat),
        count: options.filter(o => o.category === cat).length,
      }))
      .filter(c => c.count > 0);
  }, [options]);

  const effectiveFilter: CategoryFilter =
    categoryFilter !== 'all' && !availableCategories.some(c => c.id === categoryFilter)
      ? 'all'
      : categoryFilter;

  const { groupedSections, flatOrder } = useMemo(() => {
    const q = query.trim().toLowerCase();
    const orderRank = frozenOrder ? new Map(frozenOrder.map((id, i) => [id, i])) : null;
    const matched = options
      .filter(o => {
        if (effectiveFilter !== 'all' && o.category !== effectiveFilter) return false;
        if (!q) return true;
        return (
          o.displayName.toLowerCase().includes(q) ||
          o.name.toLowerCase().includes(q) ||
          pickerCategoryLabel(o.category).toLowerCase().includes(q) ||
          o.providerLabel.toLowerCase().includes(q) ||
          [o.comfyInfo?.summary, ...(o.comfyInfo?.tags.map(x => x.label) || [])].some(v => v?.toLowerCase().includes(q))
        );
      })
      .sort((a, b) => {
        if (orderRank) {
          const ra = orderRank.get(a.id);
          const rb = orderRank.get(b.id);
          if (ra != null && rb != null) return ra - rb;
          if (ra != null) return -1;
          if (rb != null) return 1;
        }
        return sortByUsage(a, b);
      });

    const sections: { key: string; title: string | null; isFrequent?: boolean; items: { opt: GpuPickerOption; idx: number }[] }[] = [];
    const flat: GpuPickerOption[] = [];
    const pushSection = (key: string, title: string | null, list: GpuPickerOption[], isFrequent = false) => {
      if (!list.length) return;
      const start = flat.length;
      flat.push(...list);
      sections.push({
        key,
        title,
        isFrequent,
        items: list.map((opt, offset) => ({ opt, idx: start + offset })),
      });
    };

    if (effectiveFilter !== 'all' || availableCategories.length <= 1) {
      pushSection('flat', null, matched);
      return { groupedSections: sections, flatOrder: flat };
    }

    const frequentIds = new Set<string>();
    if (!q) {
      const frequent = matched
        .filter(o => o.isFavorite || (o.useCount || 0) > 0)
        .slice(0, 5);
      if (frequent.length > 0 && frequent.length < matched.length) {
        for (const f of frequent) frequentIds.add(f.id);
        pushSection('frequent', t('常用模型', 'Frequently Used'), frequent, true);
      }
    }

    const byCat = new Map<PickerCategory, GpuPickerOption[]>();
    for (const opt of matched) {
      if (frequentIds.has(opt.id)) continue;
      const arr = byCat.get(opt.category) || [];
      arr.push(opt);
      byCat.set(opt.category, arr);
    }
    for (const cat of PICKER_CATEGORY_ORDER) {
      const list = byCat.get(cat);
      if (list && list.length) {
        pushSection(cat, pickerCategoryLabel(cat), list);
      }
    }
    return { groupedSections: sections, flatOrder: flat };
  }, [availableCategories.length, effectiveFilter, frozenOrder, options, query, t]);

  const updatePosition = () => {
    const el = triggerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const desiredWidth = Math.min(Math.max(rect.width, 390), vw - 24);
    const left = Math.max(12, Math.min(rect.left, vw - desiredWidth - 12));
    const spaceBelow = vh - rect.bottom - 12;
    const spaceAbove = rect.top - 12;
    const openUpward = spaceBelow < 290 && spaceAbove > spaceBelow;
    const maxHeight = Math.max(190, Math.min(370, openUpward ? spaceAbove - 6 : spaceBelow - 6));
    // The root element is zoomed (--ui-scale); fixed-position lengths are multiplied by it,
    // while rect/viewport values are in unzoomed viewport pixels.
    const z = parseFloat(getComputedStyle(document.documentElement).zoom) || 1;

    if (openUpward) {
      setMenuStyle({
        position: 'fixed',
        left: left / z,
        bottom: (vh - rect.top + 6) / z,
        width: desiredWidth / z,
        maxHeight: maxHeight / z,
      });
    } else {
      setMenuStyle({
        position: 'fixed',
        left: left / z,
        top: (rect.bottom + 6) / z,
        width: desiredWidth / z,
        maxHeight: maxHeight / z,
      });
    }
  };

  useLayoutEffect(() => {
    if (!open) return;
    updatePosition();
    const raf = requestAnimationFrame(() => searchRef.current?.focus());
    return () => cancelAnimationFrame(raf);
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const handlePointerDown = (e: MouseEvent) => {
      const target = e.target as Node | null;
      if (triggerRef.current?.contains(target) || menuRef.current?.contains(target)) return;
      setOpen(false);
    };
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setOpen(false);
        triggerRef.current?.focus();
      }
    };
    const handleReposition = () => updatePosition();
    document.addEventListener('mousedown', handlePointerDown);
    document.addEventListener('keydown', handleKeyDown);
    window.addEventListener('resize', handleReposition);
    window.addEventListener('scroll', handleReposition, true);
    return () => {
      document.removeEventListener('mousedown', handlePointerDown);
      document.removeEventListener('keydown', handleKeyDown);
      window.removeEventListener('resize', handleReposition);
      window.removeEventListener('scroll', handleReposition, true);
    };
  }, [open]);

  useEffect(() => {
    setHighlightIndex(0);
  }, [query, effectiveFilter, open]);

  const commit = (opt: GpuPickerOption) => {
    if (opt.disabled || opt.alreadyHere) return;
    setOpen(false);
    setQuery('');
    onLoad(opt);
  };

  const handleSearchKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      setHighlightIndex(i => (flatOrder.length ? (i + 1) % flatOrder.length : 0));
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setHighlightIndex(i => (flatOrder.length ? (i - 1 + flatOrder.length) % flatOrder.length : 0));
    } else if (e.key === 'Enter' && flatOrder[highlightIndex]) {
      e.preventDefault();
      commit(flatOrder[highlightIndex]);
    }
  };

  const showRuntimeHint = useMemo(() => {
    const llmProviders = new Set(options.filter(o => o.provider !== 'comfyui').map(o => o.provider));
    return llmProviders.size > 1;
  }, [options]);

  const isLoading = Boolean(loadingLabel);

  return (
    <>
      <button
        ref={triggerRef}
        type="button"
        className={`gcc-picker-trigger gcc-picker-trigger--action${open ? ' is-open' : ''}${isLoading ? ' is-loading' : ''}`}
        aria-label={ariaLabel}
        aria-haspopup="listbox"
        aria-expanded={open}
        disabled={disabled || isLoading || options.length === 0}
        onClick={() => {
          if (open) {
            setOpen(false);
            setFrozenOrder(null);
          } else {
            setQuery('');
            setFrozenOrder([...options].sort(sortByUsage).map(o => o.id));
            setOpen(true);
          }
        }}
      >
        {isLoading
          ? <CircleNotch size={14} className="gcc-spin gcc-picker-action-icon" aria-hidden="true" />
          : <DownloadSimple size={14} className="gcc-picker-action-icon" aria-hidden="true" />}
        <span className="gcc-picker-label">
          {isLoading ? loadingLabel : triggerLabel}
        </span>
        {!isLoading && triggerHint && (
          <span className="gcc-picker-trigger-hint">{triggerHint}</span>
        )}
        {!isLoading && (
          <CaretDown size={13} className={`gcc-picker-caret${open ? ' is-open' : ''}`} aria-hidden="true" />
        )}
      </button>

      {open && createPortal(
        <div
          ref={menuRef}
          className="gcc-picker-popover"
          style={menuStyle}
          role="dialog"
          aria-label={ariaLabel}
        >
          <div className="gcc-picker-search">
            <MagnifyingGlass size={14} className="gcc-picker-search-icon" aria-hidden="true" />
            <input
              ref={searchRef}
              type="text"
              value={query}
              placeholder={t('搜尋模型，點選即開始載入…', 'Search models, click to load…')}
              onChange={e => setQuery(e.target.value)}
              onKeyDown={handleSearchKeyDown}
            />
            {query && (
              <button
                type="button"
                className="gcc-picker-clear"
                aria-label={t('清除搜尋', 'Clear search')}
                onClick={() => { setQuery(''); searchRef.current?.focus(); }}
              >
                <X size={12} />
              </button>
            )}
          </div>

          {availableCategories.length > 1 && (
            <div className="gcc-picker-tabs" role="tablist" aria-label={t('依模型分類篩選', 'Filter by model category')}>
              <button
                type="button"
                role="tab"
                aria-selected={effectiveFilter === 'all'}
                className={`gcc-picker-tab${effectiveFilter === 'all' ? ' is-active' : ''}`}
                onClick={() => setCategoryFilter('all')}
              >
                {t('全部', 'All')} <span>{options.length}</span>
              </button>
              {availableCategories.map(cat => (
                <button
                  key={cat.id}
                  type="button"
                  role="tab"
                  aria-selected={effectiveFilter === cat.id}
                  className={`gcc-picker-tab is-cat-${cat.id}${effectiveFilter === cat.id ? ' is-active' : ''}`}
                  onClick={() => setCategoryFilter(cat.id)}
                >
                  {cat.label} <span>{cat.count}</span>
                </button>
              ))}
            </div>
          )}

          <div className="gcc-picker-list" role="listbox">
            {flatOrder.length === 0 ? (
              <div className="gcc-picker-empty">{t('找不到符合的模型', 'No matching models')}</div>
            ) : groupedSections.map(section => (
              <div key={section.key} className="gcc-picker-section">
                {section.title && (
                  <div className={`gcc-picker-section-head${section.isFrequent ? ' is-frequent' : ''}`}>
                    <span>{section.title}</span>
                    <span>{section.items.length}</span>
                  </div>
                )}
                {section.items.map(({ opt, idx }) => {
                  const isHighlighted = idx === highlightIndex;
                  const isUnavailable = Boolean(opt.disabled || opt.alreadyHere);
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      role="option"
                      aria-selected={Boolean(opt.alreadyHere)}
                      aria-disabled={isUnavailable}
                      disabled={isUnavailable}
                      className={`gcc-picker-option${isHighlighted && !isUnavailable ? ' is-highlighted' : ''}${opt.alreadyHere ? ' is-already-here' : ''}`}
                      onMouseEnter={() => setHighlightIndex(idx)}
                      onClick={() => commit(opt)}
                    >
                      <span className={`gcc-picker-dot${opt.isLoaded ? ' is-loaded' : ''}`} aria-hidden="true" />
                      {opt.isFavorite && <Star size={12} weight="fill" className="gcc-picker-star" aria-hidden="true" />}
                      {(() => {
                        const info = opt.comfyInfo;
                        const nameEl = <span className="gcc-picker-opt-name" title={opt.name !== opt.displayName ? `${opt.displayName} (${opt.name})` : opt.displayName}>
                          {opt.displayName}
                        </span>;
                        if (!info || (!info.summary && !info.tags.length)) return nameEl;
                        return <span className="gcc-picker-opt-stack">
                          {nameEl}
                          <span className="gcc-comfy-info gcc-picker-opt-info">
                            {info.summary && <span className="gcc-comfy-info-summary">{info.summary}</span>}
                            {info.tags.map(tag => <span key={tag.kind + tag.label} className={`gcc-comfy-tag is-${tag.kind}`} title={tag.hint}>{tag.label}</span>)}
                          </span>
                        </span>;
                      })()}
                      <span className="gcc-picker-opt-meta">
                        {opt.alreadyHere ? (
                          <span className="gcc-picker-loaded-pill">{t('已在此卡', 'On GPU')}</span>
                        ) : opt.isReassign ? (
                          <span className="gcc-picker-move-pill">
                            <ArrowsLeftRight size={11} aria-hidden="true" />
                            {t('移至此卡', 'Move')}
                          </span>
                        ) : opt.isLoaded ? (
                          <span className="gcc-picker-loaded-pill">{opt.loadedLabel || t('已載入', 'Loaded')}</span>
                        ) : null}
                        {opt.vramText && <code className="gcc-picker-vram">{opt.vramText}</code>}
                        {section.isFrequent && availableCategories.length > 1 && (
                          <span className={`gcc-picker-tag is-cat-${opt.category}`}>{pickerCategoryLabel(opt.category)}</span>
                        )}
                        {!section.isFrequent && showRuntimeHint && opt.provider !== 'comfyui' && (
                          <span className="gcc-picker-runtime-hint">{opt.providerLabel}</span>
                        )}
                      </span>
                    </button>
                  );
                })}
              </div>
            ))}
          </div>
        </div>,
        document.body,
      )}
    </>
  );
}
