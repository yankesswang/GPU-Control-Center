import { useCallback, useState } from 'react';
import { SortAscending } from '@phosphor-icons/react';
import { useI18n } from '../i18n';

export type ModelSortKey = 'smart' | 'name' | 'vram_desc' | 'vram_asc' | 'usage' | 'recent';
const KEYS: ModelSortKey[] = ['smart', 'name', 'vram_desc', 'vram_asc', 'usage', 'recent'];
const STORAGE_KEY = 'gcc.model-sort';

export interface SortableModel { name: string; favorite: boolean; usage: number; lastUsedAt: string; vramMb: number | null }

/** Sort preference shared by every model list, remembered across reloads. */
export function useModelSort(): [ModelSortKey, (key: ModelSortKey) => void] {
  const [key, setKey] = useState<ModelSortKey>(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY) as ModelSortKey | null;
      return saved && KEYS.includes(saved) ? saved : 'smart';
    } catch { return 'smart'; }
  });
  const update = useCallback((next: ModelSortKey) => {
    setKey(next);
    try { localStorage.setItem(STORAGE_KEY, next); } catch { /* storage unavailable */ }
  }, []);
  return [key, update];
}

export function compareModels(key: ModelSortKey, a: SortableModel, b: SortableModel): number {
  const byName = a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: 'base' });
  const vram = (m: SortableModel) => m.vramMb ?? -1;
  switch (key) {
    case 'name': return byName;
    case 'vram_desc': return (vram(b) - vram(a)) || byName;
    case 'vram_asc': {
      // Unknown sizes go last when sorting small → large.
      const av = a.vramMb ?? Number.POSITIVE_INFINITY;
      const bv = b.vramMb ?? Number.POSITIVE_INFINITY;
      return (av - bv) || byName;
    }
    case 'usage': return (b.usage - a.usage) || b.lastUsedAt.localeCompare(a.lastUsedAt) || byName;
    case 'recent': return b.lastUsedAt.localeCompare(a.lastUsedAt) || (b.usage - a.usage) || byName;
    default:
      return (Number(b.favorite) - Number(a.favorite))
        || (b.usage - a.usage)
        || b.lastUsedAt.localeCompare(a.lastUsedAt)
        || byName;
  }
}

export function ModelSortSelect({ value, onChange }: { value: ModelSortKey; onChange: (key: ModelSortKey) => void }) {
  const { t } = useI18n();
  const labels: Record<ModelSortKey, string> = {
    smart: t('智慧排序（常用優先）', 'Smart (favorites first)'),
    name: t('名稱 A → Z', 'Name A → Z'),
    vram_desc: t('顯存 大 → 小', 'VRAM high → low'),
    vram_asc: t('顯存 小 → 大', 'VRAM low → high'),
    usage: t('使用次數最多', 'Most used'),
    recent: t('最近使用', 'Recently used'),
  };
  return <label className="gcc-sort-select" title={t('排序方式', 'Sort by')}>
    <SortAscending size={15} aria-hidden="true"/>
    <select value={value} onChange={e => onChange(e.target.value as ModelSortKey)} aria-label={t('模型排序方式', 'Model sort order')}>
      {KEYS.map(k => <option key={k} value={k}>{labels[k]}</option>)}
    </select>
  </label>;
}
