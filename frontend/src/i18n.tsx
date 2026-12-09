import { localizeApiError, translateBackendString } from './apiErrorText';
import React, { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react';

export type Locale = 'zh-TW' | 'en';

const STORAGE_KEY = 'gcc.locale';

function readInitialLocale(): Locale {
  if (typeof window === 'undefined') return 'en';
  try {
    const saved = window.localStorage.getItem(STORAGE_KEY);
    if (saved === 'en' || saved === 'zh-TW') return saved;
  } catch {
    // Ignore storage access errors.
  }
  try {
    const nav = window.navigator;
    const candidates: string[] = [];
    if (Array.isArray(nav?.languages) && nav.languages.length > 0) {
      candidates.push(...nav.languages);
    }
    if (typeof nav?.language === 'string' && nav.language) {
      candidates.push(nav.language);
    }
    const primary = candidates.find(lang => typeof lang === 'string' && lang.trim().length > 0);
    if (primary && primary.trim().toLowerCase().startsWith('zh')) {
      return 'zh-TW';
    }
  } catch {
    // Ignore navigator access errors.
  }
  return 'en';
}

export interface I18nContextValue {
  locale: Locale;
  isZh: boolean;
  setLocale: (locale: Locale) => void;
  toggleLocale: () => void;
  t: (zh: string, en: string) => string;
  formatTime: (value: string) => string;
  formatClock: (value: string) => string;
  formatNowClock: () => string;
  statusLabel: (status: string) => string;
  blockerLabel: (blocker: string) => string;
  comfyRoleLabel: (role: string) => string;
  processCategoryLabel: (category: string) => string;
  translateApiText: (text: string) => string;
  /** Localized text for a thrown API error: by backend `code` first, then legacy message mapping. */
  apiErrorText: (error: unknown, fallback: string) => string;
}

const STATUS_LABELS: Record<Locale, Record<string, string>> = {
  'zh-TW': {
    queued: '排隊中',
    running: '執行中',
    completed: '已完成',
    failed: '失敗',
    cancelled: '已取消',
    cancelling: '取消中',
    unknown: '待確認',
    online: '在線',
    offline: '離線',
    maintenance: '維護中',
    system_disconnected: '系統未連線',
    system_reconnecting: '系統重連中',
  },
  en: {
    queued: 'Queued',
    running: 'Running',
    completed: 'Completed',
    failed: 'Failed',
    cancelled: 'Cancelled',
    cancelling: 'Cancelling',
    unknown: 'Unconfirmed',
    online: 'Online',
    offline: 'Offline',
    maintenance: 'Maintenance',
    system_disconnected: 'System Disconnected',
    system_reconnecting: 'Reconnecting',
  },
};

const BLOCKER_LABELS: Record<Locale, Record<string, string>> = {
  'zh-TW': {
    unsupported_capability: '不支援此能力',
    offline: '主機離線',
    maintenance: '維護中',
    unconfirmed_execution: '有執行狀態待確認的工作',
    slot_occupied: '工作槽已占用',
    different_target_node: '指定其他主機',
    thermal_guard: 'GPU 溫度保護暫緩',
    vram_cold_load_guard: '顯存不足暫緩冷載入',
    disk_pressure_guard: '磁碟空間不足保護暫緩',
    disk_headroom_guard: '可用磁碟低於保留值',
    ram_pressure_guard: 'RAM 使用率過高暫緩',
    ram_headroom_guard: '可用 RAM 不足暫緩',
    circuit_breaker_open: '連續失敗熔斷冷卻中',
    model_circuit_open: '該模型於此主機熔斷冷卻中',
    peak_tariff_deferred: '尖峰電價自動暫緩',
    no_compatible_node: '無相容主機',
  },
  en: {
    unsupported_capability: 'Unsupported capability',
    offline: 'Host offline',
    maintenance: 'In maintenance',
    unconfirmed_execution: 'Unconfirmed execution pending',
    slot_occupied: 'Execution slot occupied',
    different_target_node: 'Targeted to another host',
    thermal_guard: 'Deferred by GPU thermal guard',
    vram_cold_load_guard: 'Cold load deferred (VRAM guard)',
    disk_pressure_guard: 'Deferred by disk usage guard',
    disk_headroom_guard: 'Deferred (low free disk space)',
    ram_pressure_guard: 'Deferred by RAM pressure guard',
    ram_headroom_guard: 'Deferred (low available RAM)',
    circuit_breaker_open: 'Circuit breaker open (cooling down)',
    model_circuit_open: 'Model circuit open on this host',
    peak_tariff_deferred: 'Deferred during peak tariff',
    no_compatible_node: 'No compatible host',
  },
};

const COMFY_ROLES: Record<Locale, Record<string, string>> = {
  'zh-TW': {
    diffusion: '主模型',
    checkpoint: 'Checkpoint',
    text_encoder: '文字編碼',
    lora: 'LoRA',
    vae: 'VAE',
    controlnet: 'ControlNet',
    clip_vision: 'CLIP Vision',
    upscale: '放大模型',
  },
  en: {
    diffusion: 'Diffusion',
    checkpoint: 'Checkpoint',
    text_encoder: 'Text Encoder',
    lora: 'LoRA',
    vae: 'VAE',
    controlnet: 'ControlNet',
    clip_vision: 'CLIP Vision',
    upscale: 'Upscaler',
  },
};

const I18nContext = createContext<I18nContextValue | null>(null);

export function I18nProvider({ children }: { children: React.ReactNode }) {
  const [locale, setLocaleState] = useState<Locale>(readInitialLocale);

  const setLocale = useCallback((next: Locale) => {
    setLocaleState(next);
    try {
      window.localStorage.setItem(STORAGE_KEY, next);
    } catch {
      // Ignore storage write errors.
    }
  }, []);

  const toggleLocale = useCallback(() => {
    setLocale(locale === 'zh-TW' ? 'en' : 'zh-TW');
  }, [locale, setLocale]);

  useEffect(() => {
    document.documentElement.lang = locale === 'zh-TW' ? 'zh-Hant' : 'en';
    document.title = locale === 'zh-TW'
      ? 'GPU Control Center · 中央推論平台'
      : 'GPU Control Center · Inference Console';
  }, [locale]);

  const value = useMemo<I18nContextValue>(() => {
    const isZh = locale === 'zh-TW';
    const dateLocale = isZh ? 'zh-TW' : 'en-GB';
    return {
      locale,
      isZh,
      setLocale,
      toggleLocale,
      t: (zh: string, en: string) => (isZh ? zh : en),
      formatTime: (iso: string) => new Date(iso).toLocaleString(dateLocale, { hour12: false }),
      formatClock: (iso: string) => new Date(iso).toLocaleTimeString(dateLocale, { hour12: false }),
      formatNowClock: () => new Date().toLocaleTimeString(dateLocale, { hour12: false }),
      statusLabel: (status: string) => STATUS_LABELS[locale][status] || status,
      blockerLabel: (blocker: string) => BLOCKER_LABELS[locale][blocker] || blocker,
      comfyRoleLabel: (role: string) => COMFY_ROLES[locale][role] || (isZh ? '模型' : 'Model'),
      processCategoryLabel: (category: string) => {
        if (category === 'comfyui') return 'ComfyUI';
        if (category === 'lmstudio') return 'LM Studio';
        if (category === 'ollama') return 'Ollama';
        return isZh ? '外部程序' : 'External';
      },
      translateApiText: (text: string) => translateBackendString(text, locale),
      apiErrorText: (error: unknown, fallback: string) => localizeApiError(error, fallback, locale),
    };
  }, [locale, setLocale, toggleLocale]);

  return <I18nContext.Provider value={value}>{children}</I18nContext.Provider>;
}

export function useI18n(): I18nContextValue {
  const ctx = useContext(I18nContext);
  if (!ctx) {
    throw new Error('useI18n must be used inside I18nProvider');
  }
  return ctx;
}
