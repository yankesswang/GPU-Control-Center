import { type SchedulerPolicyMode, type SlaClass } from '../api';

export function resourceGuardLabel(code: string): string {
  const labels: Record<string, string> = {
    ram_pressure_guard: 'RAM 使用率過高 / RAM pressure',
    ram_headroom_guard: '可用 RAM 不足 / Low available RAM',
    memory_stall_guard: '記憶體停滯 / Memory stalls',
    disk_pressure_guard: '磁碟使用率過高 / Disk pressure',
    disk_headroom_guard: '可用磁碟空間不足 / Low free disk space',
    display_gpu_guard: '桌面 GPU 忙碌 / Display GPU busy',
    external_inference_busy: 'ComfyUI 執行中 / ComfyUI active',
  };
  return labels[code] || code;
}

export const MODE_ORDER: SchedulerPolicyMode[] = [
  'balanced',
  'compute_first',
  'idle_first',
  'throughput_warm',
  'latency_first',
  'fair_share',
  'thermal_eco',
];

export function idleStateLabel(state: string | undefined, t: (zh: string, en: string) => string): string {
  switch (state) {
    case 'idle':
      return t('閒置', 'Idle');
    case 'light':
      return t('輕載', 'Light');
    case 'busy':
      return t('忙碌', 'Busy');
    case 'occupied':
      return t('佔用', 'Occupied');
    default:
      return '—';
  }
}

export function modelFitLabel(fit: string | undefined, t: (zh: string, en: string) => string): string | null {
  switch (fit) {
    case 'warm_resident':
      return t('VRAM 常駐', 'Warm VRAM');
    case 'cold_fits':
      return t('顯存充裕', 'Fits VRAM');
    case 'cold_evict':
      return t('需置換顯存', 'Evicts VRAM');
    case 'cold_spill':
      return t('顯存溢出風險', 'Spill Risk');
    default:
      return null;
  }
}

export function cacheHitLabel(hit: string | null | undefined, t: (zh: string, en: string) => string): string | null {
  switch (hit) {
    case 'session':
      return t('對話黏著', 'Session Sticky');
    case 'prefix_deep':
      return t('KV 深層前綴', 'KV Deep Prefix');
    case 'prefix_turn':
      return t('KV 對話前綴', 'KV Prefix');
    case 'prefix_system':
      return t('系統詞前綴', 'Sys Prefix');
    default:
      return null;
  }
}

export function breakdownKeyLabel(key: string, t: (zh: string, en: string) => string): string {
  switch (key) {
    case 'warm_affinity':
      return t('熱命中', 'warm');
    case 'cache_affinity':
      return t('快取黏著', 'cache');
    case 'compute':
      return t('算力', 'compute');
    case 'idle':
      return t('閒置', 'idle');
    case 'node_health':
      return t('健康', 'health');
    case 'reliability':
      return t('穩定度', 'rel');
    case 'fairness':
      return t('公平', 'fair');
    case 'priority':
      return t('優先', 'prio');
    case 'sla':
      return 'SLA';
    case 'deadline':
      return t('截止', 'ddl');
    case 'aging':
      return t('老化', 'age');
    case 'sjf':
      return 'SJF';
    case 'preference':
      return t('偏好', 'pref');
    case 'fallback_penalty':
      return t('備援', 'fb');
    default:
      return key;
  }
}

export const SLA_OPTIONS: { value: SlaClass; zh: string; en: string }[] = [
  { value: 'realtime', zh: '即時 (realtime)', en: 'Realtime' },
  { value: 'interactive', zh: '互動 (interactive)', en: 'Interactive' },
  { value: 'standard', zh: '標準 (standard)', en: 'Standard' },
  { value: 'batch', zh: '批次 (batch)', en: 'Batch' },
  { value: 'background', zh: '背景 (background)', en: 'Background' },
];

export function actionBadgeClass(action: string): string {
  if (action === 'dispatch' || action === 'dispatch_ready') return 'is-dispatch';
  if (action === 'yield') return 'is-yield';
  if (action === 'fallback' || action === 'fallback_ready' || action === 'fallback_dispatch') return 'is-fallback';
  if (action === 'defer' || action === 'deferred') return 'is-defer';
  if (action === 'reject' || action === 'reject_quota') return 'is-reject';
  return 'is-neutral';
}

export function actionLabel(action: string, t: (zh: string, en: string) => string): string {
  switch (action) {
    case 'dispatch':
    case 'dispatch_ready':
      return t('派送執行', 'Dispatch');
    case 'yield':
      return t('智慧讓位', 'Yield Route');
    case 'fallback':
    case 'fallback_ready':
    case 'fallback_dispatch':
      return t('備援降級', 'Fallback');
    case 'defer':
    case 'deferred':
      return t('保護暫緩', 'Deferred');
    case 'reject':
    case 'reject_quota':
      return t('限流拒絕', 'Quota Reject');
    case 'waiting_slot':
    case 'queue_wait':
      return t('等待工作槽', 'Wait Slot');
    case 'no_compatible_node':
      return t('無相容主機', 'No Node');
    default:
      return action;
  }
}
