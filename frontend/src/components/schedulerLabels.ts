import type { SchedulerNodeState, SchedulerPolicyMode, SlaClass } from '../api';

type Translate = (zh: string, en: string) => string;

export function comfyActivity(node: SchedulerNodeState, t: Translate, inline = false): string {
  const cards = node.comfyui_gpu_indices;
  const running = node.comfyui_running;
  const pending = node.comfyui_pending;
  const location = cards?.length ? cards.map(i => `GPU ${i}`).join(t('、', ', ')) : t('卡號未確認', 'GPU unknown');
  const status = running ? t(`執行中 ${running} 筆`, `${running} running`)
    : node.comfyui_queue_known ? t('目前沒有執行任務', 'No jobs running') : t('執行狀態未確認', 'Queue unknown');
  const waiting = pending ? t(` · 排隊 ${pending} 筆`, ` · ${pending} pending`) : '';
  return inline ? `ComfyUI · ${status}${waiting}` : `ComfyUI · ${location} · ${status}${waiting}`;
}

export function resourceGuardLabel(
  node: SchedulerNodeState, code: string, t: (zh: string, en: string) => string,
  blockerLabel: (code: string) => string,
): string {
  if (code === 'external_inference_busy') return comfyActivity(node, t);
  const indices = node.display_guard_gpu_indices;
  if (code !== 'display_gpu_guard' || !indices?.length) return blockerLabel(code);
  const cards = indices.map(index => `GPU ${index}`).join(t('、', ', '));
  return t(
    `${cards}（螢幕顯示用）負載過高，可能用到${indices.length === 1 ? '這張卡' : '這些卡'}的任務暫緩`,
    `${cards} (display) under heavy load. Jobs that may use ${indices.length === 1 ? 'this card' : 'these cards'} are delayed.`,
  );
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
    case 'drain':
      return t('高優先換手', 'Drain for Priority');
    case 'blocked':
      return t('未派工原因', 'Not Dispatched');
    default:
      return action;
  }
}


/** Plain-language labels for the scheduler's existing policy modes. */
export const SCHEDULING_GOALS: Record<SchedulerPolicyMode, { zh: string; en: string; descZh: string; descEn: string }> = {
  balanced: { zh: '綜合平衡（推薦）', en: 'Balanced (recommended)', descZh: '綜合模型是否已載入、主機負載與速度，適合一般使用。', descEn: 'Balance loaded models, host load and speed for everyday use.' },
  compute_first: { zh: '運算速度優先', en: 'Prioritize speed', descZh: '更重視算力與過往實測速度，偏向選擇運算較快的主機。', descEn: 'Favor hosts with more compute power and faster measured performance.' },
  idle_first: { zh: '分散主機負載', en: 'Spread the load', descZh: '更重視主機是否空閒，減少任務集中在同一台。', descEn: 'Favor idle hosts to reduce work piling up on one machine.' },
  throughput_warm: { zh: '減少模型切換', en: 'Reduce model switching', descZh: '偏好已載入所需模型或可沿用快取的主機，減少重新載入。', descEn: 'Favor loaded models and reusable caches to reduce reloads.' },
  latency_first: { zh: '即時互動優先', en: 'Prioritize interactive work', descZh: '更重視即時請求、截止時間與短任務，縮短互動等待。', descEn: 'Favor realtime requests, deadlines and short jobs to reduce interactive waits.' },
  fair_share: { zh: '各服務公平分配', en: 'Share across services', descZh: '避免單一服務長期佔用資源，讓其他服務也有執行機會。', descEn: 'Give other services a turn when one service submits a large workload.' },
  thermal_eco: { zh: '溫控與離峰執行', en: 'Favor cooler, off-peak work', descZh: '更重視溫度與資源餘裕，尖峰電價時暫緩可延後的背景任務。', descEn: 'Favor cooler hosts and resource headroom; defer eligible background work at peak tariffs.' },
};
