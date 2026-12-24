// Request bodies sent by the Scheduler panel, kept pure so they can be unit-tested.
import type { SchedulerPolicy, SchedulerPolicyMode, SchedulerPolicyPreset, SlaClass } from '../api';

/** PUT /api/scheduler/policy body. Numeric fields are coerced; newer optional weights fall back to server defaults. */
export function buildPolicyPayload(nextPolicy: SchedulerPolicy, applyPreset: boolean) {
  return {
    mode: nextPolicy.mode,
    apply_preset: applyPreset,
    weight_priority: Number(nextPolicy.weight_priority),
    weight_aging: Number(nextPolicy.weight_aging),
    weight_deadline: Number(nextPolicy.weight_deadline),
    weight_fairness: Number(nextPolicy.weight_fairness),
    weight_warm_affinity: Number(nextPolicy.weight_warm_affinity),
    weight_cache_affinity: Number(nextPolicy.weight_cache_affinity ?? 1.6),
    weight_compute: Number(nextPolicy.weight_compute ?? 1.8),
    weight_idle: Number(nextPolicy.weight_idle ?? 2.2),
    weight_node_health: Number(nextPolicy.weight_node_health),
    weight_sjf: Number(nextPolicy.weight_sjf),
    aging_interval_s: Number(nextPolicy.aging_interval_s),
    fairness_window_s: Number(nextPolicy.fairness_window_s),
    max_queued_per_source: Number(nextPolicy.max_queued_per_source),
    source_weights: nextPolicy.source_weights || {},
    thermal_soft_c: Number(nextPolicy.thermal_soft_c),
    thermal_hard_c: Number(nextPolicy.thermal_hard_c),
    vram_guard_pct: Number(nextPolicy.vram_guard_pct),
    ram_guard_pct: Number(nextPolicy.ram_guard_pct),
    ram_min_available_gb: Number(nextPolicy.ram_min_available_gb),
    memory_psi_guard_pct: Number(nextPolicy.memory_psi_guard_pct),
    disk_guard_pct: Number(nextPolicy.disk_guard_pct ?? 95),
    disk_min_free_gb: Number(nextPolicy.disk_min_free_gb ?? 10),
    protect_display_gpu: Boolean(nextPolicy.protect_display_gpu),
    auto_resource_recovery: Boolean(nextPolicy.auto_resource_recovery),
    idle_cache_release_s: Number(nextPolicy.idle_cache_release_s ?? 300),
    recovery_idle_s: Number(nextPolicy.recovery_idle_s),
    recovery_cooldown_s: Number(nextPolicy.recovery_cooldown_s),
    comfyui_busy_penalty: Number(nextPolicy.comfyui_busy_penalty),
    defer_batch_on_peak_tariff: Boolean(nextPolicy.defer_batch_on_peak_tariff),
    route_reservation_s: Number(nextPolicy.route_reservation_s),
    routing_margin: Number(nextPolicy.routing_margin),
    circuit_breaker_threshold: Number(nextPolicy.circuit_breaker_threshold ?? 3),
    circuit_breaker_cooldown_s: Number(nextPolicy.circuit_breaker_cooldown_s ?? 60),
    host_preference: nextPolicy.host_preference ?? 'auto',
    host_preference_order: nextPolicy.host_preference_order ?? [],
    weight_host_preference: Number(nextPolicy.weight_host_preference ?? 3),
  };
}

/** Saved custom host order followed by hosts not yet ranked; ids of removed hosts are dropped. */
export function customHostOrder(saved: string[] | undefined, nodeIds: string[]): string[] {
  const known = new Set(nodeIds);
  const ranked = (saved || []).filter((id, i, arr) => known.has(id) && arr.indexOf(id) === i);
  return [...ranked, ...nodeIds.filter(id => !ranked.includes(id))];
}

/** Move one host up (delta -1) or down (+1) in the order; out-of-range moves return the order unchanged. */
export function moveHost(order: string[], nodeId: string, delta: -1 | 1): string[] {
  const from = order.indexOf(nodeId);
  const to = from + delta;
  if (from < 0 || to < 0 || to >= order.length) return order;
  const next = [...order];
  [next[from], next[to]] = [next[to], next[from]];
  return next;
}

export interface SimulationForm {
  model: string;
  source: string;
  sla: SlaClass;
  priority: string;
  tokens: string;
  deadline: string;
  fallback: string;
  sessionId: string;
}

/** POST /api/scheduler/simulate body from the simulator form's raw input strings. */
export function buildSimulationBody(form: SimulationForm): Record<string, unknown> {
  const body: Record<string, unknown> = {
    model: form.model,
    source: form.source.trim() || 'simulator',
    sla_class: form.sla,
    priority: Number(form.priority) || 0,
    max_tokens: Number(form.tokens) || 256,
  };
  if (form.deadline.trim()) body.deadline_seconds = Number(form.deadline);
  if (form.fallback.trim()) body.fallback_models = [form.fallback.trim()];
  if (form.sessionId.trim()) body.session_id = form.sessionId.trim();
  return body;
}

/** Add or replace a per-service fair-share weight; returns null when the input is invalid. */
export function withSourceWeight(weights: Record<string, number> | undefined, name: string, rawWeight: string): Record<string, number> | null {
  const key = name.trim();
  const val = Number(rawWeight);
  if (!key || !Number.isFinite(val) || val < 0.1 || val > 10) return null;
  return { ...(weights || {}), [key]: Number(val.toFixed(2)) };
}

/** Stage the API-provided preset locally so later tuning survives the final save. */
export function selectPolicyPreset(policy: SchedulerPolicy, mode: SchedulerPolicyMode, presets: Record<SchedulerPolicyMode, SchedulerPolicyPreset> | undefined): SchedulerPolicy {
  return { ...policy, ...presets?.[mode]?.weights, mode };
}
