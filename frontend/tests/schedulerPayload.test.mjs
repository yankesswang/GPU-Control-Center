import assert from 'node:assert/strict';
import {test} from 'node:test';
import {buildPolicyPayload, buildSimulationBody, customHostOrder, moveHost, selectPolicyPreset, withSourceWeight} from '../src/components/schedulerPayload.ts';

const policy = {
  mode: 'balanced', weight_priority: '1.5', weight_aging: 1, weight_deadline: 2.5, weight_fairness: 2.2,
  weight_warm_affinity: 2.8, weight_node_health: 1.8, weight_sjf: 0.8, aging_interval_s: '30',
  fairness_window_s: 300, max_queued_per_source: 0, source_weights: {'chat-api': 2},
  thermal_soft_c: 80, thermal_hard_c: 88, vram_guard_pct: 94, ram_guard_pct: 92, ram_min_available_gb: 4,
  memory_psi_guard_pct: 20, protect_display_gpu: 1, auto_resource_recovery: 0, recovery_idle_s: 30,
  recovery_cooldown_s: 60, comfyui_busy_penalty: 2, defer_batch_on_peak_tariff: false, route_reservation_s: 8,
  routing_margin: 1,
};

test('policy payload coerces numbers and booleans and carries apply_preset', () => {
  const body = buildPolicyPayload(policy, true);
  assert.equal(body.apply_preset, true);
  assert.equal(body.weight_priority, 1.5);
  assert.equal(body.aging_interval_s, 30);
  assert.equal(body.protect_display_gpu, true);
  assert.equal(body.auto_resource_recovery, false);
  assert.deepEqual(body.source_weights, {'chat-api': 2});
});

test('policy payload fills defaults for optional newer weights', () => {
  const body = buildPolicyPayload({...policy, source_weights: undefined}, false);
  assert.equal(body.weight_cache_affinity, 1.6);
  assert.equal(body.weight_compute, 1.8);
  assert.equal(body.weight_idle, 2.2);
  assert.equal(body.circuit_breaker_threshold, 3);
  assert.equal(body.circuit_breaker_cooldown_s, 60);
  assert.equal(body.disk_guard_pct, 95);
  assert.equal(body.disk_min_free_gb, 10);
  assert.deepEqual(body.source_weights, {});
  assert.equal(body.host_preference, 'auto');
  assert.deepEqual(body.host_preference_order, []);
  assert.equal(body.weight_host_preference, 3);
  assert.equal(body.idle_cache_release_s, 300);
  assert.equal(Object.keys(body).length, 38);
});

test('simulation body applies defaults and omits blank optional fields', () => {
  const body = buildSimulationBody({model: 'auto', source: '  ', sla: 'batch', priority: 'x', tokens: '', deadline: ' ', fallback: '', sessionId: ''});
  assert.deepEqual(body, {model: 'auto', source: 'simulator', sla_class: 'batch', priority: 0, max_tokens: 256});
});

test('simulation body includes trimmed optional fields', () => {
  const body = buildSimulationBody({model: 'm', source: ' chat ', sla: 'interactive', priority: '3', tokens: '512', deadline: '60', fallback: ' fb ', sessionId: ' s1 '});
  assert.deepEqual(body, {model: 'm', source: 'chat', sla_class: 'interactive', priority: 3, max_tokens: 512, deadline_seconds: 60, fallback_models: ['fb'], session_id: 's1'});
});

test('source weights are validated, rounded and merged', () => {
  assert.deepEqual(withSourceWeight({a: 1}, ' b ', '1.234'), {a: 1, b: 1.23});
  assert.deepEqual(withSourceWeight(undefined, 'a', '10'), {a: 10});
  assert.equal(withSourceWeight({}, '  ', '2'), null);
  assert.equal(withSourceWeight({}, 'a', '0.05'), null);
  assert.equal(withSourceWeight({}, 'a', '10.5'), null);
  assert.equal(withSourceWeight({}, 'a', 'abc'), null);
});

test('custom host order keeps saved ranking, appends new hosts and drops removed ones', () => {
  assert.deepEqual(customHostOrder(['b', 'gone', 'a', 'b'], ['a', 'b', 'c']), ['b', 'a', 'c']);
  assert.deepEqual(customHostOrder(undefined, ['a', 'b']), ['a', 'b']);
});

test('moveHost swaps neighbours and ignores out-of-range moves', () => {
  assert.deepEqual(moveHost(['a', 'b', 'c'], 'c', -1), ['a', 'c', 'b']);
  assert.deepEqual(moveHost(['a', 'b'], 'a', -1), ['a', 'b']);
  assert.deepEqual(moveHost(['a', 'b'], 'x', 1), ['a', 'b']);
});


test('staging a preset preserves host preferences and final tuning is saved without reapplying it', () => {
  const original = {...policy, host_preference: 'custom', host_preference_order: ['a', 'b'], weight_host_preference: 5};
  const presets = {compute_first: {weights: {weight_compute: 4.5, weight_idle: 1.5, defer_batch_on_peak_tariff: false}}};
  const staged = selectPolicyPreset(original, 'compute_first', presets);
  assert.equal(original.mode, 'balanced');
  assert.equal(staged.mode, 'compute_first');
  assert.equal(staged.weight_compute, 4.5);
  assert.deepEqual(staged.host_preference_order, ['a', 'b']);
  assert.equal(staged.weight_host_preference, 5);
  const body = buildPolicyPayload({...staged, weight_compute: 3.5}, false);
  assert.equal(body.apply_preset, false);
  assert.equal(body.weight_compute, 3.5);
  assert.equal(body.host_preference, 'custom');
});
