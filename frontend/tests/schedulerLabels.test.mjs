import assert from 'node:assert/strict';
import test from 'node:test';
import { resourceGuardLabel } from '../src/components/schedulerLabels.ts';

const zh = text => text;
const fallback = code => `fallback:${code}`;

test('display protection names only affected GPU indices on a multi-card host', () => {
  const node = { gpu_count: 4, display_guard_gpu_indices: [0, 3] };
  const message = resourceGuardLabel(node, 'display_gpu_guard', zh, fallback);
  assert.match(message, /^GPU 0、GPU 3（螢幕顯示用）/);
  assert.doesNotMatch(message, /GPU [12]/);
  assert.equal(resourceGuardLabel(node, 'ram_pressure_guard', zh, fallback), 'fallback:ram_pressure_guard');
});

test('display protection does not infer a card number from an older scheduler response', () => {
  assert.equal(resourceGuardLabel({ gpu_count: 4 }, 'display_gpu_guard', zh, fallback), 'fallback:display_gpu_guard');
});

test('ComfyUI counts belong to the service, even when its process spans GPUs', () => {
  const node = { comfyui_gpu_indices: [2, 3], comfyui_running: 1, comfyui_pending: 2 };
  const label = () => resourceGuardLabel(node, 'external_inference_busy', zh, fallback);
  assert.equal(label(), 'ComfyUI · GPU 2、GPU 3 · 執行中 1 筆 · 排隊 2 筆');
  node.comfyui_gpu_indices = null;
  assert.match(label(), /卡號未確認/);
  node.comfyui_running = 0;
  assert.match(label(), /執行狀態未確認/);
  node.comfyui_queue_known = true;
  assert.match(label(), /目前沒有執行任務/);
});
