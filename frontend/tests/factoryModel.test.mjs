import assert from 'node:assert/strict';
import test from 'node:test';
import { BAY_W, computeLayout, createWorld, queueBlockReason, syncWorld } from '../src/components/factoryModel.ts';

function host(gpuCount, indices) {
  return {
    node_id: 'rack',
    name: 'GPU rack',
    online: true,
    gpu_count: gpuCount,
    gpu_slots_total: 16,
    resource_guard_blockers: [],
    active_holders: indices.map((index, i) => ({
      id: String(i),
      name: `Job ${i}`,
      model: 'ollama:test',
      source: 'test',
      status: 'running',
      assigned_gpu_index: index,
    })),
  };
}

test('normal capacity waits keep their queue positions and only dispatch impediments count as blocked', () => {
  const rack = host(1, [0]);
  const queue = [
    ['slot-wait', 'waiting_slot', ['slot_occupied'], rack.node_id],
    ['comfy-wait', 'deferred', ['external_inference_busy'], rack.node_id],
    ['ready', 'dispatch_ready', [], rack.node_id],
    ['thermal', 'waiting_slot', ['slot_occupied', 'thermal_guard'], rack.node_id],
    ['unknown-holder', 'waiting_slot', ['unconfirmed_execution'], rack.node_id],
    ['no-host', 'no_compatible_node', ['no_compatible_node'], null],
  ].map(([id, action, blockers, node]) => ({
    job_id: id, name: id, source: 'test', effective_model: 'ollama:test', wait_seconds: 3600,
    decision_action: action, blockers, recommended_node_id: node,
  }));
  const layout = computeLayout([rack], queue);
  assert.equal(layout.stations.get(rack.node_id).queued, 5);
  assert.equal(layout.stations.get(rack.node_id).blockedQueued, 2);
  assert.equal(layout.lobbyBlocked, 1);
  assert.equal(queueBlockReason(queue[3]), 'thermal_guard');

  const world = createWorld();
  syncWorld(world, layout, queue, new Map(), true, value => value);
  const actors = queue.map(q => world.actors.get(q.job_id));
  assert.deepEqual(actors.map(actor => actor.info.status), ['queued', 'queued', 'queued', 'blocked', 'blocked', 'blocked']);
  assert.deepEqual(actors.map(actor => actor.restMood), ['idle', 'idle', 'idle', 'blocked', 'blocked', 'blocked']);
  assert.deepEqual(actors.map(actor => actor.ticket), [1, 2, 3, 4, 5, 1]);
  assert.equal(actors[0].info.detail, 'slot_occupied');
});

test('physical GPU tiles are independent of parallel jobs and scheduler slots', () => {
  const node = host(4, [2, 2, 2, 1, 0, 0, 1, 0, 1, 0, 2, 1]);
  const layout = computeLayout([node], []);
  const station = layout.stations.get(node.node_id);
  const empty = computeLayout([host(4, [])], []);
  assert.equal(station.bays, 4);
  assert.equal(station.cabW, 4 * BAY_W + 0.6);
  assert.equal(layout.key, empty.key);
  assert.equal(station.workers.length, 12);
  assert.deepEqual(station.workers.map(worker => worker.column), node.active_holders.map(holder => holder.assigned_gpu_index));

  const world = createWorld();
  syncWorld(world, layout, [], new Map(), true, value => value);
  const actors = [...world.actors.values()];
  assert.equal(actors.length, 12);
  assert.equal(new Set(actors.map(actor => `${actor.x}:${actor.z}`)).size, 12);
});

test('unassigned jobs and worker overflow use separate floor space without adding GPU tiles', () => {
  const rack = host(1, [0, 0, 0, 0, 0, null, 2]);
  const station = computeLayout([rack], []).stations.get(rack.node_id);
  assert.equal(station.bays, 1);
  assert.deepEqual(station.workers.map(({ column, row }) => [column, row]), [
    [0, 0], [0, 1], [0, 2], [0, 3], [1, 0], [1, 1], [1, 2],
  ]);

  const cpu = host(0, [null]);
  const cpuStation = computeLayout([cpu], []).stations.get(cpu.node_id);
  assert.equal(cpuStation.bays, 0);
  assert.equal(cpuStation.workers.length, 1);
});
