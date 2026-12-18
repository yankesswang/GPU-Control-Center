/*
 * Renderer-independent model of the dispatch factory.
 * Turns scheduler snapshots into worker actors on a ground plane (x, z) and animates the
 * transitions between snapshots: walking along aisles when a job is rerouted, visiting a bay
 * when a short job finished between polls, and leaving through the door or to the scrap bin.
 * Every target position derives from the central scheduler state; nothing here owns task state.
 * Character state machine + game loop structure follows pablodelucca/pixel-agents (MIT).
 */
import type { Job, SchedulerNodeState, SchedulerQueuePlanItem } from '../api';

export type LineHealth = 'running' | 'stuck' | 'idle' | 'blocked' | 'offline' | 'maintenance';
export type RestMood = 'idle' | 'blocked' | 'work' | 'stuck';
export type Mood = RestMood | 'walk';
export type Leaving = null | 'done' | 'failed' | 'gone';

export interface ActorInfo { id: string; name: string; source: string; model: string; status: string; detail: string }
export interface Point { x: number; z: number }

export interface Actor {
  id: string;
  info: ActorInfo;
  hue: number;
  x: number;
  z: number;
  heading: number;
  path: Point[];
  targetKey: string;
  target: Point;
  restMood: RestMood;
  mood: Mood;
  /** Heading to face once at rest (radians, three.js Y rotation). */
  restHeading: number;
  leaving: Leaving;
  celebrate: number;
  jump: number;
  phase: number;
  progress: number | null;
  waitSeconds: number;
  /** Seconds left working at a bay before heading out (short jobs finished between polls). */
  hold: number;
  exitTo: Point | null;
  /** Place in the host's waiting line (1 = next), null when not queued. */
  ticket: number | null;
}

export interface World { actors: Map<string, Actor>; synced: boolean; seen: Set<string>; vanished: { x: number; z: number; failed: boolean }[] }

type Holder = SchedulerNodeState['active_holders'][number];
interface WorkerPosition { holder: Holder; column: number; row: number }

export interface Station {
  node: SchedulerNodeState;
  health: LineHealth;
  bays: number;
  workers: WorkerPosition[];
  cabW: number;
  workWidth: number;
  cellW: number;
  x: number;
  z: number;
  row: number;
  queued: number;
  blockedQueued: number;
}

export interface FactoryLayout {
  stations: Map<string, Station>;
  rows: number;
  spineX: number;
  door: Point;
  bin: Point;
  bounds: { minX: number; maxX: number; minZ: number; maxZ: number };
  lobbyQueued: number;
  lobbyBlocked: number;
  key: string;
}

export const BAY_W = 0.95;
export const CAB_D = 1.1;
export const CAB_H = 2.1;
export const MAX_LINE = 8;
export const HEALTH_COLOR: Record<LineHealth, string> = {
  running: '#5fe08f', stuck: '#f2c14e', idle: '#6cc3f0', blocked: '#f2c14e', offline: '#f0716a', maintenance: '#b59cf2',
};
// Per-card load ramp, also used by the dispatch floor legend.
export const LOAD_STOPS: [number, string][] = [[0, '#2d6f8c'], [0.35, '#3fcf7f'], [0.65, '#f2c14e'], [0.85, '#f08a3e'], [1, '#f0504a']];
const CELL_D = 6.4;
const WORK_ROWS = 4;
const WORK_ROW_SPACING = 0.52;
export const QUEUE_Z = 3.05;
const WALK = 1.7;
const VISIT_HOLD = 1.4;
const GHOST_WINDOW_MS = 20_000;
const MAX_GHOSTS = 6;
const FACE_CABINET = Math.PI;
const FACE_RIGHT = Math.PI / 2;

export function sourceHue(source: string): number {
  let h = 0;
  for (let i = 0; i < source.length; i++) h = (h * 31 + source.charCodeAt(i)) >>> 0;
  return h % 360;
}

export function lineHealth(node: SchedulerNodeState): LineHealth {
  if (!node.online) return 'offline';
  if (node.maintenance) return 'maintenance';
  if (node.circuit_state === 'open' || node.thermal_hard_blocked ||
      node.resource_guard_blockers.some(code => code !== 'external_inference_busy')) return 'blocked';
  if (node.comfyui_running) return 'running';
  if (!node.active_holders.length) return 'idle';
  return node.active_holders.every(h => h.status === 'unknown') ? 'stuck' : 'running';
}

const QUEUE_WAIT_REASONS = new Set(['slot_occupied', 'external_inference_busy']);

export function queueBlockReason(item: SchedulerQueuePlanItem): string | undefined {
  const { blockers, decision_action: action } = item;
  return blockers.find(reason => !QUEUE_WAIT_REASONS.has(reason))
    ?? (action === 'rejected' || action === 'no_compatible_node'
      || (action === 'deferred' && blockers.length === 0) ? action : undefined);
}

export function crateBlocked(item: SchedulerQueuePlanItem): boolean {
  return queueBlockReason(item) !== undefined;
}

export function modelShort(model: string): string {
  const name = model.includes(':') ? model.slice(model.indexOf(':') + 1) : model;
  return name.replace(/\.safetensors$|\.gguf$/i, '');
}

function placeWorkers(node: SchedulerNodeState, bays: number): WorkerPosition[] {
  const usedRows = new Map<number, number>();
  let sideWorkers = 0;
  return node.active_holders.map(holder => {
    const column = holder.assigned_gpu_index ?? (holder.gpu_indices?.length === 1 ? holder.gpu_indices[0] : null);
    if (column != null && Number.isInteger(column) && column >= 0 && column < bays) {
      const row = usedRows.get(column) ?? 0;
      if (row < WORK_ROWS) {
        usedRows.set(column, row + 1);
        return { holder, column, row };
      }
    }
    // Unassigned workers and overflow stand beside the cabinet, with no extra GPU tiles.
    const slot = sideWorkers++;
    return { holder, column: bays + Math.floor(slot / WORK_ROWS), row: slot % WORK_ROWS };
  });
}

export function computeLayout(nodes: SchedulerNodeState[], queue: SchedulerQueuePlanItem[]): FactoryLayout {
  const n = Math.max(1, nodes.length);
  const cols = n <= 3 ? n : n <= 4 ? 2 : n <= 9 ? 3 : 4;
  const stations = new Map<string, Station>();
  let maxX = 0;
  const rowCursor: number[] = [];
  nodes.forEach((node, i) => {
    const row = Math.floor(i / cols);
    const bays = Math.max(0, node.gpu_count || 0);
    const workers = placeWorkers(node, bays);
    const cabW = Math.max(1, bays) * BAY_W + 0.6;
    const columns = workers.reduce((max, worker) => Math.max(max, worker.column + 1), Math.max(1, bays));
    const workWidth = columns * BAY_W + 0.6;
    const cellW = Math.max(workWidth + 3.4, 6);
    const start = rowCursor[row] ?? 0;
    const x = start + (cellW - workWidth + cabW) / 2;
    rowCursor[row] = start + cellW;
    maxX = Math.max(maxX, rowCursor[row]);
    stations.set(node.node_id, { node, health: lineHealth(node), bays, workers, cabW, workWidth, cellW, x, z: row * CELL_D, row, queued: 0, blockedQueued: 0 });
  });
  let lobbyQueued = 0;
  let lobbyBlocked = 0;
  for (const item of queue) {
    const s = item.recommended_node_id ? stations.get(item.recommended_node_id) : undefined;
    const blocked = crateBlocked(item) ? 1 : 0;
    if (s) { s.queued++; s.blockedQueued += blocked; } else { lobbyQueued++; lobbyBlocked += blocked; }
  }
  const rows = Math.ceil(nodes.length / cols) || 1;
  const midZ = ((rows - 1) * CELL_D) / 2 + 2.2;
  const key = [...stations.values()].map(s => `${s.node.node_id}:${s.bays}:${s.workWidth}`).join(',');
  return {
    stations,
    rows,
    spineX: -1.4,
    door: { x: -5.2, z: midZ },
    bin: { x: -5.0, z: midZ - 2.6 },
    bounds: { minX: -6.5, maxX: maxX + 0.5, minZ: -1.6, maxZ: (rows - 1) * CELL_D + 4.4 },
    lobbyQueued,
    lobbyBlocked,
    key,
  };
}

function bayPoint(s: Station, column: number, row = 0): Point {
  return {
    x: s.x - s.cabW / 2 + 0.3 + BAY_W * (column + 0.5),
    z: s.z + CAB_D / 2 + 0.5 + row * WORK_ROW_SPACING,
  };
}
function linePoint(layout: FactoryLayout, s: Station | null, k: number, n: number): Point {
  const shown = Math.min(n, MAX_LINE);
  if (!s) return { x: -3.4, z: layout.door.z + 1.4 + k * Math.min(0.6, 3 / Math.max(1, shown)) };
  const spacing = Math.min(0.62, (s.cellW - 1.2) / Math.max(1, shown));
  return { x: s.x - s.cabW / 2 + s.workWidth - 0.25 - k * spacing, z: s.z + QUEUE_Z };
}
export function aisleZ(row: number) { return row * CELL_D + 3.5; }

function rowOf(layout: FactoryLayout, p: Point): number | null {
  if (p.x < layout.spineX - 0.3) return null;
  return Math.max(0, Math.min(layout.rows - 1, Math.round((p.z - 1.5) / CELL_D)));
}

/** Walk along the aisle in front of each row; rows connect through the spine next to the lobby. */
function route(layout: FactoryLayout, from: Point, to: Point): Point[] {
  const rf = rowOf(layout, from);
  const rt = rowOf(layout, to);
  const pts: Point[] = [];
  if (rf === null) pts.push({ x: layout.spineX, z: from.z });
  else pts.push({ x: from.x, z: aisleZ(rf) });
  if (rt === null) {
    if (rf !== null) pts.push({ x: layout.spineX, z: aisleZ(rf) });
    pts.push({ x: layout.spineX, z: to.z });
  } else {
    if (rf === null || rf !== rt) {
      if (rf !== null) pts.push({ x: layout.spineX, z: aisleZ(rf) });
      pts.push({ x: layout.spineX, z: aisleZ(rt) });
    }
    pts.push({ x: to.x, z: aisleZ(rt) });
  }
  pts.push(to);
  const out: Point[] = [];
  let prev = from;
  for (const p of pts) {
    if (Math.hypot(p.x - prev.x, p.z - prev.z) > 0.05) out.push(p);
    prev = p;
  }
  return out;
}

export function createWorld(): World { return { actors: new Map(), synced: false, seen: new Set(), vanished: [] }; }

function pickBay(world: World, s: Station): number {
  const taken = new Set<number>();
  for (const worker of s.workers) taken.add(worker.column);
  for (const a of world.actors.values()) {
    if (a.targetKey.startsWith(`visit:${s.node.node_id}:`)) taken.add(Number(a.targetKey.slice(a.targetKey.lastIndexOf(':') + 1)));
  }
  for (let i = 0; i < s.bays; i++) if (!taken.has(i)) return i;
  return Math.floor(Math.random() * s.bays);
}

function exitPoint(layout: FactoryLayout, leaving: Leaving): Point {
  return leaving === 'failed' ? { x: layout.bin.x + 0.7, z: layout.bin.z } : { x: layout.door.x + 0.6, z: layout.door.z };
}

function visitThenExit(world: World, layout: FactoryLayout, a: Actor, s: Station) {
  const i = pickBay(world, s);
  a.targetKey = `visit:${s.node.node_id}:${i}`;
  a.target = bayPoint(s, i);
  a.path = route(layout, a, a.target);
  a.hold = VISIT_HOLD;
  a.exitTo = exitPoint(layout, a.leaving);
  a.restHeading = FACE_CABINET;
}

function lineNode(key: string): string {
  if (!key.startsWith('line:')) return '';
  return key.slice(5, key.lastIndexOf(':'));
}

interface Desired { key: string; at: Point; mood: RestMood; heading: number; info: ActorInfo; hue: number; progress: number | null; wait: number; ticket: number | null }

function newActor(id: string, info: ActorInfo, hue: number, at: Point, mood: RestMood): Actor {
  return {
    id, info, hue, x: at.x, z: at.z, heading: FACE_RIGHT, path: [], targetKey: '', target: at,
    restMood: mood, mood, restHeading: FACE_RIGHT, leaving: null, celebrate: 0, jump: 0,
    phase: Math.random() * 10, progress: null, waitSeconds: 0, hold: 0, exitTo: null, ticket: null,
  };
}

export function syncWorld(
  world: World,
  layout: FactoryLayout,
  queue: SchedulerQueuePlanItem[],
  jobsById: Map<string, Job>,
  snap: boolean,
  blockerText: (b: string) => string,
) {
  const desired = new Map<string, Desired>();
  const live = new Set<string>();
  for (const s of layout.stations.values()) {
    for (const { holder: h, column, row } of s.workers) {
      live.add(h.id);
      const job = jobsById.get(h.id);
      desired.set(h.id, {
        key: `bay:${s.node.node_id}:${column}:${row}`,
        at: bayPoint(s, column, row),
        mood: h.status === 'unknown' ? 'stuck' : 'work',
        heading: FACE_CABINET,
        info: { id: h.id, name: h.name, source: h.source, model: modelShort(h.model), status: h.status, detail: s.node.name },
        hue: sourceHue(h.source),
        progress: job && job.progress > 0 ? Math.min(100, job.progress) : null,
        wait: 0,
        ticket: null,
      });
    }
  }
  const groups = new Map<string, SchedulerQueuePlanItem[]>();
  for (const item of queue) {
    live.add(item.job_id);
    const g = item.recommended_node_id && layout.stations.has(item.recommended_node_id) ? item.recommended_node_id : '';
    groups.set(g, [...(groups.get(g) || []), item]);
  }
  for (const [g, items] of groups) {
    const s = g ? layout.stations.get(g)! : null;
    items.slice(0, MAX_LINE).forEach((item, k) => {
      if (desired.has(item.job_id)) return;
      const blocked = crateBlocked(item);
      desired.set(item.job_id, {
        key: `line:${g}:${k}`,
        at: linePoint(layout, s, k, items.length),
        mood: blocked ? 'blocked' : 'idle',
        heading: s ? FACE_RIGHT : -Math.PI / 2,
        info: {
          id: item.job_id, name: item.name, source: item.source, model: modelShort(item.effective_model),
          status: blocked ? 'blocked' : 'queued',
          detail: item.blockers.map(blockerText).join('、') || (blocked ? item.decision_action : s?.node.name ?? ''),
        },
        hue: sourceHue(item.source),
        progress: null,
        wait: item.wait_seconds,
        ticket: k + 1,
      });
    });
  }

  const firstSync = !world.synced;
  world.synced = true;
  for (const [id, d] of desired) {
    world.seen.add(id);
    let a = world.actors.get(id);
    if (!a) {
      const atTarget = firstSync || snap;
      a = newActor(id, d.info, d.hue, atTarget ? d.at : { x: layout.door.x + 0.6, z: layout.door.z }, d.mood);
      a.heading = d.heading;
      world.actors.set(id, a);
      if (!atTarget) a.path = route(layout, a, d.at);
    }
    a.info = d.info;
    a.hue = d.hue;
    a.restMood = d.mood;
    a.restHeading = d.heading;
    a.progress = d.progress;
    a.waitSeconds = d.wait;
    a.ticket = d.ticket;
    a.leaving = null;
    a.hold = 0;
    a.exitTo = null;
    const moved = Math.abs(a.target.x - d.at.x) > 0.01 || Math.abs(a.target.z - d.at.z) > 0.01;
    if (a.targetKey !== d.key || moved) {
      if (snap) { a.x = d.at.x; a.z = d.at.z; a.path = []; }
      else {
        if (d.key.startsWith('bay:') && a.targetKey && !a.targetKey.startsWith('bay:')) a.jump = 0.5;
        a.path = route(layout, a, d.at);
      }
      a.targetKey = d.key;
      a.target = d.at;
    }
  }
  for (const [id, a] of world.actors) {
    if (desired.has(id) || a.leaving) continue;
    if (live.has(id) || snap) { world.actors.delete(id); continue; }
    const job = jobsById.get(id);
    const status = job?.status;
    a.ticket = null;
    a.leaving = status === 'completed' ? 'done' : status === 'failed' || status === 'cancelled' ? 'failed' : 'gone';
    a.info = { ...a.info, status: status || a.info.status };
    // A queued worker that finished between polls never reached a bay: walk it into the machine first.
    const ranOn = layout.stations.get(job?.node_id || '') || layout.stations.get(lineNode(a.targetKey));
    if (a.leaving !== 'gone' && !a.targetKey.startsWith('bay:') && ranOn) { visitThenExit(world, layout, a, ranOn); continue; }
    if (a.leaving === 'done') a.celebrate = 0.9;
    a.targetKey = 'exit';
    a.target = exitPoint(layout, a.leaving);
    a.path = route(layout, a, a.target);
  }
  // Jobs dispatched and finished entirely between two polls: show them as quick visitors.
  if (!firstSync && !snap) {
    const now = Date.now();
    let spawned = 0;
    for (const job of jobsById.values()) {
      if (spawned >= MAX_GHOSTS) break;
      if (world.seen.has(job.id) || world.actors.has(job.id)) continue;
      if (job.status !== 'completed' && job.status !== 'failed') continue;
      if (!job.finished_at || now - new Date(job.finished_at).getTime() > GHOST_WINDOW_MS) continue;
      const s = layout.stations.get(job.node_id || '');
      if (!s) continue;
      world.seen.add(job.id);
      const a = newActor(
        job.id,
        { id: job.id, name: job.name, source: job.source, model: modelShort(job.model), status: job.status, detail: s.node.name },
        sourceHue(job.source),
        { x: layout.door.x + 0.6, z: layout.door.z },
        'work',
      );
      a.leaving = job.status === 'completed' ? 'done' : 'failed';
      world.actors.set(job.id, a);
      visitThenExit(world, layout, a, s);
      spawned++;
    }
  } else {
    for (const job of jobsById.values()) world.seen.add(job.id);
  }
  if (world.seen.size > 5000) world.seen = new Set([...world.seen].slice(-2000));
}

function turnToward(current: number, target: number, maxStep: number): number {
  let d = target - current;
  while (d > Math.PI) d -= Math.PI * 2;
  while (d < -Math.PI) d += Math.PI * 2;
  return current + Math.sign(d) * Math.min(Math.abs(d), maxStep);
}

export function updateWorld(world: World, layout: FactoryLayout, dt: number, reduced: boolean) {
  for (const [id, a] of world.actors) {
    if (a.jump > 0) a.jump = Math.max(0, a.jump - dt);
    if (a.celebrate > 0) { a.celebrate -= dt; a.mood = 'idle'; continue; }
    if (a.path.length) {
      const wp = a.path[0];
      const dx = wp.x - a.x;
      const dz = wp.z - a.z;
      const dist = Math.hypot(dx, dz);
      if (reduced || dist < 0.02) { a.x = wp.x; a.z = wp.z; a.path.shift(); }
      else {
        const step = Math.min(dist, WALK * (a.leaving ? 1.8 : 1) * dt);
        a.x += (dx / dist) * step;
        a.z += (dz / dist) * step;
        a.heading = reduced ? Math.atan2(dx, dz) : turnToward(a.heading, Math.atan2(dx, dz), 10 * dt);
        a.mood = 'walk';
      }
      continue;
    }
    if (a.leaving && a.hold > 0) {
      a.mood = 'work';
      a.heading = turnToward(a.heading, FACE_CABINET, 10 * dt);
      a.hold -= dt;
      if (a.hold <= 0) {
        if (a.leaving === 'done') a.celebrate = 0.9;
        a.targetKey = 'exit';
        a.target = a.exitTo || exitPoint(layout, a.leaving);
        a.path = route(layout, a, a.target);
      }
      continue;
    }
    if (a.leaving) {
      world.vanished.push({ x: a.x, z: a.z, failed: a.leaving === 'failed' });
      world.actors.delete(id);
      continue;
    }
    a.mood = a.restMood;
    a.heading = reduced ? a.restHeading : turnToward(a.heading, a.restHeading, 8 * dt);
  }
}
