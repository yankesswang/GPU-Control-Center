import { FactoryActivity } from './FactoryActivity';
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import type { GPU, Job, Node, SchedulerNodeState, SchedulerQueuePlanItem } from '../api';
import { useI18n } from '../i18n';
import {
  BAY_W, CAB_D, CAB_H, HEALTH_COLOR, LOAD_STOPS, MAX_LINE, aisleZ,
  computeLayout, createWorld, syncWorld, updateWorld,
  type Actor, type FactoryLayout, type Point, type Station,
} from './factoryModel';

type ScreenPoint = [number, number];
type Project = (x: number, z: number, height?: number) => ScreenPoint;

const X = Math.sqrt(3) / 2;
const Y = 0.5;
const LOAD_RGB = LOAD_STOPS.map(([stop, hex]) => {
  const rgb = Number.parseInt(hex.slice(1), 16);
  return { stop, channels: [rgb >> 16, (rgb >> 8) & 255, rgb & 255] };
});

function loadColor(percent: number | null | undefined) {
  if (percent == null || !Number.isFinite(percent)) return '#344b54';
  const fraction = Math.min(1, Math.max(0, percent / 100));
  const next = LOAD_RGB.findIndex(({ stop }) => fraction <= stop);
  if (next <= 0) return LOAD_STOPS[0][1];
  const from = LOAD_RGB[next - 1];
  const to = LOAD_RGB[next];
  const mix = (fraction - from.stop) / (to.stop - from.stop);
  return `rgb(${from.channels.map((start, i) => Math.round(start + (to.channels[i] - start) * mix)).join(',')})`;
}

function polygon(ctx: CanvasRenderingContext2D, color: string, points: ScreenPoint[]) {
  ctx.beginPath();
  ctx.moveTo(...points[0]);
  for (const point of points.slice(1)) ctx.lineTo(...point);
  ctx.closePath();
  ctx.fillStyle = color;
  ctx.fill();
}

function plane(project: Project, x: number, z: number, w: number, d: number, y = 0): ScreenPoint[] {
  return [project(x, z, y), project(x + w, z, y), project(x + w, z + d, y), project(x, z + d, y)];
}

function box(ctx: CanvasRenderingContext2D, project: Project, x: number, z: number, w: number, d: number,
  h: number, colors: [top: string, front: string, side: string]) {
  const ground = plane(project, x, z, w, d);
  const roof = plane(project, x, z, w, d, h);
  polygon(ctx, colors[1], [roof[3], roof[2], ground[2], ground[3]]);
  polygon(ctx, colors[2], [roof[1], roof[2], ground[2], ground[1]]);
  polygon(ctx, colors[0], roof);
}

function ellipse(ctx: CanvasRenderingContext2D, color: string, x: number, y: number, rx: number, ry: number) {
  ctx.beginPath();
  ctx.ellipse(x, y, rx, ry, 0, 0, Math.PI * 2);
  ctx.fillStyle = color;
  ctx.fill();
}

function label(ctx: CanvasRenderingContext2D, text: string, [x, y]: ScreenPoint, color = '#d9e6eb', maxWidth = 150) {
  ctx.font = '600 12px system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#111e24';
  const width = Math.min(ctx.measureText(text).width, maxWidth) + 12;
  ctx.beginPath();
  ctx.roundRect(x - width / 2, y - 9, width, 18, 4);
  ctx.fill();
  ctx.fillStyle = color;
  ctx.fillText(text, x, y, maxWidth);
}

function drawCabinet(ctx: CanvasRenderingContext2D, project: Project, station: Station, gpus: Map<number, GPU> | undefined,
  queueLabel: string) {
  const { x, z, cabW, bays, health, node, queued } = station;
  const left = x - cabW / 2;
  const back = z - CAB_D / 2;
  box(ctx, project, left - 0.16, back - 0.15, cabW + 0.32, CAB_D + 0.85, 0.12, ['#435b62', '#293e45', '#213139']);
  box(ctx, project, left, back, cabW, CAB_D, CAB_H, ['#647b82', '#324a53', '#243741']);
  const light = HEALTH_COLOR[health];
  for (let i = 0; i < bays; i++) {
    const slot = left + 0.36 + i * BAY_W;
    const tileWidth = BAY_W - 0.24;
    const gpu = gpus?.get(i);
    const vram = gpu && gpu.memory_total_mb && gpu.memory_used_mb != null
      ? gpu.memory_used_mb / gpu.memory_total_mb * 100 : null;
    polygon(ctx, loadColor(gpu?.utilization), plane(project, slot, back + 0.38, tileWidth, 0.56, CAB_H));
    polygon(ctx, loadColor(vram), plane(project, slot, back + 0.15, tileWidth, 0.12, CAB_H));
    const face = back + CAB_D;
    polygon(ctx, '#172a33', [project(slot, face, 1.65), project(slot + tileWidth, face, 1.65),
      project(slot + tileWidth, face, 0.32), project(slot, face, 0.32)]);
    for (const vent of [0.58, 0.81, 1.04]) {
      polygon(ctx, '#3f5961', [project(slot + 0.1, face, vent + 0.05), project(slot + tileWidth - 0.1, face, vent + 0.05),
        project(slot + tileWidth - 0.1, face, vent), project(slot + 0.1, face, vent)]);
    }
    ellipse(ctx, light, ...project(slot + 0.16, face, 1.39), 2, 2);
  }
  const sign = project(x, back, CAB_H + 0.42);
  label(ctx, node.name, sign, light, 132);
  if (queued) label(ctx, queueLabel, [sign[0], sign[1] - 20], station.blockedQueued ? '#faad93' : '#afdcef', 130);
}

function drawWorker(ctx: CanvasRenderingContext2D, actor: Actor, [x, y]: ScreenPoint, size: number, time: number) {
  const phase = time * 12 + actor.phase;
  const stride = actor.mood === 'walk' ? Math.sin(phase) : 0;
  const seated = actor.mood === 'blocked';
  const lift = actor.jump > 0 ? Math.sin(actor.jump / 0.5 * Math.PI) * 0.23 : 0;
  const bob = Math.abs(stride) * 0.09 + lift;
  const body = (seated ? 0.27 : 0.42) + bob;
  const head = body + 0.34;
  const color = actor.leaving === 'failed' ? '#96a3a9' : `hsl(${actor.hue} 70% 66%)`;
  ellipse(ctx, '#15242c', x, y, size * 0.25, size * 0.105);
  ctx.save();
  ctx.translate(x, y);
  ctx.scale(size, size);
  ctx.lineCap = 'round';
  ctx.lineWidth = 0.12;
  ctx.strokeStyle = '#192a3a';
  ctx.beginPath();
  ctx.moveTo(-0.09, -body);
  ctx.lineTo(-0.11 - stride * 0.13, -0.06);
  ctx.moveTo(0.09, -body);
  ctx.lineTo(0.11 + stride * 0.13, -(seated ? 0.12 : 0.06));
  ctx.stroke();
  ctx.fillStyle = actor.leaving === 'failed' ? '#74858c' : '#4c779d';
  ctx.beginPath();
  ctx.roundRect(-0.18, -body - 0.21, 0.36, 0.28, 0.06);
  ctx.fill();
  ctx.fillStyle = '#cadc8c';
  ctx.fillRect(-0.18, -body - 0.06, 0.36, 0.038);
  ellipse(ctx, '#edc5a2', 0, -head, 0.13, 0.14);
  ellipse(ctx, color, 0, -head - 0.09, 0.17, 0.113);
  ctx.fillStyle = color;
  ctx.fillRect(-0.19, -head - 0.053, 0.38, 0.048);
  if (actor.leaving === 'done') {
    ctx.fillStyle = '#ca965c';
    ctx.fillRect(-0.12, -body - 0.05, 0.34, 0.24);
    ctx.fillStyle = '#eecc94';
    ctx.fillRect(0.01, -body - 0.05, 0.07, 0.24);
  } else if (actor.mood === 'work') {
    const swing = Math.sin(phase) * 0.14;
    ctx.strokeStyle = '#a7c4d7';
    ctx.beginPath();
    ctx.moveTo(0.1, -body - 0.12);
    ctx.lineTo(0.33, -body - 0.36 - swing);
    ctx.stroke();
    if (Math.sin(phase) > 0.35) {
      for (const [dx, dy] of [[0.40, -0.34], [0.45, -0.47], [0.29, -0.47]]) {
        ellipse(ctx, '#ffcf79', dx, dy - body, 0.038, 0.046);
      }
    }
  }
  ctx.restore();

  const ticket = actor.ticket == null ? '' : `#${actor.ticket}`;
  const marker = actor.restMood === 'blocked' ? '!' : actor.restMood === 'stuck' ? '?' : '';
  if (ticket) drawBadge(ctx, ticket, x, y - (head + 0.34) * size, marker ? '#faad93' : '#b7e5ff', 18);
  if (marker) drawBadge(ctx, marker, x, y - (head + 0.34) * size - (ticket ? 12 : 0), '#faad93', 11);
}

function drawBadge(ctx: CanvasRenderingContext2D, text: string, x: number, y: number, color: string, width: number) {
  ctx.fillStyle = '#111e24';
  ctx.beginPath();
  ctx.roundRect(x - width / 2, y - 5.5, width, 11, 3);
  ctx.fill();
  ctx.fillStyle = color;
  ctx.font = '700 9px system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, x, y, width);
}

interface FloorLabels {
  entrance: string;
  scrap: string;
  queue: (total: number, blocked: number) => string;
  lobby: (total: number, blocked: number) => string;
}

function drawFloor(ctx: CanvasRenderingContext2D, project: Project, layout: FactoryLayout, labels: FloorLabels) {
  const { minX, maxX, minZ, maxZ } = layout.bounds;
  const surface = plane(project, minX, minZ, maxX - minX, maxZ - minZ);
  const base = plane(project, minX, minZ, maxX - minX, maxZ - minZ, -0.35);
  polygon(ctx, '#15282f', [surface[3], surface[2], base[2], base[3]]);
  polygon(ctx, '#203238', [surface[1], surface[2], base[2], base[1]]);
  polygon(ctx, '#2a4148', surface);
  for (let row = 0; row < layout.rows; row++) {
    polygon(ctx, '#46616a', plane(project, layout.spineX, aisleZ(row) - 0.35, maxX - layout.spineX, 0.7));
  }
  const lobbyEnd = Math.max(maxZ, layout.door.z + 4.5);
  polygon(ctx, '#46616a', plane(project, layout.spineX - 0.35, minZ, 0.7, maxZ - minZ));
  if (lobbyEnd > maxZ) polygon(ctx, '#2a4148', plane(project, minX, maxZ, layout.spineX - minX, lobbyEnd - maxZ));
  for (let x = Math.ceil(minX); x < maxX; x++) {
    polygon(ctx, '#39515a', plane(project, x, minZ, 0.025, maxZ - minZ));
  }
  const { door, bin } = layout;
  box(ctx, project, door.x - 0.3, door.z - 0.64, 0.46, 1.28, 1.65, ['#779293', '#48625f', '#325651']);
  const doorFace = door.x + 0.16;
  polygon(ctx, '#153139', [project(doorFace, door.z - 0.39, 1.4), project(doorFace, door.z + 0.39, 1.4),
    project(doorFace, door.z + 0.39), project(doorFace, door.z - 0.39)]);
  box(ctx, project, bin.x - 0.48, bin.z - 0.44, 0.96, 0.88, 0.57, ['#906b57', '#6e5045', '#553d39']);
  polygon(ctx, '#46332c', plane(project, bin.x - 0.36, bin.z - 0.32, 0.72, 0.64, 0.57));
  label(ctx, labels.entrance, project(door.x, door.z - 0.4, 1.98));
  label(ctx, labels.scrap, project(bin.x, bin.z - 0.42, 0.89));
  if (layout.lobbyQueued) {
    label(ctx, labels.lobby(layout.lobbyQueued, layout.lobbyBlocked), project(-3.4, door.z + 1, 0), '#afdcef');
  }
}

function depth(item: Point | Station) {
  // Start each cabinet at its left front corner so workers on its near side paint over it.
  return item.x + item.z + ('node' in item ? (CAB_D - item.cabW) / 2 : 0);
}

export function FactoryScene2D({ nodes, queue, jobs, hosts, onOpenJob }: {
  nodes: SchedulerNodeState[];
  queue: SchedulerQueuePlanItem[];
  jobs: Job[];
  hosts: Node[];
  onOpenJob: (id: string) => void;
}) {
  const { t, blockerLabel, statusLabel } = useI18n();
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const buttons = useRef(new Map<string, HTMLButtonElement>());
  const [world] = useState(createWorld);
  const [actors, setActors] = useState<Actor[]>([]);
  const [available, setAvailable] = useState(true);
  const layout = useMemo(() => computeLayout(nodes, queue), [nodes, queue]);
  const jobsById = useMemo(() => new Map(jobs.map(job => [job.id, job])), [jobs]);
  const gpusByHost = useMemo(() => new Map(hosts.map(host => [
    host.id, new Map((host.metrics.gpus ?? []).map((gpu, i) => [gpu.index ?? i, gpu])),
  ])), [hosts]);
  const queueLabel = (total: number, blocked: number) => {
    const waiting = total - blocked;
    const count = blocked ? t(`排隊 ${waiting} · 受阻 ${blocked}`, `Waiting ${waiting} · Blocked ${blocked}`) : t(`排隊 ${waiting}`, `Waiting ${waiting}`);
    return total > MAX_LINE ? `${count} ${t(`（前 ${MAX_LINE}）`, `(first ${MAX_LINE})`)}` : count;
  };
  const labels: FloorLabels = {
    entrance: t('出入口', 'Door'),
    scrap: t('廢料', 'Scrap'),
    queue: queueLabel,
    lobby: (total, blocked) => `${t('待分配', 'Unrouted')} · ${queueLabel(total, blocked)}`,
  };
  const scene = useRef({ layout, gpusByHost, labels });
  useLayoutEffect(() => {
    const movedStations = scene.current.layout.key !== layout.key;
    syncWorld(world, layout, queue, jobsById, movedStations && world.synced, blockerLabel);
    setActors([...world.actors.values()]);
  }, [world, layout, queue, jobsById, blockerLabel]);
  useLayoutEffect(() => { scene.current = { layout, gpusByHost, labels }; });

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) { setAvailable(false); return; }
    const onContextLost = () => setAvailable(false);
    canvas.addEventListener('contextlost', onContextLost);
    const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
    let raf = 0;
    let last = performance.now();
    let width = canvas.clientWidth;
    let height = canvas.clientHeight;
    const observer = new ResizeObserver(([entry]) => {
      width = entry.contentRect.width;
      height = entry.contentRect.height;
    });
    observer.observe(canvas);

    const frame = (now: number) => {
      raf = requestAnimationFrame(frame);
      const elapsed = now - last;
      if (!width || !height || elapsed < 1000 / 32) return;
      last = now;
      const { layout: current, labels: text, gpusByHost: gpus } = scene.current;
      const { minX, maxX, minZ, maxZ } = current.bounds;
      const endZ = Math.max(maxZ, current.door.z + 4.5);
      const span = maxX - minX + endZ - minZ;
      const scale = Math.min((width - 104) / (span * X), (height - 96) / (span * Y + CAB_H), 46);
      const centerX = (minX + maxX) / 2;
      const centerZ = (minZ + endZ) / 2;
      const project: Project = (x, z, y = 0) => [
        width / 2 + (x - centerX - z + centerZ) * X * scale,
        height / 2 + ((x - centerX + z - centerZ) * Y - y + CAB_H / 2) * scale,
      ];
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const pixelsWide = Math.round(width * dpr);
      const pixelsHigh = Math.round(height * dpr);
      if (canvas.width !== pixelsWide || canvas.height !== pixelsHigh) {
        canvas.width = pixelsWide;
        canvas.height = pixelsHigh;
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);
      updateWorld(world, current, Math.min(0.1, elapsed / 1000), motion.matches);
      if (world.vanished.length) {
        world.vanished.length = 0;
        setActors([...world.actors.values()]);
      }
      drawFloor(ctx, project, current, text);
      const time = motion.matches ? 0 : now / 1000;
      const items = [...current.stations.values(), ...world.actors.values()].sort((a, b) => depth(a) - depth(b));
      items.forEach((item, index) => {
        if ('node' in item) {
          drawCabinet(ctx, project, item, gpus.get(item.node.node_id), text.queue(item.queued, item.blockedQueued));
          return;
        }
        const point = project(item.x, item.z);
        drawWorker(ctx, item, point, scale, time);
        const button = buttons.current.get(item.id);
        if (button) {
          button.style.transform = `translate3d(${point[0]}px, ${point[1]}px, 0) translate(-50%, -100%)`;
          button.style.width = `${Math.max(16, scale * 0.54)}px`;
          button.style.height = `${Math.max(24, scale * 1.03)}px`;
          button.style.zIndex = String(index + 1);
          button.style.visibility = 'visible';
        }
      });
    };
    raf = requestAnimationFrame(frame);
    return () => {
      cancelAnimationFrame(raf);
      observer.disconnect();
      canvas.removeEventListener('contextlost', onContextLost);
    };
  }, [world, available]);

  if (!available) return <p className="gcc-error" role="alert">{t(
    '瀏覽器無法顯示等角派工現場。仍可從上方機櫃清單開啟任務。',
    'The browser could not render the isometric dispatch floor. Jobs can still be opened from the host list above.',
  )}</p>;

  const span = layout.bounds.maxX - layout.bounds.minX
    + Math.max(layout.bounds.maxZ, layout.door.z + 4.5) - layout.bounds.minZ;
  return (
    <div className="gcc-f3-panel">
      <section className="gcc-f3 gcc-f2" aria-label={t('派工現場 · 等角 2D', 'Dispatch floor · Isometric 2D')}>
        <span className="gcc-f2-mode" role="status">{t('等角 2D · 3D 無法顯示', 'Isometric 2D · 3D unavailable')}</span>
        <div className="gcc-f2-viewport">
          <div className="gcc-f2-stage" style={{ minWidth: Math.max(660, span * X * 26 + 104), minHeight: Math.max(420, (span * Y + CAB_H) * 26 + 96) }}>
            <canvas ref={canvasRef} aria-hidden="true" />
            <div className="gcc-f2-jobs">
              {actors.map(actor => {
                const { id, name, source, model, status, detail } = actor.info;
                const state = status === 'blocked' ? t('派工受阻', 'Blocked') : statusLabel(status);
                const seconds = Math.max(0, Math.round(actor.waitSeconds));
                const wait = actor.ticket == null ? '' : t(`已等待 ${seconds} 秒`, `Waiting ${seconds}s`);
                return <button type="button" key={id} className="gcc-f2-job" aria-label={`${name} · ${state}`}
                  title={[name, source, model, state, wait, detail].filter(Boolean).join(' · ')}
                  ref={element => { if (element) buttons.current.set(id, element); else buttons.current.delete(id); }}
                  onClick={() => onOpenJob(id)} />;
              })}
            </div>
          </div>
        </div>
      </section>
      <FactoryActivity layout={layout} />
    </div>
  );
}
