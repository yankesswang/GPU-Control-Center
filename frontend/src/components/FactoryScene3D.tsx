import { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CSS2DObject, CSS2DRenderer } from 'three/addons/renderers/CSS2DRenderer.js';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import type { GPU, Job, Node, SchedulerNodeState, SchedulerQueuePlanItem } from '../api';
import { useI18n } from '../i18n';
import { FactoryActivity } from './FactoryActivity';
import {
  BAY_W, CAB_D, CAB_H, HEALTH_COLOR, LOAD_STOPS, QUEUE_Z, aisleZ, computeLayout, createWorld, syncWorld, updateWorld,
  type Actor, type ActorInfo, type FactoryLayout, type Station,
} from './factoryModel';

/*
 * Three.js diorama of the dispatch floor: an isometric, low-poly factory where each host is a
 * station with GPU bays and each job is a worker. Labels and bubbles are HTML (CSS2DRenderer)
 * so text stays crisp. The model (factoryModel.ts) decides where workers go; this file only draws.
 */

const PALETTE = {
  bg: '#1a2a33',
  ground: '#2c3c47',
  pad: '#3e515d',
  aisle: '#4a5f6e',
  lane: '#8a7a45',
  cabinet: '#6f8492',
  face: '#2c3a44',
  slot: '#1d2830',
  vest: '#4f7799',
  stripe: '#d9e36b',
  skin: '#f1c6a0',
  pants: '#26313d',
  grey: '#7b858c',
  box: '#c98a45',
};
const LOAD_COLORS = LOAD_STOPS.map(([p, c]) => [p, new THREE.Color(c)] as const);
function loadColor(pct: number, out = new THREE.Color()): THREE.Color {
  const p = Math.max(0, Math.min(1, pct / 100));
  for (let i = 1; i < LOAD_COLORS.length; i++) {
    const [p1, c1] = LOAD_COLORS[i];
    if (p <= p1) {
      const [p0, c0] = LOAD_COLORS[i - 1];
      return out.copy(c0).lerp(c1, (p - p0) / (p1 - p0));
    }
  }
  return out.copy(LOAD_COLORS[LOAD_COLORS.length - 1][1]);
}
export function loadCss(pct: number | null): string {
  return pct == null ? '#6b7780' : `#${loadColor(pct).getHexString()}`;
}
const NO_GPU = new THREE.Color('#1d2830');

interface BayView {
  cardMat: THREE.MeshStandardMaterial;
  roofMat: THREE.MeshStandardMaterial;
  vramBar: THREE.Mesh;
  roofVram: THREE.Mesh;
  vramMat: THREE.MeshStandardMaterial;
  label: HTMLDivElement;
  /** Latest sample for this card: utilization %, VRAM %. null = no card behind this bay. */
  util: number | null;
  vram: number | null;
  shownUtil: number;
  shownVram: number;
}
interface StationView {
  group: THREE.Group;
  cabinetMat: THREE.MeshStandardMaterial;
  beaconMat: THREE.MeshStandardMaterial;
  edgeMat: THREE.MeshStandardMaterial;
  laneMat: THREE.MeshStandardMaterial;
  ledMats: THREE.MeshStandardMaterial[];
  bayViews: BayView[];
  label: HTMLDivElement;
}
const VRAM_BAR_H = 1.05;
const ROOF_Y = 0.06 + CAB_H;
const TILE_W = BAY_W - 0.14;
interface ActorView {
  group: THREE.Group;
  body: THREE.Group;
  hatMat: THREE.MeshStandardMaterial;
  vestMat: THREE.MeshStandardMaterial;
  legL: THREE.Group;
  legR: THREE.Group;
  arm: THREE.Group;
  box: THREE.Mesh;
  sparks: THREE.Mesh[];
  tag: HTMLDivElement;
  tagObj: CSS2DObject;
  tagKey: string;
}
interface Fade { group: THREE.Group; t: number; puff: THREE.Mesh }

type Hover = { x: number; y: number; actor?: ActorInfo; ticket?: number | null; wait?: number; station?: SchedulerNodeState; gpus?: GPU[] } | null;

const geo = {
  leg: new THREE.BoxGeometry(0.1, 0.3, 0.11).translate(0, -0.15, 0),
  body: new THREE.CapsuleGeometry(0.18, 0.2, 6, 14),
  stripe: new THREE.CylinderGeometry(0.185, 0.185, 0.05, 14),
  head: new THREE.SphereGeometry(0.15, 16, 12),
  hat: new THREE.SphereGeometry(0.17, 16, 8, 0, Math.PI * 2, 0, Math.PI / 2),
  brim: new THREE.CylinderGeometry(0.22, 0.22, 0.025, 18),
  arm: new THREE.BoxGeometry(0.08, 0.26, 0.08).translate(0, -0.13, 0),
  tool: new THREE.BoxGeometry(0.05, 0.05, 0.2).translate(0, -0.26, 0.08),
  carry: new RoundedBoxGeometry(0.28, 0.22, 0.22, 2, 0.03),
  spark: new THREE.SphereGeometry(0.025, 6, 4),
  puff: new THREE.SphereGeometry(0.3, 12, 8),
  shadow: new THREE.CircleGeometry(0.22, 16).rotateX(-Math.PI / 2),
};
const mat = {
  skin: new THREE.MeshStandardMaterial({ color: PALETTE.skin, roughness: 0.7 }),
  pants: new THREE.MeshStandardMaterial({ color: PALETTE.pants, roughness: 0.8 }),
  stripe: new THREE.MeshStandardMaterial({ color: PALETTE.stripe, emissive: PALETTE.stripe, emissiveIntensity: 0.25, roughness: 0.4 }),
  tool: new THREE.MeshStandardMaterial({ color: '#b9c3c9', metalness: 0.7, roughness: 0.3 }),
  box: new THREE.MeshStandardMaterial({ color: PALETTE.box, roughness: 0.8 }),
  spark: new THREE.MeshBasicMaterial({ color: '#ffd76a' }),
  grey: new THREE.MeshStandardMaterial({ color: PALETTE.grey, roughness: 0.9 }),
  shadow: new THREE.MeshBasicMaterial({ color: '#000', transparent: true, opacity: 0.25, depthWrite: false }),
};

function hatColor(hue: number) { return new THREE.Color().setHSL(hue / 360, 0.85, 0.42); }

function makeWorker(a: Actor): ActorView {
  const group = new THREE.Group();
  const body = new THREE.Group();
  group.add(body);
  const hatMat = new THREE.MeshStandardMaterial({ color: hatColor(a.hue), roughness: 0.45 });
  const vestMat = new THREE.MeshStandardMaterial({ color: PALETTE.vest, roughness: 0.7 });
  const legL = new THREE.Group(); legL.position.set(-0.08, 0.32, 0);
  const legR = new THREE.Group(); legR.position.set(0.08, 0.32, 0);
  legL.add(new THREE.Mesh(geo.leg, mat.pants));
  legR.add(new THREE.Mesh(geo.leg, mat.pants));
  const torso = new THREE.Mesh(geo.body, vestMat); torso.position.y = 0.56;
  const stripe = new THREE.Mesh(geo.stripe, mat.stripe); stripe.position.y = 0.54;
  const head = new THREE.Mesh(geo.head, mat.skin); head.position.y = 0.9;
  const hat = new THREE.Mesh(geo.hat, hatMat); hat.position.y = 0.94;
  const brim = new THREE.Mesh(geo.brim, hatMat); brim.position.set(0, 0.95, 0.03);
  const arm = new THREE.Group(); arm.position.set(0.22, 0.7, 0);
  arm.add(new THREE.Mesh(geo.arm, vestMat), new THREE.Mesh(geo.tool, mat.tool));
  const box = new THREE.Mesh(geo.carry, mat.box); box.position.set(0, 0.6, 0.26); box.visible = false;
  const sparks = Array.from({ length: 4 }, () => { const s = new THREE.Mesh(geo.spark, mat.spark); s.visible = false; group.add(s); return s; });
  const shadow = new THREE.Mesh(geo.shadow, mat.shadow); shadow.position.y = 0.01;
  body.add(legL, legR, torso, stripe, head, hat, brim, arm, box);
  group.add(shadow);
  for (const m of [torso, head, hat, brim, box]) m.castShadow = true;
  group.traverse(o => { o.userData.actorId = a.id; });
  const tag = document.createElement('div');
  tag.className = 'gcc-f3-tag';
  const tagObj = new CSS2DObject(tag);
  tagObj.position.set(0, 1.42, 0);
  group.add(tagObj);
  return { group, body, hatMat, vestMat, legL, legR, arm, box, sparks, tag, tagObj, tagKey: '' };
}

function makeStation(s: Station): StationView {
  const group = new THREE.Group();
  group.position.set(s.x, 0, s.z);
  const padW = s.cellW - 0.5;
  const pad = new THREE.Mesh(new RoundedBoxGeometry(padW, 0.06, 4.2, 2, 0.03), new THREE.MeshStandardMaterial({ color: PALETTE.pad, roughness: 0.9 }));
  pad.position.set(0, 0.03, 1.1);
  pad.receiveShadow = true;
  const edgeMat = new THREE.MeshStandardMaterial({ color: '#000', emissive: HEALTH_COLOR[s.health], emissiveIntensity: 0.6 });
  const edge = new THREE.Mesh(new THREE.BoxGeometry(padW - 0.3, 0.02, 0.05), edgeMat);
  edge.position.set(0, 0.07, 3.15);
  // Queue lane marking.
  const laneMat = new THREE.MeshStandardMaterial({ color: PALETTE.lane, roughness: 1, emissive: '#000' });
  const lane = new THREE.Mesh(new THREE.PlaneGeometry(s.cellW - 1.4, 0.55).rotateX(-Math.PI / 2), laneMat);
  lane.position.set(s.workWidth - s.cabW / 2 - (s.cellW - 1.4) / 2 + 0.1, 0.065, QUEUE_Z);
  lane.receiveShadow = true;
  // Cabinet.
  const cabinetMat = new THREE.MeshStandardMaterial({ color: PALETTE.cabinet, roughness: 0.55, metalness: 0.25 });
  const cabinet = new THREE.Mesh(new RoundedBoxGeometry(s.cabW, CAB_H, CAB_D, 3, 0.08), cabinetMat);
  cabinet.position.set(0, 0.06 + CAB_H / 2, 0);
  cabinet.castShadow = true;
  cabinet.receiveShadow = true;
  cabinet.userData.stationId = s.node.node_id;
  const ledMats: THREE.MeshStandardMaterial[] = [];
  const bayViews: BayView[] = [];
  const slotMat = new THREE.MeshStandardMaterial({ color: PALETTE.slot, roughness: 0.4, metalness: 0.4 });
  const trackMat = new THREE.MeshStandardMaterial({ color: '#10181e', roughness: 0.6 });
  for (let i = 0; i < s.bays; i++) {
    const bx = -s.cabW / 2 + 0.3 + BAY_W * (i + 0.5);
    // Card face glows with this GPU's utilization; the bar on its right edge fills with VRAM use.
    const cardMat = new THREE.MeshStandardMaterial({ color: PALETTE.slot, roughness: 0.4, metalness: 0.3, emissive: NO_GPU, emissiveIntensity: 0.6 });
    const slot = new THREE.Mesh(new RoundedBoxGeometry(BAY_W - 0.16, 1.15, 0.06, 2, 0.02), cardMat);
    slot.position.set(bx, 1.2, CAB_D / 2 + 0.01);
    slot.userData.stationId = s.node.node_id;
    const track = new THREE.Mesh(new THREE.BoxGeometry(0.07, VRAM_BAR_H, 0.02), trackMat);
    track.position.set(bx + (BAY_W - 0.16) / 2 - 0.06, 1.2, CAB_D / 2 + 0.05);
    const vramMat = new THREE.MeshStandardMaterial({ color: '#000', emissive: '#3fcf7f', emissiveIntensity: 1.3 });
    const vramBar = new THREE.Mesh(new THREE.BoxGeometry(0.07, VRAM_BAR_H, 0.025).translate(0, VRAM_BAR_H / 2, 0), vramMat);
    vramBar.position.set(track.position.x, 1.2 - VRAM_BAR_H / 2, CAB_D / 2 + 0.06);
    vramBar.scale.y = 0.001;
    // Roof tile: the same load color on top of the cabinet, where workers standing at the bay never hide it.
    const roofMat = new THREE.MeshStandardMaterial({ color: '#000', emissive: NO_GPU, emissiveIntensity: 1 });
    const roof = new THREE.Mesh(new RoundedBoxGeometry(TILE_W, 0.08, 0.6, 2, 0.02), roofMat);
    roof.position.set(bx, ROOF_Y + 0.04, 0.17);
    roof.userData.stationId = s.node.node_id;
    const roofTrack = new THREE.Mesh(new THREE.BoxGeometry(TILE_W, 0.05, 0.12), trackMat);
    roofTrack.position.set(bx, ROOF_Y + 0.025, -0.25);
    const roofVram = new THREE.Mesh(new THREE.BoxGeometry(TILE_W, 0.06, 0.12).translate(TILE_W / 2, 0, 0), vramMat);
    roofVram.position.set(bx - TILE_W / 2, ROOF_Y + 0.035, -0.25);
    roofVram.scale.x = 0.001;
    const bayLabel = document.createElement('div');
    bayLabel.className = 'gcc-f3-bay';
    const bayLabelObj = new CSS2DObject(bayLabel);
    bayLabelObj.position.set(bx, ROOF_Y + 0.12, 0.5);
    group.add(track, vramBar, roof, roofTrack, roofVram, bayLabelObj);
    bayViews.push({ cardMat, roofMat, vramBar, roofVram, vramMat, label: bayLabel, util: null, vram: null, shownUtil: 0, shownVram: 0 });
    const ledMat = new THREE.MeshStandardMaterial({ color: '#000', emissive: '#244', emissiveIntensity: 1 });
    const led = new THREE.Mesh(new THREE.BoxGeometry(BAY_W - 0.32, 0.07, 0.03), ledMat);
    led.position.set(bx, 0.8, CAB_D / 2 + 0.05);
    for (let v = 0; v < 4; v++) {
      const vent = new THREE.Mesh(new THREE.BoxGeometry(BAY_W - 0.42, 0.03, 0.02), slotMat);
      vent.position.set(bx - 0.04, 1.32 + v * 0.1, CAB_D / 2 + 0.05);
      group.add(vent);
    }
    ledMats.push(ledMat);
    group.add(slot, led);
  }
  // Beacon.
  const beaconMat = new THREE.MeshStandardMaterial({ color: '#000', emissive: HEALTH_COLOR[s.health], emissiveIntensity: 2 });
  const beacon = new THREE.Mesh(new THREE.CylinderGeometry(0.13, 0.15, 0.2, 16), beaconMat);
  const beaconX = -s.cabW / 2 + 0.2;
  beacon.position.set(beaconX, 0.06 + CAB_H + 0.12, -0.38);
  beacon.scale.setScalar(0.8);
  const base = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.18, 0.05, 16), cabinetMat);
  base.position.set(beaconX, 0.06 + CAB_H + 0.02, -0.38);
  base.scale.setScalar(0.8);
  group.add(pad, edge, lane, cabinet, beacon, base);
  // HTML label.
  const label = document.createElement('div');
  label.className = 'gcc-f3-label';
  const labelObj = new CSS2DObject(label);
  labelObj.position.set(0, CAB_H + 1.0, -1.2);
  group.add(labelObj);
  return { group, cabinetMat, beaconMat, edgeMat, laneMat, ledMats, bayViews, label };
}

function makeLobby(layout: FactoryLayout, labels: { door: string; scrap: string; lobby: string }) {
  const group = new THREE.Group();
  const { door, bin } = layout;
  const frameMat = new THREE.MeshStandardMaterial({ color: '#6d808c', roughness: 0.6, metalness: 0.3 });
  const glowMat = new THREE.MeshStandardMaterial({ color: '#000', emissive: '#6cc3f0', emissiveIntensity: 1.6 });
  for (const dz of [-0.75, 0.75]) {
    const pillar = new THREE.Mesh(new RoundedBoxGeometry(0.22, 1.9, 0.22, 2, 0.05), frameMat);
    pillar.position.set(door.x, 0.95, door.z + dz);
    pillar.castShadow = true;
    group.add(pillar);
  }
  const lintel = new THREE.Mesh(new RoundedBoxGeometry(0.3, 0.22, 1.75, 2, 0.05), frameMat);
  lintel.position.set(door.x, 1.95, door.z);
  const strip = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.05, 1.4), glowMat);
  strip.position.set(door.x + 0.16, 1.95, door.z);
  const mat2 = new THREE.Mesh(new THREE.PlaneGeometry(1.4, 1.4).rotateX(-Math.PI / 2), new THREE.MeshStandardMaterial({ color: '#2f5468', roughness: 1 }));
  mat2.position.set(door.x + 0.6, 0.011, door.z);
  const binMat = new THREE.MeshStandardMaterial({ color: '#7a868e', roughness: 0.7, metalness: 0.4 });
  const binMesh = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 0.36, 0.8, 20), binMat);
  binMesh.position.set(bin.x, 0.4, bin.z);
  binMesh.castShadow = true;
  const lid = new THREE.Mesh(new THREE.CylinderGeometry(0.46, 0.46, 0.06, 20), frameMat);
  lid.position.set(bin.x, 0.83, bin.z);
  group.add(lintel, strip, mat2, binMesh, lid);
  const tag = (text: string, x: number, y: number, z: number) => {
    const el = document.createElement('div');
    el.className = 'gcc-f3-floor-tag';
    el.textContent = text;
    const o = new CSS2DObject(el);
    o.position.set(x, y, z);
    group.add(o);
  };
  tag(labels.door, door.x, 2.4, door.z);
  tag(labels.scrap, bin.x, 1.25, bin.z);
  tag(labels.lobby, -3.4, 0.15, door.z + 3.5);
  return group;
}

function disposeGroup(g: THREE.Object3D) {
  g.traverse(o => {
    if (o instanceof CSS2DObject) o.element.remove();
    if (o instanceof THREE.Mesh) {
      if (!Object.values(geo).includes(o.geometry)) o.geometry.dispose();
      const m = o.material as THREE.Material;
      if (!Object.values(mat).includes(m as THREE.MeshStandardMaterial)) m.dispose();
    }
  });
}

/** Three.js host: owns renderer, camera, controls and maps model actors/stations to meshes. */
export function FactoryScene3D({
  nodes, queue, jobs, hosts, onOpenJob, onContextLost,
}: {
  nodes: SchedulerNodeState[];
  queue: SchedulerQueuePlanItem[];
  jobs: Job[];
  /** /api/nodes rows: per-card utilization and VRAM (the scheduler snapshot only has host totals). */
  hosts: Node[];
  onOpenJob: (id: string) => void;
  onContextLost: () => void;
}) {
  const { t, blockerLabel, statusLabel } = useI18n();
  const mountRef = useRef<HTMLDivElement>(null);
  const ctxRef = useRef<ReturnType<typeof createContext> | null>(null);
  const [hover, setHover] = useState<Hover>(null);
  const onOpenRef = useRef(onOpenJob);
  onOpenRef.current = onOpenJob;

  const layout = useMemo(() => computeLayout(nodes, queue), [nodes, queue]);
  const jobsById = useMemo(() => new Map(jobs.map(j => [j.id, j])), [jobs]);
  const gpusByNode = useMemo(() => new Map(hosts.map(h => [h.id, h.metrics.gpus || []])), [hosts]);
  const gpusRef = useRef(gpusByNode);
  gpusRef.current = gpusByNode;
  const text = useMemo(() => ({
    door: t('出入口', 'Door'),
    scrap: t('廢料', 'Scrap'),
    lobby: t('待分配', 'Unrouted'),
    offline: t('離線', 'Offline'),
    maintenance: t('維護中', 'Maintenance'),
    unconfirmed: t('未確認', 'Unconfirmed'),
  }), [t]);
  const textRef = useRef(text);
  textRef.current = text;

  useEffect(() => {
    const mount = mountRef.current!;
    const ctx = createContext(mount);
    ctxRef.current = ctx;
    const canvas = ctx.renderer.domElement;
    canvas.addEventListener('webglcontextlost', onContextLost);
    if (ctx.renderer.getContext().isContextLost()) onContextLost();
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    let raf = 0;
    let last = performance.now();
    const loop = (now: number) => {
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      if (ctx.layout) {
        updateWorld(ctx.world, ctx.layout, dt, reduced);
        animate(ctx, reduced ? 0 : now / 1000, dt, textRef.current);
      }
      ctx.controls.update();
      ctx.composer.render();
      ctx.labels.render(ctx.scene, ctx.camera);
      spaceTickets(ctx);
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    const ro = new ResizeObserver(() => resize(ctx));
    ro.observe(mount);

    const ray = new THREE.Raycaster();
    const ndc = new THREE.Vector2();
    let down: { x: number; y: number } | null = null;
    const pick = (e: PointerEvent) => {
      const r = ctx.renderer.domElement.getBoundingClientRect();
      // r is in viewport pixels; tooltip offsets are CSS pixels inside the zoomed page.
      const z = r.width / (ctx.renderer.domElement.clientWidth || r.width) || 1;
      ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
      ray.setFromCamera(ndc, ctx.camera);
      const hits = ray.intersectObjects([ctx.actorsGroup, ctx.stationsGroup], true);
      for (const h of hits) {
        if (h.object.userData.actorId) return { actorId: h.object.userData.actorId as string, rx: (e.clientX - r.left) / z, ry: (e.clientY - r.top) / z };
        if (h.object.userData.stationId) return { stationId: h.object.userData.stationId as string, rx: (e.clientX - r.left) / z, ry: (e.clientY - r.top) / z };
      }
      return { rx: (e.clientX - r.left) / z, ry: (e.clientY - r.top) / z };
    };
    const el = ctx.labels.domElement;
    const onMove = (e: PointerEvent) => {
      const p = pick(e);
      const actor = p.actorId ? ctx.world.actors.get(p.actorId) : undefined;
      const station = p.stationId ? ctx.layout?.stations.get(p.stationId) : undefined;
      ctx.hoverId = actor?.id ?? null;
      el.style.cursor = actor ? 'pointer' : '';
      setHover(actor ? { x: p.rx, y: p.ry, actor: actor.info, ticket: actor.ticket, wait: actor.waitSeconds }
        : station ? { x: p.rx, y: p.ry, station: station.node, gpus: gpusRef.current.get(station.node.node_id) } : null);
    };
    const onDown = (e: PointerEvent) => { down = { x: e.clientX, y: e.clientY }; };
    const onUp = (e: PointerEvent) => {
      if (!down || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 5) return;
      const p = pick(e);
      if (p.actorId) onOpenRef.current(p.actorId);
    };
    const onLeave = () => { ctx.hoverId = null; setHover(null); };
    el.addEventListener('pointermove', onMove);
    el.addEventListener('pointerdown', onDown);
    el.addEventListener('pointerup', onUp);
    el.addEventListener('pointerleave', onLeave);
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      canvas.removeEventListener('webglcontextlost', onContextLost);
      el.removeEventListener('pointermove', onMove);
      el.removeEventListener('pointerdown', onDown);
      el.removeEventListener('pointerup', onUp);
      el.removeEventListener('pointerleave', onLeave);
      disposeContext(ctx);
      ctxRef.current = null;
    };
  }, [onContextLost]);

  useEffect(() => {
    const ctx = ctxRef.current;
    if (!ctx) return;
    const rebuilt = !ctx.layout || ctx.layout.key !== layout.key;
    if (rebuilt) buildStatic(ctx, layout, textRef.current);
    ctx.layout = layout;
    for (const s of layout.stations.values()) {
      const view = ctx.stationViews.get(s.node.node_id);
      if (view) updateStation(view, s, textRef.current);
    }
    syncWorld(ctx.world, layout, queue, jobsById, rebuilt && ctx.world.synced, blockerLabel);
  }, [layout, queue, jobsById, blockerLabel]);

  useEffect(() => {
    const ctx = ctxRef.current;
    if (!ctx) return;
    ctx.gpus = gpusByNode;
    for (const [id, view] of ctx.stationViews) updateBays(view, gpusByNode.get(id) || []);
  }, [gpusByNode, layout]);

  const statusText: Record<string, string> = {
    queued: t('排隊中', 'Queued'),
    blocked: t('派工受阻', 'Blocked'),
    unknown: t('執行狀態未確認（保留工作槽）', 'Unconfirmed (slot held)'),
  };

  return (
    <div className="gcc-f3-panel">
      <div className="gcc-f3" ref={mountRef}>
        {hover && (
          <div className="gcc-ff-tip" style={{
            left: hover.x, top: hover.y,
            transform: `translate(${hover.x > (mountRef.current?.clientWidth ?? 0) / 2 ? 'calc(-100% - 10px)' : '10px'}, ${hover.y > (mountRef.current?.clientHeight ?? 0) / 2 ? '-100%' : '0'})`,
          }}>
            {hover.actor && <>
              <b>{hover.actor.name}</b>
              <span>{hover.actor.source} · {hover.actor.model}</span>
              <span className={`is-${hover.actor.status}`}>{statusText[hover.actor.status] || statusLabel(hover.actor.status)}{hover.actor.detail ? ` · ${hover.actor.detail}` : ''}</span>
              {hover.ticket != null && <span>#{hover.ticket} · {t('已等待', 'Waiting')} {fmtWait(hover.wait ?? 0)}</span>}
              <small>{t('點擊查看任務', 'Click to open job')}</small>
            </>}
            {hover.station && <>
              <b>{hover.station.name}</b>
              <span>{hover.station.primary_gpu_name || '—'} × {hover.station.gpu_count}</span>
              <span>VRAM {hover.station.vram_used_pct == null ? '—' : `${Math.round(hover.station.vram_used_pct)}%`} · {hover.station.power_w == null ? '—' : `${Math.round(hover.station.power_w)} W`}</span>
              {(hover.gpus || []).map((g, i) => {
                const vram = g.memory_total_mb ? (g.memory_used_mb ?? 0) / g.memory_total_mb * 100 : null;
                return (
                  <span key={g.index ?? i} className="gcc-f3-tip-gpu">
                    <i style={{ background: loadCss(g.utilization) }} />
                    GPU {g.index ?? i} · {g.utilization == null ? '—' : `${Math.round(g.utilization)}%`}
                    {' · '}VRAM {vram == null ? '—' : `${((g.memory_used_mb ?? 0) / 1024).toFixed(1)}/${(g.memory_total_mb! / 1024).toFixed(0)} GB`}
                    {g.temperature_c != null ? ` · ${Math.round(g.temperature_c)}°C` : ''}
                  </span>
                );
              })}
              {hover.station.warm_models.length > 0 && <small>{t('常駐', 'Warm')}: {hover.station.warm_models.slice(0, 4).map(m => m.split(':').pop()).join(', ')}</small>}
            </>}
          </div>
        )}
        <div className="gcc-f3-hint">{t('拖曳旋轉 · 滾輪縮放 · 右鍵平移', 'Drag to orbit · scroll to zoom · right-drag to pan')}</div>
      </div>
      <FactoryActivity layout={layout} />
    </div>
  );
}

/* ------------------------------ three.js plumbing ------------------------------ */

function createContext(mount: HTMLDivElement) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.15;
  mount.appendChild(renderer.domElement);
  const labels = new CSS2DRenderer();
  labels.domElement.className = 'gcc-f3-overlay';
  mount.appendChild(labels.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(PALETTE.bg);
  scene.fog = new THREE.Fog(PALETTE.bg, 45, 110);
  const camera = new THREE.OrthographicCamera(-10, 10, 10, -10, 0.1, 200);
  scene.add(new THREE.HemisphereLight('#dcecff', '#2a3540', 1.7));
  const sun = new THREE.DirectionalLight('#fff1dc', 3.2);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.bias = -0.0004;
  sun.shadow.radius = 4;
  scene.add(sun, sun.target);
  const rim = new THREE.DirectionalLight('#8fc2ff', 1.1);
  rim.position.set(-10, 8, -12);
  scene.add(rim);

  const controls = new OrbitControls(camera, labels.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.minPolarAngle = 0.35;
  controls.maxPolarAngle = 1.2;
  controls.minZoom = 0.5;
  controls.maxZoom = 3;
  controls.screenSpacePanning = true;

  const composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(scene, camera));
  const bloom = new UnrealBloomPass(new THREE.Vector2(256, 256), 0.5, 0.4, 0.92);
  composer.addPass(bloom);
  composer.addPass(new OutputPass());

  const staticGroup = new THREE.Group();
  const stationsGroup = new THREE.Group();
  const actorsGroup = new THREE.Group();
  const fxGroup = new THREE.Group();
  scene.add(staticGroup, stationsGroup, actorsGroup, fxGroup);

  const ctx = {
    mount, renderer, labels, scene, camera, controls, composer, bloom, sun,
    staticGroup, stationsGroup, actorsGroup, fxGroup,
    world: createWorld(),
    layout: null as FactoryLayout | null,
    stationViews: new Map<string, StationView>(),
    actorViews: new Map<string, ActorView>(),
    fades: [] as Fade[],
    hoverId: null as string | null,
    viewSize: 10,
    gpus: new Map<string, GPU[]>(),
  };
  resize(ctx);
  return ctx;
}
type Ctx = ReturnType<typeof createContext>;

function resize(ctx: Ctx) {
  const w = ctx.mount.clientWidth || 800;
  const h = ctx.mount.clientHeight || 520;
  ctx.renderer.setSize(w, h);
  ctx.labels.setSize(w, h);
  ctx.composer.setSize(w, h);
  fitCamera(ctx, false);
}

function fitCamera(ctx: Ctx, reset: boolean) {
  const w = ctx.mount.clientWidth || 800;
  const h = ctx.mount.clientHeight || 520;
  const aspect = w / h;
  const b = ctx.layout?.bounds ?? { minX: -6, maxX: 10, minZ: -2, maxZ: 6 };
  const cx = (b.minX + b.maxX) / 2;
  const cz = (b.minZ + b.maxZ) / 2;
  const spanX = b.maxX - b.minX;
  const spanZ = b.maxZ - b.minZ;
  // Isometric-ish projection compresses depth; size the frustum to fit both spans.
  const half = (Math.max(spanX / aspect * 0.5, spanZ * 0.42, (spanX * 0.38 + spanZ * 0.32) / aspect) + 0.6) * 0.98;
  ctx.viewSize = half;
  const cam = ctx.camera;
  cam.left = -half * aspect; cam.right = half * aspect; cam.top = half; cam.bottom = -half;
  cam.updateProjectionMatrix();
  if (reset) {
    ctx.controls.target.set(cx, 0.6, cz);
    cam.position.set(cx + 13, 15, cz + 19);
    cam.zoom = 1;
    cam.updateProjectionMatrix();
  }
  ctx.sun.position.set(cx + 8, 18, cz + 10);
  ctx.sun.target.position.set(cx, 0, cz);
  const s = Math.max(spanX, spanZ) * 0.75;
  Object.assign(ctx.sun.shadow.camera, { left: -s, right: s, top: s, bottom: -s, near: 1, far: 60 });
  ctx.sun.shadow.camera.updateProjectionMatrix();
}

function buildStatic(ctx: Ctx, layout: FactoryLayout, text: { door: string; scrap: string; lobby: string }) {
  for (const g of [ctx.staticGroup, ctx.stationsGroup]) {
    for (const c of [...g.children]) { g.remove(c); disposeGroup(c); }
  }
  ctx.stationViews.clear();
  const b = layout.bounds;
  const w = b.maxX - b.minX + 1.5;
  const d = b.maxZ - b.minZ + 1.5;
  const ground = new THREE.Mesh(new RoundedBoxGeometry(w, 0.5, d, 4, 0.22), new THREE.MeshStandardMaterial({ color: PALETTE.ground, roughness: 0.95 }));
  ground.position.set((b.minX + b.maxX) / 2, -0.25, (b.minZ + b.maxZ) / 2);
  ground.receiveShadow = true;
  ctx.staticGroup.add(ground);
  // Aisles and spine.
  const aisleMat = new THREE.MeshStandardMaterial({ color: PALETTE.aisle, roughness: 1 });
  for (let r = 0; r < layout.rows; r++) {
    const aisle = new THREE.Mesh(new THREE.PlaneGeometry(b.maxX - layout.spineX + 0.4, 0.7).rotateX(-Math.PI / 2), aisleMat);
    aisle.position.set((layout.spineX + b.maxX) / 2, 0.008, aisleZ(r));
    aisle.receiveShadow = true;
    ctx.staticGroup.add(aisle);
  }
  const spine = new THREE.Mesh(new THREE.PlaneGeometry(0.7, b.maxZ - b.minZ - 0.6).rotateX(-Math.PI / 2), aisleMat);
  spine.position.set(layout.spineX, 0.009, (b.minZ + b.maxZ) / 2);
  const lobby = makeLobby(layout, text);
  ctx.staticGroup.add(spine, lobby);
  for (const s of layout.stations.values()) {
    const view = makeStation(s);
    updateBays(view, ctx.gpus.get(s.node.node_id) || []);
    ctx.stationViews.set(s.node.node_id, view);
    ctx.stationsGroup.add(view.group);
  }
  ctx.layout = layout;
  fitCamera(ctx, true);
}

function updateStation(view: StationView, s: Station, text: Record<string, string>) {
  const color = HEALTH_COLOR[s.health];
  view.beaconMat.emissive.set(color);
  view.edgeMat.emissive.set(color);
  view.cabinetMat.color.set(s.health === 'offline' ? '#3b4750' : PALETTE.cabinet);
  const n = s.node;
  const util = n.avg_util_pct == null ? '—' : `${Math.round(n.avg_util_pct)}%`;
  const temp = n.max_temp_c == null ? '' : ` · ${Math.round(n.max_temp_c)}°C`;
  const tps = n.observed_tps != null ? ` · ${Math.round(n.observed_tps)} tok/s` : '';
  const chip = s.health === 'offline' ? `<em class="is-offline">${text.offline}</em>`
    : s.health === 'maintenance' ? `<em class="is-maintenance">${text.maintenance}</em>` : '';
  const html = `<b><i style="background:${color}"></i><span>${escapeHtml(n.name)}</span></b><span>GPU ${util}${temp}${tps}</span>${chip}`;
  if (view.label.innerHTML !== html) view.label.innerHTML = html;
  view.laneMat.emissive.set(s.queued ? (s.blockedQueued ? '#5a2320' : '#3a3210') : '#000');
}

/** Bay i shows telemetry for GPU index i. */
function updateBays(view: StationView, gpus: GPU[]) {
  view.bayViews.forEach((b, i) => {
    const g = gpus.find(x => x.index === i) ?? (gpus.every(x => x.index == null) ? gpus[i] : undefined);
    b.util = g ? g.utilization ?? 0 : null;
    b.vram = g && g.memory_total_mb ? Math.min(100, ((g.memory_used_mb ?? 0) / g.memory_total_mb) * 100) : null;
    const html = b.util == null ? '' : `<b style="color:${loadCss(b.util)}">${Math.round(b.util)}%</b>`;
    if (b.label.innerHTML !== html) b.label.innerHTML = html;
  });
}

function escapeHtml(s: string) {
  return s.replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]!));
}

function animate(ctx: Ctx, t: number, dt: number, text: Record<string, string>) {
  const layout = ctx.layout!;
  // Station lights.
  for (const [id, view] of ctx.stationViews) {
    const s = layout.stations.get(id);
    if (!s) continue;
    const pulse = 0.5 + 0.5 * Math.sin(t * 4);
    view.beaconMat.emissiveIntensity = s.health === 'blocked' || s.health === 'stuck' ? 0.6 + pulse * 2.4 : 2;
    const k = Math.min(1, dt * 4);
    for (const b of view.bayViews) {
      if (b.util == null) {
        b.cardMat.emissive.copy(NO_GPU); b.cardMat.emissiveIntensity = 0.6; b.vramBar.scale.y = 0.001;
        b.roofMat.emissive.copy(NO_GPU); b.roofMat.emissiveIntensity = 1; b.roofVram.scale.x = 0.001;
        continue;
      }
      b.shownUtil += (b.util - b.shownUtil) * k;
      b.shownVram += ((b.vram ?? 0) - b.shownVram) * k;
      loadColor(b.shownUtil, b.cardMat.emissive);
      // Saturated cards pulse so an overloaded GPU stands out from across the floor.
      b.cardMat.emissiveIntensity = 0.45 + (b.shownUtil / 100) * 0.55 + (b.shownUtil > 90 ? pulse * 0.35 : 0);
      b.roofMat.emissive.copy(b.cardMat.emissive);
      b.roofMat.emissiveIntensity = 0.8 + (b.shownUtil / 100) * 0.6 + (b.shownUtil > 90 ? pulse * 0.6 : 0);
      loadColor(b.shownVram, b.vramMat.emissive);
      b.vramBar.scale.y = Math.max(0.001, b.shownVram / 100);
      b.roofVram.scale.x = Math.max(0.001, b.shownVram / 100);
    }
    view.ledMats.forEach((m, i) => {
      const holders = s.workers.filter(worker => worker.column === i);
      const visiting = [...ctx.world.actors.values()].some(a => a.targetKey === `visit:${id}:${i}` && a.hold > 0 && !a.path.length);
      if (holders.length && holders.every(({ holder }) => holder.status === 'unknown')) { m.emissive.set('#f2c14e'); m.emissiveIntensity = Math.floor(t * 2) % 2 ? 2.2 : 0.3; }
      else if (holders.length || visiting) { m.emissive.set('#5fe08f'); m.emissiveIntensity = 1.4 + Math.sin(t * 9 + i) * 0.9; }
      else { m.emissive.set(s.health === 'offline' ? '#2a1414' : '#1d4a3a'); m.emissiveIntensity = 0.6; }
    });
  }
  // Workers.
  for (const [id, a] of ctx.world.actors) {
    let v = ctx.actorViews.get(id);
    if (!v) { v = makeWorker(a); ctx.actorViews.set(id, v); ctx.actorsGroup.add(v.group); }
    poseWorker(v, a, t, ctx.hoverId === id, text);
  }
  for (const [id, v] of ctx.actorViews) {
    if (ctx.world.actors.has(id)) continue;
    ctx.actorViews.delete(id);
    const puff = new THREE.Mesh(geo.puff, new THREE.MeshBasicMaterial({ color: '#dfe8ec', transparent: true, opacity: 0.5, depthWrite: false }));
    puff.position.copy(v.group.position).add(new THREE.Vector3(0, 0.6, 0));
    ctx.fxGroup.add(puff);
    v.tag.remove();
    ctx.fades.push({ group: v.group, t: 0, puff });
  }
  ctx.world.vanished.length = 0;
  ctx.fades = ctx.fades.filter(f => {
    f.t += dt;
    const k = Math.min(1, f.t / 0.45);
    f.group.scale.setScalar(Math.max(0.001, 1.2 * (1 - k)));
    f.puff.scale.setScalar(0.6 + k * 1.4);
    (f.puff.material as THREE.MeshBasicMaterial).opacity = 0.5 * (1 - k);
    if (k >= 1) {
      ctx.actorsGroup.remove(f.group);
      ctx.fxGroup.remove(f.puff);
      (f.puff.material as THREE.Material).dispose();
      disposeGroup(f.group);
      return false;
    }
    return true;
  });
}

function poseWorker(v: ActorView, a: Actor, t: number, hovered: boolean, text: Record<string, string>) {
  const tp = t + a.phase;
  v.group.position.set(a.x, 0.06, a.z);
  v.group.scale.setScalar(1.2);
  v.group.rotation.y = a.heading;
  const grey = a.leaving === 'failed' && a.hold <= 0;
  v.hatMat.color.copy(grey ? new THREE.Color(PALETTE.grey) : hatColor(a.hue));
  v.vestMat.color.set(grey ? '#59626a' : PALETTE.vest);
  v.hatMat.emissive.set(hovered ? '#ffffff' : '#000000');
  v.hatMat.emissiveIntensity = hovered ? 0.35 : 0;

  let lift = 0;
  let legSwing = 0;
  let sit = false;
  let armX = 0;
  if (a.mood === 'walk') {
    legSwing = Math.sin(tp * 11) * 0.6;
    lift = Math.abs(Math.sin(tp * 11)) * 0.05;
    armX = -legSwing * 0.6;
  } else if (a.mood === 'work') {
    armX = -1.6 + Math.sin(tp * 12) * 0.7;
  } else if (a.mood === 'blocked') {
    sit = true;
  } else if (a.mood === 'idle') {
    lift = Math.max(0, Math.sin(tp * 2.2)) * 0.02;
  }
  if (a.jump > 0) lift += Math.sin((a.jump / 0.5) * Math.PI) * 0.6;
  if (a.celebrate > 0) { lift += Math.abs(Math.sin(a.celebrate * 9)) * 0.45; v.group.rotation.y += a.celebrate * 7; }
  const jitter = a.mood === 'stuck' ? Math.sin(t * 40) * 0.015 : 0;
  v.body.position.set(jitter, lift - (sit ? 0.2 : 0), 0);
  v.body.rotation.x = sit ? -0.12 : a.mood === 'work' ? 0.12 : 0;
  v.legL.rotation.x = sit ? -1.45 : legSwing;
  v.legR.rotation.x = sit ? -1.45 : -legSwing;
  v.arm.rotation.x = armX;
  v.box.visible = a.leaving === 'done' && a.hold <= 0 && a.mood !== 'work';
  v.sparks.forEach((s, i) => {
    s.visible = a.mood === 'work' && Math.sin(tp * 12) > 0.2;
    if (!s.visible) return;
    const k = (tp * 3 + i * 0.27) % 1;
    s.position.set(0.25 + Math.sin(i * 2.3 + tp * 7) * 0.18 * k, 0.55 + k * 0.35, 0.42 + Math.cos(i * 1.7) * 0.1 * k);
  });

  // HTML tag: bubbles and progress.
  let key = '';
  let html = '';
  if (!a.path.length && !a.leaving) {
    if (a.ticket != null && (a.mood === 'idle' || a.mood === 'blocked')) {
      const state = a.mood === 'blocked' ? 'is-blocked' : a.waitSeconds > 300 ? 'is-long' : '';
      key = `q${a.ticket}:${state}`;
      html = `<span class="gcc-f3-ticket ${state}">${a.ticket}</span>`;
    }
    else if (a.mood === 'blocked') { key = 'b'; html = '<span class="gcc-f3-bubble is-blocked">!</span>'; }
    else if (a.mood === 'stuck') { key = 's'; html = `<span class="gcc-f3-bubble is-stuck" title="${text.unconfirmed}">?</span>`; }
    else if (a.mood === 'idle' && a.waitSeconds > 300) { key = 'z'; html = '<span class="gcc-f3-zzz">z<small>z</small></span>'; }
    else if (a.mood === 'work' && a.progress != null) { key = `p${Math.round(a.progress)}`; html = `<span class="gcc-f3-progress"><i style="width:${a.progress}%"></i></span>`; }
  }
  if (v.tagKey !== key) { v.tagKey = key; v.tag.innerHTML = html; }
}

// Compare projected centers without measuring DOM elements in the animation loop.
function spaceTickets(ctx: Ctx) {
  const placed: THREE.Vector3[] = [];
  const { width, height } = ctx.labels.getSize();
  for (const view of ctx.actorViews.values()) {
    if (!view.tagKey.startsWith('q')) {
      if (view.tag.style.visibility) view.tag.style.visibility = '';
      continue;
    }
    const point = new THREE.Vector3().setFromMatrixPosition(view.tagObj.matrixWorld).project(ctx.camera);
    point.x *= width / 2;
    point.y *= height / 2;
    const crowded = placed.some(p => p.distanceToSquared(point) < 14 ** 2);
    view.tag.style.visibility = crowded ? 'hidden' : '';
    if (!crowded) placed.push(point);
  }
}

function fmtWait(s: number) {
  if (s < 60) return `${Math.max(0, Math.round(s))}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m`;
  return `${Math.floor(s / 3600)}h${Math.floor((s % 3600) / 60)}m`;
}

function disposeContext(ctx: Ctx) {
  for (const g of [ctx.staticGroup, ctx.stationsGroup, ctx.actorsGroup, ctx.fxGroup]) disposeGroup(g);
  ctx.controls.dispose();
  ctx.composer.dispose();
  ctx.renderer.dispose();
  ctx.renderer.domElement.remove();
  ctx.labels.domElement.remove();
}

