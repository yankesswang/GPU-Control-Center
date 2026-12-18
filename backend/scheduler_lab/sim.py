"""Virtual-clock replay of the real dispatcher (feature list batch 0.3).

`select_job_for_claim` and the candidate evaluation run unchanged against an isolated
PostgreSQL schema. Only two things are simulated, and every result is labeled so:
- the hosts' telemetry heartbeats, generated from the scenario's host specs;
- job execution, from the GPU profile (load, prefill, decode) in `scenarios.py`.
The claim transition mirrors `/api/agent/nodes/{id}/claim`; a host claims only when it
holds no job, matching one slot per host.
"""
from __future__ import annotations

import random
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import sessionmaker

from app.db import Base, engine as app_engine
from app.models import Event, Job, Node, SchedulerDecision
from app.scheduler import POLICY_PRESETS, get_or_create_policy, select_job_for_claim
from app.scheduler.timeline import build_job_timeline, summarize_timelines

from .scenarios import ARMS, GPU_PROFILES, MODEL, MODEL_SIZE_BYTES, Arrival, HostSpec, Scenario

TICK_S = 1.0
AGENT_OVERHEAD_S = 0.05
MAX_SIM_S = 3600.0
EPOCH = datetime(2026, 1, 5, 3, 0, tzinfo=timezone.utc)  # Fixed so tariff tiers do not vary between runs.


@dataclass
class HostRuntime:
    spec: HostSpec
    resident: bool
    running: dict[str, float] = field(default_factory=dict)  # job_id -> virtual finish offset (s)

    def external_at(self, t: float):
        return next((e for e in self.spec.external if e.start_s <= t < e.end_s), None)


def _metrics(host: HostRuntime, t: float, ts: datetime) -> dict[str, Any]:
    prof = GPU_PROFILES[host.spec.gpu]
    ext = host.external_at(t)
    busy = bool(host.running)
    util = 96.0 if busy else 3.0
    vram = 900.0 + (MODEL_SIZE_BYTES / 1_048_576 if host.resident else 0.0)
    gpu: dict[str, Any] = {
        'index': 0,
        'name': prof.name,
        'utilization': max(util, ext.util_pct) if ext else util,
        'memory_used_mb': vram + (ext.vram_mb if ext else 0.0),
        'memory_total_mb': 24576.0,
        'temperature_c': 60.0 if (busy or ext) else 40.0,
        'power_w': 330.0 if (busy or ext) else 60.0,
    }
    if ext:
        gpu['other_processes'] = [{'label': 'external-app', 'memory_used_mb': ext.vram_mb}]
    loaded = [{'name': MODEL.split(':', 1)[1], 'size_bytes': MODEL_SIZE_BYTES, 'vram_bytes': MODEL_SIZE_BYTES}] if host.resident else []
    return {
        'simulated': False,  # Real-host shaped telemetry; the run itself is labeled simulated.
        'cpu_percent': 12.0,
        'ram_percent': 30.0,
        'resource_metrics_sampled_at': ts.isoformat(),
        'gpus': [gpu],
        'ollama': {'status': 'online', 'loaded_models_status': 'online', 'loaded_models': loaded},
        'lmstudio': {'status': 'offline', 'loaded_models': []},
        'comfyui': {'status': 'offline', 'running': [], 'pending': []},
    }


def _catalog() -> list[dict[str, Any]]:
    rt, name = MODEL.split(':', 1)
    return [{
        'id': MODEL, 'name': name, 'runtime': rt, 'model_type': 'llm', 'runtime_model': name,
        'capability': MODEL, 'size_bytes': MODEL_SIZE_BYTES,
    }]


def _apply_arm(db, arm: str) -> None:
    policy = get_or_create_policy(db)
    cfg = dict(ARMS[arm])
    preset = cfg.pop('preset', None)
    for key, value in POLICY_PRESETS['balanced']['weights'].items():
        setattr(policy, key, value)
    if preset:
        for key, value in POLICY_PRESETS[preset]['weights'].items():
            setattr(policy, key, value)
    for key, value in cfg.items():
        setattr(policy, key, value)


def _prompt_for(tokens: int) -> str:
    # Synthetic filler sized for the token estimator; no real prompt content is involved.
    return ('lorem ipsum dolor sit amet ' * max(1, tokens // 5))[: tokens * 4]


def run_once(scenario: Scenario, arm: str, *, seed: int, experiment_id: str) -> dict[str, Any]:
    schema = 'lab_' + uuid4().hex[:16]
    with app_engine.begin() as conn:
        conn.execute(text(f'CREATE SCHEMA {schema}'))
    eng = create_engine(app_engine.url, connect_args={'options': f'-csearch_path={schema}'})
    try:
        Base.metadata.create_all(eng)
        Session = sessionmaker(eng, expire_on_commit=False)
        return _simulate(Session, scenario, arm, seed=seed, experiment_id=experiment_id)
    finally:
        eng.dispose()
        with app_engine.begin() as conn:
            conn.execute(text(f'DROP SCHEMA {schema} CASCADE'))


def _simulate(Session, scenario: Scenario, arm: str, *, seed: int, experiment_id: str) -> dict[str, Any]:
    rng = random.Random(seed * 7919 + zlib.crc32(arm.encode()))
    hosts = {h.node_id: HostRuntime(h, resident=h.warm) for h in scenario.hosts}
    initial_residency = {nid: h.resident for nid, h in hosts.items()}
    pending: list[Arrival] = sorted(scenario.arrivals, key=lambda a: a.at_s)
    by_job: dict[str, Arrival] = {}
    cold_by_job: dict[str, bool] = {}
    t = 0.0

    with Session.begin() as db:
        _apply_arm(db, arm)
        for nid, h in hosts.items():
            db.add(Node(
                id=nid, name=nid, mode='host', capabilities=[MODEL, 'ollama.model_control'],
                model_catalog=_catalog(), metrics=_metrics(h, 0.0, EPOCH), last_seen=EPOCH,
            ))

    while t <= MAX_SIM_S:
        ts = EPOCH + timedelta(seconds=t)
        with Session.begin() as db:
            # 1. Finish jobs whose simulated execution ended by now, at their exact finish time.
            for h in hosts.values():
                for job_id, fin in list(h.running.items()):
                    if fin > t:
                        continue
                    job = db.get(Job, job_id)
                    job.status = 'completed'
                    job.progress = 100
                    job.finished_at = EPOCH + timedelta(seconds=fin)
                    job.lease_until = None
                    job.result = {**(job.result or {}), 'simulated': True}
                    db.add(Event(job_id=job.id, message='[simulated] completed'))
                    del h.running[job_id]
            # 2. Heartbeats.
            for nid, h in hosts.items():
                node = db.get(Node, nid)
                node.metrics = _metrics(h, t, ts)
                node.last_seen = ts
            # 3. Arrivals.
            while pending and pending[0].at_s <= t:
                a = pending.pop(0)
                params: dict[str, Any] = {
                    'prompt': _prompt_for(a.input_tokens),
                    'max_tokens': a.output_tokens,
                    'experiment': {'id': experiment_id, 'request_id': a.request_id, 'scenario': scenario.name, 'arm': arm},
                }
                if a.target_node_id:
                    params['target_node_id'] = a.target_node_id
                job = Job(name=f'lab {a.request_id}', source='scheduler-lab-bg' if a.background else 'scheduler-lab',
                          model=MODEL, priority=0, steps=20, parameters=params, status='queued',
                          created_at=EPOCH + timedelta(seconds=a.at_s))
                db.add(job)
                db.flush()
                by_job[job.id] = a
        # 4. Claims, in a random poll order like independent agents.
        order = list(hosts)
        rng.shuffle(order)
        for nid in order:
            h = hosts[nid]
            if h.running:
                continue
            with Session.begin() as db:
                node = db.get(Node, nid)
                picked = select_job_for_claim(db, node, now_ts=ts)
                if not picked:
                    continue
                job, reason, meta = picked
                job.status = 'running'
                job.node_id = nid
                job.assigned_gpu_index = meta.get('assigned_gpu_index')
                job.attempt_id = str(uuid4())
                job.started_at = ts
                job.lease_until = ts + timedelta(seconds=30)
                db.add(Event(job_id=job.id, message=reason))
                a = by_job[job.id]
                prof = GPU_PROFILES[h.spec.gpu]
                ext = h.external_at(t)
                slow = ext.slowdown if ext else 1.0
                load_s = 0.0 if h.resident else prof.load_s
                prefill_s = a.input_tokens / prof.prefill_tps * slow
                decode_s = a.output_tokens / prof.decode_tps * slow
                ttft_s = AGENT_OVERHEAD_S + load_s + prefill_s
                cold_by_job[job.id] = not h.resident
                h.resident = True
                h.running[job.id] = t + ttft_s + decode_s
                job.result = {
                    'simulated': True,
                    'runtime': 'ollama',
                    'model': MODEL,
                    'ttft_ms': round(ttft_s * 1000, 1),
                    'engine_load_ms': round(load_s * 1000, 1),
                    'engine_prompt_eval_ms': round(prefill_s * 1000, 1),
                    'completion_tokens': a.output_tokens,
                    'prompt_tokens': a.input_tokens,
                    'tokens_per_second': round(a.output_tokens / decode_s, 2),
                    'total_duration_ms': round((ttft_s + decode_s) * 1000, 1),
                }
        if not pending and not any(h.running for h in hosts.values()):
            with Session() as db:
                if db.scalar(select(Job.id).where(Job.status == 'queued').limit(1)) is None:
                    break
        t += TICK_S

    with Session() as db:
        jobs = db.scalars(select(Job).order_by(Job.created_at)).all()
        decisions: dict[str, list[SchedulerDecision]] = {}
        for dec in db.scalars(select(SchedulerDecision)).all():
            if dec.job_id:
                decisions.setdefault(dec.job_id, []).append(dec)
        items = []
        for j in jobs:
            if by_job[j.id].background:
                continue
            tl = build_job_timeline(j, decisions.get(j.id, []), label='simulated')
            tl['cold_start'] = cold_by_job.get(j.id)  # The simulator knows residency exactly.
            items.append(tl)
    return {
        'scenario': scenario.name,
        'arm': arm,
        'seed': seed,
        'label': 'simulated',
        'sim_seconds': t,
        'unfinished': sum(1 for i in items if i['status'] not in ('completed', 'failed', 'cancelled')),
        'initial_residency': initial_residency,
        'summary': summarize_timelines(items, slo_ttft_ms=scenario.slo_ttft_ms),
        'items': items,
    }
