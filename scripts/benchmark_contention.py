#!/usr/bin/env python3
"""Reproducible multi-app contention benchmark for GPU Control Center.

Submits mixed-priority / mixed-SLA workloads concurrently from multiple simulated
application sources (`app-chat`, `app-image`, `app-nightly`) against a running
GPU Control Center API, tracks queue wait time and end-to-end latency, inspects
scheduler explainability state, and prints a Markdown report.

Uses only the Python 3 standard library (zero external dependencies).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


TERMINAL_STATUSES = {"completed", "failed", "cancelled", "unknown"}


@dataclass(frozen=True)
class WorkloadProfile:
    source: str
    sla_class: str
    priority: int
    deadline_seconds: int
    prompt: str
    allow_defer: bool | None = None


PROFILES: dict[str, WorkloadProfile] = {
    "realtime": WorkloadProfile(
        source="app-chat",
        sla_class="realtime",
        priority=9,
        deadline_seconds=30,
        prompt="Reply in one concise sentence explaining why GPU queue fairness matters.",
        allow_defer=False,
    ),
    "interactive": WorkloadProfile(
        source="app-image",
        sla_class="interactive",
        priority=5,
        deadline_seconds=120,
        prompt="Reply in two concise sentences explaining warm model affinity on local GPUs.",
        allow_defer=False,
    ),
    "batch": WorkloadProfile(
        source="app-nightly",
        sla_class="batch",
        priority=1,
        deadline_seconds=600,
        prompt="Reply in two concise sentences listing benefits of centralized inference scheduling.",
        allow_defer=True,
    ),
}


@dataclass
class JobRecord:
    seq: int
    source: str
    sla_class: str
    priority: int
    model: str
    job_id: str | None = None
    node_id: str | None = None
    status: str = "pending"
    http_status: int | None = None
    error: str | None = None
    queue_wait_s: float | None = None
    exec_time_s: float | None = None
    e2e_latency_s: float | None = None
    explain_summary: str | None = None


class ApiClient:
    def __init__(self, base_url: str, token: str = "", timeout: float = 20.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token.strip()
        self.timeout = timeout

    def request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> tuple[int, Any]:
        url = f"{self.base_url}{path}"
        headers = {"Accept": "application/json"}
        data: bytes | None = None
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if payload is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(payload).encode("utf-8")

        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return resp.status, (json.loads(raw) if raw.strip() else {})
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                body = json.loads(raw) if raw.strip() else {"detail": exc.reason}
            except json.JSONDecodeError:
                body = {"detail": raw or str(exc.reason)}
            return exc.code, body
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Failed to reach {url}: {exc.reason}") from exc


def parse_iso_ts(value: str | None) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    normalized = value.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(normalized)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def fmt_metric(val: float | None) -> str:
    return f"{val:.2f}" if val is not None else "—"


def detect_simulated(model: str, nodes: list[dict[str, Any]]) -> bool:
    if model == "demo.progress":
        return True
    online = [n for n in nodes if n.get("status") == "online"]
    if online and all(bool((n.get("metrics") or {}).get("simulated")) for n in online):
        return True
    return False


def run_dry_run(client: ApiClient, model: str, max_tokens: int) -> dict[str, Any]:
    health_code, health = client.request("GET", "/health")
    if health_code != 200:
        raise RuntimeError(f"Health check failed (HTTP {health_code}): {health}")

    nodes_code, nodes_body = client.request("GET", "/api/nodes")
    nodes = nodes_body if nodes_code == 200 and isinstance(nodes_body, list) else []

    state_code, state = client.request("GET", "/api/scheduler/state?decision_limit=20")
    if state_code != 200:
        raise RuntimeError(f"Failed to read /api/scheduler/state (HTTP {state_code}): {state}")

    simulated = detect_simulated(model, nodes)
    simulations: list[dict[str, Any]] = []
    for key in ("realtime", "interactive", "batch"):
        prof = PROFILES[key]
        sim_payload: dict[str, Any] = {
            "model": model,
            "source": prof.source,
            "priority": prof.priority,
            "max_tokens": min(max_tokens, 2048),
            "sla_class": prof.sla_class,
            "deadline_seconds": prof.deadline_seconds,
        }
        if prof.allow_defer is not None:
            sim_payload["allow_defer"] = prof.allow_defer
        sim_code, sim_resp = client.request("POST", "/api/scheduler/simulate", sim_payload)
        simulations.append(
            {
                "profile": key,
                "source": prof.source,
                "sla_class": prof.sla_class,
                "priority": prof.priority,
                "http_status": sim_code,
                "result": sim_resp,
            }
        )

    policy = state.get("policy") or {}
    online_nodes = [n for n in nodes if n.get("status") == "online"]
    mode_tag = " (SIMULATED)" if simulated else ""

    print(f"## GPU Control Center — Contention Benchmark Dry-Run{mode_tag}\n")
    print(f"- **Target**: `{client.base_url}` (health: HTTP {health_code})")
    print(f"- **Model**: `{model}`{' _(simulated demo workload)_' if simulated else ''}")
    print(f"- **Scheduler Policy Mode**: `{policy.get('mode', 'unknown')}`")
    print(f"- **Online Nodes**: {len(online_nodes)} / {len(nodes)}")
    print()
    print("| App Source | SLA Class | Priority | Action | Selected Node | Score | Admission | Summary |")
    print("| :--- | :--- | ---: | :--- | :--- | ---: | :---: | :--- |")
    for item in simulations:
        res = item["result"] if isinstance(item["result"], dict) else {}
        action = res.get("decision_action", f"http_{item['http_status']}")
        sel_node = res.get("selected_node_name") or res.get("selected_node_id") or "—"
        score = fmt_metric(res.get("selected_score")) if isinstance(res.get("selected_score"), (int, float)) else "—"
        admitted = "yes" if res.get("admission_allowed") else ("no" if "admission_allowed" in res else "—")
        summary = str(res.get("summary") or res.get("detail") or "").replace("|", "/").strip()
        print(
            f"| `{item['source']}` | `{item['sla_class']}` | {item['priority']} | "
            f"`{action}` | `{sel_node}` | {score} | {admitted} | {summary} |"
        )
    print()
    return {
        "mode": "dry_run",
        "simulated": simulated,
        "target_url": client.base_url,
        "model": model,
        "policy": policy,
        "online_nodes": len(online_nodes),
        "total_nodes": len(nodes),
        "simulations": simulations,
    }


def submit_and_track_job(
    client: ApiClient,
    seq: int,
    profile: WorkloadProfile,
    model: str,
    steps: int,
    max_tokens: int,
    poll_interval: float,
    timeout_s: float,
    stagger_s: float,
) -> JobRecord:
    if stagger_s > 0:
        time.sleep(stagger_s)

    rec = JobRecord(
        seq=seq,
        source=profile.source,
        sla_class=profile.sla_class,
        priority=profile.priority,
        model=model,
    )
    payload: dict[str, Any] = {
        "name": f"bench-{profile.source}-{seq:02d}",
        "source": profile.source,
        "model": model,
        "priority": profile.priority,
        "steps": steps,
        "max_tokens": max_tokens,
        "sla_class": profile.sla_class,
        "deadline_seconds": profile.deadline_seconds,
    }
    if profile.allow_defer is not None:
        payload["allow_defer"] = profile.allow_defer
    if model != "demo.progress":
        payload["prompt"] = profile.prompt

    t_submit = time.monotonic()
    try:
        code, body = client.request("POST", "/api/jobs", payload)
    except Exception as exc:
        rec.status = "submit_error"
        rec.error = str(exc)
        return rec

    rec.http_status = code
    if code not in (200, 201) or not isinstance(body, dict) or not body.get("id"):
        rec.status = "rejected" if code == 429 else "submit_error"
        detail = body.get("detail") if isinstance(body, dict) else str(body)
        rec.error = f"HTTP {code}: {detail}"
        return rec

    rec.job_id = str(body["id"])
    rec.status = str(body.get("status") or "queued")
    observed_running_at: float | None = None
    deadline = t_submit + timeout_s

    while time.monotonic() < deadline:
        try:
            g_code, job = client.request("GET", f"/api/jobs/{rec.job_id}")
        except Exception as exc:
            rec.error = str(exc)
            time.sleep(poll_interval)
            continue

        if g_code != 200 or not isinstance(job, dict):
            time.sleep(poll_interval)
            continue

        status = str(job.get("status") or "unknown")
        rec.status = status
        rec.node_id = job.get("node_id")
        if status == "running" and observed_running_at is None:
            observed_running_at = time.monotonic()

        if status in TERMINAL_STATUSES:
            t_done = time.monotonic()
            created_dt = parse_iso_ts(job.get("created_at"))
            started_dt = parse_iso_ts(job.get("started_at"))
            finished_dt = parse_iso_ts(job.get("finished_at"))

            if created_dt and started_dt:
                rec.queue_wait_s = max(0.0, (started_dt - created_dt).total_seconds())
            elif observed_running_at is not None:
                rec.queue_wait_s = max(0.0, observed_running_at - t_submit)

            if started_dt and finished_dt:
                rec.exec_time_s = max(0.0, (finished_dt - started_dt).total_seconds())

            if created_dt and finished_dt:
                rec.e2e_latency_s = max(0.0, (finished_dt - created_dt).total_seconds())
            else:
                rec.e2e_latency_s = max(0.0, t_done - t_submit)

            if job.get("error"):
                rec.error = str(job["error"])
            return rec

        time.sleep(poll_interval)

    # Timed out waiting for completion; grab explainability details if available.
    rec.status = "timeout"
    rec.e2e_latency_s = max(0.0, time.monotonic() - t_submit)
    try:
        e_code, explain = client.request("GET", f"/api/jobs/{rec.job_id}/explain")
        if e_code == 200 and isinstance(explain, dict):
            rec.explain_summary = str(explain.get("summary") or explain.get("reason") or "")
    except Exception:
        pass
    return rec


def summarize_group(records: list[JobRecord]) -> dict[str, Any]:
    completed = [r for r in records if r.status == "completed"]
    failed = [r for r in records if r.status != "completed"]
    waits = [r.queue_wait_s for r in completed if r.queue_wait_s is not None]
    e2es = [r.e2e_latency_s for r in completed if r.e2e_latency_s is not None]
    return {
        "submitted": len(records),
        "completed": len(completed),
        "failed_or_timeout": len(failed),
        "queue_wait_p50_s": percentile(waits, 50),
        "queue_wait_p95_s": percentile(waits, 95),
        "queue_wait_mean_s": statistics.fmean(waits) if waits else None,
        "e2e_p50_s": percentile(e2es, 50),
        "e2e_p95_s": percentile(e2es, 95),
        "e2e_mean_s": statistics.fmean(e2es) if e2es else None,
    }


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    client = ApiClient(args.url, token=args.token)

    if args.dry_run:
        return run_dry_run(client, args.model, args.max_tokens)

    health_code, health = client.request("GET", "/health")
    if health_code != 200:
        raise RuntimeError(f"Health check failed (HTTP {health_code}): {health}")

    nodes_code, nodes_body = client.request("GET", "/api/nodes")
    nodes = nodes_body if nodes_code == 200 and isinstance(nodes_body, list) else []
    online_nodes = [n for n in nodes if n.get("status") == "online"]
    simulated = detect_simulated(args.model, nodes)

    # Build mixed contention plan: enqueue batch first (0.0s), interactive at 0.05s,
    # and realtime at 0.12s so higher-SLA jobs arrive into an active queue and
    # demonstrably preempt waiting lower-SLA work.
    plan: list[tuple[int, WorkloadProfile, float]] = []
    seq = 1
    for _ in range(args.batch_count):
        plan.append((seq, PROFILES["batch"], 0.0))
        seq += 1
    for _ in range(args.interactive_count):
        plan.append((seq, PROFILES["interactive"], 0.05))
        seq += 1
    for _ in range(args.realtime_count):
        plan.append((seq, PROFILES["realtime"], 0.12))
        seq += 1

    if not plan:
        raise RuntimeError("No workloads requested (all counts are 0).")

    t_start = time.monotonic()
    records: list[JobRecord] = []
    workers = max(1, min(args.concurrency, len(plan)))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(
                submit_and_track_job,
                client,
                job_seq,
                prof,
                args.model,
                args.steps,
                args.max_tokens,
                args.poll_interval,
                args.timeout,
                stagger_s,
            )
            for job_seq, prof, stagger_s in plan
        ]
        for fut in as_completed(futures):
            records.append(fut.result())

    total_wall_s = max(0.001, time.monotonic() - t_start)
    records.sort(key=lambda r: r.seq)

    state_code, scheduler_state = client.request("GET", "/api/scheduler/state?decision_limit=60")
    if state_code != 200 or not isinstance(scheduler_state, dict):
        scheduler_state = {}

    policy = scheduler_state.get("policy") or {}
    recent_decisions = scheduler_state.get("recent_decisions") or []
    bench_sources = {p.source for p in PROFILES.values()}
    relevant_decisions = [d for d in recent_decisions if d.get("source") in bench_sources]
    action_counts: dict[str, int] = {}
    for dec in relevant_decisions:
        act = str(dec.get("action") or "unknown")
        action_counts[act] = action_counts.get(act, 0) + 1

    per_class: dict[str, dict[str, Any]] = {}
    for key in ("realtime", "interactive", "batch"):
        prof = PROFILES[key]
        group = [r for r in records if r.sla_class == prof.sla_class]
        per_class[key] = {
            "source": prof.source,
            "sla_class": prof.sla_class,
            "priority": prof.priority,
            **summarize_group(group),
        }

    overall = summarize_group(records)
    throughput_jpm = (overall["completed"] / total_wall_s) * 60.0
    mode_tag = " (SIMULATED)" if simulated else ""

    print(f"## GPU Control Center — Multi-App Contention Benchmark{mode_tag}\n")
    print(f"- **Target**: `{client.base_url}`")
    print(f"- **Model**: `{args.model}`{' _(simulated demo execution — not real GPU inference)_' if simulated else ''}")
    print(f"- **Scheduler Policy**: `{policy.get('mode', 'unknown')}`")
    print(f"- **Online Nodes**: {len(online_nodes)} / {len(nodes)}")
    print(f"- **Total Wall Time**: {total_wall_s:.2f}s | **Throughput**: {throughput_jpm:.1f} jobs/min")
    print()
    print(
        "| App Source | SLA Class | Priority | Submitted | Completed | Failed/Timeout | "
        "Queue Wait p50 (s) | Queue Wait p95 (s) | E2E p50 (s) | E2E p95 (s) |"
    )
    print("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for key in ("realtime", "interactive", "batch"):
        row = per_class[key]
        print(
            f"| `{row['source']}` | `{row['sla_class']}` | {row['priority']} | "
            f"{row['submitted']} | {row['completed']} | {row['failed_or_timeout']} | "
            f"{fmt_metric(row['queue_wait_p50_s'])} | {fmt_metric(row['queue_wait_p95_s'])} | "
            f"{fmt_metric(row['e2e_p50_s'])} | {fmt_metric(row['e2e_p95_s'])} |"
        )
    print(
        f"| **Total** | `all` | — | {overall['submitted']} | {overall['completed']} | "
        f"{overall['failed_or_timeout']} | {fmt_metric(overall['queue_wait_p50_s'])} | "
        f"{fmt_metric(overall['queue_wait_p95_s'])} | {fmt_metric(overall['e2e_p50_s'])} | "
        f"{fmt_metric(overall['e2e_p95_s'])} |"
    )
    print()

    print("### Scheduler Explainability Summary\n")
    if action_counts:
        breakdown = ", ".join(f"`{k}`={v}" for k, v in sorted(action_counts.items()))
        print(f"- **Recent Benchmark Decisions**: {breakdown}")
    else:
        print("- **Recent Benchmark Decisions**: none recorded in recent window")

    service_pressure = scheduler_state.get("service_fairness") or scheduler_state.get("services") or []
    if isinstance(service_pressure, list) and service_pressure:
        matched = [s for s in service_pressure if isinstance(s, dict) and s.get("source") in bench_sources]
        if matched:
            parts = []
            for s in matched:
                src = s.get("source")
                recent_s = s.get("recent_runtime_s", s.get("usage_seconds"))
                weight = s.get("weight")
                parts.append(f"`{src}` (weight={weight}, recent_runtime={recent_s}s)")
            print(f"- **Fair-Share Pressure**: {', '.join(parts)}")

    rt_wait = per_class["realtime"]["queue_wait_p50_s"]
    bt_wait = per_class["batch"]["queue_wait_p50_s"]
    if rt_wait is not None and bt_wait is not None:
        if rt_wait <= bt_wait:
            print(
                f"- **SLA Prioritization Check**: `realtime` p50 queue wait ({rt_wait:.2f}s) "
                f"<= `batch` p50 queue wait ({bt_wait:.2f}s)"
            )
        else:
            print(
                f"- **SLA Prioritization Note**: `realtime` p50 queue wait ({rt_wait:.2f}s) "
                f"> `batch` p50 queue wait ({bt_wait:.2f}s) — batch jobs may have started before realtime arrived"
            )

    errors = [r for r in records if r.error]
    if errors:
        print(f"- **Errors ({len(errors)})**:")
        for err_rec in errors[:5]:
            print(f"  - `{err_rec.source}` (#{err_rec.seq}, status=`{err_rec.status}`): {err_rec.error}")
    print()

    return {
        "mode": "benchmark",
        "simulated": simulated,
        "target_url": client.base_url,
        "model": args.model,
        "wall_time_s": round(total_wall_s, 3),
        "throughput_jobs_per_min": round(throughput_jpm, 2),
        "policy": policy,
        "online_nodes": len(online_nodes),
        "total_nodes": len(nodes),
        "summary_by_sla": per_class,
        "overall": overall,
        "decision_actions": action_counts,
        "jobs": [asdict(r) for r in records],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="benchmark_contention.py",
        description="Run a reproducible multi-app SLA/priority contention benchmark against GPU Control Center.",
    )
    parser.add_argument(
        "--url",
        default=os.getenv("GCC_API_URL", "http://127.0.0.1:8088"),
        help="GPU Control Center API base URL (default: http://127.0.0.1:8088 or $GCC_API_URL)",
    )
    parser.add_argument(
        "--token",
        default=os.getenv("GCC_API_TOKEN", ""),
        help="Optional Bearer API token (default: $GCC_API_TOKEN)",
    )
    parser.add_argument(
        "--model",
        default="demo.progress",
        help="Target model ID from /api/models (default: demo.progress for simulated Demo Mode)",
    )
    parser.add_argument(
        "--realtime-count",
        type=int,
        default=3,
        help="Number of realtime SLA jobs from app-chat (default: 3)",
    )
    parser.add_argument(
        "--interactive-count",
        type=int,
        default=4,
        help="Number of interactive SLA jobs from app-image (default: 4)",
    )
    parser.add_argument(
        "--batch-count",
        type=int,
        default=6,
        help="Number of batch SLA jobs from app-nightly (default: 6)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=8,
        help="Simulated step count when using demo.progress (default: 8)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=64,
        help="Max tokens when running against real LLM models (default: 64)",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=0.4,
        help="Job status polling interval in seconds (default: 0.4)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="Per-job completion timeout in seconds (default: 300)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="Maximum concurrent submission/polling threads (default: 8)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Call /api/scheduler/state and /api/scheduler/simulate without enqueuing jobs",
    )
    parser.add_argument(
        "--json-out",
        default="",
        help="Optional file path to save structured JSON benchmark results",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    for name in ("realtime_count", "interactive_count", "batch_count"):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be >= 0")

    try:
        report = run_benchmark(args)
    except Exception as exc:
        print(f"Benchmark error: {exc}", file=sys.stderr)
        return 1

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved JSON report to `{out_path}`.")

    if report.get("mode") == "benchmark":
        overall = report.get("overall") or {}
        if overall.get("completed", 0) == 0 and overall.get("submitted", 0) > 0:
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
