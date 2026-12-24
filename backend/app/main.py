"""GPU Control Center central API: app assembly, lease reconciliation and background tasks.

Routes live in app/routers/* (console and agent APIs) and app/external_api.py (/v1, /api/v1).
"""
import asyncio
from contextlib import asynccontextmanager, suppress
from datetime import timedelta
import os

from fastapi import FastAPI
from sqlalchemy import select

from . import db as database
from . import external_api, ssh_setup, web_auth
from . import idle_release, lost_claims, remote_replica_reclaim, stall_watch
from . import ssh_telemetry as ssh_mod
from .errors import install_error_handlers
from .job_records import public_job_dict, record
from .webhooks import schedule_webhook_delivery
from .models import (
    Job,
    Node,
    now,
)
from .remote_connections import supervise_remote_connections
from .runtime_autostart import run_remote_autostart
from .retention import run_retention
from .routers import agent_api, energy, hardware, jobs, mcp_tokens, nodes, scheduling, system


def _unknown_stale_seconds() -> int:
    try:
        return max(60, int(os.getenv('GCC_UNKNOWN_STALE_SECONDS', '300')))
    except ValueError:
        return 300


def reconcile():
    ts = now()
    stale_s = _unknown_stale_seconds()
    webhook_deliveries: list[tuple[dict, str, str | None]] = []

    def notify(job: Job) -> None:
        if isinstance(job.parameters, dict) and job.parameters.get('webhook_url'):
            webhook_deliveries.append(
                (public_job_dict(job), job.parameters['webhook_url'], job.parameters.get('webhook_secret'))
            )

    with database.Session.begin() as db:
        # A claim whose answer never reached the agent was not executed: hand the job out again.
        for job in lost_claims.requeue(db, ts):
            notify(job)

        expired = db.scalars(
            select(Job)
            .where(Job.status.in_(('running', 'cancelling')), Job.lease_until < ts)
            .with_for_update(skip_locked=True)
        ).all()
        for job in expired:
            if lost_claims.awaiting_heartbeat(job, ts):
                continue
            job.status = 'unknown'
            job.error = '執行租約逾時，等待 Agent 確認；不會自動重新派送。'
            record(db, job, job.error)
            notify(job)

        # Lease renewals without progress do not keep an attempt `running` forever.
        stall_watch.mark_stalled(db, ts)

        # Release unknown LLM inferences early when host telemetry proves their GPUs went idle.
        idle_release.release_idle_unknowns(db, ts)

        # Auto-resolve long-stale unknown jobs so a dead attempt never deadlocks a node forever.
        stale_cutoff = ts - timedelta(seconds=stale_s)
        hard_cutoff = ts - timedelta(seconds=stale_s * 2)
        stale_unknowns = db.scalars(
            select(Job)
            .where(Job.status == 'unknown', Job.lease_until.is_not(None), Job.lease_until < stale_cutoff)
            .with_for_update(skip_locked=True)
        ).all()
        for job in stale_unknowns:
            node = db.get(Node, job.node_id) if job.node_id else None
            node_online = bool(node and node.last_seen and node.last_seen >= ts - timedelta(seconds=20))
            if not node_online and job.lease_until >= hard_cutoff:
                continue
            job.status = 'cancelled' if job.cancel_requested else 'failed'
            job.finished_at = ts
            job.error = (
                f'未確認任務已逾時超過 {stale_s} 秒且 Agent 未回報，系統自動結案並釋放節點插槽。'
            )
            record(db, job, job.error)
    for snapshot, webhook_url, webhook_secret in webhook_deliveries:
        schedule_webhook_delivery(snapshot, webhook_url, webhook_secret)


async def sweep():
    while True:
        await asyncio.sleep(5)
        try:
            await asyncio.to_thread(reconcile)
        except Exception:
            import logging
            logging.getLogger(__name__).exception('Lease reconciliation failed')


async def reclaim_remote_replicas():
    # Per-GPU replicas on SSH hosts are started by this API; stop the ones no request has used lately.
    while True:
        await asyncio.sleep(30)
        try:
            await asyncio.to_thread(remote_replica_reclaim.reclaim_idle_remote_replicas)
        except Exception:
            import logging
            logging.getLogger(__name__).exception('Remote replica reclaim failed')


def fetch_ssh_autoconnect_targets() -> list[tuple[str, str, str, int]]:
    with database.Session() as db:
        nodes = db.scalars(
            select(Node).where(
                Node.connection_host.is_not(None),
                Node.ssh_auto_connect.is_(True),
                Node.ssh_username.is_not(None),
            )
        ).all()
        return [
            (node.id, node.connection_host, node.ssh_username, node.ssh_port or 22)
            for node in nodes
            if node.connection_host and node.ssh_username
        ]


def persist_ssh_autoconnect_metrics(node_ids: list[str]) -> None:
    with database.Session.begin() as db:
        for node_id in node_ids:
            node = db.get(Node, node_id, with_for_update=True)
            if node and node.connection_host:
                node.metrics = ssh_mod.ssh_telemetry.overlay(node_id, node.metrics)


@asynccontextmanager
async def lifespan(app):
    task = asyncio.create_task(sweep())
    remote_task = asyncio.create_task(supervise_remote_connections())
    ssh_task = asyncio.create_task(
        ssh_mod.ssh_telemetry.run(fetch_ssh_autoconnect_targets, persist_ssh_autoconnect_metrics)
    )
    retention_task = asyncio.create_task(run_retention(lambda: database.Session))
    autostart_task = asyncio.create_task(run_remote_autostart())
    reclaim_task = asyncio.create_task(reclaim_remote_replicas())
    yield
    reclaim_task.cancel()
    with suppress(asyncio.CancelledError):
        await reclaim_task
    autostart_task.cancel()
    with suppress(asyncio.CancelledError):
        await autostart_task
    retention_task.cancel()
    with suppress(asyncio.CancelledError):
        await retention_task
    ssh_task.cancel()
    with suppress(asyncio.CancelledError):
        await ssh_task
    remote_task.cancel()
    with suppress(asyncio.CancelledError):
        await remote_task
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task
    database.engine.dispose()


app = FastAPI(title='GPU Control Center', version='0.3.0', lifespan=lifespan)
app.add_middleware(web_auth.WebAuthMiddleware)
install_error_handlers(app)

for _router in (external_api.router, ssh_setup.router, system.router, nodes.router, jobs.router, agent_api.router,
                energy.router, hardware.router, mcp_tokens.router, scheduling.router):
    app.include_router(_router)
