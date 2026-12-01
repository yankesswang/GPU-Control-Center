"""GPU Control Center central API: app assembly, lease reconciliation and background tasks.

Routes live in app/routers/* (console and agent APIs) and app/external_api.py (/v1, /api/v1).
"""
import asyncio
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI
from sqlalchemy import select

from . import db as database
from . import external_api, web_auth
from . import ssh_telemetry as ssh_mod
from .errors import install_error_handlers
from .job_records import record
from .models import (
    Job,
    Node,
    now,
)
from .remote_connections import supervise_remote_connections
from .runtime_autostart import run_remote_autostart
from .retention import run_retention
from .routers import agent_api, energy, hardware, jobs, mcp_tokens, nodes, scheduling, system


def reconcile():
    with database.Session.begin() as db:
        jobs = db.scalars(select(Job).where(Job.status.in_(('running', 'cancelling')), Job.lease_until < now()).with_for_update(skip_locked=True)).all()
        for job in jobs:
            job.status = 'unknown'
            job.error = '執行租約逾時，等待 Agent 確認；不會自動重新派送。'
            record(db, job, job.error)


async def sweep():
    while True:
        await asyncio.sleep(5)
        try:
            await asyncio.to_thread(reconcile)
        except Exception:
            import logging
            logging.getLogger(__name__).exception('Lease reconciliation failed')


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
    yield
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


app = FastAPI(title='GPU Control Center', version='0.1.0', lifespan=lifespan)
app.add_middleware(web_auth.WebAuthMiddleware)
install_error_handlers(app)

for _router in (external_api.router, system.router, nodes.router, jobs.router, agent_api.router,
                energy.router, hardware.router, mcp_tokens.router, scheduling.router):
    app.include_router(_router)
