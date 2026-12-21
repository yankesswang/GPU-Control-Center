"""Supervise stateless remote workers; scheduling remains in the central API."""
import asyncio
import json
import logging
import os
import sys
from types import SimpleNamespace

from sqlalchemy import create_engine, select, text
from sqlalchemy.pool import NullPool

from . import ssh_runtime, ssh_saved
from .connections import service_origins
from .db import Session, engine
from .models import Job, Node
from .runtime_autostart import llamacpp_router_key

log = logging.getLogger(__name__)


def worker_environment(node, links=None):
    env = dict(os.environ)
    # Do not forward credentials or local runtime settings to remote services.
    for key in (
        'LMSTUDIO_API_TOKEN',
        'LMSTUDIO_URL',
        'OLLAMA_URL',
        'COMFYUI_URL',
        'VLLM_API_KEY',
        'VLLM_URL',
        'LLAMACPP_API_KEY',
        'GCC_INSTANCE_API_KEY',
        'LLAMACPP_URL',
        'GCC_SSH_KNOWN_HOSTS',
        'GCC_SSH_PRIVATE_KEY_PATH',
    ):
        env.pop(key, None)
    host = (getattr(node, 'connection_host', None) or '').strip()
    if node.connection_services:
        endpoints = dict(node.connection_services)
    elif host:
        origin = f'http://[{host}]' if ':' in host and not host.startswith('[') else f'http://{host}'
        endpoints = service_origins(origin)
    else:
        endpoints = {}
    # Runtime ports forwarded over a saved SSH login (ssh_runtime) take precedence over direct URLs.
    endpoints = {**endpoints, **(links or {})}
    env.update(API_URL=os.getenv('REMOTE_WORKER_API_URL', 'http://127.0.0.1:8000'),
               NODE_ID=node.id, GCC_REMOTE_CONFIG=json.dumps({'name': node.name, 'host': getattr(node, 'connection_host', None), 'services': node.connection_services}))
    for provider in ('lmstudio', 'ollama', 'comfyui', 'vllm', 'llamacpp'):
        env[provider.upper() + '_URL'] = endpoints.get(provider, 'http://127.0.0.1:1')
    key = llamacpp_router_key(node.id)
    if key:
        # Authenticates to the llama-server instances GCC starts on this host.
        env['GCC_INSTANCE_API_KEY'] = key
        if 'llamacpp' in (node.connection_services or {}):
            env['LLAMACPP_API_KEY'] = key  # A keyless llama-server ignores it.
    return env


async def stop_worker(process):
    if process.returncode is not None:
        return
    process.terminate()
    try:
        await asyncio.wait_for(process.wait(), 20)
    except TimeoutError:
        process.kill()
        await process.wait()


def _poll_supervisor_state():
    with Session() as db:
        nodes = db.scalars(select(Node).where(Node.connection_host.is_not(None))).all()
        busy = set(db.scalars(select(Job.node_id).where(Job.status.in_(('running', 'cancelling')))))
        node_snapshots = [
            SimpleNamespace(
                id=n.id,
                name=n.name,
                connection_host=n.connection_host,
                connection_services=dict(n.connection_services or {}),
                metrics=dict(n.metrics or {}),
            )
            for n in nodes
        ]
    ssh_runtime.close_unused({n.connection_host for n in node_snapshots})
    links_by_id = {n.id: ssh_runtime.endpoints(n.connection_host) for n in node_snapshots}
    return node_snapshots, busy, links_by_id


def _acquire_pg_advisory_lease():
    if engine.dialect.name != 'postgresql':
        return None, None, True
    lease_engine = create_engine(engine.url, poolclass=NullPool, pool_pre_ping=True)
    conn = lease_engine.connect()
    try:
        acquired = bool(conn.scalar(text('SELECT pg_try_advisory_lock(714289900)')))
        conn.commit()
    except Exception:
        conn.close()
        lease_engine.dispose()
        raise
    if not acquired:
        conn.close()
        lease_engine.dispose()
        return None, None, False
    return lease_engine, conn, True


def _release_pg_advisory_lease(lease_engine, conn) -> None:
    if conn is not None:
        try:
            conn.execute(text('SELECT pg_advisory_unlock(714289900)'))
            conn.commit()
        except Exception:
            pass
        try:
            conn.close()
        except Exception:
            pass
    if lease_engine is not None:
        try:
            lease_engine.dispose()
        except Exception:
            pass


async def supervise_remote_connections():
    if os.getenv('ENABLE_REMOTE_WORKERS', 'true').lower() != 'true':
        return
    workers = {}
    signatures: dict[str, str] = {}
    routes: dict[str, dict] = {}
    while True:
        lease_engine = None
        lease_conn = None
        try:
            # A session advisory lock allows only one API process to supervise. The lease uses a dedicated
            # NullPool connection so the shared DB pool is never pinned.
            lease_engine, lease_conn, acquired = await asyncio.to_thread(_acquire_pg_advisory_lease)
            if not acquired:
                await asyncio.sleep(3)
                continue
            try:
                while True:
                    nodes, busy, links_by_id = await asyncio.to_thread(_poll_supervisor_state)
                    ids = {node.id for node in nodes}
                    for node_id in list(workers):
                        if node_id not in ids:
                            await stop_worker(workers.pop(node_id))
                            signatures.pop(node_id, None)
                            routes.pop(node_id, None)
                    for node in nodes:
                        links = links_by_id.get(node.id, {})
                        ssh_saved.schedule(node)
                        signature = json.dumps([node.connection_host, node.connection_services or {}], sort_keys=True)
                        running = node.id in workers and workers[node.id].returncode is None
                        if running and signatures.get(node.id) != signature:
                            # Recreate the worker with the current host and runtime URLs.
                            await stop_worker(workers.pop(node.id))
                        elif running and routes.get(node.id) != links and node.id not in busy:
                            # SSH-forwarded runtime ports changed; switch once the host is idle.
                            await stop_worker(workers.pop(node.id))
                        if node.id not in workers or workers[node.id].returncode is not None:
                            workers[node.id] = await asyncio.create_subprocess_exec(
                                sys.executable, '-m', 'app.agent', '--mode', 'host', env=worker_environment(node, links))
                            signatures[node.id] = signature
                            routes[node.id] = links
                    await asyncio.sleep(2)
            finally:
                for process in workers.values():
                    await stop_worker(process)
                workers.clear()
                signatures.clear()
                routes.clear()
                await asyncio.to_thread(ssh_runtime.close_unused, set())
                await asyncio.to_thread(_release_pg_advisory_lease, lease_engine, lease_conn)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception('Remote connection supervisor failed; retrying')
            await asyncio.sleep(3)
