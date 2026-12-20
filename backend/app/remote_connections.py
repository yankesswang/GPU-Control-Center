"""Supervise stateless remote workers; scheduling remains in the central API."""
import asyncio
import json
import logging
import os
import sys
from types import SimpleNamespace

from sqlalchemy import create_engine, select, text
from sqlalchemy.pool import NullPool

from .connections import service_origins
from .db import Session, engine
from .models import Node, Job
from . import ssh_runtime, ssh_saved

log = logging.getLogger(__name__)

_WORKER_ENV_WHITELIST = (
    'PATH',
    'HOME',
    'USER',
    'LOGNAME',
    'SHELL',
    'TMPDIR',
    'TEMP',
    'TMP',
    'LANG',
    'LC_ALL',
    'LC_CTYPE',
    'PYTHONUTF8',
    'PYTHONPATH',
    'VIRTUAL_ENV',
    'SSL_CERT_FILE',
    'SSL_CERT_DIR',
    'REQUESTS_CA_BUNDLE',
    'CURL_CA_BUNDLE',
    'SYSTEMROOT',
    'COMSPEC',
    'WINDIR',
    'LOCALAPPDATA',
    'APPDATA',
    'PROGRAMFILES',
    'PROGRAMFILES(X86)',
    'LD_LIBRARY_PATH',
    'DYLD_LIBRARY_PATH',
    'CUDA_VISIBLE_DEVICES',
    'HIP_VISIBLE_DEVICES',
    'ROCR_VISIBLE_DEVICES',
    'NVIDIA_VISIBLE_DEVICES',
    'HTTP_PROXY',
    'HTTPS_PROXY',
    'NO_PROXY',
    'http_proxy',
    'https_proxy',
    'no_proxy',
    'AGENT_TOKEN',
)


def worker_environment(node, links=None):
    env = {key: os.environ[key] for key in _WORKER_ENV_WHITELIST if key in os.environ}
    host = (getattr(node, 'connection_host', None) or '').strip()
    if node.connection_services:
        endpoints = node.connection_services
    elif host:
        origin = f'http://[{host}]' if ':' in host and not host.startswith('[') else f'http://{host}'
        endpoints = service_origins(origin)
    else:
        endpoints = {}
    endpoints = {**endpoints, **(links or {})}
    env.update(
        API_URL=os.getenv('REMOTE_WORKER_API_URL', 'http://127.0.0.1:8000'),
        NODE_ID=node.id,
        GCC_REMOTE_CONFIG=json.dumps({
            'name': node.name,
            'host': getattr(node, 'connection_host', None),
            'services': node.connection_services,
        }),
    )
    for provider in ('lmstudio', 'ollama', 'comfyui', 'vllm', 'llamacpp'):
        env[provider.upper() + '_URL'] = endpoints.get(provider, 'http://127.0.0.1:1')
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
    routes = {}
    while True:
        lease_engine = None
        lease_conn = None
        try:
            # Use a dedicated NullPool connection so the shared DB pool is never pinned.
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
                    for node in nodes:
                        links = links_by_id.get(node.id, {})
                        ssh_saved.schedule(node)
                        if node.id in workers and routes.get(node.id) != links and node.id not in busy:
                            await stop_worker(workers.pop(node.id))
                        if node.id not in workers or workers[node.id].returncode is not None:
                            routes[node.id] = links
                            workers[node.id] = await asyncio.create_subprocess_exec(
                                sys.executable, '-m', 'app.agent', '--mode', 'host', env=worker_environment(node, links))
                    await asyncio.sleep(2)
            finally:
                for process in workers.values():
                    await stop_worker(process)
                workers.clear()
                await asyncio.to_thread(ssh_runtime.close_unused, set())
                await asyncio.to_thread(_release_pg_advisory_lease, lease_engine, lease_conn)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception('Remote connection supervisor failed; retrying')
            await asyncio.sleep(3)
