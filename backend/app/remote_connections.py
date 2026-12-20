"""Supervise stateless remote workers; scheduling remains in the central API."""
import asyncio
import json
import logging
import os
import sys

from sqlalchemy import select, text

from .connections import service_origins
from .db import Session, engine
from .models import Node, Job
from . import ssh_runtime, ssh_saved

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
        'LLAMACPP_URL',
    ):
        env.pop(key, None)
    # SSH registration does not require a live runtime. Probe default endpoints
    # on each heartbeat without claiming that any of them is online.
    endpoints = node.connection_services or service_origins(f'http://{node.connection_host}')
    endpoints = {**endpoints, **(links or {})}
    env.update(API_URL=os.getenv('REMOTE_WORKER_API_URL', 'http://127.0.0.1:8000'),
               NODE_ID=node.id, GCC_REMOTE_CONFIG=json.dumps({'name': node.name, 'host': getattr(node, 'connection_host', None), 'services': node.connection_services}))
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


async def supervise_remote_connections():
    if os.getenv('ENABLE_REMOTE_WORKERS', 'true').lower() != 'true':
        return
    workers = {}
    routes = {}
    while True:
        try:
            # A session advisory lock allows only one API process to supervise.
            with engine.connect() as lease:
                acquired = lease.scalar(text('SELECT pg_try_advisory_lock(714289900)'))
                lease.commit()
                if not acquired:
                    await asyncio.sleep(3)
                    continue
                try:
                    while True:
                        with Session() as db:
                            nodes = db.scalars(select(Node).where(Node.connection_host.is_not(None))).all()
                            busy = set(db.scalars(select(Job.node_id).where(Job.status.in_(('running', 'cancelling')))))
                        ids = {node.id for node in nodes}
                        ssh_runtime.close_unused({n.connection_host for n in nodes})
                        for node_id in list(workers):
                            if node_id not in ids:
                                await stop_worker(workers.pop(node_id))
                        for node in nodes:
                            links = ssh_runtime.endpoints(node.connection_host)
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
                    ssh_runtime.close_unused(set())
                    lease.execute(text('SELECT pg_advisory_unlock(714289900)'))
                    lease.commit()
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception('Remote connection supervisor failed; retrying')
            await asyncio.sleep(3)
