"""Cluster read models shared by the console API and the External API."""
from datetime import timedelta
from typing import Any

from fastapi import Request
from sqlalchemy import func, select

from . import db as database
from .config import demo_enabled
from .models import (
    Job,
    Node,
    now,
)
from .node_views import node_dict
from .scheduler import (
    build_scheduler_state,
)

MODELS = [{'id': 'demo.progress', 'name': '排程驗證工作', 'runtime': 'demo',
           'description': '模擬步驟與進度，不執行 AI 推論。', 'capability': 'demo.progress'}]


def list_models():
    with database.Session() as db:
        catalog: dict[str, dict[str, Any]] = {}
        if demo_enabled():
            catalog['demo.progress'] = {**MODELS[0], 'available': True, 'nodes': []}
        for node in db.scalars(select(Node)):
            aliases = node.model_aliases or {}
            hidden = set(node.hidden_models or [])
            for spec in node.model_catalog:
                item = catalog.setdefault(spec['id'], {**spec, 'available': False, 'nodes': [], 'hidden': True})
                if spec['id'] not in hidden:
                    item['hidden'] = False
                if aliases.get(spec['id']) and not item.get('display_name'):
                    item['display_name'] = aliases[spec['id']]
                if not node.maintenance and node.last_seen >= now() - timedelta(seconds=20) and spec['id'] in node.capabilities:
                    item['available'] = True
                    item['nodes'].append(node.id)
        return list(catalog.values())


def list_nodes(request: Request):
    with database.Session() as db:
        return [node_dict(n, request) for n in db.scalars(select(Node).order_by(Node.name))
                if n.mode != 'demo' or demo_enabled()]


def cluster_overview():
    with database.Session() as db:
        counts: dict[str, int] = {status: count for status, count in db.execute(select(Job.status, func.count()).group_by(Job.status)).all()}
        online = select(func.count()).select_from(Node).where(Node.last_seen >= now() - timedelta(seconds=20), Node.maintenance.is_(False))
        if not demo_enabled():
            online = online.where(Node.mode != 'demo')
        return {'jobs': counts, 'total': sum(counts.values()), 'online_nodes': db.scalar(online)}


def scheduler_state(decision_limit: int = 30):
    with database.Session.begin() as db:
        return build_scheduler_state(db, decision_limit=decision_limit)
