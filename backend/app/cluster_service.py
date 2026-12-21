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
from .node_status import is_node_online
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
        cutoff = now() - timedelta(seconds=20)
        for node in db.scalars(select(Node)):
            aliases = node.model_aliases or {}
            hidden = set(node.hidden_models or [])
            online = is_node_online(node, cutoff)
            for spec in node.model_catalog:
                item = catalog.setdefault(spec['id'], {**spec, 'available': False, 'nodes': [], 'hidden': True})
                if spec['id'] not in hidden:
                    item['hidden'] = False
                if aliases.get(spec['id']) and not item.get('display_name'):
                    item['display_name'] = aliases[spec['id']]
                if online and spec['id'] in node.capabilities:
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
        cutoff = now() - timedelta(seconds=20)
        stmt = select(Node)
        if not demo_enabled():
            stmt = stmt.where(Node.mode != 'demo')
        online_count = sum(1 for n in db.scalars(stmt) if is_node_online(n, cutoff))
        return {'jobs': counts, 'total': sum(counts.values()), 'online_nodes': online_count}


def scheduler_state(decision_limit: int = 30):
    with database.Session.begin() as db:
        return build_scheduler_state(db, decision_limit=decision_limit)
