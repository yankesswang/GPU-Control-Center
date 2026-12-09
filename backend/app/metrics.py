"""Dependency-free Prometheus text exposition (0.0.4) for GPU Control Center."""
from __future__ import annotations

from collections import defaultdict
from datetime import timedelta, timezone
import hmac
import math
import os
from typing import Any

from fastapi import HTTPException, Request
from sqlalchemy import func, literal_column, select

from .config import demo_enabled
from .models import Job, Node, now

PROMETHEUS_CONTENT_TYPE = 'text/plain; version=0.0.4; charset=utf-8'
ACTIVE_STATUSES = ('running', 'cancelling', 'unknown')
NODE_STATUSES = ('online', 'offline', 'maintenance')
JOB_STATUSES = ('queued', 'running', 'cancelling', 'completed', 'failed', 'cancelled', 'unknown')
SLA_CLASSES = frozenset({'realtime', 'interactive', 'standard', 'batch', 'background'})
BYTES_PER_MIB = 1024 * 1024


def escape_label_value(value: Any) -> str:
    """Escape a Prometheus label value per the text exposition 0.0.4 specification."""
    return str(value).replace('\\', '\\\\').replace('"', '\\"').replace('\n', '\\n')


def escape_help(value: str) -> str:
    """Escape a Prometheus HELP docstring."""
    return str(value).replace('\\', '\\\\').replace('\n', '\\n')


def format_labels(labels: dict[str, Any] | None) -> str:
    if not labels:
        return ''
    parts = [f'{key}="{escape_label_value(val)}"' for key, val in labels.items()]
    return '{' + ','.join(parts) + '}'


def format_number(value: int | float) -> str:
    if isinstance(value, bool):
        return '1' if value else '0'
    if isinstance(value, int):
        return str(value)
    if not math.isfinite(value):
        raise ValueError('Metric value must be finite')
    if value == 0.0:
        return '0'
    if value.is_integer():
        return str(int(value))
    text = f'{value:.6f}'.rstrip('0').rstrip('.')
    return '0' if text == '-0' else text


def _finite_number(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _compute_node_status(node: Node, online_cutoff) -> str:
    metrics_dict = node.metrics if isinstance(node.metrics, dict) else {}
    last_seen = node.last_seen
    if last_seen is not None and last_seen.tzinfo is None:
        last_seen = last_seen.replace(tzinfo=timezone.utc)
    if last_seen is None or last_seen < online_cutoff:
        status = 'offline'
    elif node.maintenance:
        status = 'maintenance'
    else:
        status = 'online'
    if node.connection_host and not any(
        isinstance(metrics_dict.get(provider), dict) and metrics_dict[provider].get('status') == 'online'
        for provider in ('lmstudio', 'ollama', 'comfyui', 'vllm', 'llamacpp')
    ):
        status = 'offline'
    return status


class _PrometheusBuilder:
    def __init__(self) -> None:
        self._families: list[tuple[str, str, str, list[tuple[dict[str, str] | None, int | float]]]] = []
        self._index: dict[str, int] = {}

    def register(self, name: str, metric_type: str, help_text: str) -> None:
        if name not in self._index:
            self._index[name] = len(self._families)
            self._families.append((name, metric_type, help_text, []))

    def add(self, name: str, value: int | float, labels: dict[str, str] | None = None) -> None:
        idx = self._index[name]
        self._families[idx][3].append((labels, value))

    def render(self) -> str:
        lines: list[str] = []
        for name, metric_type, help_text, samples in self._families:
            lines.append(f'# HELP {name} {escape_help(help_text)}')
            lines.append(f'# TYPE {name} {metric_type}')
            for labels, value in samples:
                lines.append(f'{name}{format_labels(labels)} {format_number(value)}')
        return '\n'.join(lines) + '\n'


def verify_metrics_access(request: Request) -> None:
    """Enforce optional METRICS_API_KEY via Bearer or X-API-Key header."""
    expected = os.getenv('METRICS_API_KEY', '').strip()
    if not expected:
        return
    provided = ''
    auth_header = request.headers.get('authorization', '').strip()
    if auth_header.lower().startswith('bearer '):
        provided = auth_header[7:].strip()
    if not provided:
        provided = request.headers.get('x-api-key', '').strip()
    if not provided or not hmac.compare_digest(expected.encode('utf-8'), provided.encode('utf-8')):
        raise HTTPException(
            status_code=401,
            detail='Invalid or missing metrics API key.',
            headers={'WWW-Authenticate': 'Bearer'},
        )


def render_prometheus_metrics(db) -> str:
    """Query central PostgreSQL state and format Prometheus 0.0.4 text exposition."""
    builder = _PrometheusBuilder()
    builder.register(
        'gcc_up',
        'gauge',
        'Whether the GPU Control Center API is up and able to query PostgreSQL.',
    )
    builder.register(
        'gcc_nodes_total',
        'gauge',
        'Total number of registered nodes by status.',
    )
    builder.register(
        'gcc_node_up',
        'gauge',
        'Whether a registered node is currently online (1=online, 0=offline or maintenance); simulated label explicitly marks demo nodes.',
    )
    builder.register(
        'gcc_node_active_slot',
        'gauge',
        'Whether a node currently holds an active execution slot (1 slot per host).',
    )
    builder.register(
        'gcc_gpu_utilization_percent',
        'gauge',
        'Reported GPU compute utilization percentage.',
    )
    builder.register(
        'gcc_gpu_memory_used_bytes',
        'gauge',
        'Reported GPU VRAM used in bytes.',
    )
    builder.register(
        'gcc_gpu_memory_total_bytes',
        'gauge',
        'Reported GPU total VRAM in bytes.',
    )
    builder.register(
        'gcc_gpu_temperature_celsius',
        'gauge',
        'Reported GPU temperature in degrees Celsius.',
    )
    builder.register(
        'gcc_gpu_power_draw_watts',
        'gauge',
        'Reported GPU power draw in watts.',
    )
    builder.register(
        'gcc_jobs_total',
        'gauge',
        'Total number of jobs in the central queue by status.',
    )
    builder.register(
        'gcc_jobs_by_source_total',
        'gauge',
        'Total number of jobs by caller source and status.',
    )
    builder.register(
        'gcc_jobs_by_sla_total',
        'gauge',
        'Total number of jobs by SLA class and status.',
    )
    builder.register(
        'gcc_models_loaded_total',
        'gauge',
        'Number of resident/loaded models reported by runtime on each non-offline node.',
    )
    builder.register(
        'gcc_host_disk_usage_percent',
        'gauge',
        'Reported host system disk usage percentage (based on user-available capacity).',
    )
    builder.register(
        'gcc_host_disk_used_bytes',
        'gauge',
        'Reported host system disk used space in bytes.',
    )
    builder.register(
        'gcc_host_disk_free_bytes',
        'gauge',
        'Reported host system disk free space available to regular users in bytes.',
    )
    builder.register(
        'gcc_host_disk_total_bytes',
        'gauge',
        'Reported host system disk total capacity in bytes.',
    )
    builder.register(
        'gcc_host_disk_inode_usage_percent',
        'gauge',
        'Reported host system disk inode usage percentage.',
    )

    builder.add('gcc_up', 1)

    current_time = now()
    online_cutoff = current_time - timedelta(seconds=20)
    enable_demo = demo_enabled()

    all_nodes = db.scalars(select(Node).order_by(Node.id)).all()
    nodes = [n for n in all_nodes if n.mode != 'demo' or enable_demo]
    active_node_ids = set(
        db.scalars(
            select(Job.node_id)
            .where(Job.node_id.is_not(None), Job.status.in_(ACTIVE_STATUSES))
            .distinct()
        ).all()
    )

    node_status_counts: dict[str, int] = {status: 0 for status in NODE_STATUSES}

    for node in nodes:
        metrics_dict = node.metrics if isinstance(node.metrics, dict) else {}
        status = _compute_node_status(node, online_cutoff)
        node_status_counts[status] = node_status_counts.get(status, 0) + 1
        is_simulated = (node.mode == 'demo') or bool(metrics_dict.get('simulated'))

        builder.add(
            'gcc_node_up',
            1 if status == 'online' else 0,
            {
                'node_id': node.id,
                'node_name': node.name,
                'simulated': 'true' if is_simulated else 'false',
            },
        )
        builder.add(
            'gcc_node_active_slot',
            1 if node.id in active_node_ids else 0,
            {
                'node_id': node.id,
                'node_name': node.name,
            },
        )

        if status != 'offline':
            disk_labels = {'node_id': node.id, 'node_name': node.name}
            disk_pct = _finite_number(metrics_dict.get('disk_percent'))
            if disk_pct is not None and 0 <= disk_pct <= 100:
                builder.add('gcc_host_disk_usage_percent', disk_pct, disk_labels)
            disk_used = _finite_number(metrics_dict.get('disk_used_bytes'))
            if disk_used is not None and disk_used >= 0:
                builder.add('gcc_host_disk_used_bytes', int(round(disk_used)), disk_labels)
            disk_free = _finite_number(metrics_dict.get('disk_free_bytes'))
            if disk_free is not None and disk_free >= 0:
                builder.add('gcc_host_disk_free_bytes', int(round(disk_free)), disk_labels)
            disk_total = _finite_number(metrics_dict.get('disk_total_bytes'))
            if disk_total is not None and disk_total >= 0:
                builder.add('gcc_host_disk_total_bytes', int(round(disk_total)), disk_labels)
            disk_inode_pct = _finite_number(metrics_dict.get('disk_inode_percent'))
            if disk_inode_pct is not None and 0 <= disk_inode_pct <= 100:
                builder.add('gcc_host_disk_inode_usage_percent', disk_inode_pct, disk_labels)

            gpus = metrics_dict.get('gpus')
            if isinstance(gpus, list):
                for pos, gpu in enumerate(gpus):
                    if not isinstance(gpu, dict):
                        continue
                    raw_idx = gpu.get('index')
                    gpu_index = raw_idx if isinstance(raw_idx, int) and not isinstance(raw_idx, bool) else pos
                    gpu_name = str(gpu.get('name') or f'GPU {gpu_index}')
                    gpu_labels = {
                        'node_id': node.id,
                        'gpu_index': str(gpu_index),
                        'gpu_name': gpu_name,
                    }

                    util = _finite_number(gpu.get('utilization'))
                    if util is not None:
                        builder.add('gcc_gpu_utilization_percent', util, gpu_labels)

                    mem_used_mb = _finite_number(gpu.get('memory_used_mb'))
                    if mem_used_mb is not None and mem_used_mb >= 0:
                        builder.add(
                            'gcc_gpu_memory_used_bytes',
                            int(round(mem_used_mb * BYTES_PER_MIB)),
                            gpu_labels,
                        )

                    mem_total_mb = _finite_number(gpu.get('memory_total_mb'))
                    if mem_total_mb is not None and mem_total_mb >= 0:
                        builder.add(
                            'gcc_gpu_memory_total_bytes',
                            int(round(mem_total_mb * BYTES_PER_MIB)),
                            gpu_labels,
                        )

                    temp_c = _finite_number(gpu.get('temperature_c'))
                    if temp_c is not None:
                        builder.add('gcc_gpu_temperature_celsius', temp_c, gpu_labels)

                    power_w = _finite_number(gpu.get('power_w'))
                    if power_w is not None and power_w >= 0:
                        builder.add('gcc_gpu_power_draw_watts', power_w, gpu_labels)

            for runtime in ('lmstudio', 'ollama', 'vllm', 'llamacpp'):
                rt_info = metrics_dict.get(runtime)
                if isinstance(rt_info, dict):
                    loaded = rt_info.get('loaded_models')
                    if (
                        isinstance(loaded, list)
                        or rt_info.get('status') == 'online'
                        or rt_info.get('loaded_models_status') == 'online'
                    ):
                        count = len(loaded) if isinstance(loaded, list) else 0
                        builder.add(
                            'gcc_models_loaded_total',
                            count,
                            {'node_id': node.id, 'runtime': runtime},
                        )

            comfy_info = metrics_dict.get('comfyui')
            if isinstance(comfy_info, dict):
                comfy_loaded = comfy_info.get('loaded_models')
                if not isinstance(comfy_loaded, list):
                    comfy_loaded = comfy_info.get('active_models')
                if isinstance(comfy_loaded, list) or comfy_info.get('status') == 'online':
                    count = len(comfy_loaded) if isinstance(comfy_loaded, list) else 0
                    builder.add(
                        'gcc_models_loaded_total',
                        count,
                        {'node_id': node.id, 'runtime': 'comfyui'},
                    )

    for status in NODE_STATUSES:
        builder.add('gcc_nodes_total', node_status_counts.get(status, 0), {'status': status})

    status_counts: dict[str, int] = {status: 0 for status in JOB_STATUSES}
    for job_status, count in db.execute(select(Job.status, func.count()).group_by(Job.status)).all():
        key = str(job_status or 'unknown')
        status_counts[key] = status_counts.get(key, 0) + int(count)

    ordered_statuses = list(JOB_STATUSES) + sorted(s for s in status_counts if s not in JOB_STATUSES)
    for status in ordered_statuses:
        builder.add('gcc_jobs_total', status_counts[status], {'status': status})

    source_rows = db.execute(
        select(Job.source, Job.status, func.count()).group_by(Job.source, Job.status)
    ).all()
    for source, job_status, count in sorted(source_rows, key=lambda r: (str(r[0] or ''), str(r[1] or ''))):
        builder.add(
            'gcc_jobs_by_source_total',
            int(count),
            {'source': str(source or 'unknown'), 'status': str(job_status or 'unknown')},
        )

    sla_counts: dict[tuple[str, str], int] = defaultdict(int)
    sla_expr = literal_column("jobs.parameters->>'sla_class'")
    sla_rows = db.execute(
        select(sla_expr, Job.status, func.count()).group_by(sla_expr, Job.status)
    ).all()
    for raw_sla, job_status, count in sla_rows:
        sla_val = raw_sla if raw_sla in SLA_CLASSES else 'standard'
        sla_counts[(sla_val, str(job_status or 'unknown'))] += int(count)

    for (sla_val, job_status), count in sorted(sla_counts.items()):
        builder.add(
            'gcc_jobs_by_sla_total',
            count,
            {'sla_class': sla_val, 'status': job_status},
        )

    return builder.render()
