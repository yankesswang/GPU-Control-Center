"""Serialization of a Node for API responses (telemetry overlay, unlock state, liveness)."""
from datetime import timedelta

from fastapi import Request
from sqlalchemy.orm import object_session

from . import vram_records

from . import ssh_telemetry as ssh_mod
from .host_telemetry import host_telemetry
from .node_status import compute_node_status
from .runtime_autostart import remote_status
from .host_auth import (
    get_node_unlock_expiry,
)
from .job_records import encode
from .models import (
    now,
)


def node_dict(node, request: Request | None = None):
    data = encode(node)
    if node.connection_host:
        comfy_url = (node.connection_services or {}).get('comfyui')
        data['metrics'] = ssh_mod.ssh_telemetry.overlay(
            node.id, node.metrics, include_placement=True, comfyui_url=comfy_url,
        )
        data['ssh_telemetry'] = ssh_mod.ssh_telemetry.status(
            node.id,
            auto_connect=bool(node.ssh_auto_connect),
            username=node.ssh_username,
            port=node.ssh_port or 22,
        )
    metrics = data['metrics']
    live = host_telemetry(metrics)
    inventory = metrics.get('ssh_inventory') if isinstance(metrics, dict) else None
    # Older clients also read the nested snapshot. Keep inventory metadata but
    # never present measurements from a failed or expired probe as live.
    if node.connection_host and isinstance(inventory, dict) and live is metrics:
        hardware = inventory.get('hardware') or {}
        snapshot = dict(inventory, hardware={'cpu': hardware.get('cpu', ''), 'cores': hardware.get('cores'), 'gpus': []},
                        hardware_error=inventory.get('hardware_error') or 'SSH hardware sample expired')
        live = dict(metrics, ssh_inventory=snapshot)
    data['metrics'] = live
    data.pop('ssh_username', None)
    data.pop('ssh_port', None)
    data.pop('ssh_auto_connect', None)
    data.pop('auth_password_hash', None)
    data.pop('auth_version', None)
    expires_at = get_node_unlock_expiry(request, node)
    data['auth_required'] = bool(node.auth_password_hash)
    data['auth_unlocked'] = expires_at is not None
    data['auth_unlock_expires_at'] = expires_at
    data['runtime_autostart'] = bool(node.runtime_autostart) if node.runtime_autostart is not None else True
    data['runtime_autostart_state'] = (
        remote_status(node.id) if node.connection_host else (node.metrics or {}).get('runtime_autostart')
    )
    data['status'] = compute_node_status(node, now() - timedelta(seconds=20))
    db = object_session(node)
    data['vram_records'] = vram_records.records_for(db, node.id) if db is not None else {}
    return data
