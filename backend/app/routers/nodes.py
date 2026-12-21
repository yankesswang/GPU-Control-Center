"""Hosts: catalog, connections, SSH telemetry, host passwords, settings, storage and model control."""
import asyncio
from datetime import timedelta
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from sqlalchemy import or_, select, update
from sqlalchemy.exc import IntegrityError

from .. import cluster_service
from .. import db as database
from .. import ssh_setup
from .. import ssh_telemetry as ssh_mod
from ..connections import (
    AddConnectionInput, ConnectionInput, RemoteAddressUpdate, discover_services, move_service_origins, probe_service,
)
from ..errors import ApiError
from ..host_auth import (
    check_rate_limit,
    clear_auth_failures,
    get_node_unlock_expiry,
    hash_password,
    issue_unlock,
    record_auth_failure,
    revoke_unlock,
    validate_new_password,
    verify_password,
)
from ..job_records import ACTIVE, public_job_dict, record
from ..models import (
    HardwareEvent,
    Job,
    Node,
    now,
)
from ..node_control import ModelAction, create_model_action_job
from ..node_views import node_dict
from ..schemas import (
    HiddenModelsUpdate,
    HostPasswordUpdate,
    HostUnlockInput,
    Maintenance,
    ModelAliasUpdate,
    ModelNoteUpdate,
    NodeNameUpdate,
    ReservedGpus,
    RuntimePreference,
    RuntimeSettings,
    StorageDelete,
)
from ..runtime_autostart import remote_throttle
from ..ssh_telemetry import SSHLogin, SSHOverviewLogin, TelemetryError, public_key_info

router = APIRouter()


@router.get('/api/models')
def models():
    return cluster_service.list_models()


@router.get('/api/nodes')
def nodes(request: Request):
    return cluster_service.list_nodes(request)


@router.post('/api/connections/test')
async def test_connection(body: ConnectionInput):
    return await discover_services(body.url)


@router.post('/api/connections/ssh/register', dependencies=[Depends(ssh_setup.guard)])
def register_ssh_host(body: ssh_setup.Registration, request: Request):
    """Register a host after an SSH password login (ssh_setup). SSH secrets are never persisted."""
    # Authenticate before looking up any existing host.
    host = ssh_setup.connect(body, request)
    with database.Session.begin() as db:
        existing = db.scalar(select(Node).where(Node.connection_host == host))
        if existing:
            return {'id': existing.id, 'name': existing.name, 'created': False}
        node = Node(id=host, name=body.name or host, mode='host', connection_host=host,
                    connection_services={}, metrics={'remote': True, 'simulated': False, 'gpus': []})
        try:
            with db.begin_nested():
                db.add(node)
                db.flush()
        except IntegrityError:
            existing = db.scalar(select(Node).where(Node.connection_host == host))
            if existing:
                return {'id': existing.id, 'name': existing.name, 'created': False}
            raise HTTPException(409, '此 IP 已被其他主機用作名稱。') from None
        return {'id': node.id, 'name': node.name, 'created': True}


@router.post('/api/connections', status_code=201)
async def add_connection(body: AddConnectionInput, request: Request):
    if body.ssh_setup and urlsplit(body.url).port is not None:
        # Autostart registers runtimes on their default ports only.
        raise HTTPException(422, 'SSH setup takes a host address without a port.')
    discovered = await discover_services(body.url)
    if not discovered['ok'] and not body.ssh_setup:
        raise HTTPException(422, discovered['message'])
    services = {s['provider']: s['url'] for s in discovered['services']}
    try:
        with database.Session.begin() as db:
            # The normalized host, independent of an optional explicit port,
            # represents one scheduler slot even if it exposes several services.
            host = (urlsplit(body.url).hostname or '').lower()  # validated by AddConnectionInput
            if db.get(Node, body.name) or db.scalar(select(Node.id).where(Node.connection_host == host)):
                raise ApiError(409, 'host_already_registered', 'This host name or address is already registered.')
            password_hash = hash_password(body.password) if body.password else None
            default_rt = next(
                (p for p in ('lmstudio', 'ollama', 'vllm', 'llamacpp', 'mlx') if p in services),
                'lmstudio',
            )
            node = Node(id=body.name, name=body.name, mode='host', connection_host=host,
                        connection_services=services,
                        auth_password_hash=password_hash,
                        auth_version=1 if password_hash else 0,
                        default_runtime=default_rt,
                        capabilities=[], model_catalog=[], metrics={'remote': True, 'simulated': False, 'gpus': []})
            db.add(node)
            db.flush()
            return node_dict(node, request)
    except IntegrityError:
        raise ApiError(409, 'host_already_registered', 'This host name or address is already registered.') from None


@router.patch('/api/nodes/{node_id}/connections/address')
def update_remote_address(node_id: str, body: RemoteAddressUpdate, request: Request):
    try:
        with database.Session.begin() as db:
            node = db.get(Node, node_id, with_for_update=True)
            if not node:
                raise ApiError(404, 'node_not_found', 'Node not found.')
            if node.mode == 'demo' or not node.connection_host:
                raise ApiError(422, 'remote_host_required', 'Only registered remote hosts have an editable address.')
            if node.auth_password_hash and get_node_unlock_expiry(request, node) is None:
                if body.operation_password is None:
                    raise ApiError(403, 'host_locked', 'Unlock this host before changing its address.',
                                   headers={'X-Host-Auth-Required': 'true'})
                password = body.operation_password.get_secret_value()
                if not 1 <= len(password) <= 128:
                    raise ApiError(422, 'host_password_invalid', 'Invalid host operation password length.')
                verify_host_unlock_password(request, node, password)
            if node.connection_host == body.address:
                return node_dict(node, request)
            if db.scalar(select(Job.id).where(Job.node_id == node_id, Job.status.in_(ACTIVE)).limit(1)):
                raise ApiError(409, 'host_address_busy', 'Wait for this host’s active or unconfirmed work to finish before changing its address.')

            node.connection_host = body.address
            node.connection_services = move_service_origins(node.connection_services or {}, body.address)
            node.capabilities = []
            node.model_catalog = []
            # A worker for the new address must report before it can claim work.
            node.metrics = {'remote': True, 'simulated': False, 'gpus': [], 'remote_address_pending': True}
            db.flush()  # Check uniqueness before discarding the old SSH session.
            ssh_mod.ssh_telemetry.disconnect(node_id, replacement_host=body.address)
            remote_throttle.reset(node_id)
            return node_dict(node, request)
    except IntegrityError:
        raise ApiError(409, 'host_already_registered', 'This address is already registered.') from None


@router.post('/api/nodes/{node_id}/connections/rediscover')
async def rediscover_connection(node_id: str, request: Request):
    """Probe a registered remote host's default ports again and add newly reachable services.

    For a runtime installed after the host was added (e.g. ComfyUI). Known
    services are kept even when a probe fails: they may be briefly down, and a
    GCC-started llama.cpp router answers probes with 401.
    """
    with database.Session() as db:
        node = db.get(Node, node_id)
        if not node:
            raise HTTPException(404, 'Node not found')
        if node.mode == 'demo' or not node.connection_host:
            raise HTTPException(422, 'Only remote service hosts can be rediscovered.')
        if node.auth_password_hash and get_node_unlock_expiry(request, node) is None:
            raise ApiError(403, 'host_locked', 'Unlock this host before changing its services.',
                           headers={'X-Host-Auth-Required': 'true'})
        host = node.connection_host
    discovered = await discover_services('http://' + (f'[{host}]' if ':' in host else host))
    found = {s['provider']: s['url'] for s in discovered['services']}
    with database.Session.begin() as db:
        node = db.get(Node, node_id, with_for_update=True)
        if not node:
            raise HTTPException(404, 'Node not found')
        if node.connection_host != host:
            raise ApiError(409, 'host_address_changed', 'The host address changed. Try again.')
        current = dict(node.connection_services or {})
        added = sorted(p for p in found if p not in current)
        if added:
            # Reassign so SQLAlchemy sees the JSON change; the worker supervisor restarts on it.
            node.connection_services = {**current, **{p: found[p] for p in added}}
        return {'added': added, 'checks': discovered['checks'], 'node': node_dict(node, request)}


@router.post('/api/nodes/{node_id}/connections/retest')
async def retest_connection(node_id: str, request: Request):
    """Probe a remote host's registered services now and retry SSH key auto-connect immediately.

    Read-only toward the host record: it changes no services or settings, so it
    needs no unlock. Node status still follows the worker's next heartbeat; this
    reports what is reachable right now and skips any SSH retry backoff.
    """
    with database.Session() as db:
        node = db.get(Node, node_id)
        if not node:
            raise HTTPException(404, 'Node not found')
        if node.mode == 'demo' or not node.connection_host:
            raise HTTPException(422, 'Only remote service hosts can be retested.')
        host = node.connection_host
        services = dict(node.connection_services or {})
        ssh_target_info = (
            (node.connection_host, node.ssh_username, node.ssh_port or 22)
            if node.ssh_auto_connect and node.ssh_username else None
        )
    checks = await asyncio.gather(*(probe_service(p, url) for p, url in sorted(services.items())))
    ssh_result: dict[str, bool | str | None] = {'attempted': False, 'connected': False, 'code': None}
    if ssh_target_info is not None:
        host, username, port = ssh_target_info
        ssh_result['attempted'] = True
        connected = await asyncio.to_thread(
            ssh_mod.ssh_telemetry._connect_target, (node_id, host, username, port))
        ssh_result['connected'] = connected is not None
        if not ssh_result['connected']:
            ssh_result['code'] = ssh_mod.ssh_telemetry.last_errors.get(node_id)
    with database.Session.begin() as db:
        node = db.get(Node, node_id, with_for_update=True)
        if not node:
            raise HTTPException(404, 'Node not found')
        if node.connection_host != host:
            raise ApiError(409, 'host_address_changed', 'The host address changed. Try again.')
        if ssh_result['connected']:
            node.metrics = ssh_mod.ssh_telemetry.overlay(node_id, node.metrics)
        return {
            'reachable': any(c['ok'] for c in checks),
            'checks': list(checks),
            'ssh': ssh_result,
            'node': node_dict(node, request),
        }


def verify_host_unlock_password(request: Request, node: Node, password: str) -> None:
    check_rate_limit(request, node.id)
    if not verify_password(password, node.auth_password_hash):
        record_auth_failure(request, node.id)
        raise ApiError(401, 'host_password_invalid', 'Incorrect host operation password.')
    clear_auth_failures(request, node.id)


def ssh_target(node_id: str, request: Request, operation_password: str | None = None) -> str:
    with database.Session() as db:
        node = db.get(Node, node_id)
        if not node:
            raise HTTPException(404, 'Node not found')
        if node.mode == 'demo' or not node.connection_host:
            raise HTTPException(422, 'SSH telemetry is available for remote service hosts only.')
        if node.auth_password_hash and get_node_unlock_expiry(request, node) is None:
            if operation_password is not None:
                verify_host_unlock_password(request, node, operation_password)
                return node.connection_host
            raise HTTPException(403, 'Unlock this host before changing SSH monitoring.',
                                headers={'X-Host-Auth-Required': 'true'})
        return node.connection_host


def save_ssh_metrics(
    node_id: str,
    request: Request,
    *,
    expected_host: str,
    ssh_config: tuple[str, int, bool] | None = None,
    disable_auto_connect: bool = False,
):
    with database.Session.begin() as db:
        node = db.get(Node, node_id, with_for_update=True)
        if not node:
            ssh_mod.ssh_telemetry.disconnect(node_id)
            raise HTTPException(404, 'Node not found')
        if node.connection_host != expected_host:
            raise ApiError(409, 'host_address_changed', 'The host address changed. Try again.')
        if ssh_config is not None:
            node.ssh_username, node.ssh_port, node.ssh_auto_connect = ssh_config
        elif disable_auto_connect:
            ssh_mod.ssh_telemetry.disconnect(node_id)
            node.ssh_auto_connect = False
        node.metrics = ssh_mod.ssh_telemetry.overlay(node_id, node.metrics)
        return node_dict(node, request)


@router.get('/api/ssh-telemetry/public-key')
def get_ssh_telemetry_public_key():
    try:
        return public_key_info()
    except TelemetryError as exc:
        raise HTTPException(500, detail={'code': exc.code, 'message': exc.message}) from None


@router.post('/api/nodes/{node_id}/ssh-telemetry')
def connect_ssh_telemetry(node_id: str, body: SSHLogin, request: Request):
    host = ssh_target(node_id, request)
    return run_ssh_login(node_id, host, body, request)


@router.post('/api/nodes/{node_id}/ssh-telemetry/connect')
def connect_trusted_ssh_telemetry(node_id: str, body: SSHOverviewLogin, request: Request, response: Response):
    password = body.operation_password.get_secret_value() if body.operation_password else None
    if password is not None and not 1 <= len(password) <= 128:
        raise HTTPException(422, 'Invalid host operation password length.')
    host = ssh_target(node_id, request, password)
    result = run_ssh_login(node_id, host, body, request, trusted_keys=True)
    if password is not None and result['node']['auth_required'] and not result['node']['auth_unlocked']:
        try:
            with database.Session() as db:
                node = db.get(Node, node_id)
                if not node or not node.auth_password_hash:
                    raise HTTPException(409, 'Host protection changed. Try again.')
                verify_host_unlock_password(request, node, password)
                issue_unlock(request, response, node.id, node.auth_version, node.auth_password_hash, remember_browser=True)
                result['node']['auth_unlocked'] = True
        except HTTPException:
            ssh_mod.ssh_telemetry.disconnect(node_id)
            with database.Session.begin() as db:
                node = db.get(Node, node_id, with_for_update=True)
                if node:
                    node.ssh_auto_connect = False
            raise
    return result


def run_ssh_login(node_id: str, host: str, body: SSHLogin, request: Request, *, trusted_keys: bool = False):
    mode = body.resolved_auth_mode()
    if mode in ('password', 'install_key'):
        if body.password is None or not 1 <= len(body.password.get_secret_value()) <= 1024:
            raise HTTPException(422, 'SSH password must contain 1–1024 characters.')
    rate_key = 'ssh:' + node_id
    check_rate_limit(request, rate_key)
    try:
        ssh_mod.ssh_telemetry.connect(node_id, host, body, trusted_keys=trusted_keys)
    except TelemetryError as exc:
        if exc.code == 'ssh_host_key_required':
            return {'connected': False, 'code': exc.code, 'fingerprint': exc.fingerprint}
        if exc.code != 'ssh_host_key_unconfigured':
            record_auth_failure(request, rate_key)
        status_code = 401 if exc.code in ('ssh_auth_failed', 'ssh_key_auth_failed') else 422
        raise HTTPException(status_code, detail={'code': exc.code, 'message': exc.message}) from None
    clear_auth_failures(request, rate_key)
    ssh_config = (body.username, body.port, True) if mode in ('key', 'install_key') else None
    return {'connected': True, 'node': save_ssh_metrics(node_id, request, expected_host=host, ssh_config=ssh_config)}


@router.delete('/api/nodes/{node_id}/ssh-telemetry')
def disconnect_ssh_telemetry(node_id: str, request: Request):
    host = ssh_target(node_id, request)
    return save_ssh_metrics(node_id, request, expected_host=host, disable_auto_connect=True)


@router.post('/api/nodes/{node_id}/auth/unlock')
def unlock_node(node_id: str, body: HostUnlockInput, request: Request, response: Response):
    with database.Session() as db:
        node = db.get(Node, node_id)
        if not node:
            raise HTTPException(404, 'Node not found')
        if not node.auth_password_hash:
            return {'unlocked': True, 'auth_required': False, 'expires_at': None}
        verify_host_unlock_password(request, node, body.password)
        token, expires_at, ttl = issue_unlock(
            request, response, node.id, node.auth_version, node.auth_password_hash,
            remember_browser=body.remember_browser,
        )
        return {'unlocked': True, 'auth_required': True, 'expires_at': expires_at, 'ttl_seconds': ttl, 'token': token}


@router.post('/api/nodes/{node_id}/auth/lock')
def lock_node(node_id: str, request: Request, response: Response):
    with database.Session() as db:
        node = db.get(Node, node_id)
        if not node:
            raise HTTPException(404, 'Node not found')
        revoke_unlock(request, response, node.id)
        return {'unlocked': False, 'auth_required': bool(node.auth_password_hash), 'expires_at': None}


@router.patch('/api/nodes/{node_id}/auth/password')
def update_node_password(node_id: str, body: HostPasswordUpdate, request: Request, response: Response):
    new_pw = body.new_password if body.new_password else None
    if new_pw is not None:
        try:
            validate_new_password(new_pw)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    with database.Session.begin() as db:
        node = db.get(Node, node_id, with_for_update=True)
        if not node:
            raise HTTPException(404, 'Node not found')
        if node.mode == 'demo':
            raise ApiError(422, 'host_password_unsupported', 'Simulated hosts do not support operation passwords.')
        if node.auth_password_hash:
            check_rate_limit(request, node_id)
            if not body.current_password or not verify_password(body.current_password, node.auth_password_hash):
                record_auth_failure(request, node_id)
                raise ApiError(401, 'current_password_invalid', 'Current password is incorrect.')
            clear_auth_failures(request, node_id)
        node.auth_password_hash = hash_password(new_pw) if new_pw is not None else None
        node.auth_version = (node.auth_version or 0) + 1
        revoke_unlock(request, response, node.id)
        return node_dict(node, request)


@router.patch('/api/nodes/{node_id}/name')
def rename_node(node_id: str, body: NodeNameUpdate, request: Request):
    with database.Session.begin() as db:
        node = db.get(Node, node_id, with_for_update=True)
        if not node:
            raise HTTPException(404, 'Node not found')
        node.name = body.name
        node.name_customized = True
        return node_dict(node, request)


@router.delete('/api/nodes/{node_id}')
def delete_node(node_id: str, request: Request):
    """Forget a host. Finished jobs stay in history without a host link; active or unconfirmed work blocks removal."""
    with database.Session.begin() as db:
        node = db.get(Node, node_id, with_for_update=True)
        if not node:
            raise ApiError(404, 'node_not_found', 'Node not found.')
        if node.mode == 'demo':
            raise ApiError(422, 'demo_host_removal_unsupported', 'Simulated hosts cannot be removed.')
        if node.auth_password_hash and get_node_unlock_expiry(request, node) is None:
            raise ApiError(403, 'host_locked', 'Unlock this host before removing it.',
                           headers={'X-Host-Auth-Required': 'true'})
        if db.scalar(select(Job.id).where(Job.node_id == node_id, Job.status.in_(ACTIVE)).limit(1)):
            raise ApiError(409, 'host_busy', 'Wait for this host’s active or unconfirmed work to finish before removing it.')
        db.execute(update(Job).where(Job.node_id == node_id).values(node_id=None))
        db.add(HardwareEvent(
            recorded_at=now(), node_id=node.id, node_name=node.name, gpu_index=None, severity='info',
            event_type='host_removed', message=f'主機 {node.name} 已移除。', acknowledged=True, simulated=False,
        ))
        db.delete(node)
    # The remote supervisor stops this host's worker once the row is gone.
    ssh_mod.ssh_telemetry.disconnect(node_id)
    remote_throttle.reset(node_id)
    return {'removed': True, 'id': node_id}


@router.patch('/api/nodes/{node_id}/maintenance')
def maintenance(node_id: str, body: Maintenance, request: Request):
    with database.Session.begin() as db:
        node = db.get(Node, node_id, with_for_update=True)
        if not node:
            raise HTTPException(404, 'Node not found')
        if node.auth_password_hash and get_node_unlock_expiry(request, node) is None:
            raise ApiError(403, 'host_locked', 'Unlock this host before pausing or resuming scheduling.', headers={'X-Host-Auth-Required': 'true'})
        changed = node.maintenance != body.enabled
        node.maintenance = body.enabled
        if changed:
            db.add(HardwareEvent(
                recorded_at=now(),
                node_id=node.id,
                node_name=node.name,
                gpu_index=None,
                severity='info',
                event_type='maintenance_on' if body.enabled else 'maintenance_off',
                message=f"主機 {node.name} 已{'進入維護模式（暫停接單）' if body.enabled else '解除維護模式（恢復接單）'}。",
                acknowledged=True,
                simulated=node.mode == 'demo',
            ))
        return node_dict(node, request)


@router.patch('/api/nodes/{node_id}/reserved-gpus')
def reserved_gpus(node_id: str, body: ReservedGpus, request: Request):
    """Keep GPUs for personal use: no job is placed on them, and whole-host jobs skip the host while any is kept."""
    with database.Session.begin() as db:
        node = db.get(Node, node_id, with_for_update=True)
        if not node:
            raise HTTPException(404, 'Node not found')
        if node.auth_password_hash and get_node_unlock_expiry(request, node) is None:
            raise ApiError(403, 'host_locked', 'Unlock this host before reserving GPUs.', headers={'X-Host-Auth-Required': 'true'})
        wanted = sorted(set(body.gpu_indices))
        before = sorted(node.reserved_gpus or [])
        node.reserved_gpus = wanted
        if before != wanted:
            label = ', '.join(f'GPU {i}' for i in wanted) or '無'
            db.add(HardwareEvent(
                recorded_at=now(),
                node_id=node.id,
                node_name=node.name,
                gpu_index=None,
                severity='info',
                event_type='gpu_reservation_changed',
                message=f"主機 {node.name} 保留自用的 GPU：{label}。",
                acknowledged=True,
                simulated=node.mode == 'demo',
            ))
        return node_dict(node, request)


def require_host_unlock(request: Request, node: Node, message: str) -> None:
    if node.auth_password_hash and get_node_unlock_expiry(request, node) is None:
        raise ApiError(403, 'host_locked', message, headers={'X-Host-Auth-Required': 'true'})


@router.patch('/api/nodes/{node_id}/default-runtime')
def default_runtime(node_id: str, body: RuntimePreference, request: Request):
    with database.Session.begin() as db:
        node = db.get(Node, node_id, with_for_update=True)
        if not node:
            raise HTTPException(404, 'Node not found')
        require_host_unlock(request, node, 'Unlock this host before changing its default runtime.')
        node.default_runtime = body.runtime
        return node_dict(node, request)


@router.patch('/api/nodes/{node_id}/runtime-settings')
def runtime_settings(node_id: str, body: RuntimeSettings, request: Request):
    with database.Session.begin() as db:
        node = db.get(Node, node_id, with_for_update=True)
        if not node:
            raise HTTPException(404, 'Node not found')
        if node.mode == 'demo':
            raise ApiError(422, 'demo_host', 'Simulated hosts have no runtimes to start.')
        require_host_unlock(request, node, 'Unlock this host before changing its runtime settings.')
        if body.default_runtime is not None:
            node.default_runtime = body.default_runtime
        if body.runtime_autostart is not None:
            node.runtime_autostart = body.runtime_autostart
        # A changed preference deserves an immediate attempt, not the previous cooldown.
        remote_throttle.reset(node.id)
        return node_dict(node, request)


@router.patch('/api/nodes/{node_id}/model-aliases')
def update_model_alias(node_id: str, body: ModelAliasUpdate, request: Request):
    provider = body.model.split(':', 1)[0] if ':' in body.model else ''
    if provider not in ('ollama', 'lmstudio', 'comfyui', 'vllm', 'llamacpp', 'mlx') or not body.model.split(':', 1)[1].strip():
        raise HTTPException(422, 'Unsupported model identifier')
    with database.Session.begin() as db:
        node = db.get(Node, node_id, with_for_update=True)
        if not node:
            raise HTTPException(404, 'Node not found')
        require_host_unlock(request, node, 'Unlock this host before editing model aliases.')
        aliases = dict(node.model_aliases or {})
        cleaned = body.alias.strip()
        if cleaned:
            aliases[body.model] = cleaned
        else:
            aliases.pop(body.model, None)
        node.model_aliases = aliases
        return node_dict(node, request)


@router.patch('/api/nodes/{node_id}/model-notes')
def update_model_note(node_id: str, body: ModelNoteUpdate, request: Request):
    provider = body.model.split(':', 1)[0] if ':' in body.model else ''
    if provider not in ('ollama', 'lmstudio', 'comfyui', 'vllm', 'llamacpp', 'mlx') or not body.model.split(':', 1)[1].strip():
        raise HTTPException(422, 'Unsupported model identifier')
    if body.tags is not None and any(len(tag) > 40 for tag in body.tags):
        raise HTTPException(422, 'Tag too long')
    with database.Session.begin() as db:
        node = db.get(Node, node_id, with_for_update=True)
        if not node:
            raise HTTPException(404, 'Node not found')
        notes = dict(node.model_notes or {})
        note: dict = {}
        if not body.reset:
            if body.summary is not None:
                note['summary'] = body.summary.strip()
            if body.tags is not None:
                note['tags'] = list(dict.fromkeys(t.strip() for t in body.tags if t.strip()))
        if note:
            notes[body.model] = note
        else:
            notes.pop(body.model, None)
        node.model_notes = notes
        return node_dict(node, request)


@router.patch('/api/nodes/{node_id}/hidden-models')
def update_hidden_models(node_id: str, body: HiddenModelsUpdate, request: Request):
    def valid_model_id(mid: str) -> bool:
        if not isinstance(mid, str) or len(mid) > 100 or ':' not in mid:
            return False
        provider, rest = mid.split(':', 1)
        return provider in ('ollama', 'lmstudio', 'comfyui', 'vllm', 'llamacpp', 'mlx') and bool(rest.strip())

    if any(not valid_model_id(m) for m in body.hide + body.unhide):
        raise HTTPException(422, 'Unsupported model identifier')
    with database.Session.begin() as db:
        node = db.get(Node, node_id, with_for_update=True)
        if not node:
            raise HTTPException(404, 'Node not found')
        require_host_unlock(request, node, 'Unlock this host before changing which models are shown.')
        current = set(node.hidden_models or [])
        current.update(body.hide)
        current.difference_update(body.unhide)
        node.hidden_models = sorted(current)
        return node_dict(node, request)


def fetch_remote_storage(node_id: str) -> dict:
    """SSH inventory of a remote host's model files. Never call this while holding a DB row lock."""
    try:
        return ssh_mod.ssh_telemetry.model_storage(node_id)
    except (TelemetryError, OSError, ValueError) as exc:
        return {'entries': [], 'warnings': [str(exc)]}


def storage_snapshot(node, remote_snapshot: dict | None = None):
    if node.connection_host:
        snapshot = remote_snapshot if remote_snapshot is not None else fetch_remote_storage(node.id)
    else:
        snapshot = dict(node.metrics.get('model_storage') or {'entries': [], 'warnings': ['Update the native host agent to inspect model files.']})
    entries = [dict(entry) for entry in snapshot.get('entries', [])]
    for model in node.model_catalog or []:
        if model.get('runtime') == 'ollama':
            entries.append(dict(id=model['id'], name=model.get('name', model['id']), provider='ollama',
                kind='ollama', size_bytes=model.get('size_bytes'), on_system_disk=None))
    metrics = node_dict(node)['metrics']
    for entry in entries:
        entry['deletable'] = 'storage.delete' in (node.capabilities or [])
        entry['delete_reason'] = ''
        try:
            from ..model_storage import require_idle
            require_idle(entry['provider'], metrics, router_unloads=True)
        except RuntimeError as exc:
            entry['deletable'] = False
            entry['delete_reason'] = str(exc)
    entries.sort(key=lambda e: e.get('allocated_bytes', e.get('size_bytes')) or 0, reverse=True)
    return {**snapshot, 'entries': entries, 'warnings': snapshot.get('warnings', []),
            'disk': snapshot.get('disk') or {k: metrics.get(k) for k in ('disk_total_bytes', 'disk_used_bytes', 'disk_free_bytes')}}


@router.get('/api/nodes/{node_id}/storage')
def get_model_storage(node_id: str):
    with database.Session() as db:
        node = db.get(Node, node_id)
        if not node:
            raise HTTPException(404, 'Node not found')
        return storage_snapshot(node)


@router.post('/api/nodes/{node_id}/storage/deletions', status_code=201)
def delete_stored_model(node_id: str, body: StorageDelete, request: Request):
    # Inventory over SSH can take up to the SSH command timeout; fetch it before taking the node lock.
    # The host re-verifies the file identity immediately before unlinking, so a stale read cannot delete the wrong file.
    with database.Session() as db:
        probe = db.get(Node, node_id)
        remote_host = probe.connection_host if probe else None
    remote_snapshot = fetch_remote_storage(node_id) if remote_host else None
    with database.Session.begin() as db:
        node = db.get(Node, node_id, with_for_update=True)
        if not node:
            raise HTTPException(404, 'Node not found')
        if node.auth_password_hash and get_node_unlock_expiry(request, node) is None:
            raise ApiError(403, 'host_locked', 'Unlock this host before deleting models.', headers={'X-Host-Auth-Required': 'true'})
        if node.mode != 'host' or node.maintenance or node.last_seen < now() - timedelta(seconds=20):
            raise ApiError(409, 'host_unavailable', 'Host is offline or in maintenance.')
        pending = db.scalar(select(Job.id).where(
            or_(Job.node_id == node_id, Job.parameters['target_node_id'].as_string() == node_id),
            Job.status.in_(('queued', *ACTIVE))).limit(1))
        if pending:
            raise ApiError(409, 'host_busy', 'The host still has queued, running or unconfirmed jobs; wait for them to finish.')
        entry = next((e for e in storage_snapshot(node, remote_snapshot)['entries'] if e['id'] == body.entry_id), None)
        if not entry or not entry['deletable']:
            if not entry:
                raise ApiError(409, 'storage_entry_changed', 'The model file changed; refresh the inventory.')
            raise ApiError(409, 'storage_entry_not_deletable', entry.get('delete_reason') or 'This model file cannot be deleted right now.')
        model = entry['id'] if entry['kind'] == 'ollama' else 'storage:' + entry['id']
        job = Job(name=('刪除磁碟模型 ' + entry['name'])[:120], source='storage-control', model=model,
            priority=10, parameters={'model_action': 'delete', 'storage_delete': entry,
                                    'target_node_id': node_id})
        db.add(job)
        db.flush()
        record(db, job, '已確認刪除模型檔案，等待指定主機執行。')
        return public_job_dict(job)


@router.get('/api/overview')
def overview():
    return cluster_service.cluster_overview()


@router.post('/api/nodes/{node_id}/model-actions', status_code=201)
def model_action(node_id: str, body: ModelAction, request: Request):
    with database.Session.begin() as db:
        return create_model_action_job(
            db, node_id, body,
            host_unlocked=lambda node: get_node_unlock_expiry(request, node) is not None,
        )
