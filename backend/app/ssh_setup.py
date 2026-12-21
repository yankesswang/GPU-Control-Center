"""Interactive onboarding for LAN hosts with registered model services."""
import base64
from contextlib import ExitStack
from . import ssh_runtime, ssh_saved, ssh_probes
import json
from typing import Literal
import shlex
from pathlib import Path
import hashlib
import socket
import time
from threading import Timer
from ipaddress import IPv4Address, IPv4Network

import paramiko
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from . import web_auth

LAN = tuple(map(IPv4Network, ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16')))
UNITS = ('ollama', 'comfyui', 'ComfyUI', 'lmstudio', 'vllm', 'llama-server', 'llamacpp', 'llama.cpp')
SCOPES = {'system': 'systemctl', 'user': 'systemctl --user'}
PROVIDER_UNITS = (('llama-server', 'llamacpp'), ('llama.cpp', 'llamacpp'), ('llamacpp', 'llamacpp'),
                  ('lmstudio', 'lmstudio'), ('ollama', 'ollama'), ('comfyui', 'comfyui'), ('vllm', 'vllm'))


def unit_provider(name):
    """Runtime behind a unit, also for renamed units such as ollama-gpu.service."""
    base = name.lower().removesuffix('.service').removeprefix('homebrew.mxcl.')
    for prefix, provider in PROVIDER_UNITS:
        if base == prefix or base.startswith((prefix + '-', prefix + '_')):
            return provider
    return base


def _extract_effective_host(request: Request, trusted: bool) -> str:
    if trusted:
        xfh = request.headers.get('x-forwarded-host', '').strip()
        if xfh:
            first = xfh.split(',', 1)[0].strip().lower()
            if first.startswith('['):
                end = first.find(']')
                if end != -1:
                    return first[1:end]
            elif ':' in first:
                return first.rsplit(':', 1)[0]
            return first
    return (request.url.hostname or '').strip().lower()


def resolve_request_context(request: Request | None) -> tuple[bool, bool]:
    """Return `(is_local, is_https)` safely without trusting spoofed proxy headers."""
    if request is None:
        return False, False
    peer_ip = request.client.host if request.client else None
    trusted = web_auth.is_trusted_proxy(peer_ip)
    is_https = web_auth.is_secure_request(request)
    client_ip = web_auth.extract_client_ip(request)

    raw_xff = request.headers.get('x-forwarded-for', '').strip()
    xff_all_local_or_trusted = True
    if raw_xff:
        if not trusted:
            xff_all_local_or_trusted = False
        else:
            for hop in raw_xff.split(','):
                addr = web_auth._unwrap_ip(hop)
                if addr is None:
                    xff_all_local_or_trusted = False
                    break
                hop_str = str(addr)
                if hop_str not in ('127.0.0.1', '::1') and not web_auth.is_trusted_proxy(hop_str):
                    xff_all_local_or_trusted = False
                    break

    effective_host = _extract_effective_host(request, trusted)
    is_local = (
        client_ip in ('127.0.0.1', '::1')
        and xff_all_local_or_trusted
        and effective_host in ('127.0.0.1', 'localhost', '::1')
        and not is_https
    )
    return is_local, is_https


def guard(request: Request):
    if request.headers.get('sec-fetch-site') not in (None, 'same-origin'):
        raise HTTPException(403, '請從控制台操作。')
    is_local, is_https = resolve_request_context(request)
    if not is_local and not (is_https and web_auth.is_enabled()):
        raise HTTPException(
            403,
            'SSH 設定請使用本機控制台，或透過信任代理啟用 HTTPS 與控制台登入（Docker HTTP 部署請使用「HTTP 連線」分頁）。',
        )
    if web_auth.is_enabled() and not web_auth.get_authenticated_username(request):
        raise HTTPException(403, '請先登入控制台。')
    web_auth.check_rate_limit(request)


router = APIRouter(prefix='/api/connections/ssh', dependencies=[Depends(guard)])


class Target(BaseModel):
    model_config = ConfigDict(extra='forbid')
    ip: IPv4Address

    @field_validator('ip')
    @classmethod
    def private(cls, ip):
        if not any(ip in network for network in LAN):
            raise ValueError('請使用區域網路 IPv4 位址。')
        return ip


class Credentials(Target):
    username: str = Field(pattern=r'^[a-zA-Z_][a-zA-Z0-9_.-]{0,63}$')
    password: SecretStr = Field(min_length=1, max_length=1024)
    fingerprint: str


class Registration(Credentials):
    name: str | None = Field(default=None, max_length=100)

    @field_validator('name')
    @classmethod
    def display_name(cls, value):
        if value is None:
            return None
        if not value.strip() or not value.strip().isprintable():
            raise ValueError('請輸入有效的主機名稱。')
        return value.strip()


class GpuSample(BaseModel):
    name: str = Field(max_length=160)
    index: int
    vendor: str | None = Field(default=None, max_length=40)
    memory_total_mb: float | None = None
    memory_used_mb: float | None = None
    utilization: float | None = None
    temperature_c: float | None = None
    power_w: float | None = None
    unified_memory: bool = False
    power_limit_w: float | None = None
    fan_speed_pct: float | None = None
    clock_sm_mhz: float | None = None
    clock_mem_mhz: float | None = None
    pstate: str | None = Field(default=None, max_length=12)


class Hardware(BaseModel):
    sensor_temps: dict[str, float] = Field(default_factory=dict, max_length=16)
    load_avg_1m: float | None = None
    disk_percent: float | None = None
    ram_used_gb: float | None = None
    cpu_temp_c: float | None = None
    nvml_mismatch: bool = False
    gpu_error: str | None = Field(default=None, max_length=300)
    cpu: str = Field(max_length=256)
    cores: int | None = None
    cpu_percent: float | None = None
    ram_total_gb: float | None = None
    ram_percent: float | None = None
    gpus: list[GpuSample] = Field(default_factory=list, max_length=64)


class SavedAction(Target):
    start: str | None = None
    stop: str | None = None


class Login(Credentials):
    remember: bool = False
    link: bool = False
    start: str | None = None
    stop: str | None = None


def run(transport, command, *, timeout: float = 12.0):
    deadline = time.monotonic() + timeout
    with transport.open_session(timeout=4) as channel:
        channel.settimeout(0.25)
        channel.exec_command(command)
        data = bytearray()
        stderr_drained = 0
        while True:
            progressed = False
            while channel.recv_ready():
                chunk = channel.recv(4096)
                if not chunk:
                    break
                data.extend(chunk)
                progressed = True
                if len(data) >= 1048576:
                    raise HTTPException(502, '服務管理工具回應過長。')
            while channel.recv_stderr_ready():
                err_chunk = channel.recv_stderr(4096)
                if not err_chunk:
                    break
                stderr_drained += len(err_chunk)
                progressed = True
                if stderr_drained >= 1048576:
                    raise HTTPException(502, '服務管理工具錯誤輸出過長。')
            if channel.exit_status_ready() and not channel.recv_ready() and not channel.recv_stderr_ready():
                break
            if time.monotonic() >= deadline:
                raise HTTPException(504, '遠端指令執行逾時。')
            if not progressed:
                try:
                    chunk = channel.recv(4096)
                    if chunk:
                        data.extend(chunk)
                        if len(data) >= 1048576:
                            raise HTTPException(502, '服務管理工具回應過長。')
                    elif not channel.recv_stderr_ready():
                        if channel.exit_status_ready():
                            break
                        time.sleep(0.05)
                except socket.timeout:
                    continue
        return data.decode(errors='replace').splitlines()


def systemd(transport, start, stop=None):
    found = []
    # Also match renamed units (ollama-gpu.service); template units cannot be started directly.
    names = ' '.join(f"'{unit}.service' '{unit}-*.service' '{unit}_*.service'" for unit in UNITS)
    for scope, ctl in SCOPES.items():
        lines = run(transport, f'{ctl} --no-pager --plain --no-legend list-units --all --type=service {names} 2>/dev/null')
        # Disabled units may not be loaded in the systemd manager yet.
        files = run(transport, f'{ctl} --no-pager --no-legend list-unit-files {names} 2>/dev/null')
        states = {row[0]: row[2] for line in lines if len(row := line.split()) >= 3 and row[1] == 'loaded'}
        available = {row[0] for line in files if len(row := line.split()) >= 2 and not row[1].startswith('masked')}
        order = [unit_provider(unit) for unit in UNITS]
        for name in sorted(available, key=lambda n: (order.index(p) if (p := unit_provider(n)) in order else 99, n)):
            if '@' in name or not name.endswith('.service') or unit_provider(name) not in dict(PROVIDER_UNITS).values():
                continue
            state = states.get(name, 'inactive')
            key = f'{scope}/{name}'
            if key == stop and state == 'active':
                cmd = f'{ctl} --no-ask-password --no-block stop {name}'
                if scope == 'system':
                    cmd = f'({cmd} || sudo -n {cmd})'
                if 'accepted' not in run(transport, f'{cmd} 2>/dev/null && echo accepted'):
                    raise HTTPException(403, '停止失敗，請確認服務管理權限。')
                state = 'deactivating'
            if key == start and state in ('inactive', 'failed'):
                cmd = f'{ctl} --no-ask-password --no-block start {name}'
                if scope == 'system':
                    cmd = f'({cmd} || sudo -n {cmd})'
                if 'accepted' not in run(transport, f'{cmd} 2>/dev/null && echo accepted'):
                    raise HTTPException(403, '啟動失敗，請確認帳號有權啟動該服務，或請管理員協助。')
                state = 'activating'
            found.append(dict(id=key, name=name, scope=scope, state=state))
    if (start or stop) and not any(item['id'] == (start or stop) for item in found):
        raise HTTPException(409, '找不到選取的服務，請重新偵測。')
    return {'system': 'Linux · systemd', 'units': found}


def windows(transport, start):
    found = []
    for name in dict.fromkeys(unit.lower() for unit in UNITS):
        lines = run(transport, f'sc.exe query {name}')
        # The numeric state follows the service type, even on localized Windows.
        values = [line.split(':', 1)[1].strip().split() for line in lines if ':' in line]
        if len(values) < 3 or not values[2]:
            continue
        state = {'1': 'inactive', '2': 'activating', '4': 'active'}.get(values[2][0], 'unknown')
        key = f'windows/{name}'
        if start == key and state == 'inactive':
            if 'accepted' not in run(transport, f'cmd.exe /c "sc.exe start {name} >nul && echo accepted"'):
                raise HTTPException(403, 'Windows 無法啟動服務，請確認帳號權限。')
            state = 'activating'
        found.append(dict(id=key, name=name, scope='system', state=state))
    return {'system': 'Windows', 'units': found}


def macos(transport, start):
    found = []
    labels = (*UNITS, 'homebrew.mxcl.ollama', 'homebrew.mxcl.llama.cpp')
    for scope, domain in [('system', 'system'), ('user', 'gui/$(id -u)')]:
        command = (
            f"for label in {' '.join(labels)}; do "
            f'launchctl print {domain}/"$label" 2>/dev/null | '
            """awk -v label="$label" '$1 == "state" && $2 == "=" {print label, $3; exit}'; done"""
        )
        for line in run(transport, command):
            parts = line.split()
            if len(parts) != 2 or parts[0] not in labels:
                continue
            name, status = parts
            key = f'mac/{scope}/{name}'
            state = 'active' if status == 'running' else 'inactive'
            if start == key and state == 'inactive':
                if 'accepted' not in run(transport, f'launchctl kickstart {domain}/{name} && echo accepted'):
                    raise HTTPException(403, 'macOS 無法啟動服務，請確認帳號權限。')
                state = 'activating'
            found.append(dict(id=key, name=name, scope=scope, state=state))
    return {'system': 'macOS · launchd', 'units': found}


def services(transport, start):
    kernel = run(transport, 'uname -s')
    if 'Linux' in kernel:
        if 'systemd' not in run(transport, 'cat /proc/1/comm'):
            return {'system': 'Linux', 'unsupported': True, 'units': []}
        return systemd(transport, start)
    if 'Darwin' in kernel:
        result = macos(transport, start)
    elif any('windows' in line.lower() for line in run(transport, 'cmd.exe /c ver')):
        result = windows(transport, start)
    else:
        return {'system': 'Unknown', 'unsupported': True, 'units': []}
    if start and not any(item['id'] == start for item in result['units']):
        raise HTTPException(409, '找不到選取的服務，請重新偵測。')
    return result


def _probe(transport, system):
    if system.startswith('macOS'):
        script = Path(__file__).with_name('mac_temperatures.py').read_text()
        optional = 'if command -v python3 >/dev/null; then ' + shlex.join(['python3', '-I', '-c', script]) + '; fi'
        lines = run(transport, ssh_probes.MAC + optional)
        sample = ssh_probes.mac_sample(lines)
        if lines and lines[-1].startswith('{'):
            sample['sensor_temps'] = json.loads(lines[-1])
        return Hardware.model_validate(sample).model_dump()
    if system == 'Windows':
        command = ssh_probes.WINDOWS
    else:
        script = Path(__file__).with_name('linux_apps.py').read_text()
        command = shlex.join(['python3', '-I', '-c', script, 'hardware'])
    lines = run(transport, command, timeout=12.0)
    if not lines:
        raise RuntimeError('Remote hardware probe returned empty output')
    return Hardware.model_validate_json(lines[-1]).model_dump()


def linux_apps(transport, body):
    target = body.start or body.stop or ''
    if body.start and body.stop:
        raise HTTPException(422, '一次只能操作一個服務。')
    if 'Linux' not in run(transport, 'uname -s'):
        if body.stop:
            raise HTTPException(422, '此系統尚未支援遠端停止。')
        result = services(transport, body.start)
        if not result.get('unsupported'):
            try:
                result['hardware'] = _probe(transport, result['system'])
            except (RuntimeError, ValueError, HTTPException):
                result['partial'] = True
                result['hardware_error'] = 'SSH hardware probe failed'
                result['hardware'] = {'cpu': '', 'gpus': []}
            result['other_models'] = {}
        return result
    app = target.startswith('app/')
    has_systemd = 'systemd' in run(transport, 'cat /proc/1/comm')
    if has_systemd:
        result = systemd(transport, None if app else body.start, None if app else body.stop)
    elif (body.start or body.stop) and not app:
        raise HTTPException(409, '此 Linux 主機未使用 systemd，無法操作系統服務。')
    else:
        result = {'system': 'Linux', 'unsupported': True, 'units': []}
    registered = [unit_provider(u['name']) for u in result['units']]
    if 'llamacpp' in registered:
        registered.append('llama-server')
    script = Path(__file__).with_name('linux_apps.py').read_text()
    args = ['python3', '-I', '-c', script, 'stop' if body.stop else 'start', target if app else '', *registered]
    lines = run(transport, shlex.join(args))
    if not lines:
        if app:
            raise HTTPException(409, '應用狀態變更或無法執行，請重新偵測。')
        result['partial'] = True
        return result
    try:
        payload = json.loads(lines[-1])
        if not isinstance(payload, dict):
            raise ValueError()
        apps = payload.get('units')
        result['hardware'] = Hardware.model_validate(payload['hardware']).model_dump()
        result['local'] = [k for k in ssh_runtime.DEFAULT_PORTS if k in payload.get('local', [])]
        ports = payload.get('ports') or {}
        if not isinstance(ports, dict):
            raise ValueError()
        result['ports'] = {k: v for k, v in ports.items() if k in ssh_runtime.DEFAULT_PORTS
                           and isinstance(v, int) and not isinstance(v, bool) and 0 < v < 65536}
        result['other_models'] = {}
        for provider in ('ollama', 'comfyui'):
            names = payload.get('other_models', {}).get(provider, [])
            if not isinstance(names, list) or not all(isinstance(m, str) for m in names):
                raise ValueError()
            result['other_models'][provider] = [m[:300] for m in names[:500] if m.isprintable()]
        models = payload.get('models')
        if models is not None:
            if not isinstance(models, list) or len(models) > 500 or not all(
                isinstance(m, str) and 0 < len(m) <= 300 and m.isprintable() for m in models
            ):
                raise ValueError()
            result['models'] = models
        if not isinstance(apps, list) or not all(isinstance(a, dict) for a in apps):
            raise ValueError()
    except (ValueError, KeyError, TypeError, AttributeError):
        raise HTTPException(502, '無法讀取應用清單。') from None
    if app and not any(a.get('id') == target for a in apps):
        raise HTTPException(409, '找不到此應用，請重新偵測。')
    result['units'].extend(apps)
    return result


def connect(body: Target, request: Request, *, restore=False):
    try:
        with ExitStack() as resources:
            sock = resources.enter_context(socket.create_connection((str(body.ip), 22), timeout=4))
            if isinstance(body, Login) and body.remember:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                for option, number in [('TCP_KEEPALIVE', 30), ('TCP_KEEPIDLE', 30), ('TCP_KEEPINTVL', 10), ('TCP_KEEPCNT', 3)]:
                    if hasattr(socket, option):
                        try:
                            sock.setsockopt(socket.IPPROTO_TCP, getattr(socket, option), number)
                        except OSError:
                            pass
            transport = resources.enter_context(paramiko.Transport(sock))
            transport.banner_timeout = transport.auth_timeout = 5
            transport.start_client(timeout=6)
            key = transport.get_remote_server_key()
            digest = hashlib.sha256(key.asbytes()).digest()
            fingerprint = 'SHA256:' + base64.b64encode(digest).decode().rstrip('=')
            if not isinstance(body, Credentials):
                return {'fingerprint': fingerprint}
            if body.fingerprint != fingerprint:
                raise HTTPException(409, 'SSH 主機指紋已變更，已停止登入。請向管理員核對。')
            transport.auth_password(body.username, body.password.get_secret_value(), fallback=False)
            if not transport.is_authenticated():
                raise HTTPException(403, '此主機需要其他登入驗證。')
            if transport.auth_handler is not None:
                transport.auth_handler.password = None
            if not isinstance(body, Login):
                return str(body.ip)
            # Bound the whole remote command phase even if an SSH exec request stalls.
            deadline = Timer(18, transport.close)
            deadline.start()
            try:
                result = linux_apps(transport, body)
            finally:
                deadline.cancel()
            if body.remember and not restore:
                ssh_saved.store(str(body.ip), body)
            if body.remember or (body.link and (result.get('local') or result.get('hardware')) and not body.stop):
                from .connections import DEFAULT_PORTS
                # Retain only fixed services reachable over SSH but unavailable directly.
                services = []
                # A saved session is never re-attached while it stays up, so bridge every
                # default port: a runtime started later on the host is then reachable.
                candidates = DEFAULT_PORTS if body.remember else result.get('local', [])
                ports = {**DEFAULT_PORTS, **result.get('ports', {})}
                for provider in candidates:
                    try:
                        with socket.create_connection((str(body.ip), ports[provider]), timeout=.6):
                            continue
                    except OSError:
                        services.append(provider)
                if services or body.remember or result.get('hardware'):
                    ssh_runtime.attach(str(body.ip), transport, resources, services, remember=body.remember,
                                       ports={k: ports[k] for k in services})
            return result
    except paramiko.AuthenticationException:
        if request is not None:
            web_auth.record_auth_failure(request)
        raise HTTPException(403, 'SSH 登入失敗，請檢查帳號、密碼及主機是否允許密碼登入。') from None
    except (OSError, EOFError, paramiko.SSHException):
        raise HTTPException(502, 'SSH 連線失敗，請確認主機已啟動 SSH 並允許連接埠 22。') from None


@router.post('/key')
def host_key(body: Target, request: Request):
    return connect(body, request)


def remembered(host):
    from sqlalchemy import select
    from .db import Session
    from .models import Node
    with Session() as db:
        node = db.scalar(select(Node).where(Node.connection_host == host))
        return bool(node and node.metrics.get('ssh_remembered'))


def local_only(request: Request | None):
    is_local, _ = resolve_request_context(request)
    if not is_local:
        raise HTTPException(403, '請從本機控制台使用鑰匙圈。')


@router.post('/saved')
def saved(body: Target, request: Request):
    local_only(request)
    host = str(body.ip)
    return {**ssh_saved.status(host), 'saved': remembered(host)}


@router.post('/forget')
def forget(body: Target, request: Request):
    local_only(request)
    host = str(body.ip)
    with ssh_saved.lock(host):
        ssh_saved.forget(host)
        update_inventory(host, {}, False)
    return {'ok': True}


@router.post('/resume')
def resume(body: SavedAction, request: Request):
    local_only(request)
    host = str(body.ip)
    with ssh_saved.lock(host):
        if not remembered(host):
            raise HTTPException(409, '請先儲存 SSH 登入。')
        return resume_saved(host, request, body.start, body.stop)


class RuntimeStart(Target):
    provider: Literal['lmstudio', 'ollama', 'comfyui', 'vllm', 'llamacpp']



@router.post('/start-runtime')
def start_runtime(body: RuntimeStart, request: Request):
    """Start one model runtime with the saved SSH login, so the GUI can load a model."""
    local_only(request)
    host = str(body.ip)
    with ssh_saved.lock(host):
        if not remembered(host):
            raise HTTPException(409, '此主機未儲存 SSH 登入，請從「管理應用」啟動服務。')
        scan = resume_saved(host, request)
        units = [u for u in scan['units'] if unit_provider(u.get('name', '')) == body.provider]
        if body.provider in scan.get('local', []) or any(u.get('state') in ('active', 'listening', 'activating') for u in units):
            return {'state': 'running'}
        # Prefer a registered service over launching the app binary directly.
        startable = [u for u in units if u.get('canStart', u.get('state') in ('inactive', 'failed'))]
        if not startable:
            raise HTTPException(409, '遠端主機找不到可啟動的服務，請從「管理應用」檢查。')
        unit = min(startable, key=lambda u: u['id'].startswith('app/'))
        result = resume_saved(host, request, unit['id'])
        state = next((u.get('state') for u in result['units'] if u.get('id') == unit['id']), None)
        if state == 'failed':
            raise HTTPException(502, '遠端服務啟動失敗，請從「管理應用」檢查。')
        return {'state': 'starting', 'unit': unit['id']}


def resume_saved(host, request, start=None, stop=None):
    body = ssh_saved.read(host)
    body.remember = body.link = True
    body.start, body.stop = start, stop
    result = connect(body, request, restore=True)
    update_inventory(host, result, True)
    ssh_saved.reset(host)
    return result


@router.post('/services')
def manage(body: Login, request: Request):
    host = str(body.ip)
    if body.remember:
        local_only(request)
    with ssh_saved.lock(host):
        result = connect(body, request)
        update_inventory(host, result, True if body.remember else None)
        return result


def _record_scan(db, node, stamp):
    from .energy import record_power_sample
    from .hardware_history import record_hardware_sample
    from .host_telemetry import host_telemetry

    sample = dict(node_id=node.id, node_name=node.name, mode=node.mode,
                  metrics=host_telemetry(node.metrics, stamp), recorded_at=stamp)
    record_power_sample(db, **sample)
    record_hardware_sample(db, **sample)


def refresh_hardware(host):
    from sqlalchemy import select
    from .db import Session
    from .models import Node, now
    transport = ssh_runtime.active_transport(host)
    if not transport:
        return
    with Session() as db:
        metrics = db.scalar(select(Node.metrics).where(Node.connection_host == host))
        system = ((metrics or {}).get('ssh_inventory') or {}).get('system', 'Linux')
    deadline = Timer(15, transport.close)
    deadline.start()
    try:
        sample = _probe(transport, system)
    finally:
        deadline.cancel()
    with Session.begin() as db:
        node = db.scalar(select(Node).where(Node.connection_host == host).with_for_update())
        if node and transport is ssh_runtime.active_transport(host) and node.metrics.get('ssh_inventory'):
            stamp = now()
            inventory = dict(node.metrics['ssh_inventory'], hardware=sample, hardware_at=stamp.isoformat(), hardware_error=None)
            node.metrics = dict(node.metrics, ssh_inventory=inventory)
            _record_scan(db, node, stamp)
            from . import vram_records
            vram_records.observe(db, node)


def record_hardware_error(host, message):
    from sqlalchemy import select
    from .db import Session
    from .models import Node
    cleaned = ' '.join(str(message or '').split())[:300]
    if not cleaned:
        return
    with Session.begin() as db:
        node = db.scalar(select(Node).where(Node.connection_host == host).with_for_update())
        if node and node.metrics.get('ssh_inventory'):
            inventory = dict(node.metrics['ssh_inventory'], hardware_error=cleaned)
            node.metrics = dict(node.metrics, ssh_inventory=inventory)


def update_inventory(host, result, remember):
    from sqlalchemy import select
    from .db import Session
    from .models import Node, now
    with Session.begin() as db:
        node = db.scalar(select(Node).where(Node.connection_host == host).with_for_update())
        if node:
            scanned_at = now()
            stamp = scanned_at.isoformat()
            metrics = dict(node.metrics)
            if remember is not None:
                metrics['ssh_remembered'] = remember
            if 'models' in result:
                metrics['lmstudio_snapshot'] = {'source': 'SSH', 'at': stamp, 'names': result['models']}
            if 'hardware' in result:
                metrics['ssh_inventory'] = {
                    'at': stamp, 'system': result.get('system', 'Linux'), 'hardware': result['hardware'], 'models': result['other_models'],
                    'apps': [u['name'] for u in result['units'] if isinstance(u.get('name'), str)],
                    'hardware_error': result.get('hardware_error')}
            node.metrics = metrics
            if 'hardware' in result and not result.get('hardware_error'):
                _record_scan(db, node, scanned_at)
    return result
