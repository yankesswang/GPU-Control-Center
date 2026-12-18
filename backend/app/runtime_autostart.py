"""Start a host's preferred LLM runtime (LM Studio, Ollama or llama.cpp) when it is offline.

Local hosts: the native agent launches the runtime itself.
Remote hosts: the central API runs a fixed start command over the host's
existing SSH telemetry session. Workers never get SSH access.
When LM Studio cannot start on a remote Linux/macOS host (no app or daemon,
e.g. an AppImage install without a desktop session), the host's GGUF models
are served by llama-server instances the scheduler places per request
(see scheduler/instances.py and remote_llama_router.py), behind a per-host API key.
Every attempt is rate-limited per host so a broken install cannot loop.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import ipaddress
import logging
import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

log = logging.getLogger(__name__)

AUTOSTART_RUNTIMES = ('lmstudio', 'ollama', 'llamacpp')
DEFAULT_PORTS = {'lmstudio': 1234, 'ollama': 11434, 'llamacpp': 8080}
LOCAL_AUTOSTART_RUNTIMES = ('lmstudio', 'ollama')  # The native agent runs llama.cpp itself (direct_llama).
COOLDOWN_S = 90.0
LOOP_INTERVAL_S = 10.0
LOCAL_START_TIMEOUT_S = 90
REMOTE_START_TIMEOUT_S = 90


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def llamacpp_router_key(node_id: str) -> str | None:
    """The API key of the llama-server instances GCC starts on a remote host.

    Derived from AGENT_TOKEN, which the API and its remote workers share, so it
    is never stored and never crosses a command line.
    """
    secret = os.getenv('AGENT_TOKEN', '')
    if not secret:
        return None
    return hmac.new(secret.encode(), b'gcc-llamacpp-router:' + node_id.encode(), hashlib.sha256).hexdigest()


def runtime_is_up(runtime: str, metrics: dict | None) -> bool:
    info = (metrics or {}).get(runtime)
    if not isinstance(info, dict) or info.get('status') != 'online':
        return False
    # Local LM Studio reports "online" through the agent's direct llama.cpp
    # fallback; that is not the LM Studio server the user asked for.
    return runtime != 'lmstudio' or info.get('backend', 'lmstudio_app') == 'lmstudio_app'


def url_host_port(url: str | None, runtime: str) -> tuple[str | None, int]:
    try:
        parts = urlsplit(url or '')
        return parts.hostname, parts.port or DEFAULT_PORTS[runtime]
    except ValueError:
        return None, DEFAULT_PORTS[runtime]


def is_loopback(host: str | None) -> bool:
    if host in ('localhost',):
        return True
    try:
        return ipaddress.ip_address(host or '').is_loopback
    except ValueError:
        return False


def remote_bind_address(host: str) -> str:
    """Bind to the registered address when it is an IP literal, else all interfaces."""
    try:
        ipaddress.ip_address(host)
        return host
    except ValueError:
        return '0.0.0.0'


def remote_service_url(host: str, runtime: str) -> str:
    shown = f'[{host}]' if ':' in host else host
    return f'http://{shown}:{DEFAULT_PORTS[runtime]}'


class Throttle:
    """Per-key cooldown plus the last attempt's outcome, for display."""

    def __init__(self, cooldown: float = COOLDOWN_S):
        self.cooldown = cooldown
        self._next: dict[str, float] = {}
        self.state: dict[str, dict] = {}
        self.lock = threading.Lock()

    def claim(self, key: str) -> bool:
        with self.lock:
            now_m = time.monotonic()
            if self._next.get(key, 0.0) > now_m:
                return False
            self._next[key] = now_m + self.cooldown
            return True

    def record(self, key: str, runtime: str, result: str, detail: str | None = None) -> None:
        with self.lock:
            self.state[key] = {'runtime': runtime, 'result': result, 'detail': detail, 'attempted_at': _now_iso()}

    def reset(self, key: str) -> None:
        with self.lock:
            self._next.pop(key, None)
            self.state.pop(key, None)


# ---------------------------------------------------------------- local host

def _find_executable(runtime: str) -> str | None:
    home = Path.home()
    if runtime == 'lmstudio':
        exe = 'lms.exe' if sys.platform == 'win32' else 'lms'
        candidates = [home / '.lmstudio' / 'bin' / exe, home / '.cache' / 'lm-studio' / 'bin' / exe]
        name = 'lms'
    else:
        candidates = [Path('/usr/local/bin/ollama'), Path('/usr/bin/ollama'), Path('/opt/homebrew/bin/ollama')]
        if sys.platform == 'win32':
            candidates = [Path(os.environ.get('LOCALAPPDATA', '')) / 'Programs' / 'Ollama' / 'ollama.exe']
        name = 'ollama'
    found = shutil.which(name)
    if found:
        return found
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    return None


def _outside_agent_cgroup(command: list[str]) -> list[str]:
    """A runtime started by the agent must outlive an agent restart.

    Under systemd the agent's unit kills its whole cgroup on stop; a transient
    user scope moves the runtime out of it.
    """
    if sys.platform == 'linux' and os.environ.get('INVOCATION_ID') and shutil.which('systemd-run'):
        return ['systemd-run', '--user', '--scope', '--collect', '--quiet', *command]
    return command


def start_local_runtime(runtime: str, url: str) -> tuple[str, str | None]:
    """Launch a local runtime. Returns (result, detail); result is started|not_installed|failed|skipped."""
    host, port = url_host_port(url, runtime)
    if not is_loopback(host):
        return 'skipped', 'runtime URL is not local'
    exe = _find_executable(runtime)
    if not exe:
        return 'not_installed', None
    detach = {'start_new_session': True} if sys.platform != 'win32' else {
        'creationflags': getattr(subprocess, 'DETACHED_PROCESS', 0) | getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0)}
    try:
        if runtime == 'lmstudio':
            # `lms server start` wakes the LM Studio daemon if needed and returns once the server listens.
            result = subprocess.run(
                _outside_agent_cgroup([exe, 'server', 'start', '--port', str(port)]),
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                timeout=LOCAL_START_TIMEOUT_S, **detach,
            )
            if result.returncode != 0:
                return 'failed', (result.stderr or b'').decode('utf-8', 'replace').strip()[-300:] or None
            return 'started', None
        env = dict(os.environ, OLLAMA_HOST=f'{host}:{port}')
        subprocess.Popen(
            _outside_agent_cgroup([exe, 'serve']), env=env,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **detach,
        )
        return 'started', None
    except subprocess.TimeoutExpired:
        return 'failed', 'start timed out'
    except OSError as exc:
        return 'failed', type(exc).__name__


class LocalAutostart:
    """Used by the native agent; runs at most one start at a time, off the heartbeat thread."""

    def __init__(self, urls: dict[str, str]):
        self.urls = urls
        self.throttle = Throttle()
        self._busy = threading.Lock()

    def status(self) -> dict | None:
        with self.throttle.lock:
            state = self.throttle.state.get('local')
            return dict(state) if state else None

    def maybe_start(self, settings: dict | None, metrics: dict) -> None:
        if not settings or not settings.get('runtime_autostart'):
            return
        runtime = settings.get('default_runtime')
        if runtime not in LOCAL_AUTOSTART_RUNTIMES or runtime_is_up(runtime, metrics):
            return
        if not self._busy.acquire(blocking=False):
            return
        if not self.throttle.claim('local'):
            self._busy.release()
            return

        def run():
            try:
                self.throttle.record('local', runtime, 'starting')
                result, detail = start_local_runtime(runtime, self.urls[runtime])
                self.throttle.record('local', runtime, result, detail)
                log.info('Autostart %s: %s', runtime, result)
            finally:
                self._busy.release()

        threading.Thread(target=run, daemon=True).start()


# --------------------------------------------------------------- remote host

_POSIX_LMSTUDIO = r'''
L="$HOME/.lmstudio/bin/lms"; [ -x "$L" ] || L="$HOME/.cache/lm-studio/bin/lms"; [ -x "$L" ] || L="$(command -v lms 2>/dev/null)"
if [ -z "$L" ]; then echo NOT_INSTALLED; exit 0; fi
if "$L" server status 2>&1 | grep -qi "running"; then "$L" server stop >/dev/null 2>&1 </dev/null; fi
if "$L" server start --port {port} --bind {bind} >/dev/null 2>&1 </dev/null; then echo OK; else echo FAILED; fi
'''

_POSIX_OLLAMA = r'''
O="$(command -v ollama 2>/dev/null)"
for c in /usr/local/bin/ollama /usr/bin/ollama /opt/homebrew/bin/ollama "$HOME/.local/bin/ollama"; do [ -n "$O" ] && break; [ -x "$c" ] && O="$c"; done
if [ -z "$O" ]; then echo NOT_INSTALLED; exit 0; fi
S=""; command -v setsid >/dev/null 2>&1 && S=setsid
OLLAMA_HOST={bind}:{port} $S nohup "$O" serve >/dev/null 2>&1 </dev/null &
echo OK
'''

_WINDOWS_LMSTUDIO = r'''
$l = Join-Path $env:USERPROFILE '.lmstudio\bin\lms.exe'
if (-not (Test-Path $l)) { $c = Get-Command lms -ErrorAction SilentlyContinue; if ($c) { $l = $c.Source } else { 'NOT_INSTALLED'; exit 0 } }
if ((& $l server status 2>&1 | Out-String) -match 'running') { & $l server stop *> $null }
& $l server start --port {port} --bind {bind} *> $null
if ($LASTEXITCODE -eq 0) { 'OK' } else { 'FAILED' }
'''

_WINDOWS_OLLAMA = r'''
$o = Get-Command ollama -ErrorAction SilentlyContinue
$p = if ($o) { $o.Source } else { Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe' }
if (-not (Test-Path $p)) { 'NOT_INSTALLED'; exit 0 }
$env:OLLAMA_HOST = '{bind}:{port}'
Start-Process -FilePath $p -ArgumentList 'serve' -WindowStyle Hidden
'OK'
'''


def remote_start_command(platform: str, runtime: str, bind: str, port: int) -> str:
    # bind and port are validated values (IP literal / 0.0.0.0 and an int), never free text.
    ipaddress.ip_address(bind)
    port = int(port)
    if platform == 'windows':
        script = (_WINDOWS_LMSTUDIO if runtime == 'lmstudio' else _WINDOWS_OLLAMA)
        script = script.replace('{bind}', bind).replace('{port}', str(port))
        return 'powershell.exe -NoProfile -NonInteractive -EncodedCommand ' + base64.b64encode(script.encode('utf-16-le')).decode('ascii')
    script = (_POSIX_LMSTUDIO if runtime == 'lmstudio' else _POSIX_OLLAMA)
    script = script.replace('{bind}', bind).replace('{port}', str(port))
    return script.strip()


remote_throttle = Throttle()


def remote_status(node_id: str) -> dict | None:
    with remote_throttle.lock:
        state = remote_throttle.state.get(node_id)
        return dict(state) if state else None


def plan_remote_starts(nodes: list[dict], fresh_after: datetime) -> list[dict]:
    """Pure selection: which remote hosts need their preferred runtime started now."""
    plans = []
    for node in nodes:
        runtime = node['default_runtime']
        if not node['runtime_autostart'] or runtime not in AUTOSTART_RUNTIMES or node['maintenance']:
            continue
        if not node['ssh_connected'] or node['last_seen'] < fresh_after:
            continue  # No worker heartbeat means its runtime status is unknown.
        if runtime_is_up(runtime, node['metrics']):
            continue
        if runtime in ('lmstudio', 'llamacpp') and serves_direct_instances(node['metrics']):
            continue  # GCC's llama-server instances already serve the host's GGUF models.
        services = dict(node['connection_services'] or {})
        url = services.get(runtime) or remote_service_url(node['connection_host'], runtime)
        _, port = url_host_port(url, runtime)
        plans.append({
            'node_id': node['id'], 'host': node['connection_host'], 'runtime': runtime, 'port': port,
            'bind': remote_bind_address(node['connection_host']),
            'register_url': None if runtime in services else url,
        })
    return plans


def _remote_nodes_snapshot() -> list[dict]:
    from sqlalchemy import select
    from . import db as database
    from . import ssh_telemetry as ssh_mod
    from .models import Node
    with database.Session() as db:
        rows = db.scalars(select(Node).where(Node.connection_host.is_not(None))).all()
        return [{
            'id': n.id, 'connection_host': n.connection_host, 'connection_services': n.connection_services,
            'default_runtime': n.default_runtime, 'runtime_autostart': bool(n.runtime_autostart),
            'maintenance': bool(n.maintenance), 'metrics': n.metrics or {},
            'last_seen': n.last_seen if n.last_seen.tzinfo else n.last_seen.replace(tzinfo=timezone.utc),
            'ssh_connected': ssh_mod.ssh_telemetry.status(n.id)['connected'],
        } for n in rows]


def _register_service(node_id: str, runtime: str, url: str) -> None:
    from . import db as database
    from .models import Node
    with database.Session.begin() as db:
        node = db.get(Node, node_id, with_for_update=True)
        if node and node.connection_host == urlsplit(url).hostname and runtime not in (node.connection_services or {}):
            # Reassign so SQLAlchemy sees the JSON change; the worker supervisor restarts on it.
            node.connection_services = {**(node.connection_services or {}), runtime: url}


def serves_direct_instances(metrics: dict | None) -> bool:
    """The host's GGUF models are served by GCC's own llama-server instances (no LM Studio app needed)."""
    info = (metrics or {}).get('lmstudio')
    return isinstance(info, dict) and info.get('status') == 'online' and info.get('backend') == 'direct_llama'


def remote_router_command(platform: str) -> str:
    if platform not in ('linux', 'darwin'):
        return 'echo UNSUPPORTED'  # Windows hosts: no direct llama-server instances yet.
    program = Path(__file__).with_name('remote_llama_router.py').read_text(encoding='utf-8')
    return 'python3 -c ' + shlex.quote(program)


INSTANCE_ACTIONS = ('instances', 'instance_load', 'instance_unload', 'router_stop')
INSTANCE_TIMEOUT_S = 60


def remote_instance_action(node_id: str, host: str, action: str, *, model: str | None = None,
                           gpu_indices: list[int] | None = None, context_length: int | None = None,
                           replica: bool = False, parallel_slots: int | None = None,
                           kv_cache_quantization: str | None = None, flash_attention: bool | None = None) -> dict:
    """List, load or unload GCC's per-GPU llama-server instances on a connected remote host over SSH."""
    from . import ssh_telemetry as ssh_mod
    if action not in INSTANCE_ACTIONS:
        raise ValueError('unsupported instance action')
    key = llamacpp_router_key(node_id)
    if key is None:
        return {'ok': False, 'error': 'agent_token_missing'}
    params: dict = {'action': action, 'bind': remote_bind_address(host), 'api_key': key}
    if model is not None:
        params['model'] = model
    if gpu_indices:
        params['gpu_indices'] = [int(i) for i in gpu_indices]
    if context_length is not None:
        params['context_length'] = int(context_length)
    if replica:
        params['replica'] = True
    if parallel_slots is not None:
        params['parallel_slots'] = int(parallel_slots)
    if kv_cache_quantization is not None:
        params['kv_cache_quantization'] = kv_cache_quantization
    if flash_attention is not None:
        params['flash_attention'] = bool(flash_attention)
    output = ssh_mod.ssh_telemetry.run_command(
        node_id, remote_router_command, INSTANCE_TIMEOUT_S, stdin_data=json.dumps(params).encode(),
    ).decode('utf-8', 'replace').strip()
    if output == 'UNSUPPORTED':
        return {'ok': False, 'error': 'unsupported_platform'}
    try:
        data = json.loads(output.splitlines()[-1]) if output else None
    except ValueError:
        data = None
    if not isinstance(data, dict):
        return {'ok': False, 'error': 'invalid_response'}
    return data


def _use_direct_instances(node_id: str, host: str, requested: str) -> bool:
    """Serve the host's GGUF files with GCC's llama-server instances; records the outcome under ``requested``."""
    try:
        result = remote_instance_action(node_id, host, 'instances')
    except Exception as exc:  # SSH errors may echo remote text; keep only the type.
        remote_throttle.record(node_id, requested, 'failed', type(exc).__name__)
        return False
    if not result.get('ok') or not result.get('binary'):
        remote_throttle.record(node_id, requested, 'not_installed', 'llama-server not found')
        return False
    if not result.get('models'):
        remote_throttle.record(node_id, requested, 'failed', 'no GGUF models found')
        return False
    # Nothing to start: the scheduler starts an instance for each request where it fits.
    remote_throttle.record(node_id, requested, 'started', 'direct_instances')
    return True


def execute_remote_start(plan: dict) -> None:
    from . import ssh_telemetry as ssh_mod
    node_id, runtime = plan['node_id'], plan['runtime']
    remote_throttle.record(node_id, runtime, 'starting')
    if runtime == 'llamacpp':
        _use_direct_instances(node_id, plan['host'], runtime)
        return
    try:
        output = ssh_mod.ssh_telemetry.run_command(
            node_id, lambda platform: remote_start_command(platform, runtime, plan['bind'], plan['port']),
            REMOTE_START_TIMEOUT_S,
        ).decode('utf-8', 'replace')
    except Exception as exc:  # SSH errors may echo remote text; keep only the type.
        remote_throttle.record(node_id, runtime, 'failed', type(exc).__name__)
        return
    if 'OK' not in output:
        # LM Studio's CLI cannot start without its app or daemon; serve its models with llama-server instead.
        if runtime == 'lmstudio' and _use_direct_instances(node_id, plan['host'], runtime):
            return
        if runtime != 'lmstudio':
            remote_throttle.record(node_id, runtime, 'not_installed' if 'NOT_INSTALLED' in output else 'failed')
        return
    if plan['register_url']:
        _register_service(node_id, runtime, plan['register_url'])
    remote_throttle.record(node_id, runtime, 'started')
    log.info('Autostarted %s on remote host %s', runtime, node_id)


# Hosts this API process has asked to stop the on-demand router earlier versions started there.
_routers_retired: set[str] = set()


def plan_router_retirements(nodes: list[dict], fresh_after: datetime, retired: set[str]) -> list[dict]:
    """Pure selection: hosts reporting a llama.cpp router, not yet asked to stop GCC's own (the script leaves
    any router it did not start alone)."""
    plans = []
    for node in nodes:
        llamacpp = (node['metrics'] or {}).get('llamacpp')
        if (node['id'] in retired or not node['ssh_connected'] or node['last_seen'] < fresh_after
                or not isinstance(llamacpp, dict) or not llamacpp.get('router')
                or not runtime_is_up('llamacpp', node['metrics'])):
            continue
        plans.append({'node_id': node['id'], 'host': node['connection_host']})
    return plans


def _unregister_service(node_id: str, runtime: str, url: str) -> None:
    from . import db as database
    from .models import Node
    with database.Session.begin() as db:
        node = db.get(Node, node_id, with_for_update=True)
        services = dict(node.connection_services or {}) if node else {}
        if services.get(runtime) == url:
            services.pop(runtime)
            node.connection_services = services


def retire_router(plan: dict) -> None:
    """Stop GCC's legacy router: every model on the host is now an instance the scheduler places."""
    node_id, host = plan['node_id'], plan['host']
    try:
        result = remote_instance_action(node_id, host, 'router_stop')
    except Exception as exc:  # SSH errors may echo remote text; keep only the type.
        log.warning('Could not stop the llama.cpp router on %s: %s', node_id, type(exc).__name__)
        return
    if result.get('ok') and result.get('stopped'):
        _unregister_service(node_id, 'llamacpp', remote_service_url(host, 'llamacpp'))
        log.info('Stopped the legacy llama.cpp router on remote host %s', node_id)


def remote_autostart_tick() -> None:
    from datetime import timedelta
    fresh_after = datetime.now(timezone.utc) - timedelta(seconds=20)
    nodes = _remote_nodes_snapshot()
    for plan in plan_remote_starts(nodes, fresh_after):
        if remote_throttle.claim(plan['node_id']):
            threading.Thread(target=execute_remote_start, args=(plan,), daemon=True).start()
    for plan in plan_router_retirements(nodes, fresh_after, _routers_retired):
        _routers_retired.add(plan['node_id'])
        threading.Thread(target=retire_router, args=(plan,), daemon=True).start()


async def run_remote_autostart() -> None:
    if os.getenv('ENABLE_RUNTIME_AUTOSTART', 'true').lower() != 'true':
        return
    while True:
        await asyncio.sleep(LOOP_INTERVAL_S)
        try:
            await asyncio.to_thread(remote_autostart_tick)
        except Exception:
            log.exception('Runtime autostart check failed')
