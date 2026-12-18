"""SSH telemetry sessions owned by the central API, never by workers.

Supports two authentication modes:
- SSH key auto-connect (recommended): uses a dedicated Ed25519 keypair managed
  by the central API (persisted on disk, never exposed). Sessions stay connected
  indefinitely and automatically reconnect after API restart or network drops.
- Ephemeral password login: passwords are never stored; sessions last up to 1h.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import os
import re
import shlex
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Literal

import paramiko
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from .placement import (
    attach_gpu_other_processes,
    attach_lmstudio_observations,
    attach_ollama_observations,
    comfyui_gpu_indices,
    merge_comfyui_active_models,
    parse_nvidia_compute_apps,
)
from .ssh_probe import LINUX_PROBE, MACOS_PROBE, WINDOWS_PROBE

SESSION_SECONDS = 3600
SAMPLE_MAX_AGE = 20
MAX_OUTPUT_BYTES = 65536
DEFAULT_KEY_PATH = '/app/data/ssh/id_ed25519'
KEY_COMMENT = 'gpu-control-center'
AUTOCONNECT_BACKOFF_INITIAL = 5.0
AUTOCONNECT_BACKOFF_MAX = 60.0

PROBE_COMMANDS = {
    'linux': 'python3 -c ' + shlex.quote(LINUX_PROBE),
    'darwin': 'python3 -c ' + shlex.quote(MACOS_PROBE),
    'windows': 'powershell.exe -NoProfile -NonInteractive -EncodedCommand '
               + base64.b64encode(WINDOWS_PROBE.encode('utf-16-le')).decode('ascii'),
}

POSIX_INSTALL_KEY_PROBE = r'''
import os, sys
from pathlib import Path

key = sys.stdin.read().strip()
parts = key.split()
allowed = ('ssh-ed25519', 'ssh-rsa', 'ecdsa-sha2-nistp256', 'ecdsa-sha2-nistp384', 'ecdsa-sha2-nistp521')
if len(parts) < 2 or parts[0] not in allowed:
    raise SystemExit(2)
ssh_dir = Path.home() / '.ssh'
ssh_dir.mkdir(mode=0o700, exist_ok=True)
os.chmod(ssh_dir, 0o700)
auth = ssh_dir / 'authorized_keys'
raw = auth.read_text(encoding='utf-8', errors='ignore') if auth.exists() else ''
lines = raw.splitlines()
exists = any(line.split()[:2] == parts[:2] for line in lines if line.strip() and not line.lstrip().startswith('#'))
if not exists:
    prefix = '\n' if raw and not raw.endswith('\n') else ''
    with auth.open('a', encoding='utf-8') as handle:
        handle.write(prefix + key + '\n')
os.chmod(auth, 0o600)
print('OK')
'''

WINDOWS_INSTALL_KEY_PROBE = r'''
$ErrorActionPreference = 'Stop'
$key = [Console]::In.ReadToEnd().Trim()
$parts = $key -split '\s+'
$allowed = @('ssh-ed25519', 'ssh-rsa', 'ecdsa-sha2-nistp256', 'ecdsa-sha2-nistp384', 'ecdsa-sha2-nistp521')
if ($parts.Length -lt 2 -or ($allowed -notcontains $parts[0])) { exit 2 }
$prefix = "$($parts[0]) $($parts[1])"

function Add-KeyLine([string]$Path, [bool]$AdminFile) {
  $dir = Split-Path -Parent $Path
  if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
  $existing = if (Test-Path $Path) { Get-Content -Path $Path -ErrorAction SilentlyContinue } else { @() }
  $found = $false
  foreach ($line in $existing) {
    $trimmed = "$line".Trim()
    if ($trimmed -and -not $trimmed.StartsWith('#')) {
      $lp = $trimmed -split '\s+'
      if ($lp.Length -ge 2 -and "$($lp[0]) $($lp[1])" -eq $prefix) { $found = $true; break }
    }
  }
  if (-not $found) {
    Add-Content -Path $Path -Value $key -Encoding ascii
  }
  if ($AdminFile) {
    & icacls.exe $Path /inheritance:r /grant "*S-1-5-18:F" /grant "*S-1-5-32-544:F" | Out-Null
  }
}

$userAuth = Join-Path (Join-Path $env:USERPROFILE '.ssh') 'authorized_keys'
Add-KeyLine -Path $userAuth -AdminFile $false

$principal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
$isAdmin = $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if ($isAdmin -and (Test-Path 'C:\ProgramData\ssh')) {
  Add-KeyLine -Path 'C:\ProgramData\ssh\administrators_authorized_keys' -AdminFile $true
}
Write-Output 'OK'
'''

INSTALL_KEY_COMMANDS = {
    'linux': 'python3 -c ' + shlex.quote(POSIX_INSTALL_KEY_PROBE),
    'darwin': 'python3 -c ' + shlex.quote(POSIX_INSTALL_KEY_PROBE),
    'windows': 'powershell.exe -NoProfile -NonInteractive -EncodedCommand '
               + base64.b64encode(WINDOWS_INSTALL_KEY_PROBE.encode('utf-16-le')).decode('ascii'),
}

HARDWARE_KEYS = frozenset({
    'cpu_percent', 'cpu_temp_c', 'ram_percent', 'ram_total_gb', 'ram_used_gb',
    'ram_available_gb', 'swap_used_gb', 'swap_total_gb', 'memory_psi_some_avg10',
    'disk_total_bytes', 'disk_used_bytes', 'disk_free_bytes', 'disk_percent',
    'disk_inode_percent', 'disk_volumes', 'load_avg_1m', 'gpus', 'platform_os', 'platform_arch',
    'resource_metrics_sampled_at',
})

_key_lock = threading.Lock()


class SSHLogin(BaseModel):
    model_config = ConfigDict(extra='forbid')
    username: str = Field(min_length=1, max_length=128, pattern=r'^[^\s\x00-\x1f]+$')
    password: SecretStr | None = None
    port: int = Field(default=22, ge=1, le=65535)
    fingerprint: str | None = Field(default=None, pattern=r'^SHA256:[A-Za-z0-9+/]{43}$')
    auth_mode: Literal['key', 'install_key', 'password'] | None = None

    def resolved_auth_mode(self) -> Literal['key', 'install_key', 'password']:
        if self.auth_mode is not None:
            return self.auth_mode
        return 'password' if self.password is not None else 'key'


class SSHOverviewLogin(SSHLogin):
    operation_password: SecretStr | None = None


class TelemetryError(Exception):
    def __init__(self, code: str, message: str, fingerprint: str | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.fingerprint = fingerprint


class VerifyHostKey(paramiko.MissingHostKeyPolicy):
    def __init__(self, expected: str | None):
        self.expected = expected

    def missing_host_key(self, client, hostname, key):
        actual = key_fingerprint(key)
        if self.expected is None:
            raise TelemetryError('ssh_host_key_required', 'Confirm the SSH host fingerprint before signing in.', actual)
        if self.expected != actual:
            raise TelemetryError('ssh_host_key_mismatch', 'SSH host fingerprint changed. Verify the remote host before reconnecting.')


def key_fingerprint(key: paramiko.PKey) -> str:
    return 'SHA256:' + base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode().rstrip('=')


def ssh_key_path() -> Path:
    configured = os.getenv('GCC_SSH_PRIVATE_KEY_PATH', '').strip()
    return Path(configured or DEFAULT_KEY_PATH)


def _load_private_key_file(path: Path) -> paramiko.PKey:
    last_error: Exception | None = None
    for cls in (paramiko.Ed25519Key, paramiko.ECDSAKey, paramiko.RSAKey):
        try:
            return cls.from_private_key_file(str(path))
        except Exception as exc:
            last_error = exc
    raise TelemetryError('ssh_key_unavailable', 'Configured SSH private key cannot be loaded.') from last_error


def load_or_create_keypair(path: Path | None = None) -> tuple[paramiko.PKey, str, str]:
    target = path or ssh_key_path()
    with _key_lock:
        if not target.exists():
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.chmod(target.parent, 0o700)
                except OSError:
                    pass
                private = Ed25519PrivateKey.generate()
                pem = private.private_bytes(
                    encoding=serialization.Encoding.PEM,
                    format=serialization.PrivateFormat.OpenSSH,
                    encryption_algorithm=serialization.NoEncryption(),
                )
                tmp = target.with_name(f'.{target.name}.{os.getpid()}.tmp')
                fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                try:
                    os.write(fd, pem)
                finally:
                    os.close(fd)
                os.chmod(tmp, 0o600)
                os.replace(tmp, target)
            except OSError as exc:
                raise TelemetryError('ssh_key_unavailable', 'Cannot create or persist the central SSH keypair.') from exc
        pkey = _load_private_key_file(target)
        public_key = f'{pkey.get_name()} {pkey.get_base64()} {KEY_COMMENT}'
        pub_path = target.with_name(target.name + '.pub')
        if not pub_path.exists():
            try:
                pub_path.write_text(public_key + '\n', encoding='utf-8')
                os.chmod(pub_path, 0o644)
            except OSError:
                pass
        return pkey, public_key, key_fingerprint(pkey)


def public_key_info(path: Path | None = None) -> dict:
    pkey, public_key, fingerprint = load_or_create_keypair(path)
    return {
        'public_key': public_key,
        'fingerprint': fingerprint,
        'key_type': pkey.get_name(),
    }


def load_trusted_host_keys(client, host: str, port: int) -> None:
    hostname = host if port == 22 else f'[{host}]:{port}'
    configured = paramiko.HostKeys()
    for line in os.getenv('GCC_SSH_KNOWN_HOSTS', '').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        try:
            entry = paramiko.hostkeys.HostKeyEntry.from_line(line)
        except (ValueError, paramiko.SSHException):
            continue
        if entry:
            for name in entry.hostnames:
                configured.add(name, entry.key.get_name(), entry.key)
    matches = configured.lookup(hostname)
    if not matches:
        raise TelemetryError('ssh_host_key_unconfigured', 'The administrator has not configured a trusted SSH host key for this address and port.')
    for key_type, key in matches.items():
        client.get_host_keys().add(hostname, key_type, key)


def read_command(client, command: str, timeout: int, *, stdin_data: bytes | None = None, max_output_bytes: int = MAX_OUTPUT_BYTES) -> bytes:
    stdin, stdout, _ = client.exec_command(command, timeout=timeout)
    try:
        if stdin_data is not None:
            stdin.write(stdin_data)
            stdin.flush()
            if hasattr(stdin, 'channel') and hasattr(stdin.channel, 'shutdown_write'):
                stdin.channel.shutdown_write()
        stdin.close()
        raw = stdout.read(max_output_bytes + 1)
        if len(raw) > max_output_bytes or stdout.channel.recv_exit_status() != 0:
            raise ValueError('Probe failed')
        return raw
    finally:
        stdout.channel.close()


def detect_platform(client) -> str:
    try:
        platform = read_command(client, 'uname -s', 3).strip().lower().decode('ascii')
        if platform in ('linux', 'darwin'):
            return platform
    except (ValueError, OSError, paramiko.SSHException):
        pass
    try:
        version = read_command(client, 'cmd.exe /d /c ver', 3).lower()
        if b'microsoft windows' in version:
            return 'windows'
    except (ValueError, OSError, paramiko.SSHException):
        pass
    raise TelemetryError('ssh_platform_unsupported', 'Cannot detect a supported SSH host platform. Supported: Linux, Windows, macOS.')


def install_public_key(client, platform: str, public_key: str) -> None:
    try:
        out = read_command(client, INSTALL_KEY_COMMANDS[platform], 15, stdin_data=(public_key.strip() + '\n').encode('ascii'))
        if b'OK' not in out:
            raise ValueError('Unexpected installer output')
    except (ValueError, KeyError, OSError, paramiko.SSHException) as exc:
        raise TelemetryError(
            'ssh_key_install_failed',
            'Cannot install the SSH public key on the remote host. Check permissions on authorized_keys or add the public key manually.',
        ) from exc


_SAFE_TOKEN_RE = re.compile(r'^[A-Za-z0-9._:-]{1,48}$')
_SAFE_PORT_RE = re.compile(r'^\d{2,5}$')
_SAFE_MODEL_REL_RE = re.compile(r'^[a-z_]+(?:/[A-Za-z0-9._-]{1,64}){1,2}$')
_ALLOWED_HINTS = frozenset({'llmworker', 'systemresourcesworker', 'ollama runner', 'comfyui'})


def _apply_process_metadata(
    processes: dict[int, dict],
    hints: dict | None,
    meta_map: dict | None,
) -> None:
    """Reconstruct strictly validated, secret-free process hints for placement."""
    for pid, process in processes.items():
        pid_key = str(pid)
        meta = meta_map.get(pid_key) if isinstance(meta_map, dict) else None
        hint = None
        if isinstance(meta, dict) and isinstance(meta.get('hint'), str) and meta['hint'] in _ALLOWED_HINTS:
            hint = meta['hint']
        elif isinstance(hints, dict) and isinstance(hints.get(pid_key), str) and hints[pid_key] in _ALLOWED_HINTS:
            hint = hints[pid_key]

        project = None
        script = None
        model = None
        port = None
        paths: set[str] = set()
        if isinstance(meta, dict):
            raw_proj = meta.get('project')
            if isinstance(raw_proj, str) and _SAFE_TOKEN_RE.fullmatch(raw_proj) and ':' not in raw_proj:
                project = raw_proj
            raw_script = meta.get('script')
            if isinstance(raw_script, str) and _SAFE_TOKEN_RE.fullmatch(raw_script):
                script = raw_script
            raw_model = meta.get('model')
            if isinstance(raw_model, str) and _SAFE_TOKEN_RE.fullmatch(raw_model) and ':' not in raw_model:
                model = raw_model
            raw_port = meta.get('port')
            if isinstance(raw_port, str) and _SAFE_PORT_RE.fullmatch(raw_port):
                port = raw_port
            raw_files = meta.get('model_files')
            if isinstance(raw_files, list):
                for rel in raw_files[:24]:
                    if isinstance(rel, str) and _SAFE_MODEL_REL_RE.fullmatch(rel):
                        if rel.startswith('lmstudio/'):
                            paths.add(f'/lmstudio/models/{rel[9:]}')
                        else:
                            paths.add(f'/ComfyUI/models/{rel}')

        if project:
            process['cwd'] = f'/workspace/{project}'
        elif hint == 'comfyui':
            process['cwd'] = '/workspace/ComfyUI'

        if hint in ('llmworker', 'systemresourcesworker', 'ollama runner'):
            parts = [hint]
            if port:
                parts.extend(['--port', port])
            process['cmdline'] = ' '.join(parts)
        elif hint == 'comfyui':
            parts = ['python', script or 'main.py']
            if port:
                parts.extend(['--port', port])
            process['cmdline'] = ' '.join(parts)
            if not project:
                process['cwd'] = '/workspace/ComfyUI'
        else:
            exe = os.path.basename((process.get('process_name') or 'process').replace('\\', '/')) or 'process'
            parts = [exe]
            if script:
                parts.append(script)
            if model:
                parts.extend(['--model', model])
            if port:
                parts.extend(['--port', port])
            if len(parts) > 1:
                process['cmdline'] = ' '.join(parts)

        if paths:
            process['paths'] = paths


def read_metrics(client, platform: str) -> dict:
    try:
        data = json.loads(read_command(client, PROBE_COMMANDS[platform], 15))
        if not isinstance(data, dict) or data.get('platform_os') != platform:
            raise ValueError('Unexpected platform')
        clean = {k: v for k, v in data.items() if k in HARDWARE_KEYS}
        for key, value in clean.items():
            if key not in ('gpus', 'disk_volumes', 'platform_os', 'platform_arch') and value is not None:
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                    raise ValueError('Invalid metric')
        if 'disk_volumes' in clean and clean['disk_volumes'] is not None:
            raw_vols = clean['disk_volumes']
            if not isinstance(raw_vols, list) or len(raw_vols) > 16:
                raise ValueError('Invalid disk volumes')
            sanitized_vols = []
            for vol in raw_vols:
                if not isinstance(vol, dict) or not isinstance(vol.get('mount'), str) or not vol['mount']:
                    raise ValueError('Invalid disk volume entry')
                for k in ('total_bytes', 'used_bytes', 'free_bytes', 'percent', 'inode_percent'):
                    v = vol.get(k)
                    if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0):
                        raise ValueError('Invalid disk volume metric')
                entry = {
                    'mount': vol['mount'][:160],
                    'device': str(vol.get('device') or '')[:120],
                    'fstype': str(vol.get('fstype') or '')[:32],
                    'total_bytes': int(vol['total_bytes']) if vol.get('total_bytes') is not None else None,
                    'used_bytes': int(vol['used_bytes']) if vol.get('used_bytes') is not None else None,
                    'free_bytes': int(vol['free_bytes']) if vol.get('free_bytes') is not None else None,
                    'percent': round(float(vol['percent']), 1) if vol.get('percent') is not None else None,
                    'is_system': bool(vol.get('is_system')),
                }
                if vol.get('inode_percent') is not None:
                    entry['inode_percent'] = round(float(vol['inode_percent']), 1)
                sanitized_vols.append(entry)
            clean['disk_volumes'] = sanitized_vols
        if not isinstance(clean.get('gpus'), list) or len(clean['gpus']) > 64:
            raise ValueError('Invalid GPUs')
        for gpu in clean['gpus']:
            if not isinstance(gpu, dict) or not isinstance(gpu.get('name'), str) or not isinstance(gpu.get('index'), int):
                raise ValueError('Invalid GPU')
            if any(v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0)
                   for k, v in gpu.items() if k in ('utilization', 'memory_used_mb', 'memory_total_mb', 'temperature_c', 'power_w')):
                raise ValueError('Invalid GPU metric')
        if not isinstance(clean.get('ram_total_gb'), (int, float)) or clean['ram_total_gb'] <= 0:
            raise ValueError('Missing RAM')
        clean['resource_metrics_sampled_at'] = datetime.now(timezone.utc).isoformat()
        apps = data.get('_compute_apps')
        hints = data.get('_process_hints')
        meta_map = data.get('_process_meta')
        if isinstance(apps, str) and platform in ('linux', 'windows'):
            indices = {gpu['uuid']: gpu['index'] for gpu in clean['gpus'] if isinstance(gpu.get('uuid'), str)}
            processes = parse_nvidia_compute_apps(apps, indices)
            _apply_process_metadata(processes, hints if isinstance(hints, dict) else None, meta_map if isinstance(meta_map, dict) else None)
            clean['_compute_processes'] = processes
        return clean
    except (ValueError, TypeError, KeyError, OSError, paramiko.SSHException) as exc:
        raise TelemetryError('ssh_probe_failed', 'Cannot read hardware data. Check Python 3 on Linux/macOS or PowerShell and CIM access on Windows.') from exc


@dataclass
class SSHSession:
    client: paramiko.SSHClient
    metrics: dict
    platform: str
    auth_mode: Literal['password', 'key'] = 'password'
    expires: float = field(default_factory=lambda: time.monotonic() + SESSION_SECONDS)
    sampled: float = field(default_factory=time.monotonic)
    lock: threading.Lock = field(default_factory=threading.Lock)


class SSHTelemetry:
    def __init__(self):
        self.sessions: dict[str, SSHSession] = {}
        self.last_errors: dict[str, str] = {}
        self._replacement_hosts: dict[str, str] = {}
        self._retry_after: dict[str, float] = {}
        self._retry_backoff: dict[str, float] = {}
        self.lock = threading.RLock()

    def _open_client(
        self,
        host: str,
        port: int,
        username: str,
        *,
        password: str | None = None,
        pkey: paramiko.PKey | None = None,
        trusted_keys: bool = False,
        fingerprint: str | None = None,
    ) -> paramiko.SSHClient:
        client = paramiko.SSHClient()
        try:
            if trusted_keys:
                load_trusted_host_keys(client, host, port)
            else:
                client.set_missing_host_key_policy(VerifyHostKey(fingerprint))
            connect_kwargs = dict(
                hostname=host,
                port=port,
                username=username,
                timeout=3,
                banner_timeout=3,
                auth_timeout=3,
                allow_agent=False,
                look_for_keys=False,
            )
            if pkey is not None:
                connect_kwargs['pkey'] = pkey
            else:
                connect_kwargs['password'] = password
            client.connect(**connect_kwargs)
            transport = client.get_transport()
            # Paramiko retains the password (or a keyboard-interactive closure)
            # in AuthHandler after authentication. It is no longer needed.
            handler = getattr(transport, 'auth_handler', None)
            if handler is not None:
                handler.password = None
                handler.interactive_handler = None
            if transport is not None:
                transport.set_keepalive(15)
            return client
        except Exception as exc:
            client.close()
            if isinstance(exc, TelemetryError):
                raise
            if isinstance(exc, paramiko.BadHostKeyException):
                raise TelemetryError('ssh_host_key_mismatch', 'SSH host key differs from the trusted record.') from None
            if isinstance(exc, paramiko.AuthenticationException):
                if pkey is not None:
                    raise TelemetryError(
                        'ssh_key_auth_failed',
                        'SSH key authentication failed. Add the central public key to authorized_keys on the remote host or install it once with a password.',
                    ) from None
                raise TelemetryError('ssh_auth_failed', 'SSH sign-in failed. Check the remote username, password and SSH password authentication settings.') from None
            raise TelemetryError('ssh_connection_failed', 'Cannot connect to SSH. Check the host, port, SSH service and firewall.') from None

    def connect_with_key(
        self,
        node_id: str,
        host: str,
        username: str,
        port: int = 22,
        *,
        trusted_keys: bool = True,
        fingerprint: str | None = None,
    ) -> None:
        pkey, _, _ = load_or_create_keypair()
        client = self._open_client(
            host, port, username, pkey=pkey, trusted_keys=trusted_keys, fingerprint=fingerprint,
        )
        try:
            platform = detect_platform(client)
            metrics = read_metrics(client, platform)
        except Exception:
            client.close()
            raise
        self._store_session(node_id, host, SSHSession(client, metrics, platform, auth_mode='key', expires=float('inf')))

    def connect(self, node_id: str, host: str, login: SSHLogin, *, trusted_keys: bool = False) -> None:
        mode = login.resolved_auth_mode()
        if mode == 'key':
            self.connect_with_key(
                node_id, host, login.username, login.port,
                trusted_keys=trusted_keys, fingerprint=login.fingerprint,
            )
            return
        if login.password is None:
            raise TelemetryError('ssh_auth_failed', 'Remote password is required for this connection mode.')
        secret = login.password.get_secret_value()
        if mode == 'install_key':
            _, public_key, _ = load_or_create_keypair()
            bootstrap_client = self._open_client(
                host, login.port, login.username, password=secret,
                trusted_keys=trusted_keys, fingerprint=login.fingerprint,
            )
            try:
                platform = detect_platform(bootstrap_client)
                install_public_key(bootstrap_client, platform, public_key)
            finally:
                bootstrap_client.close()
            self.connect_with_key(
                node_id, host, login.username, login.port,
                trusted_keys=trusted_keys, fingerprint=login.fingerprint,
            )
            return
        # Ephemeral password mode
        client = self._open_client(
            host, login.port, login.username, password=secret,
            trusted_keys=trusted_keys, fingerprint=login.fingerprint,
        )
        try:
            platform = detect_platform(client)
            metrics = read_metrics(client, platform)
        except Exception:
            client.close()
            raise
        self._store_session(node_id, host, SSHSession(client, metrics, platform, auth_mode='password'))

    def _store_session(self, node_id: str, host: str, session: SSHSession) -> None:
        with self.lock:
            if self._replacement_hosts.get(node_id, host) != host:
                session.client.close()
                raise TelemetryError('host_address_changed', 'The host address changed. Try again.')
            previous = self.sessions.pop(node_id, None)
            self.sessions[node_id] = session
            self.last_errors.pop(node_id, None)
            self._retry_after.pop(node_id, None)
            self._retry_backoff.pop(node_id, None)
        if previous:
            previous.client.close()

    def disconnect(self, node_id: str, *, replacement_host: str | None = None) -> None:
        with self.lock:
            if replacement_host is not None:
                self._replacement_hosts[node_id] = replacement_host
            session = self.sessions.pop(node_id, None)
            self.last_errors.pop(node_id, None)
            self._retry_after.pop(node_id, None)
            self._retry_backoff.pop(node_id, None)
        if session:
            session.client.close()

    def overlay(
        self,
        node_id: str,
        metrics: dict,
        *,
        include_placement: bool = False,
        comfyui_url: str | None = None,
    ) -> dict:
        # Remote workers must never replace hardware data with their own machine's
        # metrics; nor may an expired SSH sample keep looking current.
        clean = {k: v for k, v in metrics.items() if k not in HARDWARE_KEYS}
        clean['gpus'] = []
        with self.lock:
            session = self.sessions.get(node_id)
            if session and time.monotonic() < session.expires and time.monotonic() - session.sampled < SAMPLE_MAX_AGE:
                clean.update({key: value for key, value in session.metrics.items() if key in HARDWARE_KEYS})
                sampled_processes = session.metrics.get('_compute_processes')
                processes = sampled_processes if include_placement else None
            else:
                sampled_processes = processes = None
        # The scheduler reads stored metrics, which carry no per-process detail: keep just the cards ComfyUI runs on.
        if isinstance(clean.get('comfyui'), dict) and isinstance(sampled_processes, dict):
            clean['comfyui'] = {**clean['comfyui'], 'gpu_indices': comfyui_gpu_indices(sampled_processes)}
        if processes is not None:
            matched: set[int] = set()
            for provider in ('lmstudio', 'ollama', 'llamacpp'):
                runtime = clean.get(provider)
                if not isinstance(runtime, dict) or runtime.get('loaded_models_status') != 'online':
                    continue
                loaded = runtime.get('loaded_models')
                if not loaded:
                    continue
                if provider in ('lmstudio', 'llamacpp') and any(isinstance(m.get('pid'), int) for m in loaded):
                    # GCC's own per-GPU llama-server instances report their PID: match it exactly.
                    observed = []
                    for m in loaded:
                        pid = m.get('pid')
                        proc = processes.get(pid) if isinstance(pid, int) else None
                        if proc is None:
                            observed.append({**m, 'observed_gpus': [], 'observed_status': 'unmatched'})
                            continue
                        matched.add(pid)
                        gpus = proc.get('gpus') or []
                        observed.append({**m, 'observed_gpus': gpus, 'observed_status': 'observed' if gpus else 'cpu_only'})
                    clean[provider] = {**runtime, 'loaded_models': observed}
                    continue
                if provider == 'lmstudio':
                    observed = attach_lmstudio_observations(loaded, processes, matched_pids=matched)
                elif provider == 'llamacpp':
                    # llama.cpp endpoints are usually LM Studio's engine or a bare llama-server.
                    observed = attach_lmstudio_observations(
                        loaded, processes, matched_pids=matched, include_llama_server=True,
                    )
                else:
                    observed = attach_ollama_observations(loaded, processes, {}, matched_pids=matched)
                clean[provider] = {**runtime, 'loaded_models': observed}
            if isinstance(clean.get('comfyui'), dict):
                clean['comfyui'] = merge_comfyui_active_models(
                    dict(clean['comfyui']), processes, comfyui_url=comfyui_url,
                )
            clean['gpus'] = [dict(gpu) for gpu in clean['gpus']]
            attach_gpu_other_processes(
                clean['gpus'],
                processes,
                exclude_pids=matched,
                comfyui=clean.get('comfyui') if isinstance(clean.get('comfyui'), dict) else None,
                comfyui_url=comfyui_url,
            )
        return clean

    def model_storage(self, node_id: str, delete_id: str | None = None) -> dict:
        from . import model_storage
        with self.lock:
            session = self.sessions.get(node_id)
            if not session or time.monotonic() >= session.expires or time.monotonic() - session.sampled >= SAMPLE_MAX_AGE:
                raise TelemetryError('ssh_storage_unavailable', 'Connect SSH hardware monitoring to inspect model files.')
        if session.platform == 'windows':
            program = Path(model_storage.__file__).with_name('model_storage_windows.ps1').read_text()
            command = 'powershell.exe -NoProfile -NonInteractive -EncodedCommand ' + base64.b64encode(program.encode('utf-16-le')).decode('ascii')
        else:
            program = Path(model_storage.__file__).read_text()
            command = 'python3 -c ' + shlex.quote(program)
        with session.lock:
            data = json.loads(read_command(session.client, command, 25,
                stdin_data=json.dumps({'delete_id': delete_id}).encode(), max_output_bytes=4 * 1024 * 1024))
        if not isinstance(data, dict):
            raise TelemetryError('ssh_storage_invalid', 'Invalid storage response.')
        return data

    def run_command(self, node_id: str, build_command: Callable[[str], str], timeout: int, *, stdin_data: bytes | None = None) -> bytes:
        """Run a fixed, server-built command on a connected host (the builder receives its platform)."""
        with self.lock:
            session = self.sessions.get(node_id)
            if not session or time.monotonic() >= session.expires or time.monotonic() - session.sampled >= SAMPLE_MAX_AGE:
                raise TelemetryError('ssh_session_unavailable', 'SSH monitoring is not connected for this host.')
        command = build_command(session.platform)
        if not session.lock.acquire(timeout=timeout):
            raise TelemetryError('ssh_session_busy', 'SSH session is busy.')
        try:
            return read_command(session.client, command, timeout, stdin_data=stdin_data)
        finally:
            session.lock.release()

    def status(
        self,
        node_id: str,
        *,
        auto_connect: bool = False,
        username: str | None = None,
        port: int = 22,
    ) -> dict:
        with self.lock:
            session = self.sessions.get(node_id)
            connected = bool(session and time.monotonic() < session.expires and time.monotonic() - session.sampled < SAMPLE_MAX_AGE)
            return {
                'connected': connected,
                'sampled_at': session.metrics['resource_metrics_sampled_at'] if connected else None,
                'platform': session.platform if connected else None,
                'auth_mode': session.auth_mode if connected else None,
                'auto_connect': bool(auto_connect),
                'username': username,
                'port': port or 22,
                'last_error': None if connected else self.last_errors.get(node_id),
            }

    def _poll_one(self, item):
        node_id, session = item
        if not session.lock.acquire(blocking=False):
            return
        try:
            if time.monotonic() >= session.expires:
                raise OSError('Expired')
            metrics = read_metrics(session.client, session.platform)
            with self.lock:
                if self.sessions.get(node_id) is session:
                    session.metrics = metrics
                    session.sampled = time.monotonic()
        except Exception:
            # Never log SSH errors: remote banners/errors may contain sensitive text.
            with self.lock:
                if self.sessions.get(node_id) is session:
                    self.sessions.pop(node_id)
            session.client.close()
        finally:
            session.lock.release()

    def poll(self):
        with self.lock:
            items = list(self.sessions.items())
        if items:
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(self._poll_one, items))

    def trigger_poll(self, node_id: str) -> None:
        with self.lock:
            session = self.sessions.get(node_id)
        if session is None:
            return
        threading.Thread(target=self._poll_one, args=((node_id, session),), daemon=True).start()

    def _connect_target(self, target: tuple[str, str, str, int]) -> str | None:
        node_id, host, username, port = target
        with self.lock:
            if self._replacement_hosts.get(node_id, host) != host:
                return None
        try:
            self.connect_with_key(node_id, host, username, port, trusted_keys=True)
            return node_id
        except Exception as exc:
            with self.lock:
                if self._replacement_hosts.get(node_id, host) != host:
                    return None
                self.last_errors[node_id] = exc.code if isinstance(exc, TelemetryError) else 'ssh_connection_failed'
                delay = min(AUTOCONNECT_BACKOFF_MAX, self._retry_backoff.get(node_id, AUTOCONNECT_BACKOFF_INITIAL / 2) * 2)
                self._retry_backoff[node_id] = delay
                self._retry_after[node_id] = time.monotonic() + delay
        return None

    def reconcile_autoconnect(self, targets: list[tuple[str, str, str, int]]) -> list[str]:
        now_m = time.monotonic()
        target_ids = {t[0] for t in targets}
        due: list[tuple[str, str, str, int]] = []
        with self.lock:
            for stale_id in list(self.last_errors):
                if stale_id not in target_ids:
                    self.last_errors.pop(stale_id, None)
                    self._retry_after.pop(stale_id, None)
                    self._retry_backoff.pop(stale_id, None)
            for target in targets:
                node_id = target[0]
                session = self.sessions.get(node_id)
                if session and now_m < session.expires and now_m - session.sampled < SAMPLE_MAX_AGE:
                    continue
                if self._retry_after.get(node_id, 0.0) > now_m:
                    continue
                due.append(target)
        if not due:
            return []
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(self._connect_target, due))
        return [node_id for node_id in results if node_id is not None]

    async def run(
        self,
        fetch_targets: Callable[[], list[tuple[str, str, str, int]]] | None = None,
        on_connected: Callable[[list[str]], None] | None = None,
    ):
        try:
            if fetch_targets is not None:
                try:
                    targets = await asyncio.to_thread(fetch_targets)
                    connected = await asyncio.to_thread(self.reconcile_autoconnect, targets)
                    if connected and on_connected is not None:
                        await asyncio.to_thread(on_connected, connected)
                except Exception:
                    pass
            while True:
                await asyncio.sleep(5)
                await asyncio.to_thread(self.poll)
                if fetch_targets is not None:
                    try:
                        targets = await asyncio.to_thread(fetch_targets)
                        connected = await asyncio.to_thread(self.reconcile_autoconnect, targets)
                        if connected and on_connected is not None:
                            await asyncio.to_thread(on_connected, connected)
                    except Exception:
                        pass
        finally:
            self.close()

    def close(self):
        with self.lock:
            sessions = list(self.sessions.values())
            self.sessions.clear()
            self.last_errors.clear()
            self._retry_after.clear()
            self._retry_backoff.clear()
        for session in sessions:
            session.client.close()


ssh_telemetry = SSHTelemetry()
