"""Native macOS credentials. Only the opt-in flag is stored in node metrics."""
import asyncio
import json
import sys
import threading
import time

from fastapi import HTTPException

from . import ssh_runtime

SERVICE = 'GPU Control Center SSH'
MAX_TRACKED_TASKS = 256
_state_lock = threading.RLock()
_host_locks: dict[str, threading.RLock] = {}
_paused: dict[str, str] = {}
_retry: dict[str, tuple[float, float]] = {}
_tasks: dict[str, asyncio.Task] = {}


def lock(host: str) -> threading.RLock:
    with _state_lock:
        rlock = _host_locks.get(host)
        if rlock is None:
            rlock = threading.RLock()
            _host_locks[host] = rlock
        return rlock


def keychain():
    if sys.platform != 'darwin':
        raise HTTPException(501, '此控制台未設定系統鑰匙圈。')
    from keyring.backends.macOS import Keyring
    return Keyring()


def store(host, body):
    value = json.dumps(dict(ip=host, username=body.username, fingerprint=body.fingerprint,
                            password=body.password.get_secret_value()))
    try:
        keychain().set_password(SERVICE, host, value)
    except Exception:
        raise HTTPException(503, '無法寫入 macOS 鑰匙圈，請確認已解鎖。') from None
    reset(host)


def read(host):
    from .ssh_setup import Login
    try:
        value = keychain().get_password(SERVICE, host)
        if value:
            body = Login.model_validate_json(value)
            if str(body.ip) == host:
                return body
    except Exception:
        raise HTTPException(503, '無法讀取 macOS 鑰匙圈，請確認已解鎖。') from None
    raise HTTPException(404, '未找到已儲存的 SSH 登入，請重新輸入。')


def reset(host):
    with _state_lock:
        _paused.pop(host, None)
        _retry.pop(host, None)


def forget(host):
    try:
        vault = keychain()
        if vault.get_password(SERVICE, host) is not None:
            vault.delete_password(SERVICE, host)
    except Exception:
        raise HTTPException(503, '無法刪除鑰匙圈項目，請確認已解鎖。') from None
    reset(host)
    ssh_runtime.disconnect(host)


def reconnect(host):
    from .ssh_setup import resume_saved, remembered, record_hardware_error
    with lock(host):
        with _state_lock:
            is_paused = host in _paused
        if is_paused or ssh_runtime.persistent(host) or not remembered(host):
            return
        try:
            resume_saved(host, None)
        except HTTPException as exc:
            if exc.status_code in (403, 404, 409, 503):
                with _state_lock:
                    _paused[host] = exc.detail
                try:
                    record_hardware_error(host, exc.detail)
                except Exception:
                    pass
                return
        except Exception:
            pass
        else:
            reset(host)
            return
        with _state_lock:
            delay = min(120, 2 * _retry.get(host, (0, 3))[1])
            _retry[host] = (time.monotonic() + delay, delay)


async def poll_hardware(host):
    from .ssh_setup import refresh_hardware, record_hardware_error
    import logging
    try:
        await asyncio.to_thread(refresh_hardware, host)
    except Exception as exc:
        logging.getLogger(__name__).warning('SSH hardware refresh failed: %s', type(exc).__name__)
        detail = getattr(exc, 'detail', None) or str(exc) or type(exc).__name__
        try:
            await asyncio.to_thread(record_hardware_error, host, detail)
        except Exception:
            pass
        await asyncio.sleep(15)
    else:
        await asyncio.sleep(4)


def _prune_tasks_locked() -> None:
    done = [h for h, task in _tasks.items() if task.done()]
    for h in done:
        _tasks.pop(h, None)


def schedule(node):
    host = node.connection_host
    if not host:
        return
    with _state_lock:
        _prune_tasks_locked()
        existing = _tasks.get(host)
        if existing is not None and not existing.done():
            return
        if host not in _tasks and len(_tasks) >= MAX_TRACKED_TASKS:
            return
        if node.metrics.get('ssh_inventory') and ssh_runtime.active_transport(host):
            _tasks[host] = asyncio.create_task(poll_hardware(host))
            return
        if not node.metrics.get('ssh_remembered') or host in _paused or ssh_runtime.persistent(host):
            return
        if time.monotonic() < _retry.get(host, (0, 0))[0]:
            return
        _tasks[host] = asyncio.create_task(asyncio.to_thread(reconnect, host))


def status(host):
    with _state_lock:
        err = _paused.get(host)
    return {'available': sys.platform == 'darwin', 'connected': ssh_runtime.persistent(host),
            'error': err}
