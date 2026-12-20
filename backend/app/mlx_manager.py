"""Lifecycle of the dedicated, local single-model mlx-lm child."""
import os
import subprocess
import threading
import time

import httpx

from .openai_runtimes import _build_catalog_spec, _build_runtime_info, mlx_inventory

_MLX_ENV_WHITELIST = (
    'PATH',
    'HOME',
    'USER',
    'LOGNAME',
    'SHELL',
    'TMPDIR',
    'TEMP',
    'TMP',
    'LANG',
    'LC_ALL',
    'LC_CTYPE',
    'SSL_CERT_FILE',
    'SSL_CERT_DIR',
    'REQUESTS_CA_BUNDLE',
    'CURL_CA_BUNDLE',
    'HF_HOME',
    'HF_HUB_CACHE',
    'HUGGINGFACE_HUB_CACHE',
    'HF_ENDPOINT',
    'MLX_METAL_DEBUG',
    'PYTHONUTF8',
    'VIRTUAL_ENV',
)


def _mlx_child_env() -> dict[str, str]:
    env = {k: os.environ[k] for k in _MLX_ENV_WHITELIST if k in os.environ}
    env['HF_HUB_OFFLINE'] = '1'
    return env


def resolve_mlx_port(port: int | None = None) -> int:
    if port is not None:
        if not (1 <= int(port) <= 65535):
            raise ValueError('MLX port must be between 1 and 65535')
        return int(port)
    raw = os.getenv('GCC_MLX_PORT', '8235').strip()
    if not raw:
        return 8235
    try:
        parsed = int(raw)
    except ValueError as exc:
        raise ValueError(f'Invalid GCC_MLX_PORT: {raw!r}') from exc
    if not (1 <= parsed <= 65535):
        raise ValueError(f'Invalid GCC_MLX_PORT: {parsed}')
    return parsed


class MlxManager:
    def __init__(self, executable: str, model: str, port: int | None = None):
        self.executable = executable
        self.model = model
        self.port = resolve_mlx_port(port)
        self.child = None
        self.ready = False
        self._lock = threading.RLock()
        self._load_gen = 0

    @staticmethod
    def _terminate_child(child) -> None:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=8)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()

    def inventory(self, client):
        with self._lock:
            running = bool(self.ready and self.child is not None and self.child.poll() is None)
        if running:
            return mlx_inventory(client, self.model)
        spec = _build_catalog_spec('mlx', self.model, None)
        spec['loaded'] = False
        info = _build_runtime_info('mlx', [])
        info['models'] = 1
        return [spec], info

    def unload(self):
        with self._lock:
            self._load_gen += 1
            self.ready = False
            child = self.child
            self.child = None
        self._terminate_child(child)

    def load(self, stop):
        with self._lock:
            if self.ready and self.child is not None and self.child.poll() is None:
                return
        self.unload()
        base_url = f'http://127.0.0.1:{self.port}'
        with httpx.Client(base_url=base_url, trust_env=False, timeout=2) as client:
            try:
                client.get('/v1/models')
            except httpx.ConnectError:
                pass
            else:
                raise RuntimeError(f'MLX port {self.port} already in use')
            popen_kwargs = {'start_new_session': True} if os.name != 'nt' else {}
            proc = subprocess.Popen(
                [
                    self.executable, '--host', '127.0.0.1', '--port', str(self.port),
                    '--model', self.model, '--chat-template-args', '{"enable_thinking":false}',
                ],
                env=_mlx_child_env(),
                **popen_kwargs,
            )
            with self._lock:
                self._load_gen += 1
                my_gen = self._load_gen
                self.child = proc
                self.ready = False
            try:
                deadline = time.monotonic() + 90
                while not stop.wait(.25) and time.monotonic() < deadline:
                    with self._lock:
                        if self._load_gen != my_gen or self.child is not proc:
                            raise RuntimeError('MLX startup interrupted')
                        rc = proc.poll()
                    if rc is not None:
                        raise RuntimeError('MLX exited during startup. Check agent.log')
                    try:
                        mlx_inventory(client, self.model)
                    except (httpx.TransportError, ValueError):
                        continue
                    except httpx.HTTPStatusError as exc:
                        if exc.response.status_code in (404, 500, 502, 503, 504):
                            continue
                        raise
                    with self._lock:
                        if self._load_gen != my_gen or self.child is not proc:
                            raise RuntimeError('MLX startup interrupted')
                        self.ready = True
                        return
                raise RuntimeError('MLX startup interrupted or timed out')
            finally:
                with self._lock:
                    should_cleanup = (not self.ready) and (self.child is proc)
                if should_cleanup:
                    self.unload()
