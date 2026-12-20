"""Lifecycle of the dedicated, local single-model mlx-lm child."""
import os
import subprocess
import time

import httpx

from .openai_runtimes import _build_catalog_spec, _build_runtime_info, mlx_inventory


class MlxManager:
    def __init__(self, executable: str, model: str):
        self.executable = executable
        self.model = model
        self.child = None
        self.ready = False

    def inventory(self, client):
        if self.ready and self.child is not None and self.child.poll() is None:
            return mlx_inventory(client, self.model)
        spec = _build_catalog_spec('mlx', self.model, None)
        spec['loaded'] = False
        info = _build_runtime_info('mlx', [])
        info['models'] = 1
        return [spec], info

    def unload(self):
        self.ready = False
        child = self.child
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=8)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        self.child = None

    def load(self, stop):
        if self.ready and self.child is not None and self.child.poll() is None:
            return
        self.unload()
        with httpx.Client(base_url='http://127.0.0.1:8235', trust_env=False, timeout=2) as client:
            try:
                client.get('/v1/models')
            except httpx.ConnectError:
                pass
            else:
                raise RuntimeError('MLX port 8235 already in use')
            self.child = subprocess.Popen([
                self.executable, '--host', '127.0.0.1', '--port', '8235',
                '--model', self.model, '--chat-template-args', '{"enable_thinking":false}',
            ], env={**os.environ, 'HF_HUB_OFFLINE': '1'})
            try:
                deadline = time.monotonic() + 90
                while not stop.wait(.25) and time.monotonic() < deadline:
                    if self.child.poll() is not None:
                        raise RuntimeError('MLX exited during startup. Check agent.log')
                    try:
                        mlx_inventory(client, self.model)
                    except httpx.TransportError:
                        continue
                    self.ready = True
                    return
                raise RuntimeError('MLX startup interrupted or timed out')
            finally:
                if not self.ready:
                    self.unload()
