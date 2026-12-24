#!/usr/bin/env python3
"""BreezyVoice on a remote GPU host: one short-lived worker process per request, standard library only.

GCC's remote worker is the only client; it picks the GPU. Run as a systemd --user service whose
KillMode=control-group guarantees that no worker outlives this process.
"""
import hmac
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HOME = Path(os.environ.get('BV_HOME') or Path.home() / 'Project/BreezyVoice')
PYTHON = HOME / '.venv/bin/python'
WORKER = HOME / 'gcc_worker.py'
TOKEN = os.environ.get('GCC_TTS_TOKEN', '')
GPU = re.compile(r'^(\d{1,2}|GPU-[0-9a-fA-F-]{36})$')
jobs: dict[str, tuple[subprocess.Popen, Path]] = {}
lock = threading.Lock()


def ready() -> bool:
    return PYTHON.is_file() and WORKER.is_file() and any(HOME.glob('voices/*.wav'))


def start(job_id: str, gpu: str, params: dict):
    folder = Path(tempfile.mkdtemp(prefix='gcc-tts-'))
    request = folder / 'request.json'
    request.write_text(json.dumps({'params': params}, ensure_ascii=False))
    env = {k: v for k, v in os.environ.items() if k != 'GCC_TTS_TOKEN'}
    env.update(BV_HOME=str(HOME), PYTHONPATH=str(HOME), PYTHONUTF8='1', CUDA_DEVICE_ORDER='PCI_BUS_ID',
               CUDA_VISIBLE_DEVICES=gpu, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    if params.get('buffered'):
        env.update(BV_BUFFER_ALL='1', BV_MAX_PAUSE='0.14', BV_RETRIES='2')
    with (folder / 'log').open('wb') as log:
        proc = subprocess.Popen([str(PYTHON), str(WORKER), str(request)], cwd=HOME, env=env,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    jobs[job_id] = (proc, folder)


def stop(job_id: str):
    with lock:
        entry = jobs.get(job_id)
    if not entry:
        return
    proc, folder = entry
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=30)
    with lock:
        jobs.pop(job_id, None)
    shutil.rmtree(folder, ignore_errors=True)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status: int, body, content_type='application/json'):
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def authorized(self) -> bool:
        ok = bool(TOKEN) and hmac.compare_digest(self.headers.get('Authorization', ''), f'Bearer {TOKEN}')
        if not ok:
            self.reply(401, {'error': 'unauthorized'})
        return ok

    def parts(self) -> list[str]:
        return self.path.strip('/').split('/')

    def do_GET(self):
        if not self.authorized():
            return
        parts = self.parts()
        if parts == ['health']:
            return self.reply(200, {'ready': ready()})
        entry = jobs.get(parts[1]) if len(parts) in (2, 3) and parts[0] == 'jobs' else None
        if not entry:
            return self.reply(404, {'error': 'unknown job'})
        proc, folder = entry
        wav = folder / 'request.wav'
        if len(parts) == 3:
            if parts[2] != 'audio' or proc.poll() != 0 or not wav.is_file():
                return self.reply(409, {'error': 'audio not available'})
            return self.reply(200, wav.read_bytes(), 'audio/wav')
        code = proc.poll()
        if code is None:
            return self.reply(200, {'state': 'running'})
        if code == 0 and wav.is_file():
            return self.reply(200, {'state': 'done'})
        tail = (folder / 'log').read_text(errors='replace')[-600:]
        return self.reply(200, {'state': 'failed', 'error': f'exit {code}: {tail}'})

    def do_POST(self):
        if not self.authorized():
            return
        try:
            length = int(self.headers.get('Content-Length', 0))
            if self.parts() != ['jobs'] or not 0 < length <= 1_000_000:
                raise ValueError('bad request')
            body = json.loads(self.rfile.read(length))
            job_id, gpu, params = str(uuid.UUID(body['id'])), str(body['gpu']), body['params']
            if not GPU.match(gpu) or not isinstance(params, dict) or not isinstance(params.get('input'), str):
                raise ValueError('bad request')
        except (ValueError, KeyError, TypeError):
            return self.reply(400, {'error': 'bad request'})
        if not ready():
            return self.reply(503, {'error': 'BreezyVoice is unavailable'})
        with lock:
            if job_id in jobs:
                return self.reply(409, {'error': 'job exists'})
            start(job_id, gpu, params)
        self.reply(202, {'state': 'running'})

    def do_DELETE(self):
        """Returns only once the worker is gone, so GCC may release the slot."""
        if not self.authorized():
            return
        parts = self.parts()
        if len(parts) != 2 or parts[0] != 'jobs':
            return self.reply(404, {'error': 'unknown path'})
        stop(parts[1])
        self.reply(200, {'state': 'stopped'})


if __name__ == '__main__':
    if not TOKEN:
        raise SystemExit('GCC_TTS_TOKEN is required')
    ThreadingHTTPServer((os.environ.get('GCC_TTS_BIND', '127.0.0.1'), int(os.environ.get('GCC_TTS_PORT', '8791'))),
                        Handler).serve_forever()
