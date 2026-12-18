"""Local embedding jobs fall back to a GCC-managed llama-server (local_runtime.embed_direct_llama)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from app import local_runtime


class _Handler(BaseHTTPRequestHandler):
    requests: list[dict] = []

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        _Handler.requests.append({'path': self.path, 'body': body})
        inputs = body['input'] if isinstance(body['input'], list) else [body['input']]
        out = {'object': 'list', 'data': [{'object': 'embedding', 'index': i, 'embedding': [0.1, 0.2]}
                                          for i, _ in enumerate(inputs)],
               'usage': {'prompt_tokens': 3, 'total_tokens': 3}}
        raw = json.dumps(out).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    _Handler.requests = []
    httpd = HTTPServer(('127.0.0.1', 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd.server_address[1]
    httpd.shutdown()


class _Inst:
    def __init__(self, port):
        self.port = port
        self.temporary = False


class _Manager:
    """Just the surface embed_direct_llama uses."""

    def __init__(self, port, loaded):
        self.port = port
        self.loaded = loaded
        self.load_calls = []
        self.released = 0

    def acquire(self, model):
        return _Inst(self.port) if self.loaded else None

    def load(self, model, model_info, **kwargs):
        self.load_calls.append((model, kwargs))
        self.loaded = True
        return _Inst(self.port)

    def release(self, inst):
        self.released += 1

    def unload_instance_if_idle(self, inst):
        raise AssertionError('embedding instances stay loaded')


def _job():
    return {'id': 'j1', 'model': 'lmstudio:text-embedding-qwen3-embedding-0.6b',
            'parameters': {'task_type': 'embedding', 'input': ['hello']}}


def _reporter():
    events = []

    def report(**kw):
        events.append(kw)
        return {'status': 'running'}
    return report, events


def test_uses_resident_instance_without_loading(server):
    mgr = _Manager(server, loaded=True)
    report, events = _reporter()
    local_runtime.embed_direct_llama(mgr, {}, _job(), report)
    assert mgr.load_calls == []
    assert _Handler.requests[0]['path'] == '/v1/embeddings'
    assert events[-1]['status'] == 'completed'
    assert mgr.released == 1


def test_loads_on_demand_with_room_for_a_resume(server):
    mgr = _Manager(server, loaded=False)
    report, events = _reporter()
    info = {'text-embedding-qwen3-embedding-0.6b': {'path': '/m.gguf', 'size_bytes': 1}}
    local_runtime.embed_direct_llama(mgr, info, _job(), report, available_gpu_indices=[0, 1])
    (model, kwargs), = mgr.load_calls
    assert model == 'text-embedding-qwen3-embedding-0.6b'
    assert kwargs['load_config']['context_length'] >= 8192
    assert kwargs['temporary'] is False and kwargs['acquire'] is True
    assert events[-1]['status'] == 'completed'


def test_unknown_model_fails_clearly(server, monkeypatch):
    monkeypatch.setattr(local_runtime, 'discover_disk_lmstudio_models', lambda: ({}, {}, {}))
    mgr = _Manager(server, loaded=False)
    report, _ = _reporter()
    with pytest.raises(RuntimeError, match='找不到'):
        local_runtime.embed_direct_llama(mgr, {}, _job(), report)
