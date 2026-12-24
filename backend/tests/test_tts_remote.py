"""Remote BreezyVoice: per-GPU placement on a remote host and the worker's HTTP client."""
import httpx
import pytest

from app import db as app_db
from app import ssh_telemetry, tts_remote
from app.models import Node
from app.runtimes import ExecutionUncertain
from test_dkol_asr import register_asr
from test_scheduler import claim_job, client  # noqa: F401

SPEECH = '/api/v1/dkol/tts/speech'


def gpus(*used_mb):
    return [{'index': i, 'uuid': f'GPU-{i}', 'name': 'RTX 4090', 'memory_used_mb': used, 'memory_total_mb': 24564,
             'utilization': 0, 'temperature_c': 40} for i, used in enumerate(used_mb)]


def register_remote(client, monkeypatch):
    # The claim endpoint takes a remote host's GPUs from SSH telemetry, which tests do not run.
    monkeypatch.setattr(ssh_telemetry.ssh_telemetry, 'overlay', lambda node_id, metrics: metrics)
    register_asr(client, 'four-gpu', caps=('dkol:breezyvoice',), gpus=gpus(5000, 5000, 23800))
    with app_db.Session.begin() as db:
        node = db.get(Node, 'four-gpu')
        node.connection_host = '10.0.0.55'
        node.metrics = {**node.metrics, 'remote': True, 'ssh_online': True}


def test_remote_host_takes_one_speech_job_per_free_gpu(client, monkeypatch):
    register_remote(client, monkeypatch)
    for text in ('一', '二', '三'):
        assert client.post(SPEECH, json={'input': text}).status_code == 202
    first, second = claim_job(client, 'four-gpu'), claim_job(client, 'four-gpu')
    assert {first['assigned_gpu_index'], second['assigned_gpu_index']} == {0, 1}
    assert claim_job(client, 'four-gpu') is None  # The third card is full.


JOB = {'id': '11111111-1111-1111-1111-111111111111', 'assigned_gpu_index': 1, 'assigned_gpu_uuid': 'GPU-1',
       'parameters': {'task_type': 'dkol_tts', 'dkol_params': {'input': '測試', 'voice': 'default'}}}


def run(monkeypatch, handler):
    monkeypatch.setenv('GCC_TTS_HOSTS', 'four-gpu=http://tts.test')
    monkeypatch.setattr(tts_remote, '_client', lambda node, url, timeout: httpx.Client(
        base_url=url, transport=httpx.MockTransport(handler)))
    reports = []

    def report(**kw):
        reports.append(kw)
        return {'status': kw['status']}
    tts_remote.execute('four-gpu', JOB, report, lambda *a: {'artifact_id': 'a'})
    return reports


def handler_for(calls, *, state='done', delete_status=200):
    def handler(request):
        calls.append((request.method, request.url.path))
        if request.method == 'POST':
            return httpx.Response(202, json={'state': 'running'})
        if request.method == 'DELETE':
            return httpx.Response(delete_status, json={})
        if request.url.path.endswith('/audio'):
            return httpx.Response(200, content=b'wav')
        return httpx.Response(200, json={'state': state, 'error': 'boom'})
    return handler


def test_client_returns_audio_and_releases_the_worker(monkeypatch):
    calls = []
    reports = run(monkeypatch, handler_for(calls))
    assert reports[-1]['status'] == 'completed' and reports[-1]['result']['audio'] == {'artifact_id': 'a'}
    assert calls[-1][0] == 'DELETE'


def test_client_raises_on_worker_failure(monkeypatch):
    with pytest.raises(RuntimeError, match='boom'):
        run(monkeypatch, handler_for([], state='failed'))


def test_client_keeps_the_slot_when_stop_is_unconfirmed(monkeypatch):
    with pytest.raises(ExecutionUncertain):
        run(monkeypatch, handler_for([], delete_status=500))


@pytest.mark.parametrize('failure', ['refused', 'unreachable'])
def test_client_releases_the_slot_when_nothing_was_started(monkeypatch, failure):
    def handler(request):
        if failure == 'unreachable':
            raise httpx.ConnectError('down', request=request)
        return httpx.Response(503, json={})
    with pytest.raises(RuntimeError) as raised:
        run(monkeypatch, handler)
    assert not isinstance(raised.value, ExecutionUncertain)
