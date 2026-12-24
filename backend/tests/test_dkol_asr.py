import io
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app import dkol_runtime as runner
from test_scheduler import AUTH, claim_job, client  # noqa: F401

ASR = 'dkol.asr:qwen3-asr-1.7b'
URL = 'https://example.com/episode.mp3'


def register_asr(client, node_id='asr-host', caps=(ASR,), gpus=None):
    spec = {'id': ASR, 'name': 'Qwen3-ASR 1.7B', 'runtime': 'dkol', 'runtime_model': 'qwen3-asr-1.7b', 'model_type': 'asr', 'capability': ASR}
    r = client.put(f'/api/agent/nodes/{node_id}', headers=AUTH, json={
        'name': node_id, 'mode': 'host', 'capabilities': list(caps), 'model_catalog': [spec],
        'metrics': {'simulated': False, 'cpu_percent': 0, 'ram_percent': 30.0, 'ram_available_gb': 32.0,
                    'gpus': gpus or [{'name': 'RTX 4090', 'memory_used_mb': 0, 'memory_total_mb': 24576,
                                      'utilization': 0, 'temperature_c': 35, 'power_w': 20}]}})
    assert r.status_code == 200, r.text


def submit(client, key='asr-1', **over):
    body = {'model': ASR, 'source_url': URL, 'language': 'auto', **over}
    return client.post('/api/v1/dkol/asr/transcribe', headers={'Idempotency-Key': key}, json=body)


# ---- endpoint -------------------------------------------------------------------------------

def test_asr_endpoint_creates_job_with_contract_parameters(client):
    register_asr(client)
    r = submit(client, language='zh-TW', name='Digital KOL 轉錄', source='digital_KOL', priority=3)
    assert r.status_code == 202, r.text
    data = r.json()
    assert data['reused'] is False and data['job_id'] == data['job']['id']
    job = data['job']
    assert job['model'] == ASR and job['priority'] == 3
    assert job['parameters'] == {'task_type': 'dkol_asr', 'dkol_task': 'asr.transcribe',
                                 'dkol_params': {'source_url': URL, 'language': 'zh-TW'},
                                 'sla_class': 'batch', 'vram_estimate_mb': 8000}
    assert submit(client, language='zh-TW').json()['job_id'] == data['job_id']  # idempotent replay


def test_asr_endpoint_503_without_capability(client):
    r = submit(client)
    assert r.status_code == 503
    assert r.json()['code'] == 'dkol_capability_unavailable'
    register_asr(client, 'image-only', caps=('dkol:minimax',))
    assert submit(client, key='asr-2').status_code == 503
    assert client.get('/api/jobs').json() == []


@pytest.mark.parametrize('over', [
    {'model': 'dkol.asr:other'},
    {'source_url': 'ftp://example.com/a.mp3'},
    {'source_url': 'file:///etc/passwd'},
    {'source_url': 'not a url'},
    {'source_url': 'https://example.com/' + 'a' * 2048},
    {'source_url': ''},
    {'language': 'English'},
    {'language': 'ZH'},
    {'language': 'zh_TW'},
    {'priority': 11},
])
def test_asr_endpoint_rejects_invalid_requests(client, over):
    register_asr(client)
    assert submit(client, **over).status_code == 422


@pytest.mark.parametrize('lang', ['auto', 'en', 'zh', 'yue', 'zh-TW', 'pt-BR', 'zh-Hant'])
def test_asr_endpoint_accepts_valid_languages(client, lang):
    register_asr(client)
    assert submit(client, language=lang).status_code == 202


def test_asr_result_transcript_visible_via_jobs_endpoint(client):
    register_asr(client)
    job_id = submit(client).json()['job_id']
    job = claim_job(client, 'asr-host')
    assert job['id'] == job_id
    transcript = {'segments': [{'text': 'hi', 'start': 0.0, 'end': 1.0}], 'engine': 'qwen3_asr'}
    r = client.post(f'/api/agent/jobs/{job_id}/report', headers=AUTH, json={
        'node_id': 'asr-host', 'attempt_id': job['attempt_id'], 'status': 'completed', 'progress': 100,
        'result': {'runtime': 'dkol', 'simulated': False, 'transcript': transcript}})
    assert r.status_code == 200, r.text
    visible = client.get(f'/api/v1/jobs/{job_id}').json()
    assert visible['status'] == 'completed'
    assert visible['result']['transcript'] == transcript


# ---- placement ------------------------------------------------------------------------------

def test_asr_job_waits_for_a_gpu_with_enough_free_vram(client):
    gpus = [
        {'index': 0, 'uuid': 'GPU-first', 'name': 'RTX 4090', 'memory_used_mb': 20000,
         'memory_total_mb': 24576, 'utilization': 0, 'temperature_c': 40},
        {'index': 1, 'uuid': 'GPU-second', 'name': 'RTX 4090', 'memory_used_mb': 20000,
         'memory_total_mb': 24576, 'utilization': 0, 'temperature_c': 40},
    ]

    def heartbeat():
        register_asr(client, 'dual', gpus=gpus)

    heartbeat()
    job_id = submit(client).json()['job_id']
    assert claim_job(client, 'dual') is None  # 4.5 GB free < 8000 MB estimate
    assert client.get(f'/api/v1/jobs/{job_id}').json()['status'] == 'queued'
    gpus[1]['memory_used_mb'] = 4000
    heartbeat()
    job = claim_job(client, 'dual')
    assert job['id'] == job_id and job['assigned_gpu_index'] == 1


def test_asr_job_prefers_the_gpu_with_more_free_vram_and_holds_the_slot(client):
    gpus = [
        {'index': 0, 'uuid': 'GPU-first', 'name': 'RTX 4090', 'memory_used_mb': 12000,
         'memory_total_mb': 24576, 'utilization': 0, 'temperature_c': 40},
        {'index': 1, 'uuid': 'GPU-second', 'name': 'RTX 4090', 'memory_used_mb': 1000,
         'memory_total_mb': 24576, 'utilization': 0, 'temperature_c': 40},
    ]
    register_asr(client, 'dual', gpus=gpus)
    submit(client)
    job = claim_job(client, 'dual')
    assert job['assigned_gpu_index'] == 1
    submit(client, key='asr-2', source_url='https://example.com/b.mp3')
    second = claim_job(client, 'dual')
    assert second is not None and second['assigned_gpu_index'] == 0


# ---- runtime dispatch -----------------------------------------------------------------------

def make_proc(events, written):
    stream = io.StringIO(''.join(json.dumps(e) + '\n' for e in events))
    return SimpleNamespace(stdout=stream, returncode=0, poll=lambda: 0)


def run_execute(monkeypatch, tmp_path, job, events, caps):
    written = {}
    proc = make_proc(events, written)

    def popen(cmd, **kw):
        written['cmd'] = cmd
        written['payload'] = json.loads(open(cmd[-1]).read())
        written['env'] = kw['env']
        return proc
    monkeypatch.setattr(runner, 'inventory', lambda: {'capabilities': caps, 'data_root': str(tmp_path)})
    monkeypatch.setattr(runner.subprocess, 'Popen', popen)
    monkeypatch.setattr(runner, 'stop_execution', lambda p, u: None)
    reports, uploads = [], []

    def report(**kw):
        reports.append(kw)
        return {'status': kw['status']}
    runner.execute(job, report, lambda *a: uploads.append(a) or {'artifact_id': 'a'})
    return written, reports, uploads


def test_execute_dispatches_dkol_asr(tmp_path, monkeypatch):
    transcript = {'segments': [], 'engine': 'qwen3_asr'}
    job = {'id': str(uuid4()), 'model': ASR, 'assigned_gpu_uuid': 'GPU-abc',
           'parameters': {'task_type': 'dkol_asr', 'dkol_task': 'asr.transcribe',
                          'dkol_params': {'source_url': URL, 'language': 'auto'}}}
    written, reports, uploads = run_execute(monkeypatch, tmp_path, job, [
        {'type': 'progress', 'progress': .4, 'message': '轉錄 40%'},
        {'type': 'result', 'result': {'transcript': transcript}}], [ASR])
    assert written['payload'] == {'task': 'asr.transcribe', 'capability': ASR,
                                  'params': {'source_url': URL, 'language': 'auto'}}
    assert written['env']['CUDA_VISIBLE_DEVICES'] == 'GPU-abc'
    assert written['env']['DKOL_GCC_JOB_ID'] == job['id']
    assert uploads == []
    assert any('轉錄' in (r.get('message') or '') for r in reports)
    assert not any('生圖' in (r.get('message') or '') + str(r.get('runtime_state', '')) for r in reports)
    assert any((r.get('runtime_state') or {}).get('phase') == 'transcribing' for r in reports)
    final = reports[-1]
    assert final['status'] == 'completed' and final['progress'] == 100
    assert final['result']['transcript'] == transcript and final['result']['simulated'] is False


def test_execute_asr_requires_capability_and_transcript(tmp_path, monkeypatch):
    job = {'id': str(uuid4()), 'model': ASR,
           'parameters': {'task_type': 'dkol_asr', 'dkol_params': {'source_url': URL, 'language': 'auto'}}}
    with pytest.raises(RuntimeError, match='ASR'):
        run_execute(monkeypatch, tmp_path, job, [], ['dkol:minimax'])
    with pytest.raises(RuntimeError, match='transcript'):
        run_execute(monkeypatch, tmp_path, job, [{'type': 'result', 'result': {}}], [ASR])


def test_execute_image_payload_is_unchanged(tmp_path, monkeypatch):
    (tmp_path / 'image.png').write_bytes(b'png')
    job = {'id': str(uuid4()), 'model': 'dkol:minimax', 'parameters': {
        'task_type': 'dkol_image', 'dkol_params': {'prompt': 'portrait'}, 'reference_image': 'abc'}}
    written, reports, uploads = run_execute(monkeypatch, tmp_path, job, [
        {'type': 'result', 'result': {'images': [{'path': 'image.png'}], 'seconds': 1}}], ['dkol:minimax'])
    assert written['payload'] == {'params': {'prompt': 'portrait'}, 'reference_image': 'abc'}
    assert uploads and reports[-1]['status'] == 'completed' and 'images' in reports[-1]['result']
    assert any('生圖' in (r.get('message') or '') for r in reports)


def test_missing_task_type_defaults_to_image_and_unknown_is_rejected():
    assert runner.task_type({'parameters': {}}) == 'dkol_image'
    with pytest.raises(RuntimeError):
        runner.task_type({'parameters': {'task_type': 'bogus'}})


@pytest.mark.parametrize('kind, model, expected', [
    ('dkol_image', 'dkol:minimax', runner.IMAGE_TIMEOUT_S),
    ('dkol_asr', ASR, runner.ASR_TIMEOUT_S),
])
def test_timeout_depends_on_task_type(tmp_path, monkeypatch, kind, model, expected):
    assert runner.IMAGE_TIMEOUT_S == 1850 and runner.ASR_TIMEOUT_S == 4 * 3600
    clock = {'t': 0.0}
    def tick():
        clock['t'] += 600  # every clock read advances the fake time
        return clock['t']
    monkeypatch.setattr(runner, 'time', SimpleNamespace(monotonic=tick))
    monkeypatch.setattr(runner, 'inventory', lambda: {'capabilities': [model], 'data_root': str(tmp_path)})
    proc = SimpleNamespace(stdout=io.StringIO(''), returncode=None, poll=lambda: None)
    monkeypatch.setattr(runner.subprocess, 'Popen', lambda *a, **kw: proc)
    monkeypatch.setattr(runner, 'stop_execution', lambda p, u: None)
    reports = []

    def report(**kw):
        reports.append(kw)
        return {'status': 'running'}
    job = {'id': str(uuid4()), 'model': model, 'parameters': {
        'task_type': kind, 'dkol_params': {'source_url': URL, 'language': 'auto'} if kind == 'dkol_asr' else {'prompt': 'x'}}}
    with pytest.raises(RuntimeError, match=str(expected)):
        runner.execute(job, report, lambda *a: {})
    # Image gives up after ~1850 fake seconds; ASR keeps running until the 4 h limit.
    assert (clock['t'] < 6000) if kind == 'dkol_image' else (clock['t'] > 14400)


def test_breezyvoice_api_claim(client, tmp_path, monkeypatch):
    url = "/api/v1/dkol/tts/speech"
    assert client.post(url, json={"input": "測試"}).status_code == 503
    register_asr(client, caps=("dkol:breezyvoice",))
    assert client.post(url, json={"input": "測試", "speed": -1}).status_code == 422
    response = client.post(url, json={"input": "測試", "voice": "f3"})
    assert response.status_code == 202, response.text
    leased = claim_job(client, "asr-host")
    assert leased["parameters"]["task_type"] == "dkol_tts"
    assert leased["assigned_gpu_index"] == 0
    import base64
    import wave
    monkeypatch.setenv("GCC_ARTIFACTS_DIR", str(tmp_path))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setparams((1, 2, 24000, 0, "NONE", ""))
        out.writeframes(b"abcd")
    upload = {"node_id": "asr-host", "attempt_id": leased["attempt_id"],
              "filename": "speech.wav", "mime_type": "audio/wav"}
    path = "/api/agent/jobs/" + leased["id"] + "/artifacts"
    for raw, expected in [(b"invalid", 422), (buf.getvalue(), 201)]:
        res = client.post(path, headers=AUTH, json={**upload, "data_base64": base64.b64encode(raw).decode()})
        assert res.status_code == expected, res.text
    assert client.get(res.json()["api_url"]).content == buf.getvalue()
