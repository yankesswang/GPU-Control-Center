"""Model-load failover: a model that cannot load on one host/runtime is retried elsewhere before failing."""
import pytest

from app import load_failover
from test_scheduler import (  # noqa: F401  (fixture re-export)
    AUTH,
    claim_job,
    client,
    complete_job,
    register_gpu_host,
    submit_llm,
)

LM = 'lmstudio:qwen3.8-27b'
LLAMA = 'llamacpp:qwen3.8-27b'
LOAD_ERROR = '推論服務回應錯誤（HTTP 400）：Failed to load model "qwen3.8-27b". Error: Failed to load model'


@pytest.fixture(autouse=True)
def _reset_blocks():
    load_failover.clear_blocks()
    yield
    load_failover.clear_blocks()


def _fail_load(client, leased, message=LOAD_ERROR):
    res = client.post(f"/api/agent/jobs/{leased['id']}/report", headers=AUTH, json={
        'node_id': leased['node_id'], 'attempt_id': leased['attempt_id'], 'status': 'failed', 'progress': 0,
        'message': message,
    })
    assert res.status_code == 200, res.text
    return res.json()


def _job(client, job_id):
    return client.get(f'/api/jobs/{job_id}').json()


def test_load_failure_patterns():
    assert load_failover.is_model_load_failure(LOAD_ERROR)
    assert load_failover.is_model_load_failure("error loading model architecture: unknown model architecture: 'qwen35'")
    assert load_failover.is_model_load_failure('LM Studio 載入模型失敗：Model load error')
    assert not load_failover.is_model_load_failure('context length exceeded: 9000 > 8192')
    assert not load_failover.is_model_load_failure(None)


def test_load_failure_requeues_to_another_host(client):
    register_gpu_host(client, 'host-a', models=[LM], warm_models=[LM])
    register_gpu_host(client, 'host-b', models=[LM])
    job = submit_llm(client, model=LM)
    leased = claim_job(client, 'host-a')
    assert leased['id'] == job['id']

    ack = _fail_load(client, leased)
    assert ack == {'status': 'queued', 'terminal': False}
    row = _job(client, job['id'])
    assert row['status'] == 'queued' and row['error'] is None

    # The failed host is excluded; the other host picks it up and finishes it.
    assert claim_job(client, 'host-a') is None
    retry = claim_job(client, 'host-b')
    assert retry['id'] == job['id']
    complete_job(client, retry)
    assert _job(client, job['id'])['status'] == 'completed'


def test_load_failure_switches_runtime_on_the_same_host(client):
    register_gpu_host(client, 'host-a', models=[LM, LLAMA])
    job = submit_llm(client, model=LM)
    leased = claim_job(client, 'host-a')
    assert leased['model'] == LM

    _fail_load(client, leased)
    retry = claim_job(client, 'host-a')
    assert retry['id'] == job['id'] and retry['model'] == LLAMA


def test_fails_only_after_every_candidate_failed(client):
    register_gpu_host(client, 'host-a', models=[LM])
    register_gpu_host(client, 'host-b', models=[LM])
    job = submit_llm(client, model=LM)
    first = claim_job(client, 'host-a') or claim_job(client, 'host-b')
    _fail_load(client, first)
    other = 'host-b' if first['node_id'] == 'host-a' else 'host-a'
    second = claim_job(client, other)
    assert second['id'] == job['id']

    ack = _fail_load(client, second)
    assert ack['terminal'] is True
    row = _job(client, job['id'])
    assert row['status'] == 'failed'
    assert '所有可用主機' in row['error'] and 'host-a' in row['error'] and 'host-b' in row['error']
    assert row['runtime_state']['error_code'] == 'model_load_failed'


def test_failed_pair_is_blocked_for_other_jobs_until_it_succeeds(client):
    register_gpu_host(client, 'host-a', models=[LM])
    register_gpu_host(client, 'host-b', models=[LM])
    first = submit_llm(client, model=LM, name='first')
    leased = claim_job(client, 'host-a')
    assert leased['id'] == first['id']
    _fail_load(client, leased)
    complete_job(client, claim_job(client, 'host-b'))
    assert _job(client, first['id'])['status'] == 'completed'

    # Another job never had host-a fail on it, but the broken pair is blocked for everyone.
    second = submit_llm(client, model=LM, name='second')
    assert claim_job(client, 'host-a') is None
    assert claim_job(client, 'host-b')['id'] == second['id']

    load_failover.unblock('host-a', LM)
    third = submit_llm(client, model=LM, name='third')
    assert claim_job(client, 'host-a')['id'] == third['id']


def test_ordinary_failure_is_not_failed_over(client):
    register_gpu_host(client, 'host-a', models=[LM])
    register_gpu_host(client, 'host-b', models=[LM])
    submit_llm(client, model=LM)
    leased = claim_job(client, 'host-a')
    ack = _fail_load(client, leased, message='CUDA error: an illegal memory access was encountered')
    assert ack['terminal'] is True
    assert _job(client, leased['id'])['status'] == 'failed'
