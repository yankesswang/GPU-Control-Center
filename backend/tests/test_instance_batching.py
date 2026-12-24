from app import db as app_db
from app.models import Job
from app.services import lmstudio_inventory

from test_scheduler import (  # noqa: F401 (ssh_gpus is a fixture)
    QWEN27, _instance, _register_instance_host, claim_job, client, complete_job, register_gpu_host, ssh_gpus, submit_llm,
)


def _oversized(client):
    """Every card holds a copy with a large context and one slot, as after a single very long request."""
    _register_instance_host(client, used_mb=22000, instances=[
        _instance('qwen3.8-27b', g, ctx=65536, slots=1, observed_mb=21000) for g in range(4)])


def test_oversized_instance_is_reloaded_with_more_slots_while_requests_wait(client, ssh_gpus):
    _oversized(client)
    for i in range(8):
        submit_llm(client, name=f'digest-{i}', model=QWEN27, max_tokens=400)
    first = claim_job(client, 'z890')
    config = first['scheduler_decision']['replica_load_config']
    assert config['resize'] is True and config['context_length'] <= 8192 and config['parallel_slots'] > 1
    assert first['scheduler_decision']['warm_hit'] is False
    with app_db.Session() as db:
        assert db.get(Job, first['id']).runtime_state['instance_config']['resize'] is True
    claimed = [first]
    while (job := claim_job(client, 'z890')) is not None:
        claimed.append(job)
    # One card reloads at a time; the others keep serving, and waiting requests join the reloading copy.
    assert [bool(c['scheduler_decision']['replica_load_config'].get('resize')) for c in claimed[1:4]] == [False] * 3
    assert len(claimed) > 4


def test_instance_keeps_its_context_without_a_backlog(client, ssh_gpus):
    _oversized(client)
    submit_llm(client, name='one', model=QWEN27, max_tokens=400)
    config = claim_job(client, 'z890')['scheduler_decision']['replica_load_config']
    assert 'resize' not in config and config['context_length'] == 65536


def test_small_requests_leave_the_largest_instance_to_drain_for_a_longer_one(client, ssh_gpus):
    # Only card 0 has room: the other three are full.
    _register_instance_host(client, used_mb=[22000, 24000, 24000, 24000],
                            instances=[_instance('qwen3.8-27b', 0, ctx=8192, slots=4, observed_mb=21000)])
    submit_llm(client, name='small-1', model=QWEN27, max_tokens=400)
    first = claim_job(client, 'z890')
    long = submit_llm(client, name='long', model=QWEN27, max_tokens=400, num_ctx=32768)
    submit_llm(client, name='small-2', model=QWEN27, max_tokens=400)
    # A free slot, but taking it would keep the instance busy and the long request waiting for ever.
    assert claim_job(client, 'z890') is None
    complete_job(client, first, duration_s=5)
    claimed = claim_job(client, 'z890')
    assert claimed['id'] == long['id']
    assert claimed['scheduler_decision']['replica_load_config']['context_length'] == 32768


class _Response:
    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


class _Client:
    def get(self, _path):
        return _Response({'models': [{'key': 'qwen3.8-27b', 'type': 'llm', 'loaded_instances': [
            {'id': 'qwen3.8-27b', 'config': {'context_length': 16384, 'parallel': 4}}]}]})


def test_lmstudio_parallel_setting_becomes_the_slot_cap():
    _, state = lmstudio_inventory(_Client())
    assert state['loaded_models'][0]['parallel_slots'] == 4


def test_lmstudio_batch_must_fit_the_shared_context(client):
    register_gpu_host(client, 'emily', models=[QWEN27], extra_metrics={'lmstudio': {
        'status': 'online', 'loaded_models': [{'name': 'qwen3.8-27b', 'parallel_slots': 4,
                                               'load_config': {'context_length': 16384}}]}})
    for i in range(3):
        submit_llm(client, name=f'short-{i}', model=QWEN27, max_tokens=400)
    shorts = [claim_job(client, 'emily') for _ in range(3)]
    assert all(shorts)
    # About 14k tokens: it fits the 16k context alone, not beside the three requests sharing it.
    long = submit_llm(client, name='long', model=QWEN27, prompt='字' * 14000, max_tokens=400)
    assert claim_job(client, 'emily') is None
    for job in shorts:
        complete_job(client, job, duration_s=5)
    assert claim_job(client, 'emily')['id'] == long['id']
