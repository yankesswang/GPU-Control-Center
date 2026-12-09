"""Recovery worker must re-check runtime idleness before touching model state."""
from types import SimpleNamespace

import httpx
import pytest

from app import resource_recovery as recovery
from app.runtimes import ExecutionUncertain


@pytest.fixture
def setup(monkeypatch):
    calls = []
    state = {'queue': {'queue_running': [], 'queue_pending': []},
             'slots': [{'is_processing': False}], 'lose_response': False}
    def handler(request):
        calls.append((request.method, request.url.path))
        if request.url.path == '/queue':
            return httpx.Response(200, json=state['queue'])
        if request.url.path == '/slots':
            return httpx.Response(200, json=state['slots'])
        if request.url.path == '/free' and state['lose_response']:
            raise httpx.ReadTimeout('response lost', request=request)
        return httpx.Response(200, json={})
    client_type = httpx.Client
    monkeypatch.setattr(recovery.httpx, 'Client', lambda **kwargs:
        client_type(**kwargs, transport=httpx.MockTransport(handler)))
    instance = SimpleNamespace(port=12345)
    unloaded = []
    manager = SimpleNamespace(get_instance=lambda name: instance if name == 'owned' else None,
                              unload=unloaded.append)
    reports = []
    def report(**kwargs):
        reports.append(kwargs)
        return {'status': 'running'}
    def execute(model='comfyui:*', metrics=None, remote=False):
        recovery.execute_resource_recovery(
            {'model': model, 'parameters': {'model_action': 'unload', 'resource_recovery': True}},
            report, manager=manager, comfyui_url='http://127.0.0.1:8188',
            collect_metrics=lambda: metrics if metrics is not None else {'gpus': [{'utilization': 10}]},
            remote=remote)
    return state, calls, unloaded, reports, execute


def test_releases_idle_comfyui_cache(setup):
    state, calls, unloaded, reports, execute = setup
    execute()
    assert calls == [('GET', '/queue'), ('POST', '/free')]
    assert reports[-1]['result']['awaiting_fresh_telemetry'] is True
    assert reports[-1]['status'] == 'completed'
    assert unloaded == []


@pytest.mark.parametrize('queue', [
    {'queue_running': [[1]], 'queue_pending': []},
    {'queue_running': [], 'queue_pending': [[1]]},
    {}, {'queue_running': None, 'queue_pending': []},
])
def test_never_clears_busy_or_unknown_comfyui(setup, queue):
    state, calls, _, _, execute = setup
    state['queue'] = queue
    with pytest.raises(RuntimeError):
        execute()
    assert ('POST', '/free') not in calls


@pytest.mark.parametrize('metrics', [{'gpus': []}, {'gpus': [{'utilization': 100}]},
                                    {'gpus': [{'utilization': None}]}])
def test_fresh_hardware_check_rejects_new_activity_or_missing_data(setup, metrics):
    _, calls, _, _, execute = setup
    with pytest.raises(RuntimeError):
        execute(metrics=metrics)
    assert not calls


def test_releases_only_owned_idle_managed_instance(setup):
    _, calls, unloaded, reports, execute = setup
    execute('lmstudio:owned')
    assert calls == [('GET', '/slots')]
    assert unloaded == ['owned']
    assert reports[-1]['status'] == 'completed'


@pytest.mark.parametrize('slots', [[], {}, [{'is_processing': True}], [{}]])
def test_busy_or_unknown_managed_slots_are_preserved(setup, slots):
    state, _, unloaded, _, execute = setup
    state['slots'] = slots
    with pytest.raises(RuntimeError):
        execute('lmstudio:owned')
    assert unloaded == []


def test_unowned_and_unsupported_models_are_never_unloaded(setup):
    _, _, unloaded, _, execute = setup
    for model in ('lmstudio:external', 'ollama:external', 'vllm:external'):
        with pytest.raises(RuntimeError):
            execute(model)
    assert unloaded == []


def test_lost_release_response_preserves_uncertain_host_slot(setup):
    state, _, _, reports, execute = setup
    state['lose_response'] = True
    with pytest.raises(ExecutionUncertain):
        execute()
    assert not any(r['status'] == 'completed' for r in reports)


def test_remote_recovery_is_not_supported(setup):
    _, calls, _, _, execute = setup
    with pytest.raises(RuntimeError):
        execute(remote=True)
    assert not calls


def test_unreadable_idle_state_fails_without_holding_uncertain_slot(monkeypatch):
    def timeout(request):
        raise httpx.ReadTimeout('no response', request=request)
    with httpx.Client(base_url='http://runtime.test', transport=httpx.MockTransport(timeout)) as client:
        with pytest.raises(RuntimeError, match='nothing unloaded'):
            recovery._read_idle_state(client, '/queue')


@pytest.mark.parametrize('url,local', [
    ('http://127.0.0.1:8188', True), ('http://localhost:8188', True),
    ('http://[::1]:8188', True), ('http://192.168.1.10:8188', False),
    ('http://remote.example', False), ('file:///tmp/test', False), ('http://[', False),
])
def test_automatic_cache_recovery_requires_loopback_service(url, local):
    assert recovery.is_local_runtime_url(url) is local
