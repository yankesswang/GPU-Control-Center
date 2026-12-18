"""Preferred-runtime autostart: settings API, heartbeat hand-off, remote planning and commands."""
from datetime import datetime, timedelta, timezone

import pytest

from app import runtime_autostart as ra
from tests.test_control import AUTH, client, register_host  # noqa: F401  (fixture re-export)


def test_runtime_settings_patch_and_heartbeat_returns_them(client):
    register_host(client)
    node = client.get('/api/nodes').json()[0]
    assert node['runtime_autostart'] is True
    res = client.patch('/api/nodes/host/runtime-settings', json={'default_runtime': 'ollama', 'runtime_autostart': False})
    assert res.status_code == 200, res.text
    assert res.json()['default_runtime'] == 'ollama'
    assert res.json()['runtime_autostart'] is False
    beat = client.put('/api/agent/nodes/host', headers=AUTH, json={'name': 'host', 'mode': 'host', 'metrics': {}})
    assert beat.json()['settings'] == {'default_runtime': 'ollama', 'runtime_autostart': False}
    # Partial update keeps the other field.
    res = client.patch('/api/nodes/host/runtime-settings', json={'runtime_autostart': True})
    assert res.json()['default_runtime'] == 'ollama' and res.json()['runtime_autostart'] is True
    assert client.patch('/api/nodes/host/runtime-settings', json={'default_runtime': 'comfyui'}).status_code == 422


def test_runtime_is_up_ignores_direct_llama_fallback():
    assert ra.runtime_is_up('lmstudio', {'lmstudio': {'status': 'online', 'backend': 'lmstudio_app'}})
    assert not ra.runtime_is_up('lmstudio', {'lmstudio': {'status': 'online', 'backend': 'direct_llama'}})
    assert ra.runtime_is_up('ollama', {'ollama': {'status': 'online'}})
    assert not ra.runtime_is_up('ollama', {'ollama': {'status': 'offline'}})
    assert not ra.runtime_is_up('ollama', {})


def _remote(**overrides):
    node = {
        'id': 'emily-pc', 'connection_host': '10.8.22.92', 'connection_services': {'lmstudio': 'http://10.8.22.92:1234'},
        'default_runtime': 'lmstudio', 'runtime_autostart': True, 'maintenance': False,
        'metrics': {'lmstudio': {'status': 'offline'}}, 'last_seen': datetime.now(timezone.utc), 'ssh_connected': True,
    }
    node.update(overrides)
    return node


FRESH = datetime.now(timezone.utc) - timedelta(seconds=20)


def test_plan_remote_start_for_offline_preferred_runtime():
    [plan] = ra.plan_remote_starts([_remote()], FRESH)
    assert plan == {'node_id': 'emily-pc', 'host': '10.8.22.92', 'runtime': 'lmstudio', 'port': 1234, 'bind': '10.8.22.92', 'register_url': None}


def test_plan_registers_missing_service_url():
    [plan] = ra.plan_remote_starts([_remote(default_runtime='ollama')], FRESH)
    assert plan['port'] == 11434
    assert plan['register_url'] == 'http://10.8.22.92:11434'


@pytest.mark.parametrize('overrides', [
    {'runtime_autostart': False},
    {'maintenance': True},
    {'ssh_connected': False},
    {'last_seen': datetime.now(timezone.utc) - timedelta(minutes=5)},
    {'default_runtime': 'vllm'},
    {'metrics': {'lmstudio': {'status': 'online', 'backend': 'lmstudio_app'}}},
])
def test_plan_skips(overrides):
    assert ra.plan_remote_starts([_remote(**overrides)], FRESH) == []


def test_hostname_binds_all_interfaces():
    assert ra.remote_bind_address('emily-pc.local') == '0.0.0.0'
    assert ra.remote_bind_address('10.0.0.5') == '10.0.0.5'


def test_remote_commands_embed_only_validated_values():
    linux = ra.remote_start_command('linux', 'lmstudio', '10.8.22.92', 1234)
    assert 'server start --port 1234 --bind 10.8.22.92' in linux
    ollama = ra.remote_start_command('darwin', 'ollama', '0.0.0.0', 11434)
    assert 'OLLAMA_HOST=0.0.0.0:11434' in ollama
    assert ra.remote_start_command('windows', 'ollama', '10.0.0.1', 11434).startswith('powershell.exe ')
    with pytest.raises(ValueError):
        ra.remote_start_command('linux', 'lmstudio', '1.2.3.4; rm -rf ~', 1234)


def test_throttle_cooldown_and_reset():
    throttle = ra.Throttle(cooldown=60)
    assert throttle.claim('n')
    assert not throttle.claim('n')
    throttle.reset('n')
    assert throttle.claim('n')


def test_local_autostart_skips_non_local_url():
    assert ra.start_local_runtime('ollama', 'http://10.0.0.9:11434') == ('skipped', 'runtime URL is not local')


def test_local_autostart_only_when_enabled_and_down(monkeypatch):
    calls = []
    monkeypatch.setattr(ra, 'start_local_runtime', lambda rt, url: calls.append((rt, url)) or ('started', None))
    auto = ra.LocalAutostart({'lmstudio': 'http://127.0.0.1:1234', 'ollama': 'http://127.0.0.1:11434'})
    auto.maybe_start({'default_runtime': 'ollama', 'runtime_autostart': False}, {})
    auto.maybe_start({'default_runtime': 'ollama', 'runtime_autostart': True}, {'ollama': {'status': 'online'}})
    auto.maybe_start(None, {})
    assert calls == []
    auto.maybe_start({'default_runtime': 'ollama', 'runtime_autostart': True}, {'ollama': {'status': 'offline'}})
    for _ in range(50):
        if auto.status() and auto.status()['result'] == 'started':
            break
        import time
        time.sleep(0.02)
    assert calls == [('ollama', 'http://127.0.0.1:11434')]
    assert auto.status()['result'] == 'started'
    # Cooldown: an immediate second detection does not start it again.
    auto.maybe_start({'default_runtime': 'ollama', 'runtime_autostart': True}, {'ollama': {'status': 'offline'}})
    assert len(calls) == 1


# ------------------------------------------------- GCC's own llama-server instances

ROUTER_URL = 'http://10.8.22.92:8080'
DIRECT = {'lmstudio': {'status': 'online', 'backend': 'direct_llama', 'cuda_replicas': True}}


def test_plan_skips_lmstudio_while_gcc_instances_serve_its_models():
    assert ra.plan_remote_starts([_remote(metrics=DIRECT)], FRESH) == []
    assert ra.plan_remote_starts([_remote(default_runtime='llamacpp', metrics=DIRECT)], FRESH) == []
    # A user's own llama-server does not stand in for LM Studio.
    own_server = {'lmstudio': {'status': 'offline'}, 'llamacpp': {'status': 'online', 'router': True}}
    services = {'lmstudio': 'http://10.8.22.92:1234', 'llamacpp': ROUTER_URL}
    assert len(ra.plan_remote_starts([_remote(connection_services=services, metrics=own_server)], FRESH)) == 1


def test_router_key_is_derived_per_host(monkeypatch):
    monkeypatch.setenv('AGENT_TOKEN', 'secret-a')
    key = ra.llamacpp_router_key('emily-pc')
    assert key and len(key) == 64 and key == ra.llamacpp_router_key('emily-pc')
    assert key != ra.llamacpp_router_key('z890')
    monkeypatch.setenv('AGENT_TOKEN', 'secret-b')
    assert ra.llamacpp_router_key('emily-pc') != key
    monkeypatch.delenv('AGENT_TOKEN')
    assert ra.llamacpp_router_key('emily-pc') is None


def test_instance_command_ships_the_standalone_script():
    command = ra.remote_router_command('linux')
    assert command.startswith('python3 -c ') and 'def scan_models' in command
    assert 'models-preset' not in command  # No router server any more.
    assert ra.remote_router_command('windows') == 'echo UNSUPPORTED'


class FakeSSH:
    def __init__(self, outputs):
        self.outputs = outputs
        self.calls = []

    def run_command(self, node_id, build_command, timeout, *, stdin_data=None):
        command = build_command('linux')
        self.calls.append((node_id, command, stdin_data))
        return self.outputs.pop(0).encode()


@pytest.fixture
def fake_ssh(monkeypatch):
    from app import ssh_telemetry as ssh_mod
    monkeypatch.setenv('AGENT_TOKEN', 'agent-secret')
    registered = []
    monkeypatch.setattr(ra, '_register_service', lambda node_id, rt, url: registered.append((node_id, rt, url)))
    monkeypatch.setattr(ra, '_unregister_service', lambda node_id, rt, url: registered.append(('-', node_id, rt, url)))

    def install(outputs):
        fake = FakeSSH(outputs)
        monkeypatch.setattr(ssh_mod, 'ssh_telemetry', fake)
        return fake, registered
    yield install
    ra.remote_throttle.reset('emily-pc')


def _plan(runtime='lmstudio'):
    return ra.plan_remote_starts([_remote(default_runtime=runtime)], FRESH)[0]


LISTING = '{"ok": true, "binary": true, "models": [{"key": "qwen3.5-4b"}], "instances": []}'


def test_lmstudio_failure_falls_back_to_gcc_instances_without_a_server(fake_ssh):
    import json
    fake, registered = fake_ssh(['FAILED\n', LISTING])
    ra.execute_remote_start(_plan())
    lms_call, listing_call = fake.calls
    assert 'server start' in lms_call[1] and lms_call[2] is None
    key = ra.llamacpp_router_key('emily-pc')
    assert key not in listing_call[1]  # The key travels on stdin, never on the command line.
    assert json.loads(listing_call[2])['action'] == 'instances'
    assert registered == []  # Nothing is started or registered: the scheduler starts instances per request.
    state = ra.remote_status('emily-pc')
    assert (state['runtime'], state['result'], state['detail']) == ('lmstudio', 'started', 'direct_instances')


def test_lmstudio_success_does_not_touch_instances(fake_ssh):
    fake, registered = fake_ssh(['OK\n'])
    ra.execute_remote_start(_plan())
    assert len(fake.calls) == 1 and registered == []
    assert ra.remote_status('emily-pc')['result'] == 'started'


@pytest.mark.parametrize('output,result,detail', [
    ('{"ok": true, "binary": false, "models": []}', 'not_installed', 'llama-server not found'),
    ('{"ok": true, "binary": true, "models": []}', 'failed', 'no GGUF models found'),
    ('/home/user/secret path', 'not_installed', 'llama-server not found'),  # Unknown remote text is never relayed.
])
def test_direct_instance_outcomes(fake_ssh, output, result, detail):
    _, registered = fake_ssh([output])
    ra.execute_remote_start(_plan('llamacpp'))
    state = ra.remote_status('emily-pc')
    assert (state['runtime'], state['result'], state['detail']) == ('llamacpp', result, detail)
    assert registered == []


def test_worker_always_gets_the_instance_key(monkeypatch):
    from types import SimpleNamespace
    from app.remote_connections import worker_environment
    monkeypatch.setenv('AGENT_TOKEN', 'agent-secret')
    monkeypatch.setenv('LLAMACPP_API_KEY', 'central-key-must-not-leak')
    monkeypatch.setenv('GCC_INSTANCE_API_KEY', 'central-key-must-not-leak')
    key = ra.llamacpp_router_key('emily-pc')
    with_server = SimpleNamespace(id='emily-pc', name='emily-pc', connection_services={'llamacpp': ROUTER_URL})
    env = worker_environment(with_server)
    assert env['LLAMACPP_URL'] == ROUTER_URL
    assert env['LLAMACPP_API_KEY'] == key == env['GCC_INSTANCE_API_KEY']
    without = SimpleNamespace(id='emily-pc', name='emily-pc', connection_services={'lmstudio': 'http://10.8.22.92:1234'})
    env = worker_environment(without)
    assert 'LLAMACPP_API_KEY' not in env and env['GCC_INSTANCE_API_KEY'] == key


def test_legacy_router_is_retired_once_per_api_process(fake_ssh):
    router_up = {'llamacpp': {'status': 'online', 'router': True}}
    node = _remote(id='z890', metrics=router_up)
    assert ra.plan_router_retirements([node], FRESH, set()) == [{'node_id': 'z890', 'host': '10.8.22.92'}]
    assert ra.plan_router_retirements([node], FRESH, {'z890'}) == []
    # Not a router, down, or unreachable: nothing to stop.
    assert ra.plan_router_retirements([_remote(metrics={'llamacpp': {'status': 'online'}})], FRESH, set()) == []
    assert ra.plan_router_retirements([_remote(metrics={'llamacpp': {'status': 'offline', 'router': True}})], FRESH, set()) == []
    assert ra.plan_router_retirements([_remote(metrics=router_up, ssh_connected=False)], FRESH, set()) == []

    fake, registered = fake_ssh(['{"ok": true, "stopped": true}', '{"ok": true, "stopped": false}'])
    ra.retire_router({'node_id': 'emily-pc', 'host': '10.8.22.92'})
    # A router GCC did not start keeps its registered URL.
    ra.retire_router({'node_id': 'emily-pc', 'host': '10.8.22.92'})
    assert registered == [('-', 'emily-pc', 'llamacpp', ROUTER_URL)]
