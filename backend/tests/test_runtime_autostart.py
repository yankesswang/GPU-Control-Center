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
    assert plan == {'node_id': 'emily-pc', 'runtime': 'lmstudio', 'port': 1234, 'bind': '10.8.22.92', 'register_url': None}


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
