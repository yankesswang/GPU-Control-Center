"""SSH login, trust, sample lifecycle, and central heartbeat integration."""
import base64
import hashlib
import io
import json
import socket
import subprocess
import sys
import threading
from types import SimpleNamespace

import paramiko
import pytest

from app import db as app_db
from app import ssh_telemetry as app_ssh
from app import main, ssh_telemetry as ssh
from app.models import Node
from app.ssh_probe import LINUX_PROBE
from test_control import AUTH, client, remote_transport  # noqa: F401


SAMPLE = {'cpu_percent': 32, 'ram_percent': 25, 'ram_total_gb': 64,
          'ram_available_gb': 48, 'platform_os': 'linux', 'platform_arch': 'x86_64',
          'gpus': [{'index': 0, 'name': 'Test NVIDIA GPU', 'vendor': 'nvidia',
                    'memory_used_mb': 1024, 'memory_total_mb': 24576, 'utilization': 10}]}


class Output(io.BytesIO):
    def __init__(self, data, status=0):
        super().__init__(data)
        self.channel = SimpleNamespace(recv_exit_status=lambda: status, close=lambda: None)


@pytest.fixture
def ssh_client(monkeypatch):
    key = paramiko.RSAKey.generate(2048)
    fingerprint = 'SHA256:' + base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode().rstrip('=')
    state = {'auth_calls': [], 'clients': [], 'fail': False}

    class FakeSSH:
        def __init__(self):
            self.closed = False
            state['clients'].append(self)

        def set_missing_host_key_policy(self, policy):
            self.policy = policy

        def connect(self, **kwargs):
            self.policy.missing_host_key(self, kwargs['hostname'], key)
            state['auth_calls'].append(kwargs)
            if kwargs['password'] != 'linux-secret':
                raise paramiko.AuthenticationException('sensitive remote text')

        def get_transport(self):
            return SimpleNamespace(set_keepalive=lambda n: None)

        def exec_command(self, command, **kwargs):
            if command == 'uname -s':
                return io.BytesIO(), Output(b'Linux\n'), io.BytesIO()
            assert command.startswith('python3 -c ')
            assert 'linux-secret' not in command
            if state['fail']:
                raise OSError('sensitive remote text')
            return io.BytesIO(), Output(json.dumps(SAMPLE).encode()), io.BytesIO()

        def close(self):
            self.closed = True

    monkeypatch.setattr(ssh.paramiko, 'SSHClient', FakeSSH)
    manager = ssh.SSHTelemetry()
    monkeypatch.setattr(app_ssh, 'ssh_telemetry', manager)
    yield manager, state, fingerprint
    manager.close()


def login(fingerprint=None, password='linux-secret'):
    return ssh.SSHLogin(username='emily', password=password, fingerprint=fingerprint)


def test_overview_unlocks_and_connects_in_one_request(client, remote_transport, monkeypatch):
    client.post('/api/connections', json={'name': 'remote', 'url': 'host', 'password': 'host-pass'})
    path = '/api/nodes/remote/ssh-telemetry/connect'
    calls = []
    monkeypatch.setattr(app_ssh.ssh_telemetry, 'connect',
                        lambda node_id, host, login, *, trusted_keys: calls.append((host, trusted_keys)))
    payload = {'username': 'emily', 'password': 'test-only-password'}
    assert client.post(path, json=payload).status_code == 403
    assert client.post(path, json={**payload, 'operation_password': 'bad-pass'}).status_code == 401
    assert not calls
    response = client.post(path, json={**payload, 'operation_password': 'host-pass'})
    assert response.status_code == 200
    assert response.json()['node']['auth_unlocked']
    assert calls == [('host', True)]
    assert client.get('/api/nodes').json()[0]['auth_unlocked']


def test_trusted_key_configuration_matches_hashed_host_and_port(monkeypatch):
    key = paramiko.RSAKey.generate(2048)
    hashed = paramiko.HostKeys.hash_host('host')
    monkeypatch.setenv('GCC_SSH_KNOWN_HOSTS', f'{hashed} {key.get_name()} {key.get_base64()}')
    client = paramiko.SSHClient()
    ssh.load_trusted_host_keys(client, 'host', 22)
    assert client.get_host_keys().check('host', key)
    with pytest.raises(ssh.TelemetryError) as caught:
        ssh.load_trusted_host_keys(client, 'host', 2222)
    assert caught.value.code == 'ssh_host_key_unconfigured'


def test_host_key_verified_before_password_authentication(ssh_client):
    manager, state, fingerprint = ssh_client
    with pytest.raises(ssh.TelemetryError) as caught:
        manager.connect('remote', '10.8.22.92', login())
    assert caught.value.fingerprint == fingerprint
    assert state['auth_calls'] == []
    assert state['clients'][-1].closed
    with pytest.raises(ssh.TelemetryError, match='fingerprint changed'):
        manager.connect('remote', '10.8.22.92', login('SHA256:' + 'a' * 43))
    assert state['auth_calls'] == []
    manager.connect('remote', '10.8.22.92', login(fingerprint))
    assert state['auth_calls'][0]['allow_agent'] is False
    assert state['auth_calls'][0]['look_for_keys'] is False
    assert 'password' not in vars(manager.sessions['remote'])


def test_bad_password_closes_transport_and_sanitizes_error(ssh_client):
    manager, state, fingerprint = ssh_client
    with pytest.raises(ssh.TelemetryError) as caught:
        manager.connect('remote', '10.8.22.92', login(fingerprint, 'wrong'))
    assert caught.value.code == 'ssh_auth_failed'
    assert 'sensitive' not in str(caught.value)
    assert not manager.sessions
    assert state['clients'][-1].closed


def test_ssh_maps_loaded_model_to_observed_gpu_without_double_counting(ssh_client):
    manager, _, fingerprint = ssh_client
    manager.connect('remote', 'host', login(fingerprint))
    manager.sessions['remote'].metrics['_compute_processes'] = {
        123: {'pid': 123, 'process_name': 'LM Studio', 'cmdline': 'llmworker',
              'gpus': [{'index': 0, 'memory_used_mb': 1024}]},
        456: {'pid': 456, 'process_name': 'other', 'gpus': [{'index': 0, 'memory_used_mb': 128}]},
    }
    raw = {'lmstudio': {'loaded_models_status': 'online', 'loaded_models': [{'name': 'model-a'}]}}
    observed = manager.overlay('remote', raw, include_placement=True)
    assert observed['lmstudio']['loaded_models'][0]['observed_gpus'] == [{'index': 0, 'memory_used_mb': 1024}]
    assert [p['pid'] for p in observed['gpus'][0]['other_processes']] == [456]
    assert '_compute_processes' not in observed
    assert 'observed_gpus' not in raw['lmstudio']['loaded_models'][0]
    raw['lmstudio']['loaded_models'].append({'name': 'model-b'})
    ambiguous = manager.overlay('remote', raw, include_placement=True)
    assert all(not m['observed_gpus'] for m in ambiguous['lmstudio']['loaded_models'])


def test_stored_metrics_keep_the_cards_comfyui_runs_on(ssh_client):
    # The scheduler reads stored metrics (no include_placement), so the ComfyUI cards must survive there.
    manager, _, fingerprint = ssh_client
    manager.connect('remote', 'host', login(fingerprint))
    manager.sessions['remote'].metrics['_compute_processes'] = {
        54429: {'pid': 54429, 'process_name': 'python', 'cmdline': 'python /home/u/ComfyUI/main.py --port 8188',
                'gpus': [{'index': 3, 'memory_used_mb': 386}]},
        123: {'pid': 123, 'process_name': 'llama-server', 'cmdline': 'llama-server', 'gpus': [{'index': 0, 'memory_used_mb': 900}]},
    }
    stored = manager.overlay('remote', {'comfyui': {'status': 'online'}})
    assert stored['comfyui']['gpu_indices'] == [3]
    assert 'other_processes' not in stored['gpus'][0]


def test_ssh_maps_llamacpp_model_to_lmstudio_engine_across_gpus(ssh_client):
    manager, _, fingerprint = ssh_client
    manager.connect('remote', 'host', login(fingerprint))
    split = [{'index': 0, 'memory_used_mb': 10280}, {'index': 1, 'memory_used_mb': 9247}]
    manager.sessions['remote'].metrics['_compute_processes'] = {
        26260: {'pid': 26260, 'process_name': 'LM Studio', 'cmdline': 'llmworker', 'gpus': split},
        456: {'pid': 456, 'process_name': 'other', 'gpus': [{'index': 0, 'memory_used_mb': 128}]},
    }
    raw = {
        'lmstudio': {'loaded_models_status': 'online', 'loaded_models': []},
        'llamacpp': {'loaded_models_status': 'online', 'loaded_models': [{'name': 'qwen3.8-27b'}]},
    }
    observed = manager.overlay('remote', raw, include_placement=True)
    model = observed['llamacpp']['loaded_models'][0]
    assert model['observed_gpus'] == split
    assert model['observed_status'] == 'observed'
    # The worker is now shown as the model, not as an unlabelled "other" process.
    assert [p['pid'] for p in observed['gpus'][0]['other_processes']] == [456]


def test_ssh_llamacpp_does_not_steal_worker_claimed_by_lmstudio(ssh_client):
    manager, _, fingerprint = ssh_client
    manager.connect('remote', 'host', login(fingerprint))
    manager.sessions['remote'].metrics['_compute_processes'] = {
        123: {'pid': 123, 'process_name': 'LM Studio', 'cmdline': 'llmworker',
              'gpus': [{'index': 0, 'memory_used_mb': 1024}]},
    }
    raw = {
        'lmstudio': {'loaded_models_status': 'online', 'loaded_models': [{'name': 'model-a'}]},
        'llamacpp': {'loaded_models_status': 'online', 'loaded_models': [{'name': 'model-b'}]},
    }
    observed = manager.overlay('remote', raw, include_placement=True)
    assert observed['lmstudio']['loaded_models'][0]['observed_gpus']
    assert observed['llamacpp']['loaded_models'][0]['observed_gpus'] == []


@pytest.mark.parametrize('failure', ['disconnect', 'expired', 'stale', 'poll_error'])
def test_missing_or_expired_data_never_looks_current(ssh_client, failure):
    manager, state, fingerprint = ssh_client
    manager.connect('remote', 'host', login(fingerprint))
    sample = manager.overlay('remote', {'remote': True, 'lmstudio': {'status': 'online'}})
    assert sample['cpu_percent'] == 32
    if failure == 'disconnect':
        manager.disconnect('remote')
    elif failure == 'expired':
        manager.sessions['remote'].expires = 0
    elif failure == 'stale':
        manager.sessions['remote'].sampled = 0
    else:
        state['fail'] = True
        manager.poll()
    clean = manager.overlay('remote', sample)
    assert clean['gpus'] == []
    assert 'cpu_percent' not in clean
    assert 'resource_metrics_sampled_at' not in clean
    assert clean['lmstudio']['status'] == 'online'
    assert not manager.status('remote')['connected']


def test_linux_probe_runs_without_third_party_remote_packages():
    result = subprocess.run([sys.executable, '-I', '-S', '-c', LINUX_PROBE],
                            capture_output=True, text=True, timeout=8, check=True)
    metrics = json.loads(result.stdout)
    assert metrics['platform_os'] == 'linux'
    assert metrics['ram_total_gb'] > 0
    assert 0 <= metrics['cpu_percent'] <= 100
    assert isinstance(metrics['gpus'], list)


def test_real_ssh_transport_authenticates_and_polls_without_retaining_password():
    """Local SSH protocol test; no remote computer or real credentials involved."""
    key = paramiko.RSAKey.generate(2048)
    fingerprint = 'SHA256:' + base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode().rstrip('=')
    listener = socket.socket()
    listener.bind(('127.0.0.1', 0))
    listener.listen(1)
    listener.settimeout(5)
    failures = []
    commands = []
    stop = threading.Event()

    class Server(paramiko.ServerInterface):
        def check_auth_password(self, username, password):
            return paramiko.AUTH_SUCCESSFUL if (username, password) == ('emily', 'test-only-password') else paramiko.AUTH_FAILED

        def check_channel_request(self, kind, chanid):
            return paramiko.OPEN_SUCCEEDED if kind == 'session' else paramiko.OPEN_FAILED_ADMINISTRATIVELY_PROHIBITED

        def check_channel_exec_request(self, channel, command):
            commands.append(command)
            ready.set()
            return True

    ready = threading.Event()

    def serve():
        transport = None
        try:
            connection, _ = listener.accept()
            transport = paramiko.Transport(connection)
            transport.add_server_key(key)
            transport.start_server(server=Server())
            while not stop.is_set() and transport.is_active():
                channel = transport.accept(timeout=0.2)
                if channel is None:
                    continue
                assert ready.wait(5)
                ready.clear()
                output = b'Linux\n' if commands[-1] == b'uname -s' else json.dumps(SAMPLE).encode()
                channel.sendall(output)
                channel.send_exit_status(0)
                channel.close()
        except Exception as exc:
            failures.append(exc)
        finally:
            if transport:
                transport.close()

    worker = threading.Thread(target=serve, daemon=True)
    worker.start()
    manager = ssh.SSHTelemetry()
    try:
        manager.connect('local-test', '127.0.0.1', ssh.SSHLogin(
            username='emily', password='test-only-password', port=listener.getsockname()[1], fingerprint=fingerprint))
        session = manager.sessions['local-test']
        assert session.client.get_transport().auth_handler.password is None
        assert session.client.get_transport().auth_handler.interactive_handler is None
        assert manager.overlay('local-test', {})['cpu_percent'] == 32
        manager.poll()
        assert commands[0] == b'uname -s'
        assert len(commands) == 3
        assert all(b'test-only-password' not in c and c.startswith(b'python3 -c ') for c in commands[1:])
        assert manager.status('local-test')['connected']
    finally:
        stop.set()
        manager.close()
        listener.close()
        worker.join(timeout=5)
    assert not worker.is_alive()
    assert failures == []


@pytest.mark.parametrize(('platform', 'uname', 'status'), [
    ('linux', b'Linux\n', 0), ('darwin', b'Darwin\n', 0), ('windows', b'', 1),
])
def test_platform_detection_selects_matching_collector(platform, uname, status):
    commands = []

    def execute(command, timeout):
        commands.append(command)
        if command == 'uname -s':
            output = Output(uname, status)
        elif command == 'cmd.exe /d /c ver':
            output = Output(b'Microsoft Windows [Version 10.0.26100]')
        else:
            output = Output(json.dumps({**SAMPLE, 'platform_os': platform}).encode())
        return io.BytesIO(), output, io.BytesIO()

    client = SimpleNamespace(exec_command=execute)
    assert ssh.detect_platform(client) == platform
    assert ssh.read_metrics(client, platform)['platform_os'] == platform
    assert commands == ['uname -s', *(['cmd.exe /d /c ver'] if platform == 'windows' else []),
                        ssh.PROBE_COMMANDS[platform]]
    if platform == 'windows':
        assert commands[-1].startswith('powershell.exe -NoProfile -NonInteractive -EncodedCommand ')
        assert len(commands[-1]) < 8191  # Default Windows OpenSSH shell is cmd.exe.


def test_connect_heartbeat_disconnect_keeps_one_host_and_runtime(client, remote_transport, ssh_client):
    manager, state, fingerprint = ssh_client
    assert client.post('/api/connections', json={'name': 'emily-pc', 'url': '10.8.22.92'}).status_code == 201
    path = '/api/nodes/emily-pc/ssh-telemetry'
    payload = {'username': 'emily', 'password': 'linux-secret'}
    first = client.post(path, json=payload)
    assert first.status_code == 200
    assert first.json()['fingerprint'] == fingerprint
    assert not state['auth_calls']
    response = client.post(path, json={**payload, 'fingerprint': fingerprint})
    assert response.status_code == 200
    assert response.json()['connected']
    assert 'linux-secret' not in response.text
    assert 'emily' == state['auth_calls'][0]['username']
    heartbeat = {'name': 'emily-pc', 'mode': 'host', 'capabilities': ['lmstudio:remote'],
                 'metrics': {'remote': True, 'gpus': [], 'lmstudio': {'status': 'online', 'models': 1}}}
    assert client.put('/api/agent/nodes/emily-pc', headers=AUTH, json=heartbeat).status_code == 200
    nodes = client.get('/api/nodes').json()
    assert len(nodes) == 1
    assert nodes[0]['metrics']['cpu_percent'] == 32
    assert nodes[0]['metrics']['lmstudio']['models'] == 1
    assert nodes[0]['ssh_telemetry']['connected']
    with app_db.Session() as db:
        saved = db.get(Node, 'emily-pc')
        assert saved.metrics['gpus'][0]['memory_total_mb'] == 24576
        assert 'password' not in str(saved.metrics)
    assert client.delete(path).status_code == 200
    assert not client.get('/api/nodes').json()[0]['ssh_telemetry']['connected']
    with app_db.Session() as db:
        assert db.get(Node, 'emily-pc').metrics['gpus'] == []


def test_ssh_respects_host_lock_and_cannot_target_local_or_missing_nodes(client, remote_transport, ssh_client):
    _, state, fingerprint = ssh_client
    path = '/api/nodes/protected/ssh-telemetry'
    payload = {'username': 'emily', 'password': 'linux-secret', 'fingerprint': fingerprint}
    assert client.post('/api/connections', json={'name': 'protected', 'url': 'host', 'password': 'host-pass'}).status_code == 201
    assert client.post(path, json=payload).status_code == 403
    assert client.delete(path).status_code == 403
    assert not state['auth_calls']
    assert client.post('/api/nodes/protected/auth/unlock', json={'password': 'host-pass'}).status_code == 200
    assert client.post(path, json=payload).json()['connected']
    assert client.post('/api/nodes/missing/ssh-telemetry', json=payload).status_code == 404
    assert client.put('/api/agent/nodes/local', headers=AUTH, json={'name': 'local', 'mode': 'host'}).status_code == 200
    assert client.post('/api/nodes/local/ssh-telemetry', json=payload).status_code == 422


def test_ssh_auth_failures_rate_limited_without_echoing_secrets(client, remote_transport, ssh_client):
    _, _, fingerprint = ssh_client
    client.post('/api/connections', json={'name': 'remote', 'url': 'host'})
    path = '/api/nodes/remote/ssh-telemetry'
    payload = {'username': 'emily', 'password': 'wrong-secret', 'fingerprint': fingerprint}
    for _ in range(5):
        response = client.post(path, json=payload)
        assert response.status_code == 401
        assert 'wrong-secret' not in response.text and 'sensitive' not in response.text
    assert client.post(path, json=payload).status_code == 429


def test_keypair_generation_persists_with_0600_and_public_key_endpoint(client, tmp_path, monkeypatch):
    key_file = tmp_path / 'ssh' / 'id_ed25519'
    monkeypatch.setenv('GCC_SSH_PRIVATE_KEY_PATH', str(key_file))
    first = client.get('/api/ssh-telemetry/public-key')
    assert first.status_code == 200
    body = first.json()
    assert body['public_key'].startswith('ssh-ed25519 ')
    assert body['fingerprint'].startswith('SHA256:')
    assert 'PRIVATE KEY' not in first.text
    assert key_file.exists()
    assert (key_file.stat().st_mode & 0o777) == 0o600
    second = client.get('/api/ssh-telemetry/public-key')
    assert second.json() == body


def test_install_key_bootstraps_with_password_then_verifies_key_login(client, remote_transport, tmp_path, monkeypatch):
    key_file = tmp_path / 'id_ed25519'
    monkeypatch.setenv('GCC_SSH_PRIVATE_KEY_PATH', str(key_file))
    host_key = paramiko.RSAKey.generate(2048)
    monkeypatch.setenv('GCC_SSH_KNOWN_HOSTS', f'10.8.22.92 {host_key.get_name()} {host_key.get_base64()}')

    pkey, pub_key, _ = ssh.load_or_create_keypair(key_file)
    events = {'connects': [], 'installed_stdin': [], 'clients': []}

    class StdinCapture(io.BytesIO):
        def __init__(self):
            super().__init__()
            self.channel = SimpleNamespace(shutdown_write=lambda: None)

        def write(self, data):
            events['installed_stdin'].append(data)
            return super().write(data)

    class FakeKeySSH:
        def __init__(self):
            self.closed = False
            self._host_keys = paramiko.HostKeys()
            events['clients'].append(self)

        def get_host_keys(self):
            return self._host_keys

        def connect(self, **kwargs):
            assert self._host_keys.check('10.8.22.92', host_key)
            events['connects'].append(kwargs)
            if 'pkey' in kwargs:
                assert kwargs['pkey'].get_base64() == pkey.get_base64()
                assert 'password' not in kwargs
            else:
                assert kwargs['password'] == 'one-time-pass'

        def get_transport(self):
            return SimpleNamespace(set_keepalive=lambda n: None, auth_handler=SimpleNamespace(password='x', interactive_handler='y'))

        def exec_command(self, command, **kwargs):
            if command == 'uname -s':
                return io.BytesIO(), Output(b'Linux\n'), io.BytesIO()
            if command == ssh.INSTALL_KEY_COMMANDS['linux']:
                assert 'one-time-pass' not in command
                assert pub_key not in command
                return StdinCapture(), Output(b'OK\n'), io.BytesIO()
            assert command == ssh.PROBE_COMMANDS['linux']
            return io.BytesIO(), Output(json.dumps(SAMPLE).encode()), io.BytesIO()

        def close(self):
            self.closed = True

    monkeypatch.setattr(ssh.paramiko, 'SSHClient', FakeKeySSH)
    manager = ssh.SSHTelemetry()
    monkeypatch.setattr(app_ssh, 'ssh_telemetry', manager)
    try:
        assert client.post('/api/connections', json={'name': 'emily-pc', 'url': '10.8.22.92'}).status_code == 201
        res = client.post('/api/nodes/emily-pc/ssh-telemetry/connect', json={
            'username': 'emily',
            'password': 'one-time-pass',
            'port': 22,
            'auth_mode': 'install_key',
        })
        assert res.status_code == 200
        assert 'one-time-pass' not in res.text
        node_json = res.json()['node']
        assert node_json['ssh_telemetry']['connected'] is True
        assert node_json['ssh_telemetry']['auth_mode'] == 'key'
        assert node_json['ssh_telemetry']['auto_connect'] is True
        assert node_json['ssh_telemetry']['username'] == 'emily'
        assert node_json['ssh_telemetry']['port'] == 22
        assert node_json['metrics']['cpu_percent'] == 32
        assert len(events['connects']) == 2
        assert 'password' in events['connects'][0]
        assert 'pkey' in events['connects'][1]
        assert events['clients'][0].closed is True
        assert pub_key.encode('ascii') in b''.join(events['installed_stdin'])
        assert manager.sessions['emily-pc'].expires == float('inf')
        with app_db.Session() as db:
            saved = db.get(Node, 'emily-pc')
            assert saved.ssh_auto_connect is True
            assert saved.ssh_username == 'emily'
            assert saved.ssh_port == 22
            assert 'one-time-pass' not in str(saved.metrics)
    finally:
        manager.close()


def test_real_ssh_publickey_auth_and_autoconnect_after_restart(client, remote_transport, tmp_path, monkeypatch):
    """End-to-end local Paramiko public-key SSH auth + simulated API restart auto-reconnect."""
    key_file = tmp_path / 'id_ed25519'
    monkeypatch.setenv('GCC_SSH_PRIVATE_KEY_PATH', str(key_file))
    client_pkey, _, _ = ssh.load_or_create_keypair(key_file)

    host_key = paramiko.RSAKey.generate(2048)
    listener = socket.socket()
    listener.bind(('127.0.0.1', 0))
    listener.listen(5)
    listener.settimeout(0.2)
    port = listener.getsockname()[1]
    monkeypatch.setenv('GCC_SSH_KNOWN_HOSTS', f'[127.0.0.1]:{port} {host_key.get_name()} {host_key.get_base64()}')

    auth_count = 0
    stop = threading.Event()
    failures = []

    class KeyOnlyServer(paramiko.ServerInterface):
        def get_allowed_auths(self, username):
            return 'publickey'

        def check_auth_publickey(self, username, key):
            nonlocal auth_count
            if username == 'emily' and key.asbytes() == client_pkey.asbytes():
                auth_count += 1
                return paramiko.AUTH_SUCCESSFUL
            return paramiko.AUTH_FAILED

        def check_channel_request(self, kind, chanid):
            return paramiko.OPEN_SUCCEEDED if kind == 'session' else paramiko.OPEN_FAILED_ADMINISTRATIVELY_PROHIBITED

        def check_channel_exec_request(self, channel, command):
            channel._cmd = command
            return True

    def handle_conn(conn):
        transport = None
        try:
            transport = paramiko.Transport(conn)
            transport.add_server_key(host_key)
            transport.start_server(server=KeyOnlyServer())
            while not stop.is_set() and transport.is_active():
                channel = transport.accept(timeout=0.2)
                if channel is None:
                    continue
                for _ in range(50):
                    if hasattr(channel, '_cmd'):
                        break
                    threading.Event().wait(0.02)
                cmd = getattr(channel, '_cmd', b'')
                output = b'Linux\n' if cmd == b'uname -s' else json.dumps(SAMPLE).encode()
                channel.sendall(output)
                channel.send_exit_status(0)
                channel.close()
        except Exception as exc:
            if not stop.is_set():
                failures.append(exc)
        finally:
            if transport:
                transport.close()

    def serve():
        threads = []
        while not stop.is_set():
            try:
                conn, _ = listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            t = threading.Thread(target=handle_conn, args=(conn,), daemon=True)
            t.start()
            threads.append(t)
        for t in threads:
            t.join(timeout=2)

    server_thread = threading.Thread(target=serve, daemon=True)
    server_thread.start()
    manager = ssh.SSHTelemetry()
    monkeypatch.setattr(app_ssh, 'ssh_telemetry', manager)
    try:
        assert client.post('/api/connections', json={'name': 'emily-pc', 'url': '127.0.0.1'}).status_code == 201
        res = client.post('/api/nodes/emily-pc/ssh-telemetry/connect', json={
            'username': 'emily',
            'port': port,
            'auth_mode': 'key',
        })
        assert res.status_code == 200
        assert res.json()['node']['ssh_telemetry']['connected'] is True
        assert res.json()['node']['ssh_telemetry']['auth_mode'] == 'key'
        assert res.json()['node']['ssh_telemetry']['auto_connect'] is True
        assert auth_count == 1

        # Simulate central API restart (all in-memory sessions cleared).
        manager.close()
        assert client.get('/api/nodes').json()[0]['ssh_telemetry']['connected'] is False
        assert client.get('/api/nodes').json()[0]['ssh_telemetry']['auto_connect'] is True

        targets = main.fetch_ssh_autoconnect_targets()
        assert targets == [('emily-pc', '127.0.0.1', 'emily', port)]
        reconnected = manager.reconcile_autoconnect(targets)
        assert reconnected == ['emily-pc']
        main.persist_ssh_autoconnect_metrics(reconnected)
        assert auth_count == 2

        after = client.get('/api/nodes').json()[0]
        assert after['ssh_telemetry']['connected'] is True
        assert after['ssh_telemetry']['auth_mode'] == 'key'
        assert after['metrics']['cpu_percent'] == 32

        # Disconnecting disables auto-connect so it does not immediately reconnect.
        assert client.delete('/api/nodes/emily-pc/ssh-telemetry').status_code == 200
        assert main.fetch_ssh_autoconnect_targets() == []
        assert client.get('/api/nodes').json()[0]['ssh_telemetry']['auto_connect'] is False
    finally:
        stop.set()
        manager.close()
        listener.close()
        server_thread.join(timeout=5)
    assert failures == []


def test_autoconnect_records_sanitized_error_and_backs_off(tmp_path, monkeypatch):
    monkeypatch.setenv('GCC_SSH_PRIVATE_KEY_PATH', str(tmp_path / 'id_ed25519'))
    monkeypatch.setenv('GCC_SSH_KNOWN_HOSTS', '')
    manager = ssh.SSHTelemetry()
    try:
        targets = [('emily-pc', '10.8.22.92', 'emily', 22)]
        assert manager.reconcile_autoconnect(targets) == []
        status = manager.status('emily-pc', auto_connect=True, username='emily', port=22)
        assert status['connected'] is False
        assert status['auto_connect'] is True
        assert status['last_error'] == 'ssh_host_key_unconfigured'
        # Immediate second call is skipped due to backoff.
        called = []
        monkeypatch.setattr(manager, 'connect_with_key', lambda *a, **k: called.append(a))
        assert manager.reconcile_autoconnect(targets) == []
        assert called == []
    finally:
        manager.close()


def test_remote_gpu_processes_identify_comfyui_and_external_apps_on_linux_and_windows():
    gpu_uuid = 'GPU-test-0001'
    payload = {
        **SAMPLE,
        'gpus': [{**SAMPLE['gpus'][0], 'uuid': gpu_uuid}],
        '_compute_apps': (
            f'{gpu_uuid}, 101, .venv/bin/python, 12000\n'
            f'{gpu_uuid}, 202, /usr/bin/python3, 4200\n'
            f'{gpu_uuid}, 303, lmstudio, 8000\n'
        ),
        '_process_hints': {'303': 'llmworker'},
        '_process_meta': {
            '101': {
                'hint': 'comfyui',
                'project': 'ComfyUI',
                'script': 'main.py',
                'port': '8188',
                'model_files': ['diffusion_models/flux_dev.safetensors', 'vae/ae.safetensors'],
            },
            '202': {
                'project': 'whisper-service',
                'script': 'server.py',
                'port': '9000',
                'model': 'large-v3',
            },
            '303': {'hint': 'llmworker'},
        },
    }
    for platform in ('linux', 'windows'):
        sample = {**payload, 'platform_os': platform}
        fake_client = SimpleNamespace(
            exec_command=lambda cmd, timeout, data=sample: (io.BytesIO(), Output(json.dumps(data).encode()), io.BytesIO())
        )
        parsed = ssh.read_metrics(fake_client, platform)
        manager = ssh.SSHTelemetry()
        manager.sessions['remote'] = ssh.SSHSession(
            client=SimpleNamespace(close=lambda: None),
            metrics=parsed,
            platform=platform,
            auth_mode='key',
            expires=float('inf'),
        )
        try:
            raw = {
                'lmstudio': {'loaded_models_status': 'online', 'loaded_models': [{'name': 'qwen3.8-27b'}]},
                'comfyui': {'status': 'online', 'active_models': [], 'active_models_source': 'none'},
            }
            observed = manager.overlay('remote', raw, include_placement=True, comfyui_url='http://10.8.22.92:8188')
            assert observed['lmstudio']['loaded_models'][0]['observed_gpus'] == [{'index': 0, 'memory_used_mb': 8000.0}]
            others = observed['gpus'][0]['other_processes']
            assert [p['pid'] for p in others] == [101, 202]
            assert others[0]['label'] == 'ComfyUI (:8188)'
            assert others[0]['category'] == 'comfyui'
            assert [m['name'] for m in others[0]['models']] == ['flux_dev.safetensors', 'ae.safetensors']
            assert others[1]['label'] == 'whisper-service · large-v3 (:9000)'
            assert others[1]['category'] == 'external'
            assert [m['name'] for m in observed['comfyui']['active_models']] == ['flux_dev.safetensors', 'ae.safetensors']
        finally:
            manager.close()


def test_remote_multi_lmstudio_models_match_distinct_workers_by_model_files():
    gpu_uuid = 'GPU-test-0002'
    sample = {
        **SAMPLE,
        'gpus': [{**SAMPLE['gpus'][0], 'uuid': gpu_uuid}],
        '_compute_apps': (
            f'{gpu_uuid}, 401, lmstudio, 17876\n'
            f'{gpu_uuid}, 402, lmstudio, 4048\n'
        ),
        '_process_hints': {'401': 'llmworker', '402': 'llmworker'},
        '_process_meta': {
            '401': {'hint': 'llmworker', 'model_files': ['lmstudio/qwen3.8-27b-gguf/qwen3.8-27b-q4_k_m.gguf']},
            '402': {'hint': 'llmworker', 'model_files': ['lmstudio/qwen3-4b-2507-gguf/qwen3-4b-2507-q4_k_m.gguf']},
        },
    }
    fake_client = SimpleNamespace(
        exec_command=lambda cmd, timeout: (io.BytesIO(), Output(json.dumps(sample).encode()), io.BytesIO())
    )
    parsed = ssh.read_metrics(fake_client, 'linux')
    manager = ssh.SSHTelemetry()
    manager.sessions['emily-pc'] = ssh.SSHSession(
        client=SimpleNamespace(close=lambda: None),
        metrics=parsed,
        platform='linux',
        auth_mode='key',
        expires=float('inf'),
    )
    try:
        raw = {
            'lmstudio': {
                'loaded_models_status': 'online',
                'loaded_models': [
                    {'name': 'qwen3.8-27b', 'instance_id': 'qwen3.8-27b'},
                    {'name': 'qwen/qwen3-4b-2507', 'instance_id': 'qwen/qwen3-4b-2507'},
                ],
            },
        }
        observed = manager.overlay('emily-pc', raw, include_placement=True)
        loaded = {m['name']: m for m in observed['lmstudio']['loaded_models']}
        assert loaded['qwen3.8-27b']['observed_gpus'] == [{'index': 0, 'memory_used_mb': 17876.0}]
        assert loaded['qwen/qwen3-4b-2507']['observed_gpus'] == [{'index': 0, 'memory_used_mb': 4048.0}]
        assert observed['gpus'][0]['other_processes'] == []
    finally:
        manager.close()


@pytest.mark.parametrize('flag', ['--model', '--model=', '-m'])
def test_linux_probe_maps_new_lmstudio_servers_without_open_model_files(monkeypatch, flag):
    # Run the actual metadata extractor, without the hardware sampling portion.
    namespace = {}
    prelude = LINUX_PROBE[LINUX_PROBE.index('SAFE_TOK ='):LINUX_PROBE.index('try:\n    result = subprocess.run')]
    exec('import os,re\nfrom pathlib import Path\n' + prelude, namespace)
    proc_name = '/home/user/.lmstudio/extensions/backends/llama.cpp-cuda/llama-server'
    files = {'401': 'Qwen3.8-27B-UD-Q4_K_S.gguf', '402': 'Qwen3-4B-Instruct-2507-Q4_K_M.gguf'}

    def read_bytes(path):
        filename = files[path.parts[-2]]
        model_path = '/home/user/.lmstudio/models/vendor/model/' + filename
        args = [proc_name, '--port', '12345']
        args += [flag + model_path] if flag.endswith('=') else [flag, model_path]
        return b'\x00'.join(arg.encode() for arg in args)

    monkeypatch.setattr('pathlib.Path.read_bytes', read_bytes)
    def no_access(*args, **kwargs):
        raise PermissionError('no mapped or open files')
    monkeypatch.setattr('pathlib.Path.read_text', no_access)
    monkeypatch.setattr('pathlib.Path.iterdir', no_access)
    monkeypatch.setattr('os.readlink', lambda path: '/home/user')
    meta = {pid: namespace['parse_safe_meta'](pid, proc_name) for pid in files}
    assert all(m['hint'] == 'llmworker' for m in meta.values())
    processes = {int(pid): {'pid': int(pid), 'process_name': proc_name,
                           'gpus': [{'index': 0, 'memory_used_mb': mb}]}
                 for pid, mb in [('401', 17876), ('402', 4048)]}
    ssh._apply_process_metadata(processes, {}, meta)
    from app.placement import attach_lmstudio_observations, attach_gpu_other_processes
    matched = set()
    loaded = attach_lmstudio_observations(
        [{'name': 'qwen3.8-27b'}, {'name': 'qwen/qwen3-4b-2507'}], processes, matched_pids=matched)
    assert [m['observed_gpus'][0]['memory_used_mb'] for m in loaded] == [17876, 4048]
    gpus = [{'index': 0}]
    attach_gpu_other_processes(gpus, processes, exclude_pids=matched)
    assert gpus[0]['other_processes'] == []
    # A standalone llama-server must not be attributed to LM Studio.
    standalone = namespace['parse_safe_meta']('401', '/usr/bin/llama-server')
    assert standalone.get('hint') != 'llmworker'
