from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from app import ssh_setup as ssh


@pytest.mark.parametrize('ip', ['127.0.0.1', '169.254.169.254', '8.8.8.8', 'example.net'])
def test_lan_only(ip):
    with pytest.raises(ValidationError):
        ssh.Target(ip=ip)


def test_changed_key_never_authenticates(monkeypatch):
    transport = MagicMock()
    transport.get_remote_server_key.return_value.asbytes.return_value = b'changed'
    monkeypatch.setattr(ssh.socket, 'create_connection', MagicMock())
    monkeypatch.setattr(ssh.paramiko, 'Transport', MagicMock())
    ssh.paramiko.Transport.return_value.__enter__.return_value = transport
    body = ssh.Login(ip='192.168.1.2', username='test', password='example', fingerprint='old')
    with pytest.raises(HTTPException) as exc:
        ssh.connect(body, None)
    assert exc.value.status_code == 409
    transport.auth_password.assert_not_called()


def test_systemd_discovery_and_start(monkeypatch):
    commands = []

    def run(_, cmd):
        commands.append(cmd)
        if cmd == 'uname -s':
            return ['Linux']
        if cmd == 'cat /proc/1/comm':
            return ['systemd']
        if '--user' in cmd:
            return []
        if 'list-unit-files' in cmd:
            return ['ollama.service disabled enabled', 'comfyui.service enabled enabled']
        if 'list-units' in cmd:
            return ['comfyui.service loaded active running ComfyUI']
        if ' start ' in cmd:
            return ['accepted']
        raise AssertionError(cmd)

    monkeypatch.setattr(ssh, 'run', run)
    result = ssh.services(None, None)
    assert [u['state'] for u in result['units']] == ['inactive', 'active']
    ssh.services(None, 'system/comfyui.service')
    with pytest.raises(HTTPException):
        ssh.services(None, 'system/unrelated.service')
    assert not any(' start ' in c for c in commands)
    assert ssh.services(None, 'system/ollama.service')['units'][0]['state'] == 'activating'
    assert len([c for c in commands if ' start ' in c]) == 1


def test_macos(monkeypatch):
    def run(_, cmd):
        if cmd == 'uname -s':
            return ['Darwin']
        if cmd.startswith('launchctl kickstart gui/'):
            return ['accepted']
        return ['homebrew.mxcl.ollama not'] if 'gui/' in cmd else []
    monkeypatch.setattr(ssh, 'run', run)
    result = ssh.services(None, 'mac/user/homebrew.mxcl.ollama')
    assert result['units'][0]['state'] == 'activating'


def test_windows(monkeypatch):
    def run(_, cmd):
        if cmd == 'cmd.exe /c ver':
            return ['Microsoft Windows']
        if cmd == 'sc.exe query ollama':
            return ['SERVICE_NAME: ollama', 'TYPE : 10 WIN32_OWN_PROCESS', 'STATE : 1 STOPPED']
        if 'sc.exe start ollama' in cmd:
            return ['accepted']
        return []
    monkeypatch.setattr(ssh, 'run', run)
    assert ssh.services(None, 'windows/ollama')['units'][0]['state'] == 'activating'


def test_unknown_os(monkeypatch):
    monkeypatch.setattr(ssh, 'run', lambda *_: [])
    assert ssh.services(None, None)['unsupported']


def test_ssh_registration_without_runtime(monkeypatch):
    from sqlalchemy import create_engine, select
    from sqlalchemy.orm import sessionmaker
    from app import db as app_db
    from app.models import Node
    from app.remote_connections import worker_environment
    from app.routers import nodes as nodes_router

    engine = create_engine('sqlite://')
    Node.__table__.create(engine)
    session = sessionmaker(engine)
    monkeypatch.setattr(app_db, 'Session', session)
    login = ssh.Registration(name=' 工作站 4090 ', ip='192.168.1.2', username='demo', password='test', fingerprint='checked')
    authenticate = MagicMock(side_effect=HTTPException(403, 'denied'))
    monkeypatch.setattr(ssh, 'connect', authenticate)
    with pytest.raises(HTTPException):
        nodes_router.register_ssh_host(login, None)
    with session() as db:
        assert db.scalar(select(Node)) is None

    authenticate.side_effect = None
    authenticate.return_value = str(login.ip)
    assert nodes_router.register_ssh_host(login, None) == {'created': True, 'id': str(login.ip), 'name': '工作站 4090'}
    assert nodes_router.register_ssh_host(login, None)['created'] is False
    with session() as db:
        node = db.scalars(select(Node)).one()
        assert node.name == '工作站 4090'
        assert node.auth_password_hash is None
        assert node.connection_services == {}
        assert node.connection_host == str(login.ip)
        assert worker_environment(node)['OLLAMA_URL'] == 'http://192.168.1.2:11434'


def test_remote_installed_without_listener(monkeypatch, tmp_path):
    from app import linux_apps as apps
    commands = []
    monkeypatch.setattr(apps, 'HOME', tmp_path)
    monkeypatch.setattr(apps.shutil, 'which', lambda binary, **kw: '/usr/bin/'+binary if binary in ('systemd-run', 'ollama') else None)
    monkeypatch.setattr(apps, 'listening', lambda port: False)
    def execute(*args):
        commands.append(args)
        return 'is-active' not in args
    monkeypatch.setattr(apps, 'execute', execute)
    unit = next(u for u in apps.inventory() if u['id'] == 'app/ollama')
    assert unit['state'] == 'installed' and unit['canStart']
    assert not any(c[0] == 'systemd-run' for c in commands)
    apps.inventory('start', 'app/ollama')
    assert commands[-1][-2:] == ('/usr/bin/ollama', 'serve')
    assert not any(u['id'] == 'app/ollama' for u in apps.inventory(registered=['ollama']))


def test_stop_only_selected_registered_unit(monkeypatch):
    commands = []
    def run(_, cmd):
        commands.append(cmd)
        if 'list-unit-files' in cmd:
            return ['ollama.service enabled enabled']
        if 'list-units' in cmd:
            return ['ollama.service loaded active running']
        if ' stop ' in cmd:
            return ['accepted']
        return []
    monkeypatch.setattr(ssh, 'run', run)
    with pytest.raises(HTTPException):
        ssh.systemd(None, None, 'system/other.service')
    assert not any(' stop ' in cmd for cmd in commands)
    assert ssh.systemd(None, None, 'user/ollama.service')['units'][1]['state'] == 'deactivating'
    assert len([cmd for cmd in commands if ' stop ' in cmd]) == 1


def test_offline_lmstudio_inventory(tmp_path, monkeypatch):
    from app.linux_apps import lmstudio_models
    monkeypatch.delenv('LMSTUDIO_MODELS_DIR', raising=False)
    assert lmstudio_models(tmp_path) is None
    root = tmp_path/'.lmstudio/models'
    root.mkdir(parents=True)
    assert lmstudio_models(tmp_path) == []
    folder = root/'publisher/model'
    folder.mkdir(parents=True)
    for file in ['a.gguf', 'b.gguf.part', 'model-01.safetensors', 'model-02.safetensors']:
        (folder/file).write_bytes(b'test')
    (folder/'empty.gguf').touch()
    assert lmstudio_models(tmp_path) == ['publisher/model', 'publisher/model/a.gguf']
    custom = tmp_path/'custom'
    custom.mkdir()
    (custom/'custom.gguf').write_bytes(b'test')
    import json
    (root.parent/'settings.json').write_text(json.dumps({'downloadsFolder': str(custom)}))
    assert lmstudio_models(tmp_path) == ['custom.gguf']


def test_disk_models_and_gpu(monkeypatch, tmp_path):
    from app import linux_apps
    monkeypatch.delenv('OLLAMA_MODELS', raising=False)
    manifest = tmp_path/'.ollama/models/manifests/registry.ollama.ai/library/qwen/4b'
    model = tmp_path/'ComfyUI/models/checkpoints/sample.safetensors'
    for file in (manifest, model):
        file.parent.mkdir(parents=True)
        file.write_text('sample')
    scanned = linux_apps.other_models(tmp_path)
    assert 'qwen:4b' in scanned['ollama']
    assert 'checkpoints/sample.safetensors' in scanned['comfyui']
    monkeypatch.setattr(linux_apps.subprocess, 'check_output', lambda *a, **kw: '0, RTX 4090, 24564, 4020, 35, 58, 110.5')
    gpu = linux_apps.hardware()['gpus'][0]
    assert gpu['name']=='RTX 4090' and gpu['memory_used_mb']==4020 and gpu['power_w']==110.5


def test_runtime_link_fixed_service_and_cleanup():
    from contextlib import ExitStack
    from app import ssh_runtime
    import socket
    import threading
    from urllib.parse import urlsplit
    transport = MagicMock()
    def channel(kind, target, source, timeout):
        assert kind == 'direct-tcpip' and target == ('127.0.0.1',1234)
        a,b = socket.socketpair()
        def respond():
            with b:
                b.sendall(b.recv(100))
        threading.Thread(target=respond,daemon=True).start()
        return a
    transport.open_channel.side_effect = channel
    host = '192.168.1.10'
    stack = ExitStack()
    stack.callback(transport.close)
    try:
        ssh_runtime.attach(host,transport,stack,['lmstudio','other'])
        links = ssh_runtime.endpoints(host)
        assert list(links)==['lmstudio']
        url = urlsplit(links['lmstudio'])
        with socket.create_connection((url.hostname,url.port),timeout=2) as client:
            client.sendall(b'test')
            assert client.recv(4)==b'test'
    finally:
        ssh_runtime.close_unused(set())
    assert ssh_runtime.endpoints(host)=={}
    transport.close.assert_called_once()


def test_saved_session_has_no_expiry_and_forget_removes_it(monkeypatch):
    from contextlib import ExitStack
    from app import ssh_saved, ssh_runtime
    host = '192.168.1.254'
    vault = MagicMock()
    monkeypatch.setattr(ssh_saved, 'keychain', lambda: vault)
    login = ssh.Login(ip=host, username='fixture', fingerprint='pinned', password='test', remember=True)
    ssh_saved.store(host, login)
    vault.get_password.return_value = vault.set_password.call_args.args[2]
    assert ssh_saved.read(host).fingerprint == 'pinned'
    transport = MagicMock()
    stack = ExitStack()
    stack.callback(transport.close)
    ssh_runtime.attach(host, transport, stack, [], remember=True)
    monkeypatch.setattr(ssh_runtime, 'time', MagicMock(monotonic=lambda: 10**12))
    ssh_runtime.endpoints(host)
    assert ssh_runtime.persistent(host)
    ssh_saved.forget(host)
    assert not ssh_runtime.persistent(host)
    vault.delete_password.assert_called_once_with(ssh_saved.SERVICE, host)
    transport.close.assert_called_once()


def test_disconnect_retry_and_fingerprint_pause(monkeypatch):
    from app import ssh_saved
    host = '192.168.1.253'
    monkeypatch.setattr(ssh, 'remembered', lambda _: True)
    resume = MagicMock(side_effect=[HTTPException(502, 'network'), HTTPException(409, 'changed')])
    monkeypatch.setattr(ssh, 'resume_saved', resume)
    ssh_saved.reconnect(host)
    assert host in ssh_saved._retry
    ssh_saved.reconnect(host)
    ssh_saved.reconnect(host)
    assert resume.call_count == 2
    assert ssh_saved.status(host)['error'] == 'changed'
    ssh_saved.reset(host)


def test_resume_never_replays_previous_action(monkeypatch):
    from app import ssh_saved
    host = '192.168.1.252'
    body = ssh.Login(ip=host, username='test', fingerprint='pinned', password='fixture', start='app/ollama')
    monkeypatch.setattr(ssh_saved, 'read', lambda _: body)
    monkeypatch.setattr(ssh, 'update_inventory', MagicMock())
    monkeypatch.setattr(ssh, 'connect', MagicMock(return_value={'units': []}))
    ssh.resume_saved(host, None)
    assert body.start is None and body.stop is None and body.remember and body.link


def test_start_runtime_prefers_service_and_skips_running(monkeypatch):
    host = '192.168.1.252'
    request = MagicMock()
    monkeypatch.setattr(ssh, 'local_only', lambda _: None)
    monkeypatch.setattr(ssh, 'remembered', lambda _: True)
    units = [dict(id='app/lmstudio', name='lmstudio', state='installed', canStart=True),
             dict(id='system/ollama.service', name='ollama.service', state='inactive'),
             dict(id='app/ollama', name='ollama', state='installed', canStart=True)]
    resume = MagicMock(return_value={'units': units})
    monkeypatch.setattr(ssh, 'resume_saved', resume)
    assert ssh.start_runtime(ssh.RuntimeStart(ip=host, provider='ollama'), request)['unit'] == 'system/ollama.service'
    assert resume.call_args.args[2] == 'system/ollama.service'
    assert ssh.start_runtime(ssh.RuntimeStart(ip=host, provider='lmstudio'), request)['unit'] == 'app/lmstudio'
    units[0]['state'] = 'listening'
    resume.reset_mock()
    assert ssh.start_runtime(ssh.RuntimeStart(ip=host, provider='lmstudio'), request) == {'state': 'running'}
    assert resume.call_count == 1
    with pytest.raises(HTTPException):
        ssh.start_runtime(ssh.RuntimeStart(ip=host, provider='vllm'), request)
    monkeypatch.setattr(ssh, 'remembered', lambda _: False)
    with pytest.raises(HTTPException):
        ssh.start_runtime(ssh.RuntimeStart(ip=host, provider='lmstudio'), request)


def test_start_lmstudio_launches_appimage_when_cli_cannot(monkeypatch, tmp_path):
    from app import linux_apps
    app = tmp_path/'Applications/LM-Studio-0.4.31-1-x64.AppImage'
    app.parent.mkdir()
    app.write_text('')
    app.chmod(0o755)
    monkeypatch.setattr(linux_apps, 'HOME', tmp_path)
    calls = []
    def fake(*args):
        calls.append(args)
        return args[:2] != ('lms', 'server') and args[-2:] != ('is-active', 'gcc-lmstudio-app.service')
    monkeypatch.setattr(linux_apps, 'execute', fake)
    assert linux_apps.start_lmstudio('lms', True)
    assert any(str(app) in c and '--run-as-service' in c for c in calls)
    assert calls[-1][:4] == ('systemd-run', '--user', '--collect', '--unit=gcc-lmstudio-server')
    calls.clear()
    assert not linux_apps.start_lmstudio('lms', False)
    assert len(calls) == 1
    monkeypatch.setattr(linux_apps, 'execute', lambda *a: True)
    assert linux_apps.start_lmstudio('lms', True)


def test_renamed_unit_and_custom_port(monkeypatch):
    from app import linux_apps, ssh_runtime
    assert ssh.unit_provider('ollama-dkol.service') == 'ollama'
    assert ssh.unit_provider('homebrew.mxcl.llama.cpp') == 'llamacpp'
    assert ssh.unit_provider('ollamax.service') == 'ollamax'
    def run(_, cmd):
        if 'list-unit-files' in cmd and '--user' in cmd:
            return ['ollama-dkol.service enabled enabled', 'ollama@.service static -']
        if 'list-units' in cmd and '--user' in cmd:
            return ['ollama-dkol.service loaded active running']
        return []
    monkeypatch.setattr(ssh, 'run', run)
    units = ssh.systemd(None, None)['units']
    assert [(u['id'], u['state']) for u in units] == [('user/ollama-dkol.service', 'active')]

    ss = ('LISTEN 0 4096 127.0.0.1:11435 0.0.0.0:* users:(("ollama",pid=10,fd=3))\n'
          'LISTEN 0 4096 127.0.0.1:40001 0.0.0.0:* users:(("ollama",pid=11,fd=3))\n'
          'LISTEN 0 512 127.0.0.1:34131 0.0.0.0:* users:(("llama-server",pid=12,fd=3))\n'
          'LISTEN 0 512 127.0.0.1:34251 0.0.0.0:* users:(("llama-server",pid=13,fd=3))\n')
    monkeypatch.setattr(linux_apps.subprocess, 'run', lambda *a, **kw: MagicMock(stdout=ss))
    monkeypatch.setattr(linux_apps, 'listening', lambda port: False)
    cmdlines = {'/proc/10/cmdline': b'/opt/ollama\0serve\0', '/proc/11/cmdline': b'/opt/ollama\0runner\0--port\0',
                '/proc/12/cmdline': b'/home/u/.lmstudio/extensions/backends/llama-server\0--port\0',
                '/proc/13/cmdline': b'/home/u/.local/ollama/lib/ollama/llama-server\0--port\0'}
    monkeypatch.setattr(linux_apps.Path, 'read_bytes', lambda self: cmdlines[str(self)])
    assert linux_apps.serving_ports() == {'ollama': 11435}

    transport = MagicMock()
    host = '192.168.1.11'
    from contextlib import ExitStack
    try:
        ssh_runtime.attach(host, transport, ExitStack(), ['ollama', 'lmstudio'], ports={'ollama': 11435})
        assert {k: s.port for k, s in ssh_runtime._sessions[host][2].items()} == {'ollama': 11435, 'lmstudio': 1234}
    finally:
        ssh_runtime.close_unused(set())


def test_platform_hardware_probes(monkeypatch):
    from app import ssh_probes
    import json

    def run(_, cmd, **kwargs):
        if cmd.startswith(ssh_probes.MAC):
            return ['Apple M3', '8', '8589934592', 'CPU usage: 80.0% idle', '"Device Utilization %"=35', '{"NAND":45}']
        assert cmd == ssh_probes.WINDOWS
        return [json.dumps({'cpu': 'CPU', 'ram_percent': 23, 'gpus': [
            {'index': 0, 'name': 'RTX', 'power_w': 75, 'clock_sm_mhz': 1560}]})]

    monkeypatch.setattr(ssh, 'run', run)
    mac = ssh._probe(None, 'macOS · launchd')
    assert mac['sensor_temps'] == {'NAND': 45}
    assert mac['cpu_percent'] == 20 and mac['gpus'][0]['unified_memory']
    assert ssh._probe(None, 'Windows')['gpus'][0]['clock_sm_mhz'] == 1560


def test_extended_linux_gpu_readings(monkeypatch):
    from app import linux_apps
    monkeypatch.setattr(linux_apps.subprocess, 'check_output', lambda *a, **kw:
                        '0, RTX, 16376, 300, 10, 45, 33, 150, [N/A], 1200, 800, P2')
    gpu = linux_apps.hardware()['gpus'][0]
    assert gpu['clock_sm_mhz'] == 1200 and gpu['pstate'] == 'P2' and gpu['fan_speed_pct'] is None
