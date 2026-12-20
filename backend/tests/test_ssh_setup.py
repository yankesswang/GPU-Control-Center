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
    from app import main
    from app.models import Node
    from app.remote_connections import worker_environment

    engine = create_engine('sqlite://')
    Node.__table__.create(engine)
    session = sessionmaker(engine)
    monkeypatch.setattr(main, 'Session', session)
    login = ssh.Registration(name=' 工作站 4090 ', ip='192.168.1.2', username='demo', password='test', fingerprint='checked')
    authenticate = MagicMock(side_effect=HTTPException(403, 'denied'))
    monkeypatch.setattr(ssh, 'connect', authenticate)
    with pytest.raises(HTTPException):
        main.register_ssh_host(login, None)
    with session() as db:
        assert db.scalar(select(Node)) is None

    authenticate.side_effect = None
    authenticate.return_value = str(login.ip)
    assert main.register_ssh_host(login, None) == {'created': True, 'id': str(login.ip), 'name': '工作站 4090'}
    assert main.register_ssh_host(login, None)['created'] is False
    with session() as db:
        node = db.scalars(select(Node)).one()
        assert node.name == '工作站 4090'
        assert node.auth_password_hash is None
        assert node.connection_services == {}
        assert node.connection_host == str(login.ip)
        assert worker_environment(node)['OLLAMA_URL'] == 'http://192.168.1.2:11434'


def test_remote_installed_without_listener(monkeypatch):
    from app import linux_apps as apps
    commands = []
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
