"""Unit tests for the `gpucc` CLI (`gpu_control_center_mcp.client_cli`)."""
from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import httpx
import pytest

_MCP_PKG_SRC = Path(__file__).resolve().parents[2] / 'mcp-package' / 'src'
if _MCP_PKG_SRC.is_dir() and str(_MCP_PKG_SRC) not in sys.path:
    sys.path.insert(0, str(_MCP_PKG_SRC))

import gpu_control_center_mcp  # noqa: E402
from gpu_control_center_mcp import client_cli  # noqa: E402

_PNG_1X1 = (
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a'
    'RX0AAAAASUVORK5CYII='
)


class _FakeClient:
    def __init__(self, responses: dict | None = None, raw_responses: dict | None = None):
        self.responses = responses or {}
        self.raw_responses = raw_responses or {}
        self.calls: list[tuple[str, dict]] = []

    async def call(self, name: str, arguments: dict | None = None):
        self.calls.append((name, arguments or {}))
        val = self.responses[name]
        return val(arguments or {}) if callable(val) else val

    async def raw(self, name: str, arguments: dict | None = None):
        self.calls.append((name, arguments or {}))
        val = self.raw_responses[name]
        return val(arguments or {}) if callable(val) else val


def test_package_version_matches_pyproject():
    assert gpu_control_center_mcp.__version__ == '0.3.0'


def test_exit_codes_for_ask_and_image_including_json(monkeypatch, capsys, tmp_path):
    import io

    parser = client_cli.build_parser()

    class _FakeTty(io.StringIO):
        def isatty(self) -> bool:
            return True

    monkeypatch.setattr(sys, 'stdin', _FakeTty())

    # ask timeout returns exit code 2 in both normal and --json modes
    c = _FakeClient({'run_inference': {'completed': False, 'timed_out': True, 'status': 'queued', 'job_id': 'j1'}})
    for argv in (['ask', 'hi'], ['ask', 'hi', '--json']):
        args = parser.parse_args(argv)
        code = asyncio.run(client_cli.cmd_ask(c, args))
        assert code == 2
        capsys.readouterr()

    # empty prompt returns exit code 1 (does not collide with timeout code 2)
    args = parser.parse_args(['ask'])
    assert asyncio.run(client_cli.cmd_ask(c, args)) == 1
    capsys.readouterr()

    # image timeout returns exit code 2 in both normal and --json modes
    c_img_to = _FakeClient({'generate_image': {'completed': False, 'timed_out': True, 'status': 'running', 'job_id': 'img1'}})
    for argv in (['image', 'a cube'], ['image', 'a cube', '--json']):
        args = parser.parse_args(argv)
        assert asyncio.run(client_cli.cmd_image(c_img_to, args)) == 2
        capsys.readouterr()

    # image completed but artifact not returned inline returns exit code 1
    c_img_big = _FakeClient(
        responses={'generate_image': {
            'completed': True, 'timed_out': False, 'job_id': '12345678-0000-0000-0000-000000000000',
            'model': 'comfyui:sdxl', 'node_id': 'n1', 'seed': 7,
            'images': [{'artifact_id': 'art-1'}],
        }},
        raw_responses={'get_artifact': SimpleNamespace(
            content=[SimpleNamespace(type='text', text='{"note":"too large"}')]
        )},
    )
    args = parser.parse_args(['image', 'a cube', '-o', str(tmp_path / 'big.png')])
    assert asyncio.run(client_cli.cmd_image(c_img_big, args)) == 1
    capsys.readouterr()

    # image creates missing parent directory and saves bytes cleanly
    c_img_ok = _FakeClient(
        responses=c_img_big.responses,
        raw_responses={'get_artifact': SimpleNamespace(
            content=[SimpleNamespace(type='image', mimeType='image/png', data=_PNG_1X1)]
        )},
    )
    out_file = tmp_path / 'nested' / 'dir' / 'cube.png'
    args = parser.parse_args(['image', 'a cube', '-o', str(out_file)])
    assert asyncio.run(client_cli.cmd_image(c_img_ok, args)) == 0
    assert out_file.read_bytes() == base64.b64decode(_PNG_1X1)


def test_call_args_validation_and_error_reporting(monkeypatch, capsys):
    parser = client_cli.build_parser()
    c = _FakeClient()

    with pytest.raises(client_cli.ToolError, match='Invalid JSON'):
        asyncio.run(client_cli.cmd_call(c, parser.parse_args(['call', 'list_nodes', '--args', '{bad'])))

    with pytest.raises(client_cli.ToolError, match='JSON object'):
        asyncio.run(client_cli.cmd_call(c, parser.parse_args(['call', 'list_nodes', '--args', '[1,2]'])))

    # main() only reports "cannot reach" for transport/network errors, not local errors
    async def fail_network(_args, _fn):
        raise httpx.ConnectError('connection refused')

    monkeypatch.setattr(client_cli, '_with_client', fail_network)
    with pytest.raises(SystemExit) as excinfo:
        client_cli.main(['nodes'])
    assert excinfo.value.code == 1
    assert 'cannot reach' in capsys.readouterr().err

    async def fail_local(_args, _fn):
        raise ValueError('bad local input')

    monkeypatch.setattr(client_cli, '_with_client', fail_local)
    with pytest.raises(SystemExit) as excinfo:
        client_cli.main(['nodes'])
    assert excinfo.value.code == 1
    err = capsys.readouterr().err
    assert 'cannot reach' not in err
    assert 'bad local input' in err


def test_nodes_handles_missing_gpu_metrics_and_models_runtimes(capsys):
    parser = client_cli.build_parser()

    c = _FakeClient({'list_nodes': {'nodes': [{
        'id': 'mac-mini', 'status': 'online', 'maintenance': False, 'active_job': None,
        'gpus': [{'index': 0, 'name': 'Apple M4', 'memory_used_mb': 4096, 'memory_total_mb': 32768,
                  'utilization_pct': None, 'temperature_c': None, 'power_w': None}],
    }]}})
    assert asyncio.run(client_cli.cmd_nodes(c, parser.parse_args(['nodes']))) == 0
    out = capsys.readouterr().out
    assert 'Apple M4' in out
    assert 'None' not in out

    for rt in ('vllm', 'llamacpp'):
        args = parser.parse_args(['models', '--runtime', rt])
        assert args.runtime == rt


def test_chat_honors_show_thinking_and_json(monkeypatch, capsys):
    parser = client_cli.build_parser()
    reply = {
        'completed': True, 'timed_out': False, 'text': 'Hello!',
        'result': {'thinking': 'step by step'},
    }
    c = _FakeClient({'chat': reply})

    inputs = iter(['hi', '/exit'])
    monkeypatch.setattr('builtins.input', lambda _prompt='': next(inputs))
    args = parser.parse_args(['chat', '--show-thinking'])
    assert asyncio.run(client_cli.cmd_chat(c, args)) == 0
    captured = capsys.readouterr()
    assert 'ai> Hello!' in captured.out
    assert '[thinking]\nstep by step\n[/thinking]' in captured.err

    inputs2 = iter(['hi', '/exit'])
    monkeypatch.setattr('builtins.input', lambda _prompt='': next(inputs2))
    args_json = parser.parse_args(['chat', '--json'])
    assert asyncio.run(client_cli.cmd_chat(c, args_json)) == 0
    captured2 = capsys.readouterr()
    parsed = json.loads(captured2.out)
    assert parsed['text'] == 'Hello!'
