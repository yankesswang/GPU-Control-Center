"""Webhook SSRF guard: fail-closed resolution and send-time IP pinning (DNS-rebinding defence)."""
import socket

import httpx
import pytest

from app import webhooks


def _addrinfo(*ips):
    return [(socket.AF_INET6 if ':' in ip else socket.AF_INET, socket.SOCK_STREAM, 6, '', (ip, 443)) for ip in ips]


@pytest.fixture
def block_private(monkeypatch):
    monkeypatch.setenv('GCC_WEBHOOK_BLOCK_PRIVATE', 'true')


def test_resolution_failure_is_rejected(block_private, monkeypatch):
    def fail(*_a, **_k):
        raise socket.gaierror('no such host')
    monkeypatch.setattr(webhooks.socket, 'getaddrinfo', fail)
    with pytest.raises(ValueError, match='could not be resolved'):
        webhooks.validate_webhook_url('https://hooks.example.com/x')


@pytest.mark.parametrize('ip', ['127.0.0.1', '10.0.0.5', '169.254.169.254', '100.64.1.1', '::1', '::ffff:127.0.0.1'])
def test_private_and_non_global_addresses_rejected(block_private, monkeypatch, ip):
    monkeypatch.setattr(webhooks.socket, 'getaddrinfo', lambda *_a, **_k: _addrinfo('93.184.216.34', ip))
    with pytest.raises(ValueError):
        webhooks.validate_webhook_url('https://hooks.example.com/x')


def test_delivery_pins_vetted_ip_and_keeps_host_and_sni(block_private, monkeypatch):
    answers = iter([_addrinfo('93.184.216.34'), _addrinfo('93.184.216.34')])
    monkeypatch.setattr(webhooks.socket, 'getaddrinfo', lambda *_a, **_k: next(answers))
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200)

    with httpx.Client(transport=httpx.MockTransport(handler)) as mock_client:
        assert webhooks.deliver_webhook({'id': 'j1', 'status': 'completed'},
                                        'https://hooks.example.com:8443/cb?x=1', client=mock_client) is True
    req = seen[0]
    assert req.url.host == '93.184.216.34'
    assert req.url.port == 8443 and req.url.path == '/cb' and req.url.query == b'x=1'
    assert req.headers['host'] == 'hooks.example.com:8443'
    assert req.extensions.get('sni_hostname') == 'hooks.example.com'


def test_delivery_refuses_when_dns_rebinds_to_private(block_private, monkeypatch):
    # First lookup (validation) is public; the send-time lookup flips to the metadata service.
    answers = iter([_addrinfo('93.184.216.34'), _addrinfo('169.254.169.254')])
    monkeypatch.setattr(webhooks.socket, 'getaddrinfo', lambda *_a, **_k: next(answers))
    calls = []
    with httpx.Client(transport=httpx.MockTransport(lambda r: calls.append(r) or httpx.Response(200))) as mock_client:
        assert webhooks.deliver_webhook({'id': 'j2', 'status': 'failed'},
                                        'https://hooks.example.com/cb', client=mock_client) is False
    assert calls == []


def test_private_targets_allowed_when_guard_disabled(monkeypatch):
    monkeypatch.delenv('GCC_WEBHOOK_BLOCK_PRIVATE', raising=False)
    assert webhooks.validate_webhook_url('http://192.168.1.20:5678/hook') == 'http://192.168.1.20:5678/hook'
    seen = []
    with httpx.Client(transport=httpx.MockTransport(lambda r: seen.append(r) or httpx.Response(204))) as mock_client:
        assert webhooks.deliver_webhook({'id': 'j3', 'status': 'completed'},
                                        'http://n8n.lan:5678/hook', client=mock_client) is True
    assert seen[0].url.host == 'n8n.lan'
