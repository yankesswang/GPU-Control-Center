"""Discover supported remote runtime services on their default ports."""
from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import re
import socket
import time
from ipaddress import ip_address
from urllib.parse import urlsplit

import httpx
from pydantic import AnyHttpUrl, BaseModel, Field, SecretStr, field_validator

from .host_auth import validate_new_password

DEFAULT_PORTS = {'lmstudio': 1234, 'ollama': 11434, 'comfyui': 8188, 'vllm': 8000, 'llamacpp': 8080}
PROBE_PATHS = {
    'lmstudio': '/api/v1/models',
    'ollama': '/api/tags',
    'comfyui': '/system_stats',
    'vllm': '/v1/models',
    'llamacpp': '/v1/models',
}

_ZERO_NET_V4 = ipaddress.ip_network('0.0.0.0/8')
_AWS_METADATA_V6 = ipaddress.ip_address('fd00:ec2::254')
_METADATA_HOSTS = frozenset({
    'metadata.google.internal',
    'metadata.goog',
    'metadata.azure.internal',
    'instance-data',
})


def _allow_loopback_connections() -> bool:
    # Hosts reached through an SSH/Tailscale port forward are registered on 127.0.0.1, so loopback stays
    # allowed by default; set GCC_ALLOW_LOOPBACK_CONNECTIONS=false to refuse it.
    return os.getenv('GCC_ALLOW_LOOPBACK_CONNECTIONS', 'true').strip().lower() == 'true'


def _unwrap_ip(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped
    return addr


def _validate_target_ip(addr: ipaddress.IPv4Address | ipaddress.IPv6Address, *, allow_loopback: bool) -> None:
    unwrapped = _unwrap_ip(addr)
    if unwrapped.is_link_local or unwrapped == _AWS_METADATA_V6:
        raise ValueError('不允許連線至 Link-Local 或雲端 Metadata 位址。')
    if unwrapped.is_unspecified or (isinstance(unwrapped, ipaddress.IPv4Address) and unwrapped in _ZERO_NET_V4):
        raise ValueError('不允許連線至未指定位址。')
    if unwrapped.is_multicast:
        raise ValueError('不允許連線至 Multicast 位址。')
    if unwrapped.is_loopback and not allow_loopback:
        raise ValueError('不允許連線至本機迴環位址 (loopback)。')


def validate_connection_origin(origin: str) -> str:
    parsed = urlsplit(origin)
    raw_host = (parsed.hostname or '').strip()
    if not raw_host:
        raise ValueError('請輸入有效的主機 IP 或名稱。')
    host = raw_host.lower().rstrip('.')
    allow_loopback = _allow_loopback_connections()

    if host in _METADATA_HOSTS:
        raise ValueError('不允許連線至雲端 Metadata 位址。')
    if (host == 'localhost' or host.endswith('.localhost')) and not allow_loopback:
        raise ValueError('不允許連線至本機迴環位址 (loopback)。')

    ip_literal: ipaddress.IPv4Address | ipaddress.IPv6Address | None
    try:
        ip_literal = ipaddress.ip_address(host.split('%', 1)[0])
    except ValueError:
        ip_literal = None

    if ip_literal is not None:
        _validate_target_ip(ip_literal, allow_loopback=allow_loopback)
        return origin

    port = parsed.port or (443 if parsed.scheme == 'https' else 80)
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError:
        # Allow unresolvable synthetic hostnames (e.g. unit-test MockTransport hosts) to reach transport.
        return origin

    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        ip_str = str(sockaddr[0]).split('%', 1)[0]
        try:
            resolved_ip = ipaddress.ip_address(ip_str)
        except ValueError:
            continue
        _validate_target_ip(resolved_ip, allow_loopback=allow_loopback)

    return origin


class ConnectionInput(BaseModel):
    url: str = Field(min_length=1, max_length=500)

    @field_validator('url')
    @classmethod
    def origin_only(cls, value):
        value = value.strip()
        if '://' not in value:
            value = 'http://' + value
        validated = AnyHttpUrl(value)
        if validated.username or validated.password or validated.path not in ('', '/') or validated.query or validated.fragment:
            raise ValueError('請輸入主機 IP 或名稱，不含路徑或帳密。')
        cleaned = str(validated).rstrip('/')
        return validate_connection_origin(cleaned)


class AddConnectionInput(ConnectionInput):
    name: str = Field(pattern=r'^[a-zA-Z0-9][a-zA-Z0-9._-]{0,99}$')
    password: str | None = Field(default=None, max_length=128)
    # Register a reachable-over-SSH host with no runtime listening yet; the
    # caller pairs SSH next and runtime autostart starts the default runtime.
    ssh_setup: bool = False

    @field_validator('password')
    @classmethod
    def check_password(cls, value):
        if value is None or value == '':
            return None
        return validate_new_password(value)


class RemoteAddressUpdate(BaseModel):
    address: str = Field(min_length=1, max_length=255)
    operation_password: SecretStr | None = None

    @field_validator('address')
    @classmethod
    def host_only(cls, value: str) -> str:
        host = value.strip().lower()
        if host.startswith('[') and host.endswith(']') and ':' in host:
            host = host[1:-1]
        if '%' not in host:
            try:
                return str(ip_address(host))
            except ValueError:
                pass
        label = r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?'
        if re.fullmatch(rf'{label}(?:\.{label})*\.?', host) and not re.fullmatch(r'[0-9.]+', host):
            return host
        raise ValueError('Enter an IP address or hostname without a scheme or port.')


def move_service_origins(services: dict[str, str], host: str) -> dict[str, str]:
    authority = f'[{host}]' if ':' in host else host
    moved = {}
    for provider, origin in services.items():
        parsed = urlsplit(origin)
        netloc = f'{authority}:{parsed.port}' if parsed.port is not None else authority
        moved[provider] = parsed._replace(netloc=netloc).geturl()
    return moved


def service_origins(address):
    parsed = urlsplit(address)
    host = parsed.hostname
    authority = f'[{host}]' if ':' in host else host
    return {provider: (address if parsed.port is not None else f'{parsed.scheme}://{authority}:{port}')
            for provider, port in DEFAULT_PORTS.items()}


async def read_json(client, path):
    async with client.stream('GET', path) as response:
        if response.status_code != 200:
            return None, response.status_code
        content = bytearray()
        async for chunk in response.aiter_bytes():
            content.extend(chunk)
            if len(content) > 1048576:
                return None, 200
        try:
            return json.loads(content), 200
        except (ValueError, UnicodeError):
            return None, 200


async def probe_service(provider, origin):
    started = time.monotonic()
    try:
        async with asyncio.timeout(4):
            async with httpx.AsyncClient(base_url=origin, timeout=3, follow_redirects=False, trust_env=False) as client:
                data, status = await read_json(client, PROBE_PATHS[provider])
                if status in (401, 403):
                    return {'provider': provider, 'ok': False, 'reason': '服務要求 API 認證'}
                if provider in ('vllm', 'llamacpp'):
                    valid = (
                        isinstance(data, dict)
                        and isinstance(data.get('data'), list)
                        and all(isinstance(m, dict) and isinstance(m.get('id'), str) for m in data['data'])
                        and not any(
                            str(m.get('owned_by', '')).lower() == 'gpu-control-center'
                            for m in data['data']
                        )
                    )
                    if valid and provider == 'vllm':
                        has_sig = any(
                            str(m.get('owned_by', '')).lower() == 'vllm'
                            for m in data['data']
                        )
                        if not has_sig:
                            ver_data, ver_status = await read_json(client, '/version')
                            has_sig = (
                                ver_status == 200
                                and isinstance(ver_data, dict)
                                and 'version' in ver_data
                                and ver_data['version'] is not None
                            )
                        valid = has_sig
                    elif valid and provider == 'llamacpp':
                        has_sig = any(
                            str(m.get('owned_by', '')).lower() == 'llamacpp'
                            for m in data['data']
                        )
                        if not has_sig:
                            props_data, props_status = await read_json(client, '/props')
                            has_sig = (
                                props_status == 200
                                and isinstance(props_data, dict)
                                and ('default_generation_settings' in props_data or 'total_slots' in props_data)
                            )
                        valid = has_sig
                    if not valid:
                        return {'provider': provider, 'ok': False, 'reason': '回應不符合此服務格式'}
                    return {
                        'provider': provider,
                        'ok': True,
                        'url': origin,
                        'model_count': len(data.get('data', [])),
                        'latency_ms': round((time.monotonic() - started) * 1000),
                    }
        valid = isinstance(data, dict) and (
            isinstance(data.get('models'), list) if provider in ('lmstudio', 'ollama')
            else isinstance(data.get('system'), dict) and isinstance(data.get('devices'), list))
        if valid and provider == 'lmstudio':
            valid = all(isinstance(m, dict) and isinstance(m.get('key'), str) and m.get('type') in ('llm', 'embedding') for m in data['models'])
        if valid and provider == 'ollama':
            valid = all(isinstance(m, dict) and isinstance(m.get('name'), str) for m in data['models'])
        if not valid:
            return {'provider': provider, 'ok': False, 'reason': '回應不符合此服務格式'}
        return {'provider': provider, 'ok': True, 'url': origin,
                'model_count': len(data.get('models', [])), 'latency_ms': round((time.monotonic() - started) * 1000)}
    except (TimeoutError, httpx.TimeoutException):
        return {'provider': provider, 'ok': False, 'reason': '連線逾時'}
    except (httpx.HTTPError, OSError):
        return {'provider': provider, 'ok': False, 'reason': '無法建立連線'}


async def discover_services(address):
    validate_connection_origin(address)
    probes = await asyncio.gather(*(probe_service(provider, origin) for provider, origin in service_origins(address).items()))
    services = [item for item in probes if item['ok']]
    return {'ok': bool(services), 'services': services, 'checks': probes,
            'message': '已找到可連線的服務。' if services else '未找到可用服務，請確認遠端服務已啟動並允許區網連線。'}
