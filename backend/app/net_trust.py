"""Trusted-proxy aware client address and scheme resolution.

`X-Forwarded-For` / `X-Forwarded-Proto` are only honoured when the direct peer
is a trusted proxy (TRUSTED_PROXIES, comma-separated IPs or CIDRs). The default
trusts loopback and the Docker bridge range so the bundled nginx container and
local docker-proxy connections work, while LAN clients that reach the API port
directly cannot spoof their address to evade login rate limits.
"""
from __future__ import annotations

import ipaddress
import os
from functools import lru_cache

DEFAULT_TRUSTED_PROXIES = '127.0.0.0/8,::1/128,172.16.0.0/12'

IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network
IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address


@lru_cache(maxsize=8)
def _parse_networks(raw: str) -> tuple[IPNetwork, ...]:
    networks: list[IPNetwork] = []
    for item in raw.split(','):
        item = item.strip()
        if not item:
            continue
        try:
            networks.append(ipaddress.ip_network(item, strict=False))
        except ValueError:
            continue
    return tuple(networks)


def trusted_networks() -> tuple[IPNetwork, ...]:
    raw = os.getenv('TRUSTED_PROXIES')
    return _parse_networks(DEFAULT_TRUSTED_PROXIES if raw is None else raw)


def _parse_ip(value: str | None) -> IPAddress | None:
    if not value:
        return None
    value = value.strip()
    if value.startswith('[') and ']' in value:
        value = value[1:value.index(']')]
    try:
        addr = ipaddress.ip_address(value)
    except ValueError:
        return None
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped
    return addr


def is_trusted_proxy(value: str | None) -> bool:
    addr = _parse_ip(value)
    return addr is not None and any(addr in net for net in trusted_networks())


def _peer_host(request) -> str:
    client = getattr(request, 'client', None)
    return client.host if client and client.host else 'unknown'


def client_ip(request) -> str:
    """Return the originating client address, walking X-Forwarded-For only through trusted proxies."""
    peer = _peer_host(request)
    if not is_trusted_proxy(peer):
        return peer
    hops = [h.strip() for h in request.headers.get('x-forwarded-for', '').split(',') if h.strip()]
    if not hops:
        return peer
    for hop in reversed(hops):
        addr = _parse_ip(hop)
        if addr is None:
            # Malformed entry: stop trusting the chain and attribute to the last trusted hop.
            return peer
        if not any(addr in net for net in trusted_networks()):
            return str(addr)
    first = _parse_ip(hops[0])
    return str(first) if first is not None else peer


def is_secure_request(request) -> bool:
    if request.url.scheme == 'https':
        return True
    if not is_trusted_proxy(_peer_host(request)):
        return False
    proto = request.headers.get('x-forwarded-proto', '').split(',')[0].strip().lower()
    return proto == 'https'
