"""Optional Web Console authentication using signed HttpOnly cookies."""
from __future__ import annotations

import base64
import hashlib
import hmac
import ipaddress
import json
import os
import secrets
import threading
import time

from fastapi import HTTPException, Request, Response
from fastapi.responses import JSONResponse

from .host_auth import verify_password

COOKIE_NAME = 'gcc_web_session'
INTERNAL_MCP_HEADER = 'X-GCC-Internal-Token'
DEFAULT_USERNAME = 'admin'
DEFAULT_TTL_SECONDS = 43200  # 12 hours
MIN_TTL_SECONDS = 300
MAX_TTL_SECONDS = 604800  # 7 days
RATE_LIMIT_WINDOW_SECONDS = 60
RATE_LIMIT_MAX_FAILURES = 8
MAX_FAILED_ATTEMPT_KEYS = 4096

EXEMPT_API_PATHS = frozenset({
    '/api/auth/status',
    '/api/auth/login',
    '/api/auth/logout',
})

_EPHEMERAL_FALLBACK = secrets.token_hex(32)
_rate_lock = threading.Lock()
_failed_attempts: dict[str, list[float]] = {}


def configured_password() -> str:
    return os.getenv('WEB_AUTH_PASSWORD', '')


def is_enabled() -> bool:
    return bool(configured_password().strip())


def configured_username() -> str:
    return os.getenv('WEB_AUTH_USERNAME', '').strip() or DEFAULT_USERNAME


def ttl_seconds() -> int:
    try:
        value = int(os.getenv('WEB_AUTH_TTL_SECONDS', str(DEFAULT_TTL_SECONDS)))
        return max(MIN_TTL_SECONDS, min(value, MAX_TTL_SECONDS))
    except ValueError:
        return DEFAULT_TTL_SECONDS


def _signing_key() -> bytes:
    secret = os.getenv('WEB_AUTH_SECRET', '').strip() or _EPHEMERAL_FALLBACK
    return hmac.new(b'gcc-web-auth-v1', secret.encode('utf-8'), hashlib.sha256).digest()


def _credential_fingerprint() -> str:
    material = f'{configured_username()}:{configured_password()}'.encode('utf-8')
    return hmac.new(_signing_key(), material, hashlib.sha256).hexdigest()[:16]


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b'=').decode('ascii')


def _b64url_decode(encoded: str) -> bytes:
    pad = '=' * (-len(encoded) % 4)
    return base64.urlsafe_b64decode((encoded + pad).encode('ascii'))


def _sign_payload(payload: dict) -> str:
    body = _b64url_encode(json.dumps(payload, separators=(',', ':'), sort_keys=True).encode('utf-8'))
    sig = _b64url_encode(hmac.new(_signing_key(), body.encode('ascii'), hashlib.sha256).digest())
    return f'{body}.{sig}'


def _verify_payload(token: str | None) -> dict | None:
    if not token or '.' not in token:
        return None
    body, sig = token.rsplit('.', 1)
    expected = _b64url_encode(hmac.new(_signing_key(), body.encode('ascii'), hashlib.sha256).digest())
    if not hmac.compare_digest(sig.encode('utf-8'), expected.encode('utf-8')):
        return None
    try:
        data = json.loads(_b64url_decode(body))
        return data if isinstance(data, dict) else None
    except (ValueError, TypeError):
        return None


def _unwrap_ip(raw_ip: str | None) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    if not raw_ip or not isinstance(raw_ip, str):
        return None
    cleaned = raw_ip.strip()
    if cleaned.startswith('[') and cleaned.endswith(']'):
        cleaned = cleaned[1:-1].strip()
    if '%' in cleaned:
        cleaned = cleaned.split('%', 1)[0].strip()
    if not cleaned:
        return None
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError:
        return None
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped
    return addr


def parse_trusted_proxies() -> list[ipaddress.IPv4Network | ipaddress.IPv6Network]:
    raw = os.getenv('TRUSTED_PROXIES', '').strip()
    if not raw:
        return []
    networks: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    for part in raw.split(','):
        item = part.strip()
        if not item:
            continue
        if item.startswith('[') and item.endswith(']'):
            item = item[1:-1].strip()
        try:
            net = ipaddress.ip_network(item, strict=False)
        except ValueError:
            continue
        if isinstance(net, ipaddress.IPv6Network) and net.network_address.ipv4_mapped is not None and net.prefixlen >= 96:
            mapped_addr = net.network_address.ipv4_mapped
            v4_prefix = net.prefixlen - 96
            networks.append(ipaddress.ip_network(f'{mapped_addr}/{v4_prefix}', strict=False))
        else:
            networks.append(net)
    return networks


def is_trusted_proxy(ip: str | None) -> bool:
    addr = _unwrap_ip(ip)
    if addr is None:
        return False
    for net in parse_trusted_proxies():
        if addr.version == net.version and addr in net:
            return True
    return False


def extract_client_ip(request: Request) -> str:
    if request.client is None or not request.client.host:
        return 'unknown'
    peer_raw = request.client.host.strip()
    peer_addr = _unwrap_ip(peer_raw)
    peer_str = str(peer_addr) if peer_addr is not None else peer_raw
    if not is_trusted_proxy(peer_raw):
        return peer_str

    xff = request.headers.get('x-forwarded-for', '')
    if not xff.strip():
        return peer_str

    trusted_nets = parse_trusted_proxies()
    last_valid: str | None = None
    for hop in reversed(xff.split(',')):
        addr = _unwrap_ip(hop)
        if addr is None:
            continue
        hop_str = str(addr)
        last_valid = hop_str
        if not any(addr.version == net.version and addr in net for net in trusted_nets):
            return hop_str
    return last_valid or peer_str


def is_secure_request(request: Request) -> bool:
    if request.url.scheme == 'https':
        return True
    peer = request.client.host if request.client else None
    if is_trusted_proxy(peer):
        proto = request.headers.get('x-forwarded-proto', '').split(',')[0].strip().lower()
        return proto == 'https'
    return False


_is_secure_request = is_secure_request


def verify_credentials(username: str, password: str) -> bool:
    """Verify username and password in constant time (plaintext or scrypt$ hash)."""
    expected_password = configured_password()
    if not expected_password.strip():
        return False
    expected_username = configured_username()
    user_ok = hmac.compare_digest(
        (username or '').encode('utf-8'),
        expected_username.encode('utf-8'),
    )
    if expected_password.startswith('scrypt$'):
        pass_ok = verify_password(password or '', expected_password)
    else:
        pass_ok = hmac.compare_digest(
            (password or '').encode('utf-8'),
            expected_password.encode('utf-8'),
        )
    return user_ok and pass_ok


def issue_session(request: Request, response: Response, username: str) -> None:
    now_ts = time.time()
    ttl = ttl_seconds()
    exp = int(now_ts + ttl)
    signed = _sign_payload({
        'u': username,
        'e': exp,
        'f': _credential_fingerprint(),
    })
    response.set_cookie(
        key=COOKIE_NAME,
        value=signed,
        max_age=ttl,
        httponly=True,
        samesite='lax',
        secure=is_secure_request(request),
        path='/',
    )


def clear_session(request: Request, response: Response) -> None:
    response.delete_cookie(
        key=COOKIE_NAME,
        path='/',
        samesite='lax',
        httponly=True,
        secure=is_secure_request(request),
    )


def get_authenticated_username(request: Request) -> str | None:
    """Return authenticated username from valid session cookie, else None."""
    if not is_enabled():
        return None
    data = _verify_payload(request.cookies.get(COOKIE_NAME))
    if not data:
        return None
    user = data.get('u')
    exp = data.get('e')
    fp = data.get('f')
    if (
        not isinstance(user, str)
        or not isinstance(exp, int)
        or isinstance(exp, bool)
        or not isinstance(fp, str)
    ):
        return None
    if exp <= time.time():
        return None
    if not hmac.compare_digest(fp.encode('utf-8'), _credential_fingerprint().encode('utf-8')):
        return None
    if not hmac.compare_digest(user.encode('utf-8'), configured_username().encode('utf-8')):
        return None
    return user


def has_valid_internal_mcp_token(request: Request) -> bool:
    expected = os.getenv('MCP_INTERNAL_SECRET', '').strip()
    provided = request.headers.get('x-gcc-internal-token', '').strip()
    if not expected or not provided:
        return False
    return hmac.compare_digest(expected.encode('utf-8'), provided.encode('utf-8'))


def path_requires_web_auth(path: str) -> bool:
    """Return True if path is a management /api/* route guarded by Web Auth."""
    if path != '/api' and not path.startswith('/api/'):
        return False
    if path in EXEMPT_API_PATHS:
        return False
    if path == '/api/agent' or path.startswith('/api/agent/'):
        return False
    if path == '/api/v1' or path.startswith('/api/v1/'):
        return False
    return True


def _prune_failed_attempts_locked(cutoff: float) -> None:
    expired = [k for k, timestamps in _failed_attempts.items() if not timestamps or timestamps[-1] < cutoff]
    for k in expired:
        _failed_attempts.pop(k, None)
    while len(_failed_attempts) >= MAX_FAILED_ATTEMPT_KEYS:
        oldest_key = next(iter(_failed_attempts))
        _failed_attempts.pop(oldest_key, None)


def check_rate_limit(request: Request) -> None:
    key = extract_client_ip(request)
    cutoff = time.monotonic() - RATE_LIMIT_WINDOW_SECONDS
    with _rate_lock:
        recent = [ts for ts in _failed_attempts.get(key, []) if ts >= cutoff]
        if recent:
            _failed_attempts[key] = recent
        else:
            _failed_attempts.pop(key, None)
        if len(recent) >= RATE_LIMIT_MAX_FAILURES:
            raise HTTPException(429, 'Too many failed login attempts. Try again later.')


def record_auth_failure(request: Request) -> None:
    key = extract_client_ip(request)
    now_mono = time.monotonic()
    cutoff = now_mono - RATE_LIMIT_WINDOW_SECONDS
    with _rate_lock:
        recent = [ts for ts in _failed_attempts.get(key, []) if ts >= cutoff]
        recent.append(now_mono)
        if key not in _failed_attempts and len(_failed_attempts) >= MAX_FAILED_ATTEMPT_KEYS:
            _prune_failed_attempts_locked(cutoff)
        _failed_attempts.pop(key, None)
        _failed_attempts[key] = recent


def clear_auth_failures(request: Request) -> None:
    key = extract_client_ip(request)
    with _rate_lock:
        _failed_attempts.pop(key, None)


def reset_rate_limit() -> None:
    with _rate_lock:
        _failed_attempts.clear()


class WebAuthMiddleware:
    """Pure ASGI middleware guarding management /api/* routes when WEB_AUTH_PASSWORD is set."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or not is_enabled():
            await self.app(scope, receive, send)
            return
        path = scope.get('path', '')
        if not path_requires_web_auth(path):
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        if has_valid_internal_mcp_token(request) or get_authenticated_username(request) is not None:
            await self.app(scope, receive, send)
            return
        response = JSONResponse(
            {
                'detail': 'Web console authentication required.',
                'code': 'web_auth_required',
            },
            status_code=401,
            headers={'X-GCC-Web-Auth-Required': '1'},
        )
        await response(scope, receive, send)
