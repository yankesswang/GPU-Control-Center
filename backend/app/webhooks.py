"""Webhook URL validation, HMAC-SHA256 signing, and resilient delivery for job events."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import socket
import threading
import time
from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)

_MAX_WEBHOOK_URL_LENGTH = 1000
_WEBHOOK_TIMEOUT_S = 10.0
_RETRY_DELAYS_S = (0.5, 1.5)


def _is_disallowed_ip(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_reserved
        or addr.is_multicast
        or addr.is_unspecified
        or not addr.is_global  # e.g. CGNAT 100.64.0.0/10 and other non-routable ranges
    )


def _block_private_enabled() -> bool:
    return os.getenv('GCC_WEBHOOK_BLOCK_PRIVATE', 'false').strip().lower() == 'true'


def _resolve_public_addresses(hostname: str, port: int) -> list[str]:
    """Resolve `hostname` and return its addresses, failing closed on errors or any private address."""
    host = hostname.lower().rstrip('.')
    if host == 'localhost' or host.endswith('.localhost'):
        raise ValueError('Webhook URL host cannot be loopback/private')
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        if _is_disallowed_ip(literal):
            raise ValueError('Webhook URL IP cannot be private, loopback, or link-local')
        return [str(literal)]
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError('Webhook URL host could not be resolved') from exc
    addresses: list[str] = []
    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        try:
            resolved_ip = ipaddress.ip_address(sockaddr[0])
        except ValueError:
            continue
        if _is_disallowed_ip(resolved_ip):
            raise ValueError('Webhook URL resolves to a private, loopback, or link-local IP')
        if str(resolved_ip) not in addresses:
            addresses.append(str(resolved_ip))
    if not addresses:
        raise ValueError('Webhook URL host could not be resolved')
    return addresses


def _pinned_request_target(url: str) -> tuple[str, dict[str, str], dict[str, str]]:
    """Resolve once at send time and connect to that vetted IP, closing the DNS-rebinding window.

    Returns (request_url, extra_headers, extensions). The Host header and TLS SNI keep the
    original hostname so virtual hosting and certificate verification are unchanged.
    """
    if not _block_private_enabled():
        return url, {}, {}
    target = httpx.URL(url)
    hostname = target.host
    addresses = _resolve_public_addresses(hostname, target.port or (443 if target.scheme == 'https' else 80))
    try:
        ipaddress.ip_address(hostname)
        return url, {}, {}  # Already an IP literal, validated above.
    except ValueError:
        pass
    pinned = target.copy_with(host=addresses[0])
    host_header = hostname if target.port is None else f'{hostname}:{target.port}'
    extensions = {'sni_hostname': hostname} if target.scheme == 'https' else {}
    return str(pinned), {'Host': host_header}, extensions


def validate_webhook_url(url: str) -> str:
    if not isinstance(url, str):
        raise ValueError('Webhook URL must be a string')
    cleaned = url.strip()
    if not cleaned:
        raise ValueError('Webhook URL must not be empty')
    if len(cleaned) > _MAX_WEBHOOK_URL_LENGTH:
        raise ValueError(f'Webhook URL exceeds maximum length of {_MAX_WEBHOOK_URL_LENGTH}')

    parsed = urlparse(cleaned)
    if parsed.scheme not in ('http', 'https'):
        raise ValueError('Webhook URL scheme must be http or https')
    if not parsed.netloc or not parsed.hostname:
        raise ValueError('Webhook URL must include a valid host')
    if parsed.username is not None or parsed.password is not None:
        raise ValueError('Webhook URL must not contain embedded credentials')

    if _block_private_enabled():
        _resolve_public_addresses(parsed.hostname, parsed.port or (443 if parsed.scheme == 'https' else 80))

    return cleaned


def sign_webhook_payload(body_bytes: bytes, secret: str) -> str:
    digest = hmac.new(secret.encode('utf-8'), body_bytes, hashlib.sha256).hexdigest()
    return f'sha256={digest}'


def build_webhook_payload(job_dict: dict) -> dict:
    status = str(job_dict.get('status') or 'unknown')
    job_id = job_dict.get('id') if job_dict.get('id') is not None else job_dict.get('job_id')
    return {
        'event': f'job.{status}',
        'timestamp': datetime.now(timezone.utc).isoformat(),
        'job_id': job_id,
        'status': status,
        'name': job_dict.get('name'),
        'source': job_dict.get('source'),
        'model': job_dict.get('model'),
        'node_id': job_dict.get('node_id'),
        'error': job_dict.get('error'),
        'result': job_dict.get('result'),
    }


def deliver_webhook(
    job_dict: dict,
    webhook_url: str,
    webhook_secret: str | None = None,
    *,
    client: httpx.Client | None = None,
) -> bool:
    try:
        cleaned_url = validate_webhook_url(webhook_url)
    except ValueError as exc:
        logger.warning('Skipping invalid webhook URL %r: %s', webhook_url, exc)
        return False

    try:
        payload = build_webhook_payload(job_dict)
        body_bytes = json.dumps(
            payload,
            ensure_ascii=False,
            separators=(',', ':'),
            default=str,
        ).encode('utf-8')
    except Exception as exc:
        logger.warning('Failed to serialize webhook payload for job %r: %s', job_dict.get('id'), exc)
        return False

    headers = {
        'Content-Type': 'application/json',
        'X-GCC-Event': str(payload['event']),
        'X-GCC-Job-Id': str(payload['job_id'] or ''),
    }
    if webhook_secret:
        headers['X-GCC-Signature'] = sign_webhook_payload(body_bytes, webhook_secret)

    owns_client = client is None
    http_client = client or httpx.Client(timeout=_WEBHOOK_TIMEOUT_S, follow_redirects=False)
    max_attempts = 1 + len(_RETRY_DELAYS_S)

    try:
        for attempt in range(max_attempts):
            try:
                request_url, pin_headers, extensions = _pinned_request_target(cleaned_url)
            except ValueError as exc:
                # Send-time resolution no longer passes the private-address policy (e.g. DNS rebinding).
                logger.warning('Refusing webhook delivery to %s for job %s: %s', cleaned_url, payload['job_id'], exc)
                return False
            try:
                response = http_client.post(
                    request_url,
                    content=body_bytes,
                    headers={**headers, **pin_headers},
                    timeout=_WEBHOOK_TIMEOUT_S,
                    follow_redirects=False,
                    extensions=extensions or None,
                )
                status_code = response.status_code
                if 200 <= status_code < 300:
                    return True
                if 400 <= status_code < 500:
                    logger.warning(
                        'Webhook delivery to %s rejected with HTTP %s for job %s',
                        cleaned_url,
                        status_code,
                        payload['job_id'],
                    )
                    return False
                logger.warning(
                    'Webhook delivery to %s returned HTTP %s (attempt %s/%s) for job %s',
                    cleaned_url,
                    status_code,
                    attempt + 1,
                    max_attempts,
                    payload['job_id'],
                )
            except Exception as exc:
                logger.warning(
                    'Webhook delivery error to %s (attempt %s/%s) for job %s: %s',
                    cleaned_url,
                    attempt + 1,
                    max_attempts,
                    payload['job_id'],
                    exc,
                )
            if attempt < len(_RETRY_DELAYS_S):
                time.sleep(_RETRY_DELAYS_S[attempt])
        return False
    finally:
        if owns_client:
            try:
                http_client.close()
            except Exception:
                pass


def schedule_webhook_delivery(
    job_dict: dict,
    webhook_url: str | None,
    webhook_secret: str | None = None,
) -> None:
    if not webhook_url:
        return
    try:
        cleaned_url = validate_webhook_url(webhook_url)
    except ValueError as exc:
        logger.warning('Refusing to schedule invalid webhook URL %r: %s', webhook_url, exc)
        return
    snapshot = dict(job_dict)
    thread = threading.Thread(
        target=deliver_webhook,
        args=(snapshot, cleaned_url, webhook_secret),
        name='gcc-webhook-delivery',
        daemon=True,
    )
    thread.start()
