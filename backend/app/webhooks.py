"""Webhook URL validation, HMAC-SHA256 signing, and resilient delivery for job events."""
from __future__ import annotations

import atexit
from concurrent.futures import ThreadPoolExecutor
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
_WEBHOOK_WORKERS = 4

_executor_lock = threading.Lock()
_webhook_executor: ThreadPoolExecutor | None = None


def _get_executor() -> ThreadPoolExecutor:
    global _webhook_executor
    with _executor_lock:
        if _webhook_executor is None:
            _webhook_executor = ThreadPoolExecutor(
                max_workers=_WEBHOOK_WORKERS,
                thread_name_prefix='gcc-webhook',
            )
            atexit.register(_shutdown_executor)
        return _webhook_executor


def _shutdown_executor() -> None:
    global _webhook_executor
    with _executor_lock:
        if _webhook_executor is not None:
            _webhook_executor.shutdown(wait=False, cancel_futures=False)
            _webhook_executor = None


def _block_private_enabled() -> bool:
    return os.getenv('GCC_WEBHOOK_BLOCK_PRIVATE', 'true').strip().lower() == 'true'


def _unwrap_ip(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped
    return addr


def _is_disallowed_ip(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    unwrapped = _unwrap_ip(addr)
    return (
        not unwrapped.is_global
        or unwrapped.is_private
        or unwrapped.is_loopback
        or unwrapped.is_link_local
        or unwrapped.is_reserved
        or unwrapped.is_multicast
        or unwrapped.is_unspecified
    )


def _resolve_and_validate_webhook_url(url: str) -> tuple[str, str | None, str | None]:
    """Validate webhook URL and return (cleaned_url, pinned_ip, original_hostname)."""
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

    raw_host = parsed.hostname
    host = raw_host.lower().rstrip('.')
    if not _block_private_enabled():
        return cleaned, None, raw_host

    if host == 'localhost' or host.endswith('.localhost'):
        raise ValueError('Webhook URL host cannot be loopback/private')

    try:
        ip = ipaddress.ip_address(host.split('%', 1)[0])
    except ValueError:
        ip = None

    if ip is not None:
        if _is_disallowed_ip(ip):
            raise ValueError('Webhook URL IP cannot be private, loopback, or link-local')
        return cleaned, None, raw_host

    port = parsed.port or (443 if parsed.scheme == 'https' else 80)
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError(f'Webhook URL DNS resolution failed for {host}') from exc

    if not infos:
        raise ValueError(f'Webhook URL DNS resolution returned no addresses for {host}')

    pinned_ip: str | None = None
    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        resolved_ip_str = str(sockaddr[0]).split('%', 1)[0]
        try:
            resolved_ip = ipaddress.ip_address(resolved_ip_str)
        except ValueError as exc:
            raise ValueError('Webhook URL resolved to an invalid IP address') from exc
        if _is_disallowed_ip(resolved_ip):
            raise ValueError('Webhook URL resolves to a private, loopback, or link-local IP')
        if pinned_ip is None:
            pinned_ip = str(_unwrap_ip(resolved_ip))

    if pinned_ip is None:
        raise ValueError(f'Webhook URL DNS resolution returned no usable addresses for {host}')

    return cleaned, pinned_ip, raw_host


def validate_webhook_url(url: str) -> str:
    cleaned, _pinned_ip, _orig_host = _resolve_and_validate_webhook_url(url)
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
        cleaned_url, pinned_ip, orig_host = _resolve_and_validate_webhook_url(webhook_url)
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
    if owns_client:
        http_client = httpx.Client(
            timeout=_WEBHOOK_TIMEOUT_S,
            follow_redirects=False,
            trust_env=False,
        )
    else:
        http_client = client

    target_url: str | httpx.URL = cleaned_url
    req_headers = dict(headers)
    extensions: dict[str, str] | None = None
    if owns_client and pinned_ip and orig_host:
        parsed_httpx = httpx.URL(cleaned_url)
        target_url = parsed_httpx.copy_with(host=pinned_ip)
        req_headers['Host'] = parsed_httpx.netloc.decode('ascii')
        if parsed_httpx.scheme == 'https':
            extensions = {'sni_hostname': orig_host}

    max_attempts = 1 + len(_RETRY_DELAYS_S)

    try:
        for attempt in range(max_attempts):
            try:
                post_kwargs: dict = {
                    'content': body_bytes,
                    'headers': req_headers,
                    'timeout': _WEBHOOK_TIMEOUT_S,
                }
                if extensions is not None:
                    post_kwargs['extensions'] = extensions
                response = http_client.post(target_url, **post_kwargs)
                status_code = response.status_code
                if 200 <= status_code < 300:
                    return True
                if 400 <= status_code < 500 or 300 <= status_code < 400:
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
    _get_executor().submit(deliver_webhook, snapshot, cleaned_url, webhook_secret)
