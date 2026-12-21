"""API token authentication, role checks and job source attribution."""
from __future__ import annotations

import hmac
import os
from dataclasses import dataclass
from typing import Literal

from fastapi import Header, HTTPException, Request

from .. import db as database
from .. import web_auth
from ..api_tokens import active_token_exists, find_api_token, record_token_use
from ..mcp_auth import (
    DEFAULT_ALLOWED_APIS,
    ROLE_LEVEL,
    role_allows,
)


@dataclass(frozen=True)
class ApiCaller:
    authenticated: bool
    role: str
    source_tag: str | None
    client_name: str
    token_id: str | None = None


def _extract_raw_token(authorization: str | None, x_api_key: str | None) -> str:
    if authorization:
        stripped = authorization.strip()
        if stripped.lower().startswith('bearer '):
            tok = stripped[7:].strip()
            if tok:
                return tok
    if x_api_key:
        return x_api_key.strip()
    return ''


def _default_api_role() -> str:
    raw = (
        os.getenv('EXTERNAL_API_DEFAULT_ROLE')
        or os.getenv('MCP_DEFAULT_ROLE')
        or 'admin'
    ).strip().lower()
    return raw if raw in ROLE_LEVEL else 'admin'


def _auth_enforced_by_env() -> bool:
    return (
        web_auth.is_enabled()
        or bool(os.getenv('EXTERNAL_API_KEY', '').strip())
        or bool(os.getenv('MCP_API_KEY', '').strip())
        or os.getenv('EXTERNAL_API_REQUIRE_AUTH', 'false').strip().lower() == 'true'
        or os.getenv('MCP_REQUIRE_AUTH', 'false').strip().lower() == 'true'
    )


def _authenticate_request(
    request: Request | None,
    authorization: str | None,
    x_api_key: str | None,
) -> ApiCaller:
    has_explicit_header = bool((authorization and authorization.strip()) or (x_api_key and x_api_key.strip()))
    raw = _extract_raw_token(authorization, x_api_key)
    ext_key = os.getenv('EXTERNAL_API_KEY', '').strip()
    mcp_key = os.getenv('MCP_API_KEY', '').strip()

    if has_explicit_header and not raw:
        # A malformed header must not fall through to the anonymous (local) caller.
        raise HTTPException(
            401,
            'Invalid API token header (use Authorization: Bearer <token> or X-API-Key)',
            headers={'WWW-Authenticate': 'Bearer'},
        )

    if raw:
        raw_bytes = raw.encode('utf-8')
        if (ext_key and hmac.compare_digest(raw_bytes, ext_key.encode('utf-8'))) or (
            mcp_key and hmac.compare_digest(raw_bytes, mcp_key.encode('utf-8'))
        ):
            source_tag = os.getenv('EXTERNAL_API_SOURCE_TAG', '').strip() or 'api-client'
            return ApiCaller(
                authenticated=True,
                role='admin',
                source_tag=source_tag,
                client_name='static-api-key',
            )

    with database.Session.begin() as db:
        if raw:
            tok = find_api_token(db, raw)
            if not tok or tok.revoked_at is not None:
                raise HTTPException(
                    401,
                    'Invalid or revoked API token',
                    headers={'WWW-Authenticate': 'Bearer'},
                )
            allowed_apis = list(tok.allowed_apis or DEFAULT_ALLOWED_APIS)
            if 'api' not in allowed_apis:
                raise HTTPException(
                    403,
                    'This token is not authorized for External API access',
                )
            record_token_use(db, tok)
            return ApiCaller(
                authenticated=True,
                role=tok.role,
                source_tag=tok.source_tag,
                client_name=tok.name,
                token_id=tok.id,
            )

        # A signed-in console session acts as admin on the External API too.
        web_user = web_auth.get_authenticated_username(request) if request is not None else None
        if web_user is not None:
            return ApiCaller(
                authenticated=True,
                role='admin',
                source_tag=None,
                client_name=f'web:{web_user}',
            )

        enforced = _auth_enforced_by_env() or active_token_exists(db)
        if enforced:
            raise HTTPException(
                401,
                'API token required (Authorization: Bearer <token> or X-API-Key)',
                headers={'WWW-Authenticate': 'Bearer'},
            )
        return ApiCaller(
            authenticated=False,
            role=_default_api_role(),
            source_tag=None,
            client_name='local',
        )


def require_api_role(required: Literal['read', 'infer', 'admin']):
    def _dep(
        request: Request,
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None, alias='X-API-Key'),
    ) -> ApiCaller:
        caller = _authenticate_request(request, authorization, x_api_key)
        if not role_allows(caller.role, required):
            raise HTTPException(
                403,
                f"Permission denied: requires '{required}' role, token has '{caller.role}' role",
            )
        return caller

    return _dep


def _require_job_access(caller: ApiCaller, job_source: str | None) -> None:
    """A non-admin token sees only the jobs of its own source tag."""
    if caller.authenticated and caller.role != 'admin':
        if not caller.source_tag or job_source != caller.source_tag:
            raise HTTPException(
                403,
                'Access denied: token scope cannot access jobs owned by another source',
            )


def _resolve_source(
    caller: ApiCaller,
    requested: str | None = None,
    header_source: str | None = None,
) -> str:
    if caller.authenticated and caller.source_tag:
        return caller.source_tag
    cleaned = (requested or header_source or '').strip()
    return (cleaned[:80] if cleaned else 'api')
