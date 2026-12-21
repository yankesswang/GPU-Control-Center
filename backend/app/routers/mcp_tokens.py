"""MCP/API token management and the internal MCP token verification endpoint."""
import os

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select

from .. import db as database
from .. import web_auth
from ..api_tokens import client_auth_required, find_api_token, record_token_use
from ..deps import internal_auth
from ..mcp_auth import (
    API_ENDPOINT_CATALOG,
    PROMPT_CATALOG,
    RESOURCE_CATALOG,
    TOOL_CATALOG,
    generate_token,
    serialize_token,
)
from ..models import (
    McpToken,
    now,
)
from ..schemas import McpTokenCreate, McpTokenVerify

router = APIRouter()


@router.get('/api/mcp/info')
def mcp_info():
    with database.Session() as db:
        tokens = db.scalars(select(McpToken)).all()
    active_tokens = sum(1 for t in tokens if t.revoked_at is None)
    total_requests = sum(int(t.request_count or 0) for t in tokens)
    static_key = bool(os.getenv('MCP_API_KEY', '').strip())
    require_auth_env = os.getenv('MCP_REQUIRE_AUTH', 'false').lower() == 'true'
    try:
        mcp_port = int(os.getenv('MCP_PORT', '8090'))
    except ValueError:
        mcp_port = 8090
    try:
        api_port = int(os.getenv('API_PORT', '8088'))
    except ValueError:
        api_port = 8088
    return {
        'protocol': 'streamable-http',
        'default_port': mcp_port,
        'api_port': api_port,
        'path': '/mcp',
        'auth_enabled': active_tokens > 0 or static_key or require_auth_env or web_auth.is_enabled(),
        'auth_enforced_by_tokens': active_tokens > 0,
        'auth_enforced_by_web_login': web_auth.is_enabled(),
        'web_auth_enabled': web_auth.is_enabled(),
        'static_api_key_configured': static_key,
        'require_auth_env': require_auth_env,
        'default_role': os.getenv('MCP_DEFAULT_ROLE', 'admin'),
        'active_tokens': active_tokens,
        'total_tokens': len(tokens),
        'total_requests': total_requests,
        'tools': TOOL_CATALOG,
        'resources': RESOURCE_CATALOG,
        'prompts': PROMPT_CATALOG,
        'api_endpoints': API_ENDPOINT_CATALOG,
        'api_base_paths': {'openai': '/v1', 'rest': '/api/v1'},
    }


@router.get('/api/mcp/tokens')
def list_mcp_tokens():
    with database.Session() as db:
        tokens = db.scalars(select(McpToken).order_by(McpToken.created_at.desc())).all()
        return [serialize_token(t) for t in tokens]


@router.post('/api/mcp/tokens', status_code=201)
def create_mcp_token(body: McpTokenCreate):
    raw, prefix, digest = generate_token(body.allowed_apis)
    with database.Session.begin() as db:
        tok = McpToken(
            name=body.name,
            source_tag=body.source_tag,
            role=body.role,
            allowed_apis=body.allowed_apis,
            token_prefix=prefix,
            token_hash=digest,
            notes=body.notes,
        )
        db.add(tok)
        db.flush()
        return {**serialize_token(tok), 'token': raw}


@router.post('/api/mcp/tokens/{token_id}/revoke')
def revoke_mcp_token(token_id: str):
    with database.Session.begin() as db:
        tok = db.get(McpToken, token_id, with_for_update=True)
        if not tok:
            raise HTTPException(404, 'MCP token not found')
        if tok.revoked_at is None:
            tok.revoked_at = now()
        db.flush()
        return serialize_token(tok)


@router.delete('/api/mcp/tokens/{token_id}')
def delete_mcp_token(token_id: str):
    with database.Session.begin() as db:
        tok = db.get(McpToken, token_id, with_for_update=True)
        if not tok:
            raise HTTPException(404, 'MCP token not found')
        db.delete(tok)
        return {'ok': True, 'id': token_id}


@router.post('/api/mcp/tokens/verify', dependencies=[Depends(internal_auth)])
def verify_mcp_token(body: McpTokenVerify):
    raw = body.token.strip()
    web_auth_enabled = web_auth.is_enabled()
    with database.Session.begin() as db:
        if not raw:
            return {'valid': False, 'web_auth_enabled': web_auth_enabled, 'auth_required': client_auth_required(db)}
        tok = find_api_token(db, raw)
        if not tok:
            return {'valid': False, 'web_auth_enabled': web_auth_enabled, 'auth_required': client_auth_required(db), 'reason': 'invalid'}
        if tok.revoked_at is not None:
            return {'valid': False, 'web_auth_enabled': web_auth_enabled, 'auth_required': client_auth_required(db), 'reason': 'revoked'}
        allowed_apis = list(tok.allowed_apis or ['mcp', 'api'])
        if 'mcp' not in allowed_apis:
            return {'valid': False, 'web_auth_enabled': web_auth_enabled, 'auth_required': True, 'reason': 'protocol_not_allowed'}
        record_token_use(db, tok)
        return {
            'valid': True,
            'auth_required': True,
            'web_auth_enabled': web_auth_enabled,
            'token_id': tok.id,
            'name': tok.name,
            'source_tag': tok.source_tag,
            'role': tok.role,
            'allowed_apis': allowed_apis,
        }
