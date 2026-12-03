"""Lookup and accounting for scoped API/MCP tokens (shared by the console API, External API and MCP verify)."""
from sqlalchemy import func, select, update

from . import web_auth
from .mcp_auth import hash_token
from .models import McpToken, now


def active_token_exists(db) -> bool:
    return bool(db.scalar(select(McpToken.id).where(McpToken.revoked_at.is_(None)).limit(1)))


def client_auth_required(db) -> bool:
    """Token auth is mandatory once any token exists or the console itself is password protected."""
    return web_auth.is_enabled() or active_token_exists(db)


def find_api_token(db, raw: str) -> McpToken | None:
    return db.scalar(select(McpToken).where(McpToken.token_hash == hash_token(raw)))


def record_token_use(db, tok: McpToken) -> None:
    # Atomic increment: no SELECT ... FOR UPDATE, so concurrent requests on one token do not queue on a row lock.
    db.execute(
        update(McpToken)
        .where(McpToken.id == tok.id)
        .values(request_count=func.coalesce(McpToken.request_count, 0) + 1, last_used_at=now())
    )
