"""Regression test for MCP Bearer token > 256 characters returning 401 instead of 503."""
from __future__ import annotations

import asyncio

import httpx
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app import main  # import main first before mcp_server
from app import mcp_server
from app.db import Base


def test_mcp_oversized_bearer_token_returns_401_not_503(monkeypatch):
    eng = create_engine(
        'sqlite://',
        connect_args={'check_same_thread': False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(eng)
    SessionLocal = sessionmaker(eng, expire_on_commit=False)
    monkeypatch.setattr(main, 'Session', SessionLocal)
    monkeypatch.setattr(main, 'engine', eng)
    monkeypatch.setenv('MCP_INTERNAL_SECRET', 'reg-internal-secret')
    monkeypatch.setenv('WEB_AUTH_PASSWORD', 'reg-web-pw')

    original_async_client = httpx.AsyncClient

    def patched_async_client(*args, **kwargs):
        kwargs['transport'] = httpx.ASGITransport(app=main.app)
        kwargs.setdefault('base_url', 'http://test-api')
        return original_async_client(*args, **kwargs)

    monkeypatch.setattr(mcp_server.httpx, 'AsyncClient', patched_async_client)

    try:
        oversized_token = 'jwt.' + ('a' * 300)
        caller, status_code, detail = asyncio.run(mcp_server.authenticate_http_token(oversized_token))
        assert caller is None
        assert status_code == 401, f'Expected 401 for oversized token, got {status_code}: {detail}'
    finally:
        eng.dispose()
