"""Regression test for MCP Bearer token > 256 characters returning 401 instead of 503."""
from __future__ import annotations

import asyncio

import httpx
from uuid import uuid4

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app import main  # import main first before mcp_server
from app import db as app_db
from app import mcp_server
from app.db import Base


def test_mcp_oversized_bearer_token_returns_401_not_503(monkeypatch):
    schema = 'test_' + uuid4().hex
    base_engine = app_db.engine
    with base_engine.begin() as conn:
        conn.execute(text(f'CREATE SCHEMA {schema}'))
    eng = create_engine(base_engine.url, connect_args={'options': f'-csearch_path={schema}'})
    Base.metadata.create_all(eng)
    monkeypatch.setattr(app_db, 'Session', sessionmaker(eng, expire_on_commit=False))
    monkeypatch.setattr(app_db, 'engine', eng)
    monkeypatch.setenv('INTERNAL_API_TOKEN', 'reg-internal-secret')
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
        with base_engine.begin() as conn:
            conn.execute(text(f'DROP SCHEMA {schema} CASCADE'))
