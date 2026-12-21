"""FastAPI dependencies for agent and internal (API <-> MCP) authentication."""
import hmac
import os

from fastapi import Header, HTTPException


def agent_auth(x_agent_token: str = Header(default='')):
    expected = os.getenv('AGENT_TOKEN', '')
    # Compare bytes: str comparison raises TypeError (HTTP 500) on non-ASCII header values.
    if not expected or not x_agent_token or not hmac.compare_digest(
        expected.encode('utf-8'), x_agent_token.encode('utf-8'),
    ):
        raise HTTPException(401, 'Invalid agent token')


def internal_auth(x_internal_token: str = Header(default='')):
    """Server-to-server auth for the MCP container; GPU hosts never receive this token."""
    expected = os.getenv('INTERNAL_API_TOKEN', '').strip()
    if not expected or not hmac.compare_digest(expected.encode('utf-8'), x_internal_token.encode('utf-8')):
        raise HTTPException(401, 'Invalid internal token')
