"""Health, Prometheus metrics and Web console login."""

from fastapi import APIRouter, Request, Response
from sqlalchemy import text

from .. import db as database
from .. import web_auth
from ..errors import ApiError
from ..host_auth import (
    clear_browser_unlocks,
)
from ..metrics import PROMETHEUS_CONTENT_TYPE, render_prometheus_metrics, verify_metrics_access
from ..schemas import WebAuthLoginInput

router = APIRouter()


@router.get('/health')
def health():
    with database.Session() as db:
        db.execute(text('SELECT 1'))
    return {'status': 'ok', 'database': 'ok'}


@router.get('/metrics')
def prometheus_metrics(request: Request):
    verify_metrics_access(request)
    with database.Session() as db:
        body = render_prometheus_metrics(db)
    return Response(content=body, media_type=PROMETHEUS_CONTENT_TYPE)


@router.get('/api/auth/status')
def web_auth_status(request: Request):
    if not web_auth.is_enabled():
        return {'enabled': False, 'authenticated': True, 'username': None}
    username = web_auth.get_authenticated_username(request)
    return {'enabled': True, 'authenticated': username is not None, 'username': username}


@router.post('/api/auth/login')
def web_auth_login(body: WebAuthLoginInput, request: Request, response: Response):
    if not web_auth.is_enabled():
        return {'enabled': False, 'authenticated': True, 'username': None}
    web_auth.check_rate_limit(request)
    if not web_auth.verify_credentials(body.username, body.password):
        web_auth.record_auth_failure(request)
        raise ApiError(401, 'invalid_credentials', 'Invalid username or password.')
    web_auth.clear_auth_failures(request)
    expected_username = web_auth.configured_username()
    web_auth.issue_session(request, response, expected_username)
    return {'enabled': True, 'authenticated': True, 'username': expected_username}


@router.post('/api/auth/logout')
def web_auth_logout(request: Request, response: Response):
    web_auth.clear_session(request, response)
    clear_browser_unlocks(request, response)
    enabled = web_auth.is_enabled()
    return {'enabled': enabled, 'authenticated': not enabled, 'username': None}
