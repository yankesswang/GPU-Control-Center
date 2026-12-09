"""Uniform API error contract: every error response carries a stable `code` and an English `detail`.

Response body: ``{"detail": "<English message>", "code": "<snake_case_code>"}``.
`detail` stays a plain string (backward compatible with existing clients); UIs
translate by `code`. Plain ``HTTPException`` raised anywhere still gets a
status-derived generic code, and request validation errors get
``validation_error`` with the usual pydantic error list in `detail`.
"""
from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

STATUS_CODES: dict[int, str] = {
    400: 'bad_request',
    401: 'unauthorized',
    403: 'forbidden',
    404: 'not_found',
    405: 'method_not_allowed',
    409: 'conflict',
    413: 'payload_too_large',
    422: 'validation_error',
    429: 'rate_limited',
    500: 'internal_error',
    502: 'upstream_error',
    503: 'service_unavailable',
    504: 'upstream_timeout',
}


class ApiError(HTTPException):
    """HTTPException with a stable machine-readable `code` and an English message."""

    def __init__(self, status_code: int, code: str, message: str, *, headers: dict[str, str] | None = None):
        super().__init__(status_code=status_code, detail=message, headers=headers)
        self.code = code


def default_code(status_code: int) -> str:
    return STATUS_CODES.get(status_code, 'client_error' if 400 <= status_code < 500 else 'server_error')


def error_code_for(exc: StarletteHTTPException) -> str:
    code = getattr(exc, 'code', None)
    if isinstance(code, str) and code:
        return code
    detail = exc.detail
    if isinstance(detail, dict) and isinstance(detail.get('code'), str):
        return detail['code']
    return default_code(exc.status_code)


async def http_error_handler(_request: Request, exc: Exception) -> Response:
    assert isinstance(exc, StarletteHTTPException)
    headers = getattr(exc, 'headers', None)
    if exc.status_code in (204, 304):
        return Response(status_code=exc.status_code, headers=headers)
    body: dict[str, Any] = {'detail': exc.detail, 'code': error_code_for(exc)}
    return JSONResponse(jsonable_encoder(body), status_code=exc.status_code, headers=headers)


async def validation_error_handler(_request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    return JSONResponse(
        jsonable_encoder({'detail': exc.errors(), 'code': 'validation_error'}),
        status_code=422,
    )


def install_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(StarletteHTTPException, http_error_handler)
    app.add_exception_handler(RequestValidationError, validation_error_handler)
