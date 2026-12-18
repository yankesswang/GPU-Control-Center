"""Submit and track jobs through the GPU Control Center REST API."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from http.client import HTTPException
from typing import Any, Callable, Mapping
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled", "unknown"})


class GCCError(RuntimeError):
    """The server rejected the request or returned an invalid response."""


class GCCUncertainError(GCCError):
    """The submission or execution could not be confirmed."""

    def __init__(self, *, job_id: str | None = None, idempotency_key: str | None = None):
        self.job_id = job_id
        self.idempotency_key = idempotency_key
        ref = f"job {job_id}" if job_id else f"submission {idempotency_key}"
        super().__init__(f"GCC could not confirm {ref}")


class _RetryableError(GCCError):
    pass


@dataclass(frozen=True)
class JobSnapshot:
    id: str
    status: str
    progress: float
    phase: str | None
    node_id: str | None
    result: dict[str, Any]
    error: str | None

    @classmethod
    def from_response(cls, data: dict[str, Any]) -> JobSnapshot:
        runtime = data.get("runtime_state") or {}
        return cls(
            id=data["id"],
            status=data["status"],
            progress=float(data.get("progress") or 0),
            phase=runtime.get("phase"),
            node_id=data.get("node_id"),
            result=data.get("result") or {},
            error=data.get("error"),
        )


class GCCClient:
    def __init__(self, base_url: str, *, token: str = "", source: str = "",
                 request_timeout: float = 10.0):
        self.base_url = base_url.rstrip("/")
        self.headers = {"Accept": "application/json"}
        if token:
            self.headers["Authorization"] = f"Bearer {token}"
        if source:
            self.headers["X-GCC-Source"] = source
        self.request_timeout = request_timeout

    def _request(self, method: str, path: str, *, payload: Mapping[str, Any] | None = None,
                 key: str | None = None, timeout: float | None = None) -> JobSnapshot:
        headers = self.headers.copy()
        data = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(payload).encode()
        if key:
            headers["Idempotency-Key"] = key
        request = Request(f"{self.base_url}{path}", data=data, headers=headers, method=method)
        try:
            with urlopen(request, timeout=timeout or self.request_timeout) as response:
                return JobSnapshot.from_response(json.load(response))
        except HTTPError as exc:
            error_type = _RetryableError if exc.code == 408 or exc.code >= 500 else GCCError
            raise error_type(f"GCC HTTP {exc.code}") from exc
        except (OSError, HTTPException, ValueError, TypeError, KeyError, AttributeError) as exc:
            raise _RetryableError("GCC response unavailable") from exc

    def submit(self, payload: Mapping[str, Any], *, idempotency_key: str) -> JobSnapshot:
        """Submit an asynchronous GCC job. Retry uncertain responses with the same key."""
        if not idempotency_key.strip() or len(idempotency_key.strip()) > 128:
            raise ValueError("idempotency_key must contain 1–128 characters")
        for attempt in range(3):
            try:
                return self._request("POST", "/api/v1/jobs", payload=dict(payload), key=idempotency_key)
            except _RetryableError as exc:
                if attempt == 2:
                    raise GCCUncertainError(idempotency_key=idempotency_key) from exc
                time.sleep(attempt + 1)
            except GCCError as exc:
                if attempt:
                    raise GCCUncertainError(idempotency_key=idempotency_key) from exc
                raise
        raise AssertionError("submission retry loop exhausted")

    def submit_text(self, payload: Mapping[str, Any], *, idempotency_key: str) -> JobSnapshot:
        return self.submit({**payload, "task_type": "text_generate"}, idempotency_key=idempotency_key)

    def get_job(self, job_id: str, *, timeout: float | None = None) -> JobSnapshot:
        return self._request("GET", f"/api/v1/jobs/{quote(job_id, safe='')}", timeout=timeout)

    def cancel(self, job_id: str, *, timeout: float | None = None) -> JobSnapshot:
        return self._request("POST", f"/api/v1/jobs/{quote(job_id, safe='')}/cancel", timeout=timeout)

    def wait(self, job_id: str, *, initial: JobSnapshot | None = None, timeout: float = 900,
             poll_interval: float = 1.0, cancel_timeout: float = 60,
             on_update: Callable[[JobSnapshot], None] | None = None,
             cancel_requested: Callable[[], bool] | None = None) -> JobSnapshot:
        """Watch one job and wait for GCC to acknowledge cancellation if requested."""
        deadline = time.monotonic() + timeout
        cancelling = cancel_sent = False
        snapshot = initial
        previous = None
        while True:
            if snapshot is not None:
                state = (snapshot.status, snapshot.progress, snapshot.phase, snapshot.node_id)
                if state != previous and on_update is not None:
                    on_update(snapshot)
                previous = state
                if snapshot.status in TERMINAL_STATUSES:
                    return snapshot

            if not cancelling and cancel_requested is not None and cancel_requested():
                cancelling = True
                deadline = time.monotonic() + cancel_timeout
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise GCCUncertainError(job_id=job_id)
            request_timeout = min(remaining, self.request_timeout)
            try:
                if cancelling and not cancel_sent:
                    snapshot = self.cancel(job_id, timeout=request_timeout)
                    cancel_sent = True
                else:
                    snapshot = self.get_job(job_id, timeout=request_timeout)
            except _RetryableError:
                snapshot = None
            except GCCError as exc:
                raise GCCUncertainError(job_id=job_id) from exc
            if snapshot is not None and snapshot.status in TERMINAL_STATUSES:
                continue
            time.sleep(max(0, min(poll_interval, deadline - time.monotonic())))
