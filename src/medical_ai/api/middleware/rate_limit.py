from __future__ import annotations

import hashlib
import os
import threading
import time
from collections import deque

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

EXEMPT_PATHS = frozenset({"/health", "/health/live", "/health/ready", "/metrics"})
MAX_TRACKED_KEYS = 10_000


class SlidingWindowRateLimitMiddleware(BaseHTTPMiddleware):
    """Bounded per-actor/IP sliding-window rate limiter for the main AI FastAPI app."""

    def __init__(
        self,
        app,
        *,
        max_requests: int | None = None,
        window_seconds: int | None = None,
        enabled: bool | None = None,
    ) -> None:
        super().__init__(app)
        env_max = os.getenv("AI_API_RATE_LIMIT_MAX", "").strip()
        env_window = os.getenv("AI_API_RATE_LIMIT_WINDOW_SECONDS", "").strip()
        self.max_requests = max_requests or (int(env_max) if env_max.isdigit() and int(env_max) > 0 else 60)
        self.window_seconds = window_seconds or (
            int(env_window) if env_window.isdigit() and int(env_window) > 0 else 60
        )
        if enabled is not None:
            self.enabled = enabled
        else:
            env_flag = os.getenv("AI_API_RATE_LIMIT_ENABLED", "").strip().lower()
            if env_flag in {"0", "false", "no"}:
                self.enabled = False
            elif env_flag in {"1", "true", "yes"}:
                self.enabled = True
            else:
                # Active by default in all non-test environments; tests can opt in explicitly.
                self.enabled = os.getenv("PYTEST_CURRENT_TEST") is None
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def _actor_key(self, request: Request) -> str:
        auth = request.headers.get("authorization", "")
        if auth:
            digest = hashlib.sha256(auth.encode("utf-8")).hexdigest()[:16]
            return f"auth:{digest}:{request.url.path}"
        host = request.client.host if request.client else "unknown"
        digest = hashlib.sha256(host.encode("utf-8")).hexdigest()[:16]
        return f"ip:{digest}:{request.url.path}"

    def _evict_if_needed(self, now: float) -> None:
        if len(self._buckets) < MAX_TRACKED_KEYS:
            return
        cutoff = now - self.window_seconds
        expired = [k for k, q in self._buckets.items() if not q or q[-1] < cutoff]
        for k in expired:
            del self._buckets[k]
        if len(self._buckets) >= MAX_TRACKED_KEYS:
            for k in list(self._buckets.keys())[: len(self._buckets) // 4]:
                del self._buckets[k]

    async def dispatch(self, request: Request, call_next) -> Response:
        if not self.enabled or request.url.path in EXEMPT_PATHS:
            return await call_next(request)

        key = self._actor_key(request)
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            self._evict_if_needed(now)
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = deque()
                self._buckets[key] = bucket
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (now - bucket[0])))
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Rate limit exceeded; please retry shortly."},
                    headers={"Retry-After": str(retry_after)},
                )
            bucket.append(now)

        return await call_next(request)
