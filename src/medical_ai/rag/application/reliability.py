"""Provider-neutral retrieval failure and telemetry contracts."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Protocol


class RagRetrievalUnavailable(RuntimeError):
    """A dependency failed; do not return unverified or partial evidence."""


class RetrievalObserver(Protocol):
    def observe(self, *, mode: str, status: str, seconds: float) -> None: ...
    def filtered(self, *, reason: str, count: int = 1) -> None: ...
    def issue(self, *, kind: str, count: int = 1) -> None: ...
    def stage(self, *, name: str, status: str, seconds: float) -> None: ...


class NoopRetrievalObserver:
    def observe(self, *, mode: str, status: str, seconds: float) -> None:
        pass

    def filtered(self, *, reason: str, count: int = 1) -> None:
        pass

    def issue(self, *, kind: str, count: int = 1) -> None:
        pass

    def stage(self, *, name: str, status: str, seconds: float) -> None:
        pass


@contextmanager
def timed_stage(observer: RetrievalObserver, name: str):
    started = time.perf_counter()
    status = "ok"
    try:
        yield
    except Exception as exc:
        status = "timeout" if isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower() else "error"
        raise
    finally:
        observer.stage(name=name, status=status, seconds=time.perf_counter() - started)
