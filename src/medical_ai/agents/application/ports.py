from __future__ import annotations

from typing import Protocol


class PublicSearchPort(Protocol):
    def search(self, *, query: str, max_results: int) -> list[dict]: ...
