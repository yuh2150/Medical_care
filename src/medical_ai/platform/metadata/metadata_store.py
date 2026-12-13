from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class MetadataStore(ABC):
    @abstractmethod
    def put(self, namespace: str, key: str, payload: dict[str, Any]) -> None: ...

    @abstractmethod
    def get(self, namespace: str, key: str) -> dict[str, Any] | None: ...
