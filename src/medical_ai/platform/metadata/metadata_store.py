from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional


class MetadataStore(ABC):
    @abstractmethod
    def put(self, namespace: str, key: str, payload: Dict[str, Any]) -> None: ...

    @abstractmethod
    def get(self, namespace: str, key: str) -> Optional[Dict[str, Any]]: ...
