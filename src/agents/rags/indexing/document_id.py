from uuid import uuid4
from typing import Any


def generate_document_ids(documents: list[Any]) -> list[str]:
    return [str(uuid4()) for _ in documents]