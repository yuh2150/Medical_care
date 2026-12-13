"""Identity verified by an adapter; never inferred from chat content."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Actor:
    subject: str
    role: str
