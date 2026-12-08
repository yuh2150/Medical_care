from __future__ import annotations

from contextlib import contextmanager
from typing import TypedDict

import psycopg
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.serde.encrypted import EncryptedSerializer
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from psycopg.rows import dict_row


class SafeReviewState(TypedDict):
    review_id: str
    tenant_hash: str
    subject_hash: str
    request_hash: str
    evidence_digest: str
    expected_revision: int
    phase: str


def _await_review(state: SafeReviewState) -> dict[str, str]:
    decision = interrupt({"review_id": state["review_id"], "phase": "pending_review"})
    if decision != "approved":
        raise RuntimeError("Invalid durable review decision")
    return {"phase": "resuming"}


def _complete(_: SafeReviewState) -> dict[str, str]:
    return {"phase": "completed"}


def _builder() -> StateGraph:
    graph = StateGraph(SafeReviewState)
    graph.add_node("await_review", _await_review)
    graph.add_node("complete", _complete)
    graph.add_edge(START, "await_review")
    graph.add_edge("await_review", "complete")
    graph.add_edge("complete", END)
    return graph


class PostgresReviewCheckpointer:
    """Open a short-lived DB connection per operation; state remains durable in PostgreSQL."""

    def __init__(self, database_url: str, *, encryption_key: bytes | None = None) -> None:
        if not database_url.startswith(
            ("postgresql://", "postgres://", "postgresql+psycopg://", "postgresql+psycopg2://")
        ):
            raise ValueError("Durable human review requires PostgreSQL")
        self._database_url = database_url.replace("postgresql+psycopg://", "postgresql://", 1).replace(
            "postgresql+psycopg2://", "postgresql://", 1
        )
        serde = JsonPlusSerializer(pickle_fallback=False, allowed_json_modules=[])
        self._serde = (
            EncryptedSerializer.from_pycryptodome_aes(serde=serde, key=encryption_key) if encryption_key else serde
        )

    @contextmanager
    def _saver(self):
        with psycopg.connect(self._database_url, autocommit=True, row_factory=dict_row) as connection:
            yield PostgresSaver(connection, serde=self._serde)

    def setup(self) -> None:
        with self._saver() as saver:
            saver.setup()

    def pause(self, *, thread_id: str, state: SafeReviewState) -> None:
        with self._saver() as saver:
            graph = _builder().compile(checkpointer=saver)
            result = graph.invoke(state, {"configurable": {"thread_id": thread_id}})
            if result.get("phase") != "pending_review":
                raise RuntimeError("Review graph did not pause")

    def resume(self, *, thread_id: str) -> None:
        with self._saver() as saver:
            graph = _builder().compile(checkpointer=saver)
            result = graph.invoke(Command(resume="approved"), {"configurable": {"thread_id": thread_id}})
            if result.get("phase") != "completed":
                raise RuntimeError("Review graph did not complete")

    def checkpoint_values(self, *, thread_id: str) -> dict:
        with self._saver() as saver:
            checkpoint = saver.get({"configurable": {"thread_id": thread_id}})
            return dict(checkpoint.get("channel_values", {})) if checkpoint else {}
