"""Refactoring must preserve the public API and encrypted, pending conversations."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from uuid import NAMESPACE_URL, uuid4, uuid5

import pytest
from cryptography.fernet import Fernet

from medical_ai.agents.domain.chat import ToolCall
from medical_ai.agents.domain.errors import AgentError
from medical_ai.agents.domain.identity import Actor
from medical_ai.agents.graph.workflow import ConversationWorkflow
from medical_ai.agents.memory.conversation_store import ConversationStore
from medical_ai.agents.policies.confirmation_policy import ConfirmationPolicy
from medical_ai.care_agent.api import create_app


def test_public_openapi_contract_is_unchanged():
    root = Path(__file__).resolve().parents[2]
    expected = json.loads((root / "ai-agent/docs/openapi.json").read_text(encoding="utf-8"))
    store = ConversationStore(":memory:", Fernet.generate_key().decode())
    try:
        assert create_app(ConversationWorkflow(None, store)).openapi() == expected
    finally:
        store.close()


def test_pre_refactor_pending_confirmation_reopens_and_remains_one_shot(tmp_path):
    path = tmp_path / "before-refactor.sqlite3"
    key = Fernet.generate_key()
    cipher = Fernet(key)
    subject, conversation = "1" * 24, str(uuid4())
    call = ToolCall.model_validate(
        {
            "tool": "book_appointment",
            "arguments": {
                "doctorId": "2" * 24,
                "planId": "3" * 24,
                "date": "2027-01-15",
                "timeSlot": "09:00-10:00",
            },
        }
    )
    original_call = call.model_dump(exclude_none=True)
    identity = str(uuid5(NAMESPACE_URL, subject + conversation + json.dumps(original_call, sort_keys=True)))
    original_history = {
        "responses": [{"status": "pending_confirmation", "confirmation_id": identity}],
        "turns": [[{"role": "user", "content": "Tôi chọn 9 giờ"}]],
    }
    # This is the pre-refactor table/body format, written independently of ConversationStore.
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE state (id TEXT PRIMARY KEY, owner TEXT, kind TEXT, conversation TEXT, "
            "expires REAL, body BLOB, status TEXT)"
        )
        for state_id, kind, parent, body in (
            (conversation, "conversation", "", original_history),
            (identity, "confirmation", conversation, {"conversation_id": conversation, "call": original_call}),
        ):
            connection.execute(
                "INSERT INTO state VALUES (?, ?, ?, ?, ?, ?, 'pending')",
                (
                    state_id,
                    hashlib.sha256(subject.encode()).hexdigest(),
                    kind,
                    parent,
                    time.time() + 900,
                    cipher.encrypt(json.dumps(body, ensure_ascii=False).encode()),
                ),
            )
    store = ConversationStore(str(path), key.decode())
    try:
        assert store.read(subject, conversation, "conversation")[0] == original_history
        assert ConfirmationPolicy.stage(call, Actor(subject, "customer"), conversation, store) == identity
        assert store.claim(subject, identity)["call"] == original_call
        with pytest.raises(AgentError, match="confirmation_consumed_or_outcome_unknown"):
            store.claim(subject, identity)
        with pytest.raises(AgentError, match="state_not_found_or_expired"):
            store.read("4" * 24, conversation, "conversation")
    finally:
        store.close()
