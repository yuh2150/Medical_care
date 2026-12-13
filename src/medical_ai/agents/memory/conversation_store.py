"""Encrypted ancillary state, atomic one-shot confirmations, TTL and owner isolation."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from threading import RLock
from uuid import uuid4

from cryptography.fernet import Fernet

from medical_ai.agents.domain.errors import AgentError
from medical_ai.agents.memory.session_memory import emergency_active


class ConversationStore:
    def __init__(self, path: str, key: str, ttl: int = 900):
        if not 60 <= ttl <= 86400:
            raise ValueError("State retention must be between 60 and 86400 seconds")
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.cipher, self.ttl, self.lock = Fernet(key.encode()), ttl, RLock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS state (id TEXT PRIMARY KEY, owner TEXT, kind TEXT, "
            "conversation TEXT, expires REAL, body BLOB, status TEXT)"
        )
        self.db.execute("CREATE INDEX IF NOT EXISTS state_expiry ON state(expires)")
        self.db.commit()

    @staticmethod
    def owner(subject: str) -> str:
        return hashlib.sha256(subject.encode()).hexdigest()

    def purge(self):
        with self.lock, self.db:
            self.db.execute("DELETE FROM state WHERE expires <= ?", (time.time(),))

    def put(self, subject: str, kind: str, body: dict, conversation: str = "", identity: str | None = None):
        identity = identity or str(uuid4())
        encrypted = self.cipher.encrypt(json.dumps(body, ensure_ascii=False).encode())
        with self.lock, self.db:
            self.db.execute(
                "INSERT INTO state VALUES (?, ?, ?, ?, ?, ?, 'pending')",
                (identity, self.owner(subject), kind, conversation, time.time() + self.ttl, encrypted),
            )
        return identity

    def read(self, subject: str, identity: str, kind: str):
        with self.lock:
            row = self.db.execute(
                "SELECT body, status FROM state WHERE id=? AND owner=? AND kind=? AND expires>?",
                (identity, self.owner(subject), kind, time.time()),
            ).fetchone()
        if row is None:
            raise AgentError("state_not_found_or_expired", 404)
        return json.loads(self.cipher.decrypt(row[0])), row[1]

    def append(self, subject: str, conversation: str, response: dict):
        with self.lock, self.db:
            body, _ = self.read(subject, conversation, "conversation")
            body["responses"] = (body.get("responses", []) + [response])[-20:]
            self.db.execute(
                "UPDATE state SET body=? WHERE id=? AND owner=?",
                (
                    self.cipher.encrypt(json.dumps(body, ensure_ascii=False).encode()),
                    conversation,
                    self.owner(subject),
                ),
            )

    def append_turn(self, subject: str, conversation: str, messages: list[dict]):
        """Retain complete tool exchanges, encrypted and isolated like existing responses."""
        with self.lock, self.db:
            body, _ = self.read(subject, conversation, "conversation")
            body["turns"] = (body.get("turns", []) + [messages])[-10:]
            self.db.execute(
                "UPDATE state SET body=? WHERE id=? AND owner=?",
                (self.cipher.encrypt(json.dumps(body, ensure_ascii=False).encode()), conversation, self.owner(subject)),
            )

    def claim(self, subject: str, identity: str):
        with self.lock, self.db:
            body, _ = self.read(subject, identity, "confirmation")
            if body.get("conversation_id"):
                history, _ = self.read(subject, body["conversation_id"], "conversation")
                if emergency_active(history):
                    raise AgentError("emergency_workflow_active", 409)
            changed = self.db.execute(
                "UPDATE state SET status='executing' WHERE id=? AND owner=? AND status='pending' AND expires>?",
                (identity, self.owner(subject), time.time()),
            ).rowcount
            if changed != 1:
                raise AgentError("confirmation_consumed_or_outcome_unknown", 409)
        return body

    def finish(self, subject: str, identity: str, status: str):
        with self.lock, self.db:
            self.db.execute("UPDATE state SET status=? WHERE id=? AND owner=?", (status, identity, self.owner(subject)))

    def delete(self, subject: str, conversation: str):
        with self.lock, self.db:
            self.read(subject, conversation, "conversation")
            self.db.execute(
                "DELETE FROM state WHERE owner=? AND (id=? OR conversation=?)",
                (self.owner(subject), conversation, conversation),
            )

    def close(self):
        self.db.close()
