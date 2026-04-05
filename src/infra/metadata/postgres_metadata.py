from __future__ import annotations

import json
from typing import Any, Dict, Optional

from sqlalchemy import text
from sqlalchemy.engine import Engine

from .metadata_store import MetadataStore


class PostgresMetadataStore(MetadataStore):
    """Postgres metadata adapter for stage metadata and run summaries."""

    def __init__(self, engine: Engine, table_name: str = "mlops_metadata"):
        self.engine = engine
        self.table_name = table_name
        self._ensure_table()

    def _ensure_table(self) -> None:
        ddl = f"""
        CREATE TABLE IF NOT EXISTS {self.table_name} (
            namespace TEXT NOT NULL,
            key TEXT NOT NULL,
            payload JSONB NOT NULL,
            updated_at TIMESTAMPTZ DEFAULT NOW(),
            PRIMARY KEY (namespace, key)
        )
        """
        with self.engine.begin() as conn:
            conn.execute(text(ddl))

    def put(self, namespace: str, key: str, payload: Dict[str, Any]) -> None:
        sql = f"""
        INSERT INTO {self.table_name}(namespace, key, payload, updated_at)
        VALUES (:namespace, :key, CAST(:payload AS JSONB), NOW())
        ON CONFLICT (namespace, key)
        DO UPDATE SET payload = EXCLUDED.payload, updated_at = NOW()
        """
        with self.engine.begin() as conn:
            conn.execute(
                text(sql),
                {"namespace": namespace, "key": key, "payload": json.dumps(payload)},
            )

    def get(self, namespace: str, key: str) -> Optional[Dict[str, Any]]:
        sql = f"SELECT payload FROM {self.table_name} WHERE namespace=:namespace AND key=:key"
        with self.engine.begin() as conn:
            row = conn.execute(text(sql), {"namespace": namespace, "key": key}).fetchone()
        if row is None:
            return None
        payload = row[0]
        if isinstance(payload, dict):
            return payload
        return json.loads(payload)
