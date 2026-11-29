"""Read-only inventory restricted to jobs already proven to belong to a tenant."""

from __future__ import annotations

from urllib.parse import urlparse

from sqlalchemy import select
from sqlalchemy.orm import Session

from medical_ai.platform.persistence.sqlalchemy_jobs import InferenceJobRow


class InferenceOrphanInventory:
    def __init__(self, engine, object_store):
        self.engine = engine
        self.object_store = object_store

    def scan(self, *, tenant_id: str, limit: int = 100) -> dict:
        if not tenant_id or not 1 <= limit <= 200:
            raise ValueError("Tenant and bounded limit are required")
        with Session(self.engine) as session:
            jobs = session.scalars(select(InferenceJobRow).where(
                InferenceJobRow.tenant_id == tenant_id,
                InferenceJobRow.owner_id.is_not(None),
            ).order_by(InferenceJobRow.job_id).limit(limit)).all()
            references = [(job.job_id, job.input_uri) for job in jobs]
        outcomes = []
        for job_id, uri in references:
            prefix = f"inference/{job_id}/"
            keys, truncated = self.object_store.list_keys(prefix=prefix, limit=1000)
            parsed = urlparse(uri)
            expected = parsed.path.lstrip("/") if parsed.scheme == "s3" else ""
            confirmed = expected in keys and expected.startswith(prefix)
            outcomes.append({"job_id": job_id, "confirmed_reference": int(confirmed),
                             "suspected_orphan": len([key for key in keys if key != expected]),
                             "unknown": int(not confirmed or truncated), "truncated": truncated})
        return {"tenant_id": tenant_id, "read_only": True, "outcomes": outcomes,
                "limitation": "Unreferenced job prefixes cannot be assigned to a tenant safely"}
