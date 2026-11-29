from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from medical_ai.platform.persistence.inference_inventory import InferenceOrphanInventory
from medical_ai.platform.persistence.sqlalchemy_jobs import Base, InferenceJobRow


def test_inventory_is_read_only_and_restricted_to_verified_tenant_jobs():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session, session.begin():
        session.add_all([
            InferenceJobRow(job_id="owned", tenant_id="clinic-a", owner_id="user-a",
                            status="queued", input_uri="s3://bucket/inference/owned/image.png"),
            InferenceJobRow(job_id="other", tenant_id="clinic-b", owner_id="user-b",
                            status="queued", input_uri="s3://bucket/inference/other/image.png"),
            InferenceJobRow(job_id="unowned", tenant_id="clinic-a", owner_id=None,
                            status="queued", input_uri="s3://bucket/inference/unowned/image.png"),
        ])

    class Store:
        def __init__(self):
            self.prefixes = []

        def list_keys(self, *, prefix, limit):
            self.prefixes.append(prefix)
            return ["inference/owned/image.png", "inference/owned/extra.png"], False

    store = Store()
    report = InferenceOrphanInventory(engine, store).scan(tenant_id="clinic-a")
    assert store.prefixes == ["inference/owned/"]
    assert report["read_only"] is True
    assert report["outcomes"] == [{"job_id": "owned", "confirmed_reference": 1,
                                   "suspected_orphan": 1, "unknown": 0, "truncated": False}]
    assert "other" not in str(report) and "unowned" not in str(report)
