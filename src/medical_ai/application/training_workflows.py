import uuid
from datetime import UTC, datetime


def trigger_training_job(reason: str | None = None) -> dict:
    job_id = uuid.uuid4().hex
    return {
        "status": "queued",
        "job_id": job_id,
        "reason": reason,
        "queued_at": datetime.now(UTC).isoformat(),
    }
