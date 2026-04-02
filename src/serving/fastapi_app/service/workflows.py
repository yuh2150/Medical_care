import uuid
from datetime import datetime, timezone
from typing import Optional


def trigger_training_job(reason: Optional[str] = None) -> dict:
    job_id = uuid.uuid4().hex
    return {
        "status": "queued",
        "job_id": job_id,
        "reason": reason,
        "queued_at": datetime.now(timezone.utc).isoformat(),
    }
