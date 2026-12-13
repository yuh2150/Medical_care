import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from medical_ai.platform.observability.logging_config import get_logger

logger = get_logger(__name__)

_AUDIT_PATH = Path("logs/audit.log")
_SAFE_FIELDS = {
    "model_reload": {"status"},
    "model_switch": {"status"},
    "model_promote": {"status", "model_name", "model_version", "alias", "stage"},
    "train_triggered": {"status", "job_id", "queued_at"},
    "agent_execution": {"request_id", "tools_called", "authorization", "citations", "escalated", "outcome", "tool_count", "timestamp"},
    "vision_inference": {
        "inference_hash", "tenant_hash", "status", "explanation_status",
        "model_artifact_hash", "artifact_id",
    },
}


def log_audit_event(event: str, payload: dict[str, Any]) -> None:
    _AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "event": event,
        "timestamp": datetime.now(UTC).isoformat(),
        "payload": {key: value for key, value in payload.items() if key in _SAFE_FIELDS.get(event, set())},
    }
    try:
        with _AUDIT_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    except Exception as exc:  # noqa: BLE001 - retain existing third-party failure boundary
        logger.warning("audit_log_failed", error_type=type(exc).__name__, event=event)
