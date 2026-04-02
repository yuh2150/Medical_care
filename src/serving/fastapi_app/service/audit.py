import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from observability.logging_config import get_logger

logger = get_logger(__name__)

_AUDIT_PATH = Path("logs/audit.log")


def log_audit_event(event: str, payload: Dict[str, Any]) -> None:
    _AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "event": event,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "payload": payload,
    }
    try:
        with _AUDIT_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    except Exception as exc:  # noqa: BLE001
        logger.warning("audit_log_failed", error=str(exc), event=event)
