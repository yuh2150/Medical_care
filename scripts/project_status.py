"""Evidence-bound progress journal for executable project tasks."""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATUS_PATH = ROOT / "AI_PROJECT_STATUS.json"


def record_task(
    task_id: str,
    status: str,
    *,
    acceptance: list[str],
    evidence: list[str] = (),
    details: dict | None = None,
    blockers: list[str] = (),
) -> None:
    lock = ROOT / "AI_PROJECT_STATUS.lock"
    deadline = time.monotonic() + 10
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError("Project status writer lock is busy") from None
            time.sleep(0.05)
    try:
        _record_task(task_id, status, acceptance=acceptance, evidence=evidence, details=details, blockers=blockers)
    finally:
        lock.rmdir()


def _record_task(
    task_id: str,
    status: str,
    *,
    acceptance: list[str],
    evidence: list[str] = (),
    details: dict | None = None,
    blockers: list[str] = (),
) -> None:
    if status not in {"IN_PROGRESS", "COMPLETED", "BLOCKED", "FAILED", "PENDING"}:
        raise ValueError("Unsupported task status")
    if status == "COMPLETED" and (not evidence or blockers):
        raise ValueError("Completed tasks require evidence and no blockers")
    for item in evidence:
        if not (ROOT / item).is_file():
            raise ValueError(f"Missing evidence: {item}")
    now = datetime.now(UTC).isoformat()
    state = (
        json.loads(STATUS_PATH.read_text(encoding="utf-8"))
        if STATUS_PATH.exists()
        else {
            "schema_version": 1,
            "requested_priorities": ["P18", "P19", "P20", "P21", "P06", "P07", "P08", "P09", "P10", "P11", "P12"],
            "backlog_mapping": "UNRESOLVED: repository workbook uses P0-001 through P6-011; no guessed equivalence",
            "constraints": {
                "reuse_old_skin_checkpoint": False,
                "tune_on_test": False,
                "lower_quality_gate": False,
                "disable_safety": False,
            },
            "tasks": {},
            "events": [],
        }
    )
    state["updated_at"] = now
    scope_path = ROOT / "configs/ai_execution_scope.json"
    if scope_path.exists():
        state["execution_scope"] = json.loads(scope_path.read_text(encoding="utf-8"))
    state["tasks"][task_id] = {
        "status": status,
        "updated_at": now,
        "acceptance_criteria": acceptance,
        "evidence": list(evidence),
        "details": details or {},
        "blockers": list(blockers),
    }
    state["events"].append({"task_id": task_id, "status": status, "at": now})
    counts = dict(Counter(task["status"] for task in state["tasks"].values()))
    state["summary"] = {
        "counts": counts,
        "blocked_tasks": [key for key, value in state["tasks"].items() if value["status"] == "BLOCKED"],
    }
    state["overall_status"] = (
        "IN_PROGRESS"
        if counts.get("IN_PROGRESS") or counts.get("PENDING")
        else "PARTIAL_WITH_BLOCKERS"
        if counts.get("BLOCKED") or counts.get("FAILED")
        else "COMPLETED"
    )
    temporary = STATUS_PATH.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, STATUS_PATH)
