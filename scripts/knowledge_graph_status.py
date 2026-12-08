"""Keep KG backlog, workbook and project checkpoint synchronized with real evidence."""

import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

from openpyxl import load_workbook

from scripts.project_status import ROOT, STATUS_PATH, record_task


def update_graph_checkpoint(**details):
    lock = ROOT / "AI_PROJECT_STATUS.lock"
    deadline = time.monotonic() + 15
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            if time.monotonic() > deadline:
                raise TimeoutError("Project checkpoint writer busy") from None
            time.sleep(0.05)
    try:
        state = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
        state.setdefault("knowledge_graph", {}).update(details)
        state["updated_at"] = datetime.now(UTC).isoformat()
        temporary = STATUS_PATH.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(temporary, STATUS_PATH)
    finally:
        lock.rmdir()


def kg_task(task_id, status, *, evidence=(), details=None, blockers=()):
    lock = Path("KG_BACKLOG.lock")
    deadline = time.monotonic() + 15
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            if time.monotonic() > deadline:
                raise TimeoutError("KG backlog writer busy") from None
            time.sleep(0.05)
    try:
        _kg_task(task_id, status, evidence=evidence, details=details, blockers=blockers)
    finally:
        lock.rmdir()


def _kg_task(task_id, status, *, evidence=(), details=None, blockers=()):
    path = Path("configs/knowledge_graph_backlog.json")
    backlog = json.loads(path.read_text(encoding="utf-8"))
    task = next(row for row in backlog["tasks"] if row["id"] == task_id)
    if status == "COMPLETED" and (not evidence or blockers):
        raise ValueError("Full acceptance requires actual evidence and no blockers")
    if status == "COMPLETED":
        statuses = {item["id"]: item["status"] for item in backlog["tasks"]}
        if any(statuses.get(dependency) != "COMPLETED" for dependency in task["depends_on"]):
            raise ValueError("Required KG dependencies have not reached full acceptance")
    record_task(
        task_id,
        status,
        acceptance=task["acceptance_criteria"],
        evidence=list(evidence),
        details=details,
        blockers=list(blockers),
    )
    task.update(
        status=status,
        updated_at=datetime.now(UTC).isoformat(),
        evidence=list(evidence),
        implementation_details=details or {},
        blockers=list(blockers),
    )
    backlog.update(
        planning_status="EXECUTION_AUTHORIZED",
        implementation_status="IN_PROGRESS",
        scope="AI/ML implementation authorized; isolated draft research graph only until independent approval",
    )
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(backlog, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temp, path)
    book_path = Path("production_refactor_backlog.xlsx")
    workbook = load_workbook(book_path)
    sheet = workbook["Knowledge Graph"]
    for row in sheet.iter_rows(min_row=2):
        if row[0].value == task_id:
            row[11].value = status
            row[14].value = json.dumps({"evidence": list(evidence), "blockers": list(blockers)}, ensure_ascii=False)
    temp_book = book_path.with_name("production_refactor_backlog.kg.tmp.xlsx")
    workbook.save(temp_book)
    workbook.close()
    os.replace(temp_book, book_path)
