"""Validate concrete handbook structure, links, calculations and evidence references; no clinical review claim."""

import json
import re
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

from scripts.build_graduation_inventory import ROOT
from scripts.knowledge_graph_status import update_graph_checkpoint
from scripts.project_status import record_task

BOOK = ROOT / "docs/graduation_handbook"


def normalize_links():
    """Make existing local paths clickable in Codex; preserve runnable fenced commands."""
    prefixes = (
        "src/",
        "scripts/",
        "configs/",
        "artifacts/",
        "tests/",
        "infrastructure/",
        "contracts/",
        "benchmarks/",
        ".github/",
        ".dvc/",
    )
    for path in BOOK.glob("*.md"):
        output, fenced = [], False
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("```"):
                fenced = not fenced
            if not fenced:

                def inline(match):
                    value = match.group(1)
                    if value.startswith(prefixes) and (ROOT / value).exists():
                        return "[" + value + "](" + (ROOT / value).as_posix() + ")"
                    return match.group(0)

                line = re.sub(r"`([^`]+)`", inline, line)

                def local_link(match, directory=path.parent):
                    target = match.group(2)
                    if re.match(r"(?:https?://|[A-Za-z]:/|#)", target):
                        return match.group(0)
                    local = directory / target.split("#")[0]
                    if local.exists():
                        return "[" + match.group(1) + "](" + local.resolve().as_posix() + ")"
                    return match.group(0)

                line = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", local_link, line)
            output.append(line)
        path.write_text("\n".join(output) + "\n", encoding="utf-8")


def main():
    normalize_links()
    chapters = sorted(p for p in BOOK.glob("[0-2][0-9]_*.md"))
    indices = {int(p.name[:2]) for p in chapters}
    if indices != set(range(26)) or len(chapters) != 26:
        raise ValueError("All26 concrete chapters are required")
    failures, chapter_receipts = [], []
    for path in chapters:
        text = path.read_text(encoding="utf-8")
        authored = text.split("<!-- GENERATED EVIDENCE TABLES -->")[0]
        if len(authored) < 2200:
            failures.append(path.name + ": insufficient authored explanation")
        if re.search(r"\b(?:TODO|TBD|lorem ipsum)\b", authored, re.IGNORECASE):
            failures.append(path.name + ": unresolved prose placeholder")
        chapter_receipts.append(
            {
                "path": str(path.relative_to(ROOT)),
                "authored_characters": len(authored),
                "total_bytes": path.stat().st_size,
                "sha256": sha256(path.read_bytes()).hexdigest(),
            }
        )
    for path in BOOK.glob("*.md"):
        text = path.read_text(encoding="utf-8")
        for target in re.findall(r"\[[^\]]+\]\(([^)]+)\)", text):
            if target.startswith(("http://", "https://", "#")):
                continue
            target = re.sub(r":\d+$", "", target.split("#")[0])
            local = Path(target) if re.match(r"[A-Za-z]:/", target) else path.parent / target
            if not local.exists():
                failures.append(f"{path.name}: missing link {target}")
    qa = (BOOK / "23_THESIS_DEFENSE_QUESTIONS_AND_ANSWERS.md").read_text(encoding="utf-8").count("**Hỏi:**")
    diagrams = (BOOK / "02_SYSTEM_ARCHITECTURE_EXPLAINED.md").read_text(encoding="utf-8").count("```mermaid")
    runbook_steps = len(
        re.findall(r"^\|\d+\|", (BOOK / "20_COMPLETE_PROJECT_RUNBOOK.md").read_text(encoding="utf-8"), re.MULTILINE)
    )
    if qa < 150 or diagrams < 10 or runbook_steps != 60:
        failures.append("Required defense questions/architecture diagrams/runbook steps missing")
    inventory = json.loads((BOOK / "evidence/repository_inventory.json").read_text(encoding="utf-8"))
    assessment = json.loads((BOOK / "evidence/completion_assessment.json").read_text(encoding="utf-8"))
    actual_score = sum(v["score"] * v["weight"] for v in assessment["modules"].values())
    if (
        abs(actual_score - assessment["overall_percent"]) > 0.002
        or abs(sum(assessment["weights"].values()) - 1) > 0.00001
    ):
        failures.append("Assessment formula/weights inconsistent")
    for row in assessment["features"]:
        if not (ROOT / row["source"]).exists() or not (ROOT / row["evidence"]).is_file():
            failures.append("Assessment references missing source/evidence: " + row["sub_feature"])
    if any(r["file"] == "unresolved" for r in inventory["api_routes"]):
        failures.append("Unresolved API source")
    if any(r["expected"] != r["actual"] for r in inventory["http_boundary_checks"]):
        failures.append("HTTP boundary checks failed")
    state = json.loads((ROOT / "AI_PROJECT_STATUS.json").read_text(encoding="utf-8"))
    regression = state["tasks"]["full_regression"]["details"]
    if regression.get("acceptance") != "PASS" or regression["counts"]["tests"] < 434:
        failures.append("Required434 baseline regression not verified")
    result = {
        "generated_at": datetime.now(UTC).isoformat(),
        "chapters": chapter_receipts,
        "questions": qa,
        "architecture_diagrams": diagrams,
        "runbook_steps": runbook_steps,
        "inventory_counts": inventory["counts"],
        "regression": regression,
        "overall_engineering_percent": assessment["overall_percent"],
        "failures": failures,
        "status": "PASS" if not failures else "FAIL",
        "clinical_approval_claimed": False,
        "coverage_scope": "Structure, local links, reference existence, disclosed arithmetic and selected HTTP boundaries; not independent academic/medical review or all command execution",
        "remaining_documentation_limitations": [
            "All60 runbook variants not re-executed",
            "Installed GPU environment differs from locked base environment",
            "No independent academic/clinical review of prose",
            "Static call/test mapping is not runtime line coverage",
        ],
    }
    output = BOOK / "evidence/handbook_validation.json"
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    progress = {
        "updated_at": datetime.now(UTC).isoformat(),
        "implementation_experiment": "DONE_DEVELOPMENT_ONLY_NOT_PROMOTED",
        "repository_inventory": "DONE_STATIC_AND_SELECTED_RUNTIME",
        "assessment": "DONE_DISCLOSED_RUBRIC",
        "handbook": "WRITTEN_DRAFT",
        "handbook_structure_validation": result["status"],
        "academic_review": "NOT_PERFORMED",
        "clinical_validation": "BLOCKED",
        "evidence": str(output.relative_to(ROOT)),
    }
    (BOOK / "PROGRESS.json").write_text(json.dumps(progress, indent=2, ensure_ascii=False), encoding="utf-8")
    record_task(
        "graduation_handbook",
        "COMPLETED" if not failures else "BLOCKED",
        acceptance=[
            "26substantive source-grounded chapters, exhaustive AST/API/test appendices and dataset profiles",
            "At least150actual defense QAs,10architecture diagrams,60runbook steps",
            "Completion formula/evidence/blockers disclosed, local links and selected commands checked",
            "Clinical approval/provider/holdout safety preserved; remaining verification limits explicit",
        ],
        evidence=[
            str(output.relative_to(ROOT)),
            "docs/graduation_handbook/README.md",
            "docs/graduation_handbook/evidence/repository_inventory.json",
        ],
        details={k: v for k, v in result.items() if k != "chapters"},
        blockers=failures,
    )
    update_graph_checkpoint(
        graduation_handbook="docs/graduation_handbook/README.md",
        graduation_assessment="docs/graduation_handbook/evidence/completion_assessment.json",
    )
    print(
        json.dumps({k: v for k, v in result.items() if k not in {"chapters", "regression"}}, ensure_ascii=False),
        flush=True,
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
