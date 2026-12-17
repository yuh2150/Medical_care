"""Explicit, hash-bound review gates. No CLI flag fabricates approval."""

import hashlib
import json
from pathlib import Path

from .data import file_sha256


def config_hash(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def require_training_review(dataset: Path, receipt: dict, config: dict, approval: Path | None) -> None:
    if approval is None:
        raise PermissionError("Full training requires a reviewed, hash-bound approval receipt")
    decision = json.loads(approval.read_text(encoding="utf-8"))
    if (
        decision.get("approved") is not True
        or not decision.get("reviewed_by")
        or not decision.get("reviewed_at")
        or decision.get("config_sha256") != config_hash(config)
        or decision.get("manifest_sha256") != receipt["manifest_sha256"]
        or decision.get("validation_sha256") != file_sha256(dataset / "validation.json")
        or (receipt.get("taxonomy_reviewed") is not True and decision.get("taxonomy_reviewed") is not True)
        or (receipt.get("rights_review_required") and decision.get("upstream_rights_reviewed") is not True)
    ):
        raise PermissionError("Training configuration/dataset/taxonomy approval is missing or stale")
    if receipt.get("dataset") == "SKIN22":
        if decision.get("dataset_audit_reviewed") is not True:
            raise PermissionError("The source/exclusion/leakage audit requires explicit review")
        for path_key, hash_key in (("data_rights_evidence", "data_rights_sha256"), ("audit_receipt", "audit_sha256")):
            evidence_path = Path(decision.get(path_key, ""))
            if not evidence_path.is_file() or file_sha256(evidence_path) != decision.get(hash_key):
                raise PermissionError("Reviewed rights/audit evidence is missing or changed")
        audit = json.loads(Path(decision["audit_receipt"]).read_text(encoding="utf-8"))
        if (
            audit.get("scope") != "SOURCE_TO_FROZEN_MANIFEST_AUDIT"
            or audit.get("manifest_sha256") != receipt["manifest_sha256"]
            or audit.get("validation_sha256") != file_sha256(dataset / "validation.json")
            or audit.get("retained_images") != receipt["images"]
            or set(audit.get("prepared_cross_split_groups", {}))
            != {"image_sha256", "pixel_sha256", "near_group", "group_id"}
            or any(audit["prepared_cross_split_groups"].values())
        ):
            raise PermissionError("Reviewed audit does not match this dataset or still contains leakage")
    smoke = Path(decision.get("smoke_training_receipt", ""))
    if not smoke.is_file() or file_sha256(smoke) != decision.get("smoke_training_sha256"):
        raise PermissionError("Verified smoke receipt required before full training")
    evidence = json.loads(smoke.read_text(encoding="utf-8"))
    if (
        evidence.get("scope") != "PIPELINE_SMOKE_NOT_QUALIFICATION"
        or evidence.get("manifest_sha256") != receipt["manifest_sha256"]
        or evidence.get("config_sha256") != config_hash(config)
        or not 1 <= evidence.get("steps", 0) <= 4
    ):
        raise PermissionError("Smoke evidence does not match this dataset and experiment")
