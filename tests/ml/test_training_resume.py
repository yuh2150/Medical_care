"""Epoch-boundary resume/staging tests on explicitly synthetic fixtures, not medical training."""

import copy
import json
import shutil
from pathlib import Path

import pytest
import torch
import yaml
from torch import nn

from medical_ai.ml.skin import pipeline
from medical_ai.ml.skin.data import file_sha256, save
from medical_ai.ml.skin.gates import config_hash


class TinySkin(nn.Module):
    def __init__(self, num_classes, **_kwargs):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 4), nn.ReLU(), nn.Dropout(0.1)
        )
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(4, num_classes))
        self.binary_head = None

    def forward_tasks(self, images):
        return self(images), None

    def forward(self, images):
        return self.head(self.backbone(images))


def fixture_review(candidate, tmp_path):
    dataset, _, config, _ = candidate
    config = copy.deepcopy(config)
    config["data"]["minimum_cases_per_class"] = 10
    config["training"].update(
        epochs=4,
        head_epochs=2,
        fine_tune_epochs=2,
        patience=8,
        device="cpu",
        batch_size=8,
        num_workers=0,
        pretrained=False,
    )
    config["mlflow"] = {
        "enabled": True,
        "tracking_uri": "sqlite:///" + (tmp_path / "tracking.db").as_posix(),
        "experiment": "UNIT_RESUME_CONTRACT_NOT_MEDICAL_TRAINING",
    }
    data = tmp_path / "unit-dataset"
    shutil.copytree(dataset, data)
    receipt = json.loads((data / "validation.json").read_text())
    receipt["max_cases"] = None
    save(data / "validation.json", receipt)
    smoke = tmp_path / "unit-review-smoke.json"
    save(
        smoke,
        {
            "scope": "PIPELINE_SMOKE_NOT_QUALIFICATION",
            "steps": 1,
            "config_sha256": config_hash(config),
            "manifest_sha256": receipt["manifest_sha256"],
        },
    )
    approval = tmp_path / "unit-review.json"
    save(
        approval,
        {
            "approved": True,
            "reviewed_by": "UNIT_TEST_FIXTURE_NOT_PUBLISHER_APPROVAL",
            "reviewed_at": "unit",
            "taxonomy_reviewed": True,
            "config_sha256": config_hash(config),
            "manifest_sha256": receipt["manifest_sha256"],
            "validation_sha256": file_sha256(data / "validation.json"),
            "smoke_training_receipt": str(smoke),
            "smoke_training_sha256": file_sha256(smoke),
        },
    )
    return data, config, approval


def test_default_stages_are_five_plus_forty_five():
    config = yaml.safe_load(Path("configs/skin22.yaml").read_text())
    assert pipeline.training_schedule(config) == (5, 45)
    config["training"]["fine_tune_epochs"] = 44
    with pytest.raises(ValueError, match="schedule"):
        pipeline.training_schedule(config)


def test_resume_matches_uninterrupted_stages_and_mlflow_records_failure(candidate, tmp_path, monkeypatch, capsys):
    import mlflow

    data, config, approval = fixture_review(candidate, tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", config["mlflow"]["tracking_uri"])
    monkeypatch.setattr(pipeline, "SkinCNN", TinySkin)
    reference = pipeline.train(data, tmp_path / "reference", config, execute=True, approval=approval)
    original = pipeline.logits_for
    calls = 0

    def interrupted(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("simulated process failure before next epoch checkpoint")
        return original(*args, **kwargs)

    monkeypatch.setattr(pipeline, "logits_for", interrupted)
    with pytest.raises(RuntimeError, match="simulated"):
        pipeline.train(data, tmp_path / "interrupted", config, execute=True, approval=approval)
    checkpoint = tmp_path / "interrupted/last-training.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert state["next_epoch"] == 2 and state["stage"] == "head"
    client = mlflow.tracking.MlflowClient(tracking_uri=config["mlflow"]["tracking_uri"])
    assert client.get_run(state["mlflow_run_id"]).info.status == "FAILED"
    monkeypatch.setattr(pipeline, "logits_for", original)
    resumed = pipeline.train(data, tmp_path / "resumed", config, execute=True, approval=approval, resume=checkpoint)
    assert resumed["mlflow_run_id"] == state["mlflow_run_id"]
    assert client.get_run(state["mlflow_run_id"]).info.status == "FINISHED"
    assert resumed["history"] == reference["history"] and resumed["steps"] == reference["steps"]
    stages = resumed["history"]
    assert [row["stage"] for row in stages] == ["head", "head", "fine_tune", "fine_tune"]
    assert [row["backbone_trainable"] for row in stages] == [False, False, True, True]
    assert all(row["gradient_norm_max"] > 0 for row in stages)
    assert [row["backbone_gradient_present"] for row in stages] == [False, False, True, True]
    last = torch.load(tmp_path / "resumed/last-training.pt", weights_only=True)
    assert any(
        not torch.equal(value, last["state_dict"][key])
        for key, value in state["state_dict"].items()
        if key.startswith("backbone.")
    )
    a = torch.load(tmp_path / "reference/model.pt", weights_only=True)["state_dict"]
    b = torch.load(tmp_path / "resumed/model.pt", weights_only=True)["state_dict"]
    assert all(torch.equal(a[key], b[key]) for key in a)
    with pytest.raises(ValueError, match="complete"):
        pipeline.train(
            data,
            tmp_path / "finished-resume",
            config,
            execute=True,
            approval=approval,
            resume=tmp_path / "resumed/last-training.pt",
        )
    console = capsys.readouterr().out
    for text in (
        "Training started",
        "stage=head",
        "stage=fine_tune",
        "batch 1/",
        "validating",
        "val_macro_f1=",
        "checkpoint=",
        "Training complete",
    ):
        assert text in console
    config["training"]["batch_size"] = 4
    with pytest.raises(ValueError, match="mismatch"):
        pipeline._resume_checkpoint(checkpoint, config, json.loads((data / "validation.json").read_text()), smoke=False)
    checkpoint.write_bytes(checkpoint.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="integrity"):
        pipeline._resume_checkpoint(
            checkpoint, resumed["config"], json.loads((data / "validation.json").read_text()), smoke=False
        )
