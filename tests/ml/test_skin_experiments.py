"""Controlled ablations preserve baseline behavior and separate experiment factors."""

import copy
from pathlib import Path

import pytest
import torch
import yaml
from PIL import Image

from medical_ai.ml.infrastructure.image_preprocessing import transform
from medical_ai.ml.skin.experiments import ABLATIONS, experiment_config
from medical_ai.ml.skin.pipeline import class_loss_weights, stage_scheduler


def changed_paths(left, right, prefix=""):
    result = set()
    for key in left.keys() | right.keys():
        path = f"{prefix}.{key}".strip(".")
        if isinstance(left.get(key), dict) and isinstance(right.get(key), dict):
            result |= changed_paths(left[key], right[key], path)
        elif key not in left and isinstance(right[key], dict):
            result |= changed_paths({}, right[key], path)
        elif left.get(key) != right.get(key):
            result.add(path)
    return result


def test_ablation_configs_change_only_the_declared_factor():
    base = yaml.safe_load(Path("configs/skin22.yaml").read_text())
    original = copy.deepcopy(base)
    for name, expected in ABLATIONS.items():
        candidate = experiment_config(base, name)
        assert changed_paths(base, candidate) == set(expected)
        assert candidate["architecture"] == "efficientnet_b0" and candidate["input_size"] == 224
        assert candidate["seed"] == base["seed"] and candidate["data"] == base["data"]
    assert base == original


def test_weight_power_softens_imbalance_without_changing_baseline():
    counts, labels = {"rare": 10, "common": 90}, ["rare", "common"]
    full = class_loss_weights(counts, labels, 1, "cpu")
    mild = class_loss_weights(counts, labels, 0.5, "cpu")
    assert float(full[0] / full[1]) == pytest.approx(9)
    assert float(mild[0] / mild[1]) == pytest.approx(3)
    assert torch.equal(class_loss_weights(counts, labels, 0, "cpu"), torch.ones(2))
    with pytest.raises(ValueError):
        class_loss_weights(counts, labels, -1, "cpu")


def test_plateau_uses_macro_metric_and_resumes_its_patience():
    parameter = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.AdamW([parameter], lr=0.001)
    scheduler = stage_scheduler(optimizer, {"scheduler": "plateau"}, "fine_tune", 10)
    scheduler.step(0.7)
    for _ in range(4):
        scheduler.step(0.69)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.0005)
    restored = stage_scheduler(optimizer, {"scheduler": "plateau"}, "fine_tune", 10)
    restored.load_state_dict(scheduler.state_dict())
    assert restored.state_dict() == scheduler.state_dict()
    assert isinstance(
        stage_scheduler(optimizer, {"scheduler": "plateau"}, "head", 5), torch.optim.lr_scheduler.CosineAnnealingLR
    )


def test_augmentation_settings_do_not_change_validation_preprocessing():
    image = Image.new("RGB", (319, 173), (40, 110, 230))
    assert torch.equal(transform()(image), transform(False, rotation=10, color_jitter=0)(image))
    assert transform(True, rotation=10, color_jitter=0)(image).shape == (3, 224, 224)
    with pytest.raises(ValueError):
        transform(True, rotation=-1)


def test_confident_error_counts_include_high_confidence_failures():
    import numpy as np

    from medical_ai.ml.skin.diagnostics import confidence_errors

    result = confidence_errors(np.array([[0.99, 0.01], [0.05, 0.95], [0.6, 0.4]]), np.array([1, 1, 0]))
    assert result["0.9"] == {"samples": 2, "errors": 1, "error_rate": 0.5}
    assert result["0.98"] == {"samples": 1, "errors": 1, "error_rate": 1.0}


def test_http_benchmark_refuses_unverified_sample_before_model_or_network(tmp_path, monkeypatch):
    from medical_ai.ml.skin.performance import benchmark_runtime

    monkeypatch.setenv("SKIN_BENCH_TOKEN", "SYNTHETIC_UNIT_TOKEN_NOT_REAL_CREDENTIAL")
    with pytest.raises(ValueError, match="verify the sample"):
        benchmark_runtime(
            tmp_path, tmp_path / "result.json", {}, api_url="http://localhost:1/v1/predict", image=tmp_path / "test.png"
        )
    assert not (tmp_path / "result.json").exists()


@pytest.mark.parametrize("kind", ["cosine", "plateau"])
def test_fine_tune_lr_and_scheduler_resume_on_synthetic_fixture(candidate, tmp_path, monkeypatch, kind):
    import json

    from medical_ai.ml.skin import pipeline
    from medical_ai.ml.skin.data import save
    from medical_ai.ml.skin.gates import config_hash
    from tests.ml.test_training_resume import TinySkin, fixture_review

    data, config, approval = fixture_review(candidate, tmp_path)
    config["training"].update(classifier_learning_rate=1e-3, fine_tune_classifier_learning_rate=1e-4, scheduler=kind)
    decision = json.loads(approval.read_text())
    decision["config_sha256"] = config_hash(config)
    smoke_path = Path(decision["smoke_training_receipt"])
    smoke = json.loads(smoke_path.read_text())
    smoke["config_sha256"] = config_hash(config)
    save(smoke_path, smoke)
    decision["smoke_training_sha256"] = pipeline.file_sha256(smoke_path)
    save(approval, decision)
    monkeypatch.setattr(pipeline, "SkinCNN", TinySkin)
    baseline = pipeline.train(data, tmp_path / "reference", config, execute=True, approval=approval)
    assert baseline["history"][0]["classifier_learning_rate"] == pytest.approx(0.001)
    assert baseline["history"][2]["classifier_learning_rate"] == pytest.approx(0.0001)
    original = pipeline.logits_for
    calls = 0

    def interrupt(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 4:
            raise RuntimeError("synthetic interruption during fine-tune")
        return original(*args, **kwargs)

    monkeypatch.setattr(pipeline, "logits_for", interrupt)
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        pipeline.train(data, tmp_path / "interrupted", config, execute=True, approval=approval)
    monkeypatch.setattr(pipeline, "logits_for", original)
    resumed = pipeline.train(
        data,
        tmp_path / "resumed",
        config,
        execute=True,
        approval=approval,
        resume=tmp_path / "interrupted/last-training.pt",
    )
    assert resumed["history"] == baseline["history"]
