import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from fastapi.testclient import TestClient

from medical_ai.application.training_workflows import TrainingUnavailable, trigger_training_job
from medical_ai.bootstrap.api import create_app


def test_training_helper_cannot_fabricate_a_job():
    with pytest.raises(TrainingUnavailable):
        trigger_training_job("not sent to a trainer")


def test_legacy_train_and_predict_are_explicitly_retired(monkeypatch):
    monkeypatch.setenv("DEV_AUTH_BYPASS", "true")
    settings = SimpleNamespace(database_init_on_startup=False, model_preload_on_startup=False)
    with TestClient(create_app(SimpleNamespace(settings=settings))) as client:
        assert client.post("/predict", json={"features": [1, 2]}).status_code == 410
        assert client.post("/train").status_code == 410
        result = client.post("/internal/train", json={})
        assert result.status_code == 503
        assert "job_id" not in result.text


def test_pipeline_thresholds_match_existing_acceptance_without_training():
    import hashlib

    from medical_ai.ml.config.acceptance import load_acceptance
    root = Path(__file__).resolve().parents[2]
    config = yaml.safe_load((root / "configs/pipeline/evaluation.yaml").read_text())["model_evaluation"]
    acceptance = json.loads((root / "configs/skin_v2_acceptance.json").read_text())
    loaded, digest = load_acceptance()
    assert loaded == acceptance
    assert digest == hashlib.sha256((root / "configs/skin_v2_acceptance.json").read_bytes()).hexdigest()
    for name in ("min_accuracy", "min_macro_f1", "min_macro_recall", "min_auc", "max_ece"):
        assert config[name] == acceptance[name]
    assert config["max_latency_ms"] + config["latency_tolerance_ms"] == acceptance["max_latency_ms"]


@pytest.mark.parametrize("operation", ["reload", "switch", "promote"])
def test_model_release_mutations_are_disabled_by_default(monkeypatch, operation):
    monkeypatch.setenv("DEV_AUTH_BYPASS", "true")
    monkeypatch.delenv("MODEL_RELEASE_OPERATIONS_ENABLED", raising=False)
    settings = SimpleNamespace(database_init_on_startup=False, model_preload_on_startup=False)
    with TestClient(create_app(SimpleNamespace(settings=settings))) as client:
        result = client.post("/internal/models/" + operation, json={"model_name": "synthetic", "model_version": "1"})
        assert result.status_code == 503
