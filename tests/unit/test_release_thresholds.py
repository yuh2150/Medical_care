import pytest
import yaml
from box import ConfigBox

from medical_ai.ml.config.acceptance import ACCEPTANCE_PATH, load_acceptance


def test_pipeline_factory_uses_canonical_thresholds_even_if_yaml_is_weaker(tmp_path):
    from medical_ai.ml.config.configuration import ConfigurationManager

    root = ACCEPTANCE_PATH.parents[1]
    config = yaml.safe_load((root / "configs/pipeline/evaluation.yaml").read_text())
    config["model_evaluation"].update(root_dir=str(tmp_path), min_accuracy=0, max_latency_ms=999)
    manager = ConfigurationManager.__new__(ConfigurationManager)
    manager.config = ConfigBox(config)
    result = manager.get_model_evaluation_config()
    acceptance, digest = load_acceptance()
    assert result.min_accuracy == acceptance["min_accuracy"]
    assert result.max_latency_ms == acceptance["max_latency_ms"]
    assert result.latency_tolerance_ms == 0
    assert result.thresholds_sha256 == digest


@pytest.mark.parametrize("auc,latency,passed", [(None, 122, False), (1, 122.1, False), (1, 122, True)])
def test_gate_requires_auc_and_exact_latency_boundary_without_running_a_model(auc, latency, passed):
    from medical_ai.ml.skin.quality import quality_gate

    _acceptance, digest = load_acceptance()
    result = quality_gate(
        {"accuracy": 1, "macro_f1": 1, "macro_recall": 1, "auc": auc}, {"ece": 0}, {"p95_ms": latency}
    )
    assert result["passed"] is passed
    assert result["thresholds_sha256"] == digest


@pytest.mark.parametrize("accuracy,passed", [(0.699999, False), (0.70, True), (0.7450879007238883, True)])
def test_user_revised_accuracy_boundary_preserves_other_quality_and_release_holds(accuracy, passed):
    from medical_ai.ml.skin.quality import quality_gate

    limits, digest = load_acceptance()
    assert limits["version"] == 2 and limits["min_accuracy"] == 0.70
    assert {
        key: limits[key] for key in ("min_macro_f1", "min_macro_recall", "min_auc", "max_ece", "max_latency_ms")
    } == {
        "min_macro_f1": 0.65,
        "min_macro_recall": 0.65,
        "min_auc": 0.75,
        "max_ece": 0.08,
        "max_latency_ms": 122.0,
    }
    result = quality_gate(
        {"accuracy": accuracy, "macro_f1": 1, "macro_recall": 1, "auc": 1}, {"ece": 0}, {"p95_ms": 122}
    )
    assert result["passed"] is passed and result["thresholds_sha256"] == digest
    assert result["release"] == "BLOCKED_INDEPENDENT_CLINICAL_AND_OOD_REVIEW_REQUIRED"


def test_lower_accuracy_threshold_does_not_fabricate_unmeasured_latency_pass():
    from medical_ai.ml.skin.quality import quality_gate

    result = quality_gate(
        {"accuracy": 0.7450879007238883, "macro_f1": 1, "macro_recall": 1, "auc": 1},
        {"ece": 0},
        {"p95_ms": None},
    )
    assert not result["passed"]
    assert next(check for check in result["checks"] if check["name"] == "min_accuracy")["passed"]
    assert not next(check for check in result["checks"] if check["name"] == "max_latency_ms")["passed"]
