from types import SimpleNamespace

import pytest
import yaml
from box import ConfigBox

from medical_ai.ml.config.acceptance import ACCEPTANCE_PATH, load_acceptance


def test_pipeline_factory_uses_canonical_thresholds_even_if_yaml_is_weaker(tmp_path):
    from medical_ai.ml.config.configuration import ConfigurationManager

    root = ACCEPTANCE_PATH.parents[1]
    config = yaml.safe_load((root / 'configs/pipeline/evaluation.yaml').read_text())
    config['model_evaluation'].update(root_dir=str(tmp_path), min_accuracy=0, max_latency_ms=999)
    manager = ConfigurationManager.__new__(ConfigurationManager)
    manager.config = ConfigBox(config)
    result = manager.get_model_evaluation_config()
    acceptance, digest = load_acceptance()
    assert result.min_accuracy == acceptance['min_accuracy']
    assert result.max_latency_ms == acceptance['max_latency_ms']
    assert result.latency_tolerance_ms == 0
    assert result.thresholds_sha256 == digest


@pytest.mark.parametrize('auc,latency,passed', [(None, 122, False), (1, 122.1, False), (1, 122, True)])
def test_gate_requires_auc_and_exact_latency_boundary_without_running_a_model(auc, latency, passed):
    from medical_ai.ml.components.model_evaluator import ModelEvaluator

    acceptance, digest = load_acceptance()
    evaluator = ModelEvaluator.__new__(ModelEvaluator)
    evaluator.config = SimpleNamespace(**{k: v for k, v in acceptance.items() if k.startswith(('min_', 'max_'))},
                                      latency_tolerance_ms=0, thresholds_sha256=digest)
    result = evaluator._quality_gate({'accuracy': 1, 'macro_f1': 1, 'macro_recall': 1, 'auc': auc},
                                     {'ece': 0}, {'p95_ms': latency}, {})
    assert result['passed'] is passed
    assert result['thresholds_sha256'] == digest
