"""Shared manifest, inference ordering and training split boundaries."""

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from medical_ai.ml.skin import pipeline
from medical_ai.ml.skin.data import validate_manifest
from medical_ai.ml.skin.pipeline import logits_for


def test_missing_manifest_validation_receipt_is_not_accepted(tmp_path):
    (tmp_path / "manifest.csv").write_text("case_id,label,split\nx,ECZEMA,train\n")
    with pytest.raises(FileNotFoundError):
        validate_manifest(tmp_path)


def test_logits_preserve_sample_order_and_disable_gradients():
    class Model:
        def eval(self):
            return self

        def __call__(self, images):
            assert not torch.is_grad_enabled()
            return images

    images = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    targets = torch.tensor([0, 1, 0])
    logits, labels = logits_for(Model(), DataLoader(TensorDataset(images, targets), batch_size=2), torch.device("cpu"))
    np.testing.assert_array_equal(logits, images.numpy())
    np.testing.assert_array_equal(labels, targets.numpy())


def test_training_only_loads_train_and_validation(candidate, tmp_path, monkeypatch):
    dataset, _, config, _ = candidate
    original = pipeline.SkinImages
    loaded = []

    class Trap(original):
        def __init__(self, frame, labels, **kwargs):
            splits = set(frame.split)
            assert splits.issubset({"train", "val"})
            loaded.extend(splits)
            super().__init__(frame, labels, **kwargs)

    monkeypatch.setattr(pipeline, "SkinImages", Trap)
    result = pipeline.train(dataset, tmp_path / "new-model", config, smoke=True)
    assert result["test_used"] is False and result["calibration_used"] is False
    assert set(loaded) == {"train", "val"}
