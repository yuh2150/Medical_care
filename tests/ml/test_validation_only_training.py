"""Control-flow regression: a test-set trap cannot influence checkpoint selection."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import torch

from scripts.train_validation_only import train_validation_only


class TrainingHarness:
    def __init__(self, root):
        self.root_dir = root
        self.config = SimpleNamespace(
            batch_size=2,
            num_workers=0,
            pin_memory=False,
            label_smoothing=0.0,
            learning_rate=0.001,
            weight_decay=0.05,
            num_epochs=2,
            early_stopping_patience=5,
            model_name="test-model",
        )
        self.device = torch.device("cpu")
        self.data_artifact = SimpleNamespace(train_dir="train", val_dir="val", test_dir="FORBIDDEN")
        self.loaded = []
        for name in ("best_model_path", "last_model_path", "history_path", "metrics_path"):
            setattr(self, name, root / name)

    def _validate_config(self):
        pass

    def _set_seed(self):
        torch.manual_seed(42)

    def _load_transforms_config(self):
        return {"class_labels": ["a", "b"], "normalization": {"mean": [0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0]}}

    def _load_split_manifest(self, split):
        assert split != "FORBIDDEN", "Test data was accessed during model selection"
        self.loaded.append(split)
        return pd.DataFrame({"image_path": ["fixture-a", "fixture-b"], "label": ["a", "b"]})

    def _build_transforms(self, *_args):
        return torch.nn.Identity()

    def _compute_class_weights(self, *_args):
        return torch.ones(2)

    def _build_model(self):
        return torch.nn.Linear(1, 2)

    def _build_scheduler(self, optimizer):
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _epoch: 1.0)

    def _train_one_epoch(self, model, _loader, _criterion, optimizer, _scaler, epoch):
        with torch.no_grad():
            model.weight.fill_(epoch + 1)
        optimizer.step()
        return {"accuracy": (epoch + 1) / 2, "macro_recall": 0.5, "loss": 1.0}

    def _evaluate(self, model, *_args):
        # Validation worsens while training accuracy improves: selection must
        # preserve epoch one, regardless of the inaccessible test-set trap.
        return {"macro_recall": 0.8 if model.weight[0, 0] == 1 else 0.2, "accuracy": 0.5, "loss": 1.0}

    def _save_checkpoint(self, model, *_args):
        torch.save(model.state_dict(), self.last_model_path)


def test_training_never_reads_test_and_selects_validation_checkpoint(tmp_path):
    trainer = TrainingHarness(tmp_path)
    result = train_validation_only(trainer)
    assert trainer.loaded == ["train", "val"]
    metrics = json.loads(trainer.metrics_path.read_text())
    assert metrics["selected_epoch"] == 1 and metrics["test_evaluated"] is False
    state = torch.load(result.best_model_path, weights_only=True)
    assert torch.equal(state["weight"], torch.ones(2, 1))
    assert not (tmp_path / "test_predictions.csv").exists()
