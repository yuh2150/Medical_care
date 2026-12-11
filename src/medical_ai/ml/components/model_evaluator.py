import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from transformers import ViTForImageClassification

from src.entity.artifact_entity import DataTransformationArtifact, ModelEvaluationArtifact
from src.entity.config_entity import ModelEvaluationConfig
from ..mlflow import log_artifacts, log_metrics, log_params, setup_mlflow
from ...platform.observability.config import ObservabilitySettings
from ...platform.observability.logging_config import get_logger
from ...platform.observability.metrics import ObservabilityMetrics
from ...platform.observability.tracing import trace_function
from .model_evaluator_dataset import HAM10000EvalDataset

logger = get_logger(__name__)
_settings = ObservabilitySettings()
_metrics = ObservabilityMetrics(namespace=_settings.service_name.replace("-", "_"))

class ModelEvaluator:
    def __init__(self, config: ModelEvaluationConfig, data_artifact: DataTransformationArtifact):
        self.config = config
        self.data_artifact = data_artifact
        self.root_dir = self.config.resolve_dir()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.metrics_path = self.root_dir / "metrics.json"
        self.per_class_metrics_path = self.root_dir / "per_class_metrics.json"
        self.confusion_matrix_path = self.root_dir / "confusion_matrix.png"
        self.calibration_path = self.root_dir / "calibration.json"
        self.calibration_plot_path = self.root_dir / "calibration_plot.png"
        self.latency_path = self.root_dir / "latency.json"
        self.quality_gate_path = self.root_dir / "quality_gate.json"
        self.predictions_path = self.root_dir / "predictions.csv"
        self.fairness_report_path = self.root_dir / "fairness_report.json"
        self.comparison_path = self.root_dir / "comparison.json"
        self.evidently_report_path = self.root_dir / "evidently_report.html"

    def _set_seed(self):
        random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)
        torch.cuda.manual_seed_all(self.config.seed)

    @staticmethod
    def _load_transforms_config(path: str) -> Dict:
        cfg_path = Path(path)
        if cfg_path.exists():
            with cfg_path.open("r", encoding="utf-8") as f:
                return json.load(f)
        return {
            "image_size": [224, 224],
            "normalization": {
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
            },
            "augmentation_by_split": {},
            "class_labels": [],
        }

    @staticmethod
    def _build_transforms(cfg: Dict) -> transforms.Compose:
        size = cfg.get("image_size", [224, 224])
        mean = cfg.get("normalization", {}).get("mean", [0.485, 0.456, 0.406])
        std = cfg.get("normalization", {}).get("std", [0.229, 0.224, 0.225])
        return transforms.Compose(
            [
                transforms.Resize(size),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )

    @staticmethod
    def _load_split_manifest(split_dir: str) -> pd.DataFrame:
        manifest_path = Path(split_dir) / "manifest.csv"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")
        df = pd.read_csv(manifest_path)
        if "image_path" not in df.columns:
            raise ValueError(f"manifest.csv missing image_path column in {manifest_path}")
        label_col = "dx" if "dx" in df.columns else "label"
        if label_col not in df.columns:
            raise ValueError(f"manifest.csv missing label column in {manifest_path}")
        df = df.copy()
        df["label"] = df[label_col].astype(str).str.strip().str.lower()
        df["image_path"] = df["image_path"].astype(str)
        return df

    def _build_dataloader(self, df: pd.DataFrame, transform: transforms.Compose, label_to_index: Dict[str, int]) -> DataLoader:
        dataset = HAM10000EvalDataset(df, label_to_index, transform)
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            pin_memory=self.config.pin_memory,
        )

    def _build_model(self, num_classes: int) -> nn.Module:
        if not self.config.pretrained_model_name:
            raise ValueError("pretrained_model_name must be set for evaluation")
        model = ViTForImageClassification.from_pretrained(
            self.config.pretrained_model_name,
            num_labels=num_classes,
            ignore_mismatched_sizes=True,
        )
        return model.to(self.device)

    @staticmethod
    def _extract_state_dict(checkpoint: object) -> Dict:
        if isinstance(checkpoint, dict):
            for key in ["state_dict", "model_state_dict", "model", "model_state", "net", "net_state_dict"]:
                state = checkpoint.get(key)
                if isinstance(state, dict):
                    return state
        return checkpoint  # type: ignore[return-value]

    def _predict(self, model: nn.Module, loader: DataLoader) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        model.eval()
        probs_list: List[np.ndarray] = []
        labels_list: List[np.ndarray] = []
        idx_list: List[np.ndarray] = []

        # inference_mode() is slightly faster than no_grad() and also disables autograd.
        with torch.inference_mode():
            for images, labels, indices in loader:
                images = images.to(self.device, non_blocking=True)
                outputs = model(images)
                logits = outputs.logits if hasattr(outputs, "logits") else outputs
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                probs_list.append(probs)
                labels_list.append(labels.numpy())
                idx_list.append(indices.numpy())

        return (
            np.concatenate(probs_list, axis=0),
            np.concatenate(labels_list, axis=0),
            np.concatenate(idx_list, axis=0),
        )

    def _compute_metrics(self, probs: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        preds = probs.argmax(axis=1)
        metrics = {
            "accuracy": float(accuracy_score(labels, preds)),
            "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
            "macro_recall": float(recall_score(labels, preds, average="macro", zero_division=0)),
            "macro_precision": float(precision_score(labels, preds, average="macro", zero_division=0)),
        }

        try:
            metrics["auc"] = float(
                roc_auc_score(labels, probs, multi_class="ovr", average="macro")
            )
        except ValueError:
            metrics["auc"] = None

        return metrics

    @staticmethod
    def _compute_brier_multiclass(probs: np.ndarray, labels: np.ndarray, num_classes: int) -> float:
        one_hot = np.zeros_like(probs)
        one_hot[np.arange(len(labels)), labels] = 1.0
        return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    def _compute_calibration(self, probs: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        preds = probs.argmax(axis=1)
        confidences = probs.max(axis=1)
        correctness = (preds == labels).astype(int)

        prob_true, prob_pred = calibration_curve(correctness, confidences, n_bins=self.config.calibration_bins)
        ece = 0.0
        bin_edges = np.linspace(0.0, 1.0, self.config.calibration_bins + 1)
        bin_ids = np.digitize(confidences, bin_edges, right=True)

        for bin_idx in range(1, len(bin_edges)):
            mask = bin_ids == bin_idx
            if not np.any(mask):
                continue
            bin_acc = float(np.mean(correctness[mask]))
            bin_conf = float(np.mean(confidences[mask]))
            ece += abs(bin_acc - bin_conf) * float(np.mean(mask))

        brier = self._compute_brier_multiclass(probs, labels, probs.shape[1])

        return {
            "ece": float(ece),
            "brier": float(brier),
            "prob_true": prob_true.tolist(),
            "prob_pred": prob_pred.tolist(),
        }

    def _save_confusion_matrix(self, labels: np.ndarray, preds: np.ndarray, class_labels: List[str]):
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay

        cm = confusion_matrix(labels, preds)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_labels)
        fig, ax = plt.subplots(figsize=(8, 8))
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        plt.tight_layout()
        fig.savefig(self.confusion_matrix_path, dpi=160)
        plt.close(fig)

    def _save_calibration_plot(self, calibration: Dict[str, float]):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
        ax.plot(calibration["prob_pred"], calibration["prob_true"], marker="o")
        ax.set_xlabel("Predicted confidence")
        ax.set_ylabel("Empirical accuracy")
        ax.set_title("Calibration curve")
        plt.tight_layout()
        fig.savefig(self.calibration_plot_path, dpi=160)
        plt.close(fig)

    def _benchmark_latency(self, model: nn.Module, loader: DataLoader) -> Dict[str, float]:
        model.eval()
        timings: List[float] = []

        with torch.inference_mode():
            for batch_idx, (images, _, _) in enumerate(loader):
                if batch_idx >= self.config.latency_warmup_batches + self.config.latency_num_batches:
                    break
                images = images.to(self.device, non_blocking=True)

                # Make sure any pending CUDA work is completed before timing.
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                start = time.perf_counter()
                _ = model(images)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                end = time.perf_counter()

                if batch_idx >= self.config.latency_warmup_batches:
                    timings.append((end - start) * 1000.0)

        if not timings:
            return {"p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0}

        timings_sorted = sorted(timings)
        p50 = timings_sorted[int(0.5 * (len(timings_sorted) - 1))]
        p95 = timings_sorted[int(0.95 * (len(timings_sorted) - 1))]
        mean = float(np.mean(timings_sorted))
        return {"p50_ms": float(p50), "p95_ms": float(p95), "mean_ms": mean}

    def _compute_fairness(self, df: pd.DataFrame, labels: np.ndarray, preds: np.ndarray) -> Dict[str, Dict]:
        fairness_report: Dict[str, Dict] = {}
        df = df.reset_index(drop=True)

        def _group_metrics(mask: pd.Series) -> Dict[str, float]:
            if mask.sum() == 0:
                return {"accuracy": None, "macro_f1": None, "macro_recall": None}
            g_labels = labels[mask.values]
            g_preds = preds[mask.values]
            return {
                "accuracy": float(accuracy_score(g_labels, g_preds)),
                "macro_f1": float(f1_score(g_labels, g_preds, average="macro", zero_division=0)),
                "macro_recall": float(recall_score(g_labels, g_preds, average="macro", zero_division=0)),
            }

        if "sex" in df.columns:
            fairness_report["sex"] = {
                str(val): _group_metrics(df["sex"].astype(str).str.lower() == str(val).lower())
                for val in df["sex"].dropna().unique()
            }

        if "age" in df.columns:
            age_series = pd.to_numeric(df["age"], errors="coerce")
            bins = [-1, 20, 40, 60, 120]
            labels_bins = ["0-20", "21-40", "41-60", "60+"]
            age_groups = pd.cut(age_series, bins=bins, labels=labels_bins)
            fairness_report["age_group"] = {
                str(val): _group_metrics(age_groups == val)
                for val in age_groups.dropna().unique()
            }

        if "localization" in df.columns:
            fairness_report["localization"] = {
                str(val): _group_metrics(df["localization"].astype(str).str.lower() == str(val).lower())
                for val in df["localization"].dropna().unique()
            }

        return fairness_report

    def _compare_models(
        self,
        new_metrics: Dict[str, float],
        prod_metrics: Optional[Dict[str, float]],
    ) -> Dict[str, Dict[str, Optional[float]]]:
        if not prod_metrics:
            return {}

        comparison: Dict[str, Dict[str, Optional[float]]] = {}
        for key in ["accuracy", "macro_f1", "macro_recall", "auc"]:
            new_val = new_metrics.get(key)
            prod_val = prod_metrics.get(key)
            if new_val is None or prod_val is None:
                comparison[key] = {"new": new_val, "production": prod_val, "delta": None}
            else:
                comparison[key] = {"new": new_val, "production": prod_val, "delta": float(new_val - prod_val)}
        return comparison

    def _quality_gate(
        self,
        metrics: Dict[str, float],
        calibration: Dict[str, float],
        latency: Dict[str, float],
        comparison: Dict[str, Dict[str, Optional[float]]],
    ) -> Dict:
        checks = []

        latency_tolerance_ms = float(getattr(self.config, "latency_tolerance_ms", 0.0) or 0.0)

        def _add_check(
            name: str,
            value: Optional[float],
            threshold: float,
            comparator: str,
            tolerance: float = 0.0,
        ):
            if value is None:
                checks.append({"name": name, "passed": False, "value": None, "threshold": threshold})
                return
            if comparator == "min":
                passed = value >= threshold
                effective_threshold = threshold
            else:
                effective_threshold = threshold + tolerance
                passed = value <= effective_threshold
            checks.append({"name": name, "passed": passed, "value": float(value), "threshold": float(effective_threshold)})

        _add_check("min_accuracy", metrics.get("accuracy"), self.config.min_accuracy, "min")
        _add_check("min_macro_f1", metrics.get("macro_f1"), self.config.min_macro_f1, "min")
        _add_check("min_macro_recall", metrics.get("macro_recall"), self.config.min_macro_recall, "min")
        _add_check("min_auc", metrics.get("auc"), self.config.min_auc, "min")
        _add_check("max_ece", calibration.get("ece"), self.config.max_ece, "max")
        _add_check(
            "max_latency_ms",
            latency.get("p95_ms"),
            self.config.max_latency_ms,
            "max",
            tolerance=latency_tolerance_ms,
        )

        if comparison:
            for key, vals in comparison.items():
                delta = vals.get("delta")
                if delta is None:
                    checks.append({
                        "name": f"max_regression_{key}",
                        "passed": False,
                        "value": None,
                        "threshold": self.config.max_allowed_regression,
                    })
                else:
                    passed = delta >= -self.config.max_allowed_regression
                    checks.append({
                        "name": f"max_regression_{key}",
                        "passed": passed,
                        "value": float(delta),
                        "threshold": -self.config.max_allowed_regression,
                    })

        passed = all(check["passed"] for check in checks)
        return {"passed": passed, "checks": checks,
                "thresholds_sha256": getattr(self.config, "thresholds_sha256", None)}

    def _build_evidently_report(
        self,
        current_df: pd.DataFrame,
        reference_df: Optional[pd.DataFrame],
    ) -> Optional[str]:
        import importlib

        try:
            # Evidently has changed module layouts across versions.
            # - v0.4.x: `evidently.report.Report`
            # - v0.7.x+: report moved under `evidently.core.report` (legacy APIs still exist)
            report_mod = None
            for mod_name in (
                "evidently.report",
                "evidently.core.report",
                "evidently.legacy.report",
                "evidently.legacy.report.report",
                "evidently.future.report",
            ):
                try:
                    report_mod = importlib.import_module(mod_name)
                    if hasattr(report_mod, "Report"):
                        break
                except Exception:  # noqa: BLE001
                    report_mod = None

            if report_mod is None or not hasattr(report_mod, "Report"):
                raise ModuleNotFoundError("Could not import Evidently Report")

            Report = getattr(report_mod, "Report")

            # Presets also moved across versions.
            preset_mod = None
            for preset_name in (
                "evidently.metric_preset",
                "evidently.presets",
                "evidently.legacy.metric_preset",
            ):
                try:
                    preset_mod = importlib.import_module(preset_name)
                    if hasattr(preset_mod, "ClassificationPreset"):
                        break
                except Exception:  # noqa: BLE001
                    preset_mod = None

            if preset_mod is None:
                raise ModuleNotFoundError("Could not import Evidently presets")

            ClassificationPreset = getattr(preset_mod, "ClassificationPreset")
            DataDriftPreset = getattr(preset_mod, "DataDriftPreset")
        except Exception as exc:  # noqa: BLE001
            logger.warning("evidently_unavailable", error=str(exc))
            return None

        metrics = [ClassificationPreset()]
        if reference_df is not None:
            metrics.append(DataDriftPreset())

        report = Report(metrics=metrics)
        report.run(reference_data=reference_df, current_data=current_df)
        report.save_html(str(self.evidently_report_path))
        return str(self.evidently_report_path)

    def _load_reference_df(self) -> Optional[pd.DataFrame]:
        ref_path = self.config.reference_manifest_path
        if ref_path is None and self.data_artifact.train_dir:
            ref_path = str(Path(self.data_artifact.train_dir) / "manifest.csv")
        if not ref_path:
            return None
        ref_path_obj = Path(ref_path)
        if not ref_path_obj.exists():
            return None
        ref_df = pd.read_csv(ref_path_obj)
        if "image_path" in ref_df.columns:
            ref_df = ref_df.copy()
            label_col = "dx" if "dx" in ref_df.columns else "label"
            if label_col in ref_df.columns:
                ref_df["target"] = ref_df[label_col].astype(str).str.strip().str.lower()
                ref_df["prediction"] = ref_df["target"]
        return ref_df

    @trace_function("run_model_evaluation", attributes={"component": "model_evaluator"})
    def initiate_model_evaluation(self) -> ModelEvaluationArtifact:
        self._set_seed()

        transforms_cfg = self._load_transforms_config(self.config.transforms_config_path)
        df = self._load_split_manifest(self.data_artifact.test_dir)
        class_labels = transforms_cfg.get("class_labels") or sorted(df["label"].unique().tolist())
        label_to_index = {label: idx for idx, label in enumerate(class_labels)}

        transform = self._build_transforms(transforms_cfg)
        loader = self._build_dataloader(df, transform, label_to_index)

        model = self._build_model(num_classes=len(class_labels))
        checkpoint = torch.load(self.config.model_checkpoint_path, map_location=self.device)
        state_dict = self._extract_state_dict(checkpoint)
        incompatible = model.load_state_dict(state_dict, strict=False)
        if getattr(incompatible, "missing_keys", None) or getattr(incompatible, "unexpected_keys", None):
            logger.warning(
                "checkpoint_state_mismatch",
                missing_keys=getattr(incompatible, "missing_keys", []),
                unexpected_keys=getattr(incompatible, "unexpected_keys", []),
            )

        probs, labels, indices = self._predict(model, loader)
        preds = probs.argmax(axis=1)

        results_df = df.iloc[indices].copy().reset_index(drop=True)
        results_df["pred_index"] = preds
        results_df["true_index"] = labels
        results_df["pred_label"] = [class_labels[idx] for idx in preds]
        for idx, label in enumerate(class_labels):
            results_df[f"prob_{label}"] = probs[:, idx]

        results_df.to_csv(self.predictions_path, index=False)

        metrics = self._compute_metrics(probs, labels)
        per_class = classification_report(
            labels,
            preds,
            target_names=class_labels,
            output_dict=True,
            zero_division=0,
        )
        calibration = self._compute_calibration(probs, labels)
        latency = self._benchmark_latency(model, loader)
        self._save_confusion_matrix(labels, preds, class_labels)
        self._save_calibration_plot(calibration)

        fairness = self._compute_fairness(results_df, labels, preds)

        production_metrics = None
        if self.config.production_model_path:
            prod_path = Path(self.config.production_model_path)
            if prod_path.exists():
                prod_model = self._build_model(num_classes=len(class_labels))
                prod_checkpoint = torch.load(prod_path, map_location=self.device)
                prod_state_dict = self._extract_state_dict(prod_checkpoint)
                prod_incompatible = prod_model.load_state_dict(prod_state_dict, strict=False)
                if getattr(prod_incompatible, "missing_keys", None) or getattr(prod_incompatible, "unexpected_keys", None):
                    logger.warning(
                        "production_checkpoint_state_mismatch",
                        missing_keys=getattr(prod_incompatible, "missing_keys", []),
                        unexpected_keys=getattr(prod_incompatible, "unexpected_keys", []),
                    )
                prod_probs, prod_labels, _ = self._predict(prod_model, loader)
                production_metrics = self._compute_metrics(prod_probs, prod_labels)

        comparison = self._compare_models(metrics, production_metrics)
        quality_gate = self._quality_gate(metrics, calibration, latency, comparison)

        _metrics.set_model_performance(
            model_name=os.getenv("MODEL_NAME", "ham10000-vit"),
            model_alias=os.getenv("MODEL_ALIAS", "unknown"),
            service=_settings.service_name,
            accuracy=metrics.get("accuracy"),
            macro_f1=metrics.get("macro_f1"),
            macro_recall=metrics.get("macro_recall"),
            topk_accuracy=None,
        )
        _metrics.push_metrics(
            _settings.metrics_pushgateway_url,
            job=_settings.metrics_pushgateway_job,
            instance=_settings.metrics_pushgateway_instance,
        )

        metrics_payload = {
            "metrics": metrics,
            "calibration": {"ece": calibration["ece"], "brier": calibration["brier"]},
            "latency": latency,
            "class_labels": class_labels,
        }

        with self.metrics_path.open("w", encoding="utf-8") as f:
            json.dump(metrics_payload, f, indent=2)
        with self.per_class_metrics_path.open("w", encoding="utf-8") as f:
            json.dump(per_class, f, indent=2)
        with self.calibration_path.open("w", encoding="utf-8") as f:
            json.dump(calibration, f, indent=2)
        with self.latency_path.open("w", encoding="utf-8") as f:
            json.dump(latency, f, indent=2)
        with self.quality_gate_path.open("w", encoding="utf-8") as f:
            json.dump(quality_gate, f, indent=2)
        with self.fairness_report_path.open("w", encoding="utf-8") as f:
            json.dump(fairness, f, indent=2)
        if comparison:
            with self.comparison_path.open("w", encoding="utf-8") as f:
                json.dump(comparison, f, indent=2)

        reference_df = self._load_reference_df()
        current_df = results_df.copy()
        current_df["target"] = current_df["label"]
        current_df["prediction"] = current_df["pred_label"]
        evidently_path = self._build_evidently_report(current_df, reference_df)

        mlflow = None
        if self.config.enable_mlflow:
            mlflow = setup_mlflow(
                tracking_uri=self.config.mlflow_tracking_uri,
                experiment_name=self.config.mlflow_experiment_name,
                tags=self.config.mlflow_tags,
            )
            if mlflow is not None:
                mlflow.start_run(run_name=self.config.mlflow_run_name or "model-evaluation")
                cfg_payload = self.config.model_dump() if hasattr(self.config, "model_dump") else dict(self.config.__dict__)
                log_params(mlflow, cfg_payload)
                log_metrics(
                    mlflow,
                    {
                        "accuracy": metrics.get("accuracy", 0.0),
                        "macro_f1": metrics.get("macro_f1", 0.0),
                        "macro_recall": metrics.get("macro_recall", 0.0),
                        "auc": metrics.get("auc") or 0.0,
                        "ece": calibration.get("ece", 0.0),
                        "brier": calibration.get("brier", 0.0),
                        "latency_p95_ms": latency.get("p95_ms", 0.0),
                        "quality_gate_passed": 1.0 if quality_gate["passed"] else 0.0,
                    },
                )
                log_artifacts(
                    mlflow,
                    [
                        str(self.metrics_path),
                        str(self.per_class_metrics_path),
                        str(self.confusion_matrix_path),
                        str(self.calibration_path),
                        str(self.calibration_plot_path),
                        str(self.latency_path),
                        str(self.quality_gate_path),
                        str(self.predictions_path),
                        str(self.fairness_report_path),
                    ],
                )
                if comparison:
                    log_artifacts(mlflow, [str(self.comparison_path)])
                if evidently_path:
                    log_artifacts(mlflow, [evidently_path])
                mlflow.end_run()

        if not quality_gate["passed"]:
            logger.error("quality_gate_failed", details=quality_gate)
            raise RuntimeError("Quality gate failed. See quality_gate.json for details.")

        return ModelEvaluationArtifact(
            metrics_path=str(self.metrics_path),
            per_class_metrics_path=str(self.per_class_metrics_path),
            confusion_matrix_path=str(self.confusion_matrix_path),
            calibration_path=str(self.calibration_path),
            latency_path=str(self.latency_path),
            quality_gate_path=str(self.quality_gate_path),
            predictions_path=str(self.predictions_path),
            evidently_report_path=str(evidently_path) if evidently_path else None,
            comparison_path=str(self.comparison_path) if comparison else None,
            fairness_report_path=str(self.fairness_report_path),
            message="Model evaluation completed.",
        )
