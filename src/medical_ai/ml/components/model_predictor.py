import json
import math
import os
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
from transformers import ViTForImageClassification

from src.entity.artifact_entity import ModelPredictionArtifact
from src.entity.config_entity import ModelPredictionConfig
from ...platform.observability.config import ObservabilitySettings
from ...platform.observability.logging_config import get_logger
from ...platform.observability.metrics import ObservabilityMetrics
from ...platform.observability.tracing import trace_function

logger = get_logger(__name__)
_settings = ObservabilitySettings()
_metrics = ObservabilityMetrics(namespace=_settings.service_name.replace("-", "_"))


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _extract_state_dict(checkpoint: object) -> Dict:
    if isinstance(checkpoint, dict):
        for key in ["state_dict", "model_state_dict", "model", "model_state", "net", "net_state_dict"]:
            state = checkpoint.get(key)
            if isinstance(state, dict):
                return state
    return checkpoint  # type: ignore[return-value]


def _select_prediction_label_column(df: pd.DataFrame) -> Optional[str]:
    for name in ["pred_label", "label", "prediction", "pred_index"]:
        if name in df.columns:
            return name
    return None


def _label_distribution(series: pd.Series, labels: Optional[List[str]] = None) -> Tuple[Dict[str, int], Dict[str, float]]:
    values = series.dropna().astype(str)
    counts = values.value_counts().to_dict()
    if labels:
        for label in labels:
            counts.setdefault(str(label), 0)
    total = float(sum(counts.values()))
    if total <= 0:
        return counts, {key: 0.0 for key in counts}
    return counts, {key: float(val) / total for key, val in counts.items()}


def _compute_psi(reference: Dict[str, float], current: Dict[str, float], epsilon: float = 1e-6) -> float:
    keys = set(reference.keys()) | set(current.keys())
    psi = 0.0
    for key in keys:
        ref = max(reference.get(key, 0.0), epsilon)
        cur = max(current.get(key, 0.0), epsilon)
        psi += (cur - ref) * math.log(cur / ref)
    return float(psi)


class ModelPredictor:
    def __init__(self, config: ModelPredictionConfig):
        self.config = config
        self.root_dir = self.config.resolve_dir()
        self.device = _resolve_device(self.config.device)

        self.output_csv_path = Path(self.config.output_csv)

    @staticmethod
    def _load_transforms_config(path: str) -> Dict:
        path_obj = Path(path)
        if path_obj.exists():
            with path_obj.open("r", encoding="utf-8") as f:
                return json.load(f)
        return {
            "image_size": [224, 224],
            "normalization": {
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
            },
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

    def _build_model(self, num_classes: int) -> ViTForImageClassification:
        model = ViTForImageClassification.from_pretrained(
            self.config.pretrained_model_name,
            num_labels=num_classes,
            ignore_mismatched_sizes=True,
        )
        return model.to(self.device)

    @staticmethod
    def _list_images(input_path: str, extensions: Sequence[str]) -> List[str]:
        path = Path(input_path)
        if path.is_file():
            return [str(path)]
        if not path.exists():
            raise FileNotFoundError(f"Input path not found: {input_path}")

        ext_set = {ext.lower() for ext in extensions}
        images: List[str] = []
        for root, _, files in os.walk(path):
            for name in files:
                lower = name.lower()
                if any(lower.endswith(ext) for ext in ext_set):
                    images.append(str(Path(root) / name))
        return sorted(images)

    def _prepare_batch(self, image_paths: List[str], transform: transforms.Compose) -> torch.Tensor:
        tensors: List[torch.Tensor] = []
        for path in image_paths:
            with Image.open(path) as img:
                img = img.convert("RGB")
                tensors.append(transform(img))
        return torch.stack(tensors, dim=0)

    def _predict_batch(
        self,
        model: ViTForImageClassification,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        model.eval()
        with torch.no_grad():
            outputs = model(batch.to(self.device))
            logits = outputs.logits if hasattr(outputs, "logits") else outputs
            probs = torch.softmax(logits, dim=1)
        return probs.cpu()

    @trace_function("run_batch_prediction", attributes={"component": "model_predictor"})
    def run(self) -> ModelPredictionArtifact:
        cfg = self._load_transforms_config(self.config.transforms_config_path)
        class_labels = cfg.get("class_labels") or []
        if not class_labels:
            class_labels = [str(i) for i in range(self.config.num_classes)]

        transform = self._build_transforms(cfg)
        image_paths = self._list_images(self.config.input_dir, self.config.image_extensions)
        if not image_paths:
            raise RuntimeError(f"No images found in {self.config.input_dir}")

        model = self._build_model(num_classes=len(class_labels))
        checkpoint = torch.load(self.config.model_checkpoint_path, map_location=self.device)
        state_dict = _extract_state_dict(checkpoint)
        incompatible = model.load_state_dict(state_dict, strict=False)
        if getattr(incompatible, "missing_keys", None) or getattr(incompatible, "unexpected_keys", None):
            logger.warning(
                "checkpoint_state_mismatch",
                missing_keys=getattr(incompatible, "missing_keys", []),
                unexpected_keys=getattr(incompatible, "unexpected_keys", []),
            )

        records: List[Dict[str, object]] = []
        batch_size = max(1, int(self.config.batch_size))
        top_k = max(1, int(self.config.top_k))

        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i : i + batch_size]
            batch_tensor = self._prepare_batch(batch_paths, transform)
            probs = self._predict_batch(model, batch_tensor)

            top_scores, top_indices = torch.topk(probs, k=min(top_k, probs.shape[1]), dim=1)

            for idx, img_path in enumerate(batch_paths):
                pred_index = int(top_indices[idx][0].item())
                pred_label = class_labels[pred_index]
                pred_confidence = float(top_scores[idx][0].item())
                top_labels = [class_labels[int(k)] for k in top_indices[idx].tolist()]
                top_scores_list = [float(s) for s in top_scores[idx].tolist()]

                record: Dict[str, object] = {
                    "image_path": img_path,
                    "pred_index": pred_index,
                    "pred_label": pred_label,
                    "pred_confidence": pred_confidence,
                    "topk_labels": ";".join(top_labels),
                    "topk_scores": ";".join(f"{s:.6f}" for s in top_scores_list),
                }

                if self.config.include_probs:
                    for c_idx, c_label in enumerate(class_labels):
                        record[f"prob_{c_label}"] = float(probs[idx][c_idx].item())

                records.append(record)

        df = pd.DataFrame.from_records(records)
        self.output_csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.output_csv_path, index=False)

        label_col = _select_prediction_label_column(df)
        if label_col:
            counts, dist = _label_distribution(df[label_col], labels=class_labels)
            _metrics.record_prediction_counts(
                model_name=os.getenv("MODEL_NAME", "ham10000-vit"),
                model_alias=os.getenv("MODEL_ALIAS", "unknown"),
                counts=counts,
                service=_settings.service_name,
            )
            _metrics.push_metrics(
                _settings.metrics_pushgateway_url,
                job=_settings.metrics_pushgateway_job,
                instance=_settings.metrics_pushgateway_instance,
            )
            report_path = Path(self.config.prediction_drift_report_json)
            report_path.parent.mkdir(parents=True, exist_ok=True)

            ref_path = self.config.reference_predictions_path
            if not ref_path:
                payload = {
                    "status": "skipped",
                    "reason": "reference_not_configured",
                }
                report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            else:
                ref_file = Path(ref_path)
                if not ref_file.exists():
                    payload = {
                        "status": "skipped",
                        "reason": "reference_not_found",
                        "reference_predictions_path": str(ref_file),
                    }
                    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                else:
                    ref_df = pd.read_csv(ref_file)
                    ref_col = _select_prediction_label_column(ref_df)
                    if not ref_col:
                        payload = {
                            "status": "skipped",
                            "reason": "missing_prediction_column",
                            "reference_predictions_path": str(ref_file),
                        }
                        report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                    else:
                        _, ref_dist = _label_distribution(ref_df[ref_col], labels=class_labels)
                        psi = _compute_psi(ref_dist, dist)
                        passed = psi <= float(self.config.prediction_drift_threshold)
                        payload = {
                            "status": "completed",
                            "method": self.config.prediction_drift_method,
                            "threshold": float(self.config.prediction_drift_threshold),
                            "psi": float(psi),
                            "passed": bool(passed),
                            "reference_predictions_path": str(ref_file),
                            "current_predictions_path": str(self.output_csv_path),
                            "label_distribution": {
                                "reference": ref_dist,
                                "current": dist,
                            },
                        }
                        report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

                        _metrics.set_prediction_drift(
                            model_name=os.getenv("MODEL_NAME", "ham10000-vit"),
                            model_alias=os.getenv("MODEL_ALIAS", "unknown"),
                            method=self.config.prediction_drift_method,
                            score=float(psi),
                            passed=bool(passed),
                            service=_settings.service_name,
                        )
                        _metrics.push_metrics(
                            _settings.metrics_pushgateway_url,
                            job=_settings.metrics_pushgateway_job,
                            instance=_settings.metrics_pushgateway_instance,
                        )

        payload = {
            "output_csv": str(self.output_csv_path),
            "num_images": len(df),
        }
        logger.info("batch_prediction_completed", **payload)

        return ModelPredictionArtifact(
            predictions_csv_path=str(self.output_csv_path),
            num_images=len(df),
            message="Batch prediction completed.",
        )
