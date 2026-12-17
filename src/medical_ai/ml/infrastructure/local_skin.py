"""Shared CNN runtime; research models never imply clinical qualification."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from medical_ai.ml.domain.models import ModelIdentity, PredictionResult, ResolvedImage
from medical_ai.ml.domain.ports import ModelPredictorPort
from medical_ai.ml.infrastructure.efficientnet import ARCHITECTURES, SkinCNN
from medical_ai.ml.infrastructure.image_preprocessing import (
    NORMALIZATION,
    PREPROCESSING_VERSION,
    preprocessing_hash,
    transform,
)
from medical_ai.ml.reliability.artifacts import CalibrationArtifact
from medical_ai.ml.skin.data import file_sha256
from medical_ai.ml.skin.taxonomy import SKIN22_CLASSES, TARGETS, skin22_mapping, validate_taxonomy


class LocalSkinPredictor(ModelPredictorPort):
    def __init__(
        self,
        *,
        checkpoint_path,
        metadata_path,
        model_name="skin22-efficientnet-b0",
        calibration_path=None,
        ood_threshold_path=None,
        runtime="torch",
        onnx_path=None,
    ):
        if runtime not in {"torch", "onnx"}:
            raise ValueError("Unsupported skin runtime")
        self._checkpoint_path, self._metadata_path = Path(checkpoint_path), Path(metadata_path)
        self._calibration_path = Path(calibration_path) if calibration_path else None
        self._onnx_path = Path(onnx_path) if onnx_path else None
        self._runtime, self._model_name = runtime, model_name
        self._lock = threading.RLock()
        self._model = self._session = self._identity = self._calibration = None
        self._labels = []
        self._artifact_hash = self._preprocessing_hash = None
        self._binary_calibration = None
        self._architecture = "efficientnet_b0"

    def _load(self):
        try:
            return self._load_artifacts()
        except (ValueError, KeyError, OSError) as exc:
            raise RuntimeError("Skin model artifact validation failed") from exc

    def _load_artifacts(self):
        with self._lock:
            if self._model is not None:
                return self._model, self._transform, self._labels, self._identity
            if not self._checkpoint_path.is_file() or not self._metadata_path.is_file():
                raise RuntimeError("Skin model artifacts are unavailable")
            metadata = json.loads(self._metadata_path.read_text(encoding="utf-8"))
            labels = metadata.get("class_labels", [])
            digest = file_sha256(self._checkpoint_path)
            if (
                metadata.get("schema_version") not in {1, 2, 3}
                or metadata.get("architecture") not in ARCHITECTURES
                or metadata.get("image_size") != [224, 224]
                or len(labels) < 2
                or len(set(labels)) != len(labels)
                or (metadata.get("schema_version") == 1 and not set(labels).issubset(TARGETS))
                or metadata.get("release_status") != "RESEARCH_ONLY"
                or metadata.get("checkpoint_sha256") != digest
                or metadata.get("normalization") != NORMALIZATION
            ):
                raise RuntimeError("Skin artifact contract mismatch")
            if metadata.get("schema_version", 1) >= 2:
                validate_taxonomy(labels, metadata["dataset"])
            if metadata.get("schema_version") == 3 and metadata.get("class_mapping") != skin22_mapping():
                raise RuntimeError("Bilingual class mapping mismatch")
            model = SkinCNN(
                len(labels),
                architecture=metadata["architecture"],
                binary_head=metadata.get("binary_head", False),
                dropout=float(metadata.get("classifier_dropout", 0.3)),
            )
            checkpoint = torch.load(self._checkpoint_path, map_location="cpu", weights_only=True)
            if (
                checkpoint.get("class_labels") != labels
                or checkpoint.get("preprocessing_version") != PREPROCESSING_VERSION
            ):
                raise RuntimeError("Checkpoint taxonomy/preprocessing mapping mismatch")
            model.load_state_dict(checkpoint["state_dict"], strict=True)
            model.eval()
            prehash = preprocessing_hash(metadata)
            if self._calibration_path and self._calibration_path.is_file():
                candidate = CalibrationArtifact.load(self._calibration_path)
                if candidate.fit_split != "calibration" or not candidate.compatible(
                    model_sha256=digest,
                    preprocessing_sha256=prehash,
                    preprocessing_version=PREPROCESSING_VERSION,
                    class_labels=labels,
                ):
                    raise RuntimeError("Calibration provenance mismatch")
                self._calibration = candidate
            binary_path = self._checkpoint_path.parent / "binary-calibration.json"
            if model.binary_head is not None and binary_path.is_file():
                candidate = CalibrationArtifact.load(binary_path)
                if candidate.fit_split != "calibration" or not candidate.compatible(
                    model_sha256=digest,
                    preprocessing_sha256=prehash,
                    preprocessing_version=PREPROCESSING_VERSION,
                    class_labels=["NOT_IMPETIGINIZED", "IMPETIGINIZED"],
                ):
                    raise RuntimeError("Binary calibration provenance mismatch")
                self._binary_calibration = candidate
            if self._runtime == "onnx":
                if not self._onnx_path or file_sha256(self._onnx_path) != metadata.get("onnx_sha256"):
                    raise RuntimeError("ONNX artifact hash mismatch")
                import onnxruntime as ort

                options = ort.SessionOptions()
                options.intra_op_num_threads = 4
                self._session = ort.InferenceSession(
                    str(self._onnx_path), sess_options=options, providers=["CPUExecutionProvider"]
                )
            self._model, self._labels, self._artifact_hash = model, labels, digest
            self._preprocessing_hash, self._transform = prehash, transform()
            self._architecture = metadata["architecture"]
            self._identity = ModelIdentity(
                name=self._model_name, uri=str(self._checkpoint_path), version=digest[:16], alias="research-only"
            )
            return self._model, self._transform, self._labels, self._identity

    def load(self):
        return self._load()[0]

    def reload(self):
        with self._lock:
            self._model = self._session = self._identity = self._calibration = None
            self._binary_calibration = None

    def set_override(self, *, model_uri=None, model_name=None, model_alias=None):
        if model_uri or model_alias or (model_name and model_name != self._model_name):
            raise ValueError("Unverified skin overrides are forbidden")

    def status(self):
        return {
            "loaded": self._model is not None,
            "model_name": self._model_name,
            "model_uri": str(self._checkpoint_path),
            "model_version": self._identity.version if self._identity else None,
            "runtime": self._runtime,
            "architecture": self._architecture,
            "qualification_status": "RESEARCH_ONLY",
            "model_artifact_hash": self._artifact_hash,
            "gradient_capable": True,
            "calibration_status": "CALIBRATED" if self._calibration else "CALIBRATION_UNAVAILABLE",
            "ood_status": "OOD_NOT_VALIDATED",
        }

    @staticmethod
    def _tensor(path, preprocessing):
        with Image.open(path) as image:
            original = ImageOps.exif_transpose(image).convert("RGB")
        # Transform the native image once, exactly as the training/calibration loader does.
        tensor = preprocessing(original).unsqueeze(0)
        visualization = original.resize((224, 224), resample=Image.Resampling.BILINEAR)
        return tensor, visualization

    def predict_image(self, image: ResolvedImage, *, request_id=None) -> PredictionResult:
        model, preprocessing, labels, identity = self._load()
        started = time.perf_counter()
        tensor, _ = self._tensor(image.local_path, preprocessing)
        binary_logits = None
        with self._lock, torch.inference_mode():
            if self._session:
                outputs = self._session.run(None, {"images": tensor.numpy()})
                logits = torch.from_numpy(outputs[0])
                binary_logits = torch.from_numpy(outputs[1]) if model.binary_head is not None else None
            else:
                logits, binary_logits = model.forward_tasks(tensor)
            if not torch.isfinite(logits).all():
                raise RuntimeError("Non-finite model output")
            raw = torch.softmax(logits, 1)[0]
            scores = torch.softmax(logits / self._calibration.temperature, 1)[0] if self._calibration else raw
        index = int(scores.argmax())
        reasons = ["MODEL_NOT_QUALIFIED", "OOD_NOT_VALIDATED", "REVIEW_REQUIRED"]
        if self._calibration is None:
            reasons.insert(1, "CALIBRATION_UNAVAILABLE")
        auxiliary = {}
        if binary_logits is not None:
            if not torch.isfinite(binary_logits).all():
                raise RuntimeError("Non-finite binary model output")
            raw_binary = float(torch.sigmoid(binary_logits.reshape(-1)[0]))
            auxiliary["impetiginized"] = {
                "raw_model_score": raw_binary,
                "calibrated_confidence": float(
                    torch.sigmoid(binary_logits.reshape(-1)[0] / self._binary_calibration.temperature)
                )
                if self._binary_calibration
                else None,
                "calibration_status": "CALIBRATED" if self._binary_calibration else "CALIBRATION_UNAVAILABLE",
                "requires_review": True,
                "meaning": "Possible impetiginization; not a fifth disease class or prescription",
            }
        return PredictionResult(
            predicted_class=labels[index],
            confidence=float(raw[index]),
            probabilities={label: float(scores[i]) for i, label in enumerate(labels)},
            model=identity,
            request_id=request_id,
            duration_ms=(time.perf_counter() - started) * 1000,
            raw_model_score=float(raw[index]),
            calibrated_confidence=float(scores[index]) if self._calibration else None,
            calibration_status="CALIBRATED" if self._calibration else "CALIBRATION_UNAVAILABLE",
            status="ABSTAINED",
            abstained=True,
            abstention_reason=reasons[0],
            abstention_reasons=tuple(reasons),
            model_artifact_hash=self._artifact_hash,
            preprocessing_version=PREPROCESSING_VERSION,
            preprocessing_artifact_hash=self._preprocessing_hash,
            ood_status="OOD_NOT_VALIDATED",
            warnings=("Research candidates are not diagnoses. Consult a qualified clinician.",),
            auxiliary_predictions=auxiliary,
            class_details=(skin22_mapping() if tuple(labels) == SKIN22_CLASSES else []),
            uncertainty={
                "entropy": float(-(scores * scores.clamp_min(1e-12).log()).sum()),
                "normalized_entropy": float(-(scores * scores.clamp_min(1e-12).log()).sum() / np.log(len(labels))),
                "interpretation": "Predictive entropy; not validated clinical or OOD uncertainty",
            },
        )

    def explain_components(self, image: ResolvedImage, *, target_index=None, method="gradcam"):
        from medical_ai.ml.skin.explain import explain

        model, preprocessing, _, _ = self._load()
        tensor, original = self._tensor(image.local_path, preprocessing)
        with self._lock:
            return explain(model, tensor, original, target_index=target_index, method=method)

    def explain_image(self, image: ResolvedImage, *, target_index=None, method="gradcam") -> bytes:
        return self.explain_components(image, target_index=target_index, method=method)["overlay"]
