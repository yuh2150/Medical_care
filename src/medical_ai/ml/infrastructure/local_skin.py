from __future__ import annotations

import json
import threading
import time
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from transformers import ViTConfig, ViTForImageClassification

from medical_ai.ml.domain.models import ModelIdentity, PredictionResult, ResolvedImage
from medical_ai.ml.domain.ports import ModelPredictorPort
from medical_ai.ml.reliability.artifacts import CalibrationArtifact, OodThresholdArtifact
from medical_ai.ml.reliability.policy import ReliabilityDecision, VisionReliabilityPolicy


class LocalSkinPredictor(ModelPredictorPort):
    """Shared local serving path for existing ViT and research-only EfficientNet."""

    def __init__(self, *, checkpoint_path: str, metadata_path: str,
                 model_name: str = "ham10000-vit", calibration_path: str | None = None,
                 ood_threshold_path: str | None = None, runtime: str = "torch",
                 onnx_path: str | None = None) -> None:
        if runtime not in {"torch", "onnx"}:
            raise ValueError("Skin runtime must be torch or onnx")
        self._runtime = runtime
        self._onnx_path = Path(onnx_path) if onnx_path else None
        self._session = None
        self._architecture = "vit"
        self._checkpoint_path = Path(checkpoint_path)
        self._metadata_path = Path(metadata_path)
        self._model_name = model_name
        self._calibration_path = Path(calibration_path) if calibration_path else None
        self._ood_threshold_path = Path(ood_threshold_path) if ood_threshold_path else None
        self._model = None
        self._transform = None
        self._labels: list[str] = []
        self._artifact_hash: str | None = None
        self._identity: ModelIdentity | None = None
        self._preprocessing_hash: str | None = None
        self._calibration: CalibrationArtifact | None = None
        self._ood_threshold: OodThresholdArtifact | None = None
        self._reliability_errors: tuple[str, ...] = ()
        self._lock = threading.Lock()

    def load(self):
        return self._load()[0]

    def reload(self) -> None:
        with self._lock:
            self._model = None
            self._transform = None
            self._labels = []
            self._artifact_hash = None
            self._identity = None
            self._preprocessing_hash = None
            self._calibration = None
            self._ood_threshold = None
            self._reliability_errors = ()
            self._session = None

    def set_override(self, *, model_uri: str | None, model_name: str | None,
                     model_alias: str | None) -> None:
        if model_uri and Path(model_uri).resolve() != self._checkpoint_path.resolve():
            raise ValueError("Local runtime does not permit an unverified model override")
        if model_name and model_name != self._model_name:
            raise ValueError("Model name does not match the local artifact")

    def status(self) -> dict:
        return {
            "model_uri": str(self._checkpoint_path),
            "model_name": self._model_name,
            "model_version": self._identity.version if self._identity else None,
            "model_alias": "local-audited",
            "loaded": self._model is not None,
            "model_artifact_hash": self._artifact_hash,
            "gradient_capable": True,
            "runtime": self._runtime,
            "architecture": self._architecture,
            "qualification_status": "RESEARCH_ONLY" if self._architecture == "efficientnet_b0" else "NOT_EVALUATED",
            "calibration_status": "CALIBRATED" if self._calibration else "CALIBRATION_UNAVAILABLE",
            "ood_status": "VALIDATED" if self._ood_threshold else "OOD_NOT_VALIDATED",
            "reliability_errors": self._reliability_errors,
        }

    def predict_image(self, image: ResolvedImage, *, request_id: str | None = None) -> PredictionResult:
        model, transform, labels, identity = self._load()
        started = time.perf_counter()
        tensor, _ = self._tensor(image.local_path, transform)
        with self._lock, torch.inference_mode():
            logits = self._logits(model, tensor)
            probabilities = torch.softmax(logits, dim=1)[0]
        index = int(probabilities.argmax().item())
        raw_score = float(probabilities[index].item())
        calibrated_confidence = None
        output_probabilities = probabilities
        if self._calibration is not None:
            output_probabilities = torch.softmax(logits / self._calibration.temperature, dim=1)[0]
            calibrated_confidence = float(output_probabilities[index].item())
        ood_score = calibrated_confidence
        is_ood = None
        if self._ood_threshold is not None and ood_score is not None:
            is_ood = ood_score < self._ood_threshold.threshold
        decision = VisionReliabilityPolicy.decide(
            calibration_available=self._calibration is not None,
            ood_validated=self._ood_threshold is not None,
            is_ood=is_ood,
        )
        if self._architecture == "efficientnet_b0":
            decision = ReliabilityDecision("ABSTAINED", ("MODEL_NOT_QUALIFIED",) + decision.reasons)
        warnings = ["Raw softmax score is not calibrated clinical confidence."]
        if self._calibration is None:
            warnings.append("Calibration artifact is unavailable or incompatible.")
        if self._ood_threshold is None:
            warnings.append("OOD detection has not been validated; prediction is abstained.")
        warnings.extend(self._reliability_errors)
        return PredictionResult(
            predicted_class=labels[index],
            confidence=raw_score,
            raw_model_score=raw_score,
            calibrated_confidence=calibrated_confidence,
            calibration_status="CALIBRATED" if self._calibration else "CALIBRATION_UNAVAILABLE",
            status=decision.status,
            abstained=decision.status != "PREDICTED",
            abstention_reason=decision.reasons[0] if decision.reasons else None,
            abstention_reasons=decision.reasons,
            probabilities={label: float(output_probabilities[i].item()) for i, label in enumerate(labels)},
            model=identity,
            request_id=request_id,
            duration_ms=(time.perf_counter() - started) * 1000,
            model_artifact_hash=self._artifact_hash,
            preprocessing_version="imagenet-224-v1",
            preprocessing_artifact_hash=self._preprocessing_hash,
            ood_status=("OUT_OF_SCOPE" if is_ood else "IN_DISTRIBUTION")
            if self._ood_threshold else "OOD_NOT_VALIDATED",
            ood_score=ood_score,
            reliability_policy_version=VisionReliabilityPolicy.version,
            warnings=tuple(warnings),
        )

    def explain_image(self, image: ResolvedImage, *, target_index: int | None = None) -> bytes:
        model, transform, labels, _ = self._load()
        tensor, original = self._tensor(image.local_path, transform)
        activation = None

        def capture(_module, _inputs, output):
            nonlocal activation
            activation = output
            activation.retain_grad()

        # Patch tokens at the output of the final block no longer influence the CLS
        # classifier. Hook before its self-attention so class gradients remain real.
        target_layer = (model.backbone.conv_head if self._architecture == "efficientnet_b0"
                        else model.vit.encoder.layer[-1].layernorm_before)
        self._lock.acquire()
        handle = target_layer.register_forward_hook(capture)
        try:
            model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                logits = (model(tensor) if self._architecture == "efficientnet_b0"
                          else model(pixel_values=tensor).logits)
                index = int(logits.argmax(dim=1).item()) if target_index is None else target_index
                if not 0 <= index < len(labels):
                    raise ValueError("Grad-CAM target class is outside model output dimensions")
                logits[0, index].backward()
            if activation is None or activation.grad is None:
                raise RuntimeError("Gradient-capable activation was not captured")
            if self._architecture == "efficientnet_b0":
                activations, grads = activation[0], activation.grad[0]
            else:
                tokens = activation[0, 1:, :]
                gradients = activation.grad[0, 1:, :]
                side = int(tokens.shape[0] ** 0.5)
                if side * side != tokens.shape[0]:
                    raise RuntimeError("ViT patch tokens cannot be reshaped into a heatmap")
                activations = tokens.reshape(side, side, -1).permute(2, 0, 1)
                grads = gradients.reshape(side, side, -1).permute(2, 0, 1)
            weights = grads.mean(dim=(1, 2), keepdim=True)
            heatmap = torch.relu((weights * activations).sum(dim=0))
            maximum = heatmap.max()
            if not torch.isfinite(heatmap).all() or float(maximum.item()) <= 0:
                raise RuntimeError("Grad-CAM heatmap is empty or non-finite")
            heatmap = (heatmap / maximum).detach().cpu().numpy()
            heatmap_image = Image.fromarray(np.uint8(heatmap * 255), mode="L").resize(
                original.size, Image.Resampling.BILINEAR,
            )
            base = np.asarray(original, dtype=np.float32)
            values = np.asarray(heatmap_image, dtype=np.float32) / 255.0
            color = np.zeros_like(base)
            color[..., 0] = values * 255.0
            overlay = np.uint8(np.clip(base * 0.55 + color * 0.45, 0, 255))
            output = BytesIO()
            Image.fromarray(overlay, mode="RGB").save(output, format="PNG")
            return output.getvalue()
        finally:
            handle.remove()
            model.zero_grad(set_to_none=True)
            self._lock.release()

    def _logits(self, model, tensor):
        if self._session is not None:
            values = self._session.run(None, {self._session.get_inputs()[0].name: tensor.numpy()})[0]
            logits = torch.from_numpy(values)
        else:
            logits = model(tensor) if self._architecture == "efficientnet_b0" else model(pixel_values=tensor).logits
        if logits.shape != (tensor.shape[0], len(self._labels)) or not torch.isfinite(logits).all():
            raise RuntimeError("Invalid model outputs")
        return logits

    def _load(self):
        if self._model is not None:
            return self._model, self._transform, self._labels, self._identity
        with self._lock:
            if self._model is not None:
                return self._model, self._transform, self._labels, self._identity
            if not self._checkpoint_path.is_file() or not self._metadata_path.is_file():
                raise RuntimeError("Audited local model artifacts are unavailable")
            metadata = json.loads(self._metadata_path.read_text(encoding="utf-8"))
            architecture = metadata.get("architecture", "vit")
            labels = metadata.get("class_labels")
            size = metadata.get("image_size")
            normalization = metadata.get("normalization", {})
            if (
                architecture not in {"vit", "efficientnet_b0"}
                or not isinstance(labels, list) or len(labels) < 2 or len(set(labels)) != len(labels)
                or any(not isinstance(label, str) or not label.strip() for label in labels)
                or (architecture == "vit" and len(labels) != 7)
                or size != [224, 224]
            ):
                raise RuntimeError("Model metadata does not match the audited inference contract")
            digest = sha256()
            with self._checkpoint_path.open("rb") as stream:
                while block := stream.read(1024 * 1024):
                    digest.update(block)
            artifact_hash = digest.hexdigest()
            preprocessing_hash = sha256(self._metadata_path.read_bytes()).hexdigest()
            state = torch.load(self._checkpoint_path, map_location="cpu", weights_only=True)
            if architecture == "efficientnet_b0":
                from medical_ai.ml.infrastructure.efficientnet import EfficientNetSkin

                if (metadata.get("schema_version") != 1 or metadata.get("checkpoint_sha256") != artifact_hash
                        or metadata.get("release_status") != "RESEARCH_ONLY"):
                    raise RuntimeError("EfficientNet requires bound research-only metadata")
                if "model_state_dict" in state:
                    if state.get("classes") != labels:
                        raise RuntimeError("Checkpoint class order does not match metadata")
                    state = state["model_state_dict"]
                model = EfficientNetSkin(len(labels))
            else:
                classifier = state.get("classifier.weight")
                if classifier is None or tuple(classifier.shape) != (len(labels), 768):
                    raise RuntimeError("Checkpoint output dimensions do not match class mapping")
                config = ViTConfig(image_size=224, patch_size=16, num_labels=len(labels))
                model = ViTForImageClassification(config)
            model.load_state_dict(state, strict=True)
            model.eval()
            mean = normalization.get("mean")
            std = normalization.get("std")
            if mean != [0.485, 0.456, 0.406] or std != [0.229, 0.224, 0.225]:
                raise RuntimeError("Normalization contract is not the audited ImageNet transform")
            self._transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ])
            if self._runtime == "onnx":
                if architecture != "efficientnet_b0" or self._onnx_path is None:
                    raise RuntimeError("ONNX requires an explicit EfficientNet artifact")
                onnx_hash = sha256(self._onnx_path.read_bytes()).hexdigest()
                if metadata.get("onnx_sha256") != onnx_hash:
                    raise RuntimeError("ONNX artifact hash mismatch")
                import onnxruntime as ort

                options = ort.SessionOptions()
                options.intra_op_num_threads = 4
                self._session = ort.InferenceSession(str(self._onnx_path), sess_options=options,
                                                     providers=["CPUExecutionProvider"])
            self._architecture = architecture
            self._model = model
            self._labels = labels
            self._artifact_hash = artifact_hash
            self._preprocessing_hash = preprocessing_hash
            self._identity = ModelIdentity(
                name=self._model_name,
                uri=str(self._checkpoint_path),
                version=artifact_hash[:16],
                alias="local-audited",
            )
            self._load_reliability_artifacts(
                model_hash=artifact_hash, preprocessing_hash=preprocessing_hash, labels=labels,
            )
            return self._model, self._transform, self._labels, self._identity

    def _load_reliability_artifacts(self, *, model_hash: str, preprocessing_hash: str,
                                    labels: list[str]) -> None:
        errors: list[str] = []
        if self._calibration_path and self._calibration_path.is_file():
            try:
                candidate = CalibrationArtifact.load(self._calibration_path)
                if not candidate.compatible(
                    model_sha256=model_hash, preprocessing_sha256=preprocessing_hash,
                    preprocessing_version="imagenet-224-v1", class_labels=labels,
                ):
                    raise ValueError("Calibration artifact provenance does not match the runtime")
                self._calibration = candidate
            except (KeyError, OSError, TypeError, ValueError) as exc:
                errors.append(f"calibration_rejected:{type(exc).__name__}")
        if self._ood_threshold_path and self._ood_threshold_path.is_file():
            try:
                candidate = OodThresholdArtifact.load(self._ood_threshold_path)
                if self._calibration is None or not candidate.compatible(
                    model_sha256=model_hash,
                    calibration_sha256=self._calibration.artifact_sha256,
                    preprocessing_sha256=preprocessing_hash,
                ):
                    raise ValueError("OOD threshold provenance does not match the runtime")
                self._ood_threshold = candidate
            except (KeyError, OSError, TypeError, ValueError) as exc:
                errors.append(f"ood_threshold_rejected:{type(exc).__name__}")
        self._reliability_errors = tuple(errors)

    @staticmethod
    def _tensor(path: str, transform):
        with Image.open(path) as image:
            original = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
        return transform(original).unsqueeze(0), original
