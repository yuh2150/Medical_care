from __future__ import annotations

from hashlib import sha256
from uuid import uuid4

from PIL import Image, ImageStat

from medical_ai.ml.application.predict_image import PredictImage
from medical_ai.ml.domain.models import ImageInput
from medical_ai.ml.domain.skin_models import SkinAnalysisResult
from medical_ai.ml.infrastructure.local_skin import LocalSkinPredictor
from medical_ai.ml.infrastructure.skin_artifacts import SkinArtifactStore


class TrustworthySkinAnalysis:
    """Real inference and gradient explanation with mandatory abstention when trust artifacts are absent."""

    def __init__(
        self,
        *,
        resolver: PredictImage,
        predictor: LocalSkinPredictor,
        artifacts: SkinArtifactStore,
        metrics=None,
        service_name: str = "medical-ai",
        audit_sink=None,
    ) -> None:
        self._resolver = resolver
        self._predictor = predictor
        self._artifacts = artifacts
        self._metrics = metrics
        self._service_name = service_name
        self._audit_sink = audit_sink

    def analyze(
        self, *, tenant_id: str, image: ImageInput, request_id: str | None = None, xai_method: str = "gradcam"
    ) -> SkinAnalysisResult:
        inference_id = request_id or uuid4().hex
        try:
            with self._resolver.resolve(image) as resolved:
                with Image.open(resolved.local_path) as candidate:
                    insufficient = min(candidate.size) < 96 or ImageStat.Stat(candidate.convert("L")).stddev[0] < 2
                if insufficient:
                    result = SkinAnalysisResult(
                        inference_id=inference_id,
                        status="INVALID_IMAGE",
                        prediction=None,
                        gradcam_artifact_id=None,
                        explanation_status="EXPLANATION_UNAVAILABLE",
                        requires_review=True,
                        warnings=("Image resolution or visual information is insufficient; provide a clearer image.",),
                    )
                    self._record(result, tenant_id=tenant_id)
                    return result
                image_hash = self._hash_file(resolved.local_path)
                prediction = self._predictor.predict_image(resolved, request_id=inference_id)
                try:
                    if xai_method == "none":
                        raise RuntimeError("XAI disabled by caller")
                    heatmap = (
                        self._predictor.explain_image(resolved)
                        if xai_method == "gradcam"
                        else self._predictor.explain_image(resolved, method=xai_method)
                    )
                    artifact_id = self._artifacts.put_gradcam(
                        tenant_id=tenant_id,
                        inference_id=inference_id,
                        image_hash=image_hash,
                        model_hash=prediction.model_artifact_hash or "unavailable",
                        png=heatmap,
                    )
                    explanation_status = "AVAILABLE"
                except Exception:  # noqa: BLE001 - retain existing third-party failure boundary
                    artifact_id = None
                    explanation_status = "EXPLANATION_UNAVAILABLE"
        except (RuntimeError, OSError):
            result = SkinAnalysisResult(
                inference_id=inference_id,
                status="MODEL_UNAVAILABLE",
                prediction=None,
                gradcam_artifact_id=None,
                explanation_status="EXPLANATION_UNAVAILABLE",
                requires_review=True,
                warnings=("Model runtime is unavailable.",),
            )
            self._record(result, tenant_id=tenant_id)
            return result
        warnings = tuple(prediction.warnings) + (
            "Model output is research support only and is not a diagnosis.",
            "Grad-CAM is an attribution visualization, not evidence that the prediction is correct.",
        )
        result = SkinAnalysisResult(
            inference_id=inference_id,
            status=prediction.status,
            prediction=prediction,
            gradcam_artifact_id=artifact_id,
            explanation_status=explanation_status,
            requires_review=True,
            warnings=warnings,
        )
        self._record(result, tenant_id=tenant_id)
        return result

    def get_gradcam(self, *, tenant_id: str, artifact_id: str) -> bytes | None:
        return self._artifacts.get_gradcam(tenant_id=tenant_id, artifact_id=artifact_id)

    def artifact_revision_valid(self, *, tenant_id: str, artifact_id: str, revision: int) -> bool:
        return self._artifacts.revision_valid(
            tenant_id=tenant_id,
            artifact_id=artifact_id,
            revision=revision,
        )

    def delete_artifact(self, *, tenant_id: str, artifact_id: str) -> bool:
        return self._artifacts.delete_gradcam(tenant_id=tenant_id, artifact_id=artifact_id)

    def _record(self, result: SkinAnalysisResult, *, tenant_id: str) -> None:
        if self._metrics is not None:
            self._metrics.record_vision_outcome(
                outcome=result.status,
                explanation_status=result.explanation_status,
                service=self._service_name,
            )
        if self._audit_sink is not None:
            self._audit_sink(
                {
                    "inference_hash": sha256(result.inference_id.encode()).hexdigest(),
                    "tenant_hash": sha256(tenant_id.encode()).hexdigest(),
                    "status": result.status,
                    "explanation_status": result.explanation_status,
                    "model_artifact_hash": (result.prediction.model_artifact_hash if result.prediction else None),
                    "artifact_id": result.gradcam_artifact_id,
                }
            )

    @staticmethod
    def _hash_file(path: str) -> str:
        digest = sha256()
        with open(path, "rb") as stream:
            while block := stream.read(1024 * 1024):
                digest.update(block)
        return digest.hexdigest()
