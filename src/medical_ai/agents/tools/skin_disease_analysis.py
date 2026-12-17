"""Skin tool for the existing Agent registry. Each image remains an independent observation."""

from __future__ import annotations

from medical_ai.agents.domain.models import AgentRequest, ToolResult
from medical_ai.ml.domain.models import ImageInput


class SkinDiseaseAnalysisTool:
    name = "ml_inference"
    allowed_roles = frozenset({"clinician", "admin", "service"})
    required_scopes = frozenset({"ml:infer"})
    risk_level = "high"
    idempotent = True

    def __init__(self, service, *, skin_analysis_service=None):
        self._service, self._skin_analysis_service = service, skin_analysis_service

    def execute(self, request: AgentRequest) -> ToolResult:
        images = list(dict.fromkeys(([request.image_uri] if request.image_uri else []) + request.image_uris))
        if not images or len(images) > 5:
            return ToolResult(
                tool_name=self.name,
                status="failed",
                data={"reason": "1–5 images required"},
                error_code="invalid_request",
            )
        if self._skin_analysis_service is None:
            return ToolResult(tool_name=self.name, status="unavailable", data={"status": "MODEL_UNAVAILABLE"})
        results, refs = [], []
        single_prediction = None
        for index, uri in enumerate(images):
            try:
                image = ImageInput.from_object_uri(uri) if uri.startswith("s3://") else ImageInput.from_local_path(uri)
                analysis = self._skin_analysis_service.analyze(
                    tenant_id=request.tenant_id,
                    image=image,
                    request_id=f"{request.request_id}-{index}",
                    xai_method=request.xai_method,
                )
                data = analysis.to_dict()
                prediction = data.get("prediction") or {}
                if len(images) == 1:
                    single_prediction = prediction
                calibrated = prediction.get("calibration_status") == "CALIBRATED"
                scores = sorted(prediction.get("probabilities", {}).items(), key=lambda x: -x[1])
                confidence = prediction.get("calibrated_confidence")
                if analysis.status in {"INVALID_IMAGE", "MODEL_UNAVAILABLE"}:
                    status = analysis.status
                elif not calibrated or confidence is None or confidence < 0.35:
                    status = "UNKNOWN"
                elif confidence < 0.6:
                    status = "LOW_CONFIDENCE"
                else:
                    status = "REQUIRES_REVIEW"
                details = {item["label"]: item for item in prediction.get("class_details", [])}
                results.append(
                    {
                        "image_index": index,
                        "status": status,
                        "calibration_status": prediction.get("calibration_status"),
                        "auxiliary_predictions": prediction.get("auxiliary_predictions", {}),
                        "label_scope": "Unknown_Normal and OTHERS are source labels, not OOD detection or confirmation of health",
                        "uncertainty": prediction.get("uncertainty", {}),
                        "abstained": prediction.get("abstained", True),
                        "xai_method": request.xai_method,
                        "top_predictions": [
                            {
                                "class": label,
                                **details.get(label, {}),
                                "calibrated_confidence": score if calibrated else None,
                                "raw_model_score": score if not calibrated else None,
                            }
                            for label, score in scores[: request.top_k]
                        ],
                        "gradcam_artifact_id": analysis.gradcam_artifact_id,
                        "explanation_status": analysis.explanation_status,
                        "abstention_reasons": prediction.get("abstention_reasons", []),
                        "requires_review": True,
                        "model_version": prediction.get("model", {}).get("version"),
                    }
                )
                if analysis.gradcam_artifact_id:
                    refs.append(
                        {
                            "document_id": analysis.gradcam_artifact_id,
                            "document_version": "skin-v1",
                            "approval_revision": analysis.artifact_revision,
                        }
                    )
            except (ValueError, OSError):
                results.append(
                    {"image_index": index, "status": "INVALID_IMAGE", "top_predictions": [], "requires_review": True}
                )
        return ToolResult(
            tool_name=self.name,
            status="success",
            data={
                "analysis_tool": "skin_disease_analysis",
                "user_context_supplied": request.skin_context is not None,
                "status": "ABSTAINED",
                "prediction": single_prediction,
                "images": results,
                "evidence_refs": refs,
                "requires_review": True,
                "release": "BLOCKED",
                "aggregation": "independent_images_no_diagnostic_averaging",
                "recommendation": "Kết quả nghiên cứu không phải chẩn đoán. Hãy khám chuyên khoa da liễu; "
                "nếu có dấu hiệu nặng hoặc diễn tiến nhanh, cần được đánh giá y tế kịp thời.",
            },
        )
