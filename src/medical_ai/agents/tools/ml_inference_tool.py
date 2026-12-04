from __future__ import annotations

from medical_ai.agents.domain.models import AgentRequest, ToolResult
from medical_ai.ml.application.predict_image import PredictImage
from medical_ai.ml.application.skin_analysis import TrustworthySkinAnalysis
from medical_ai.ml.domain.models import ImageInput


class MlInferenceTool:
    name = "ml_inference"
    allowed_roles = frozenset({"clinician", "admin", "service"})
    required_scopes = frozenset({"ml:infer"})
    risk_level = "high"
    idempotent = True

    def __init__(self, service: PredictImage, *,
                 skin_analysis_service: TrustworthySkinAnalysis | None = None) -> None:
        self._service = service
        self._skin_analysis_service = skin_analysis_service

    def execute(self, request: AgentRequest) -> ToolResult:
        if not request.image_uri:
            return ToolResult(tool_name=self.name, status="failed", data={"reason": "image_uri is required"})
        image = ImageInput.from_object_uri(request.image_uri) if request.image_uri.startswith("s3://") else ImageInput.from_local_path(request.image_uri)
        if self._skin_analysis_service is not None:
            analysis = self._skin_analysis_service.analyze(
                tenant_id=request.tenant_id, image=image, request_id=request.request_id,
            )
            data = analysis.to_dict()
            if analysis.gradcam_artifact_id:
                data["evidence_refs"] = [{
                    "document_id": analysis.gradcam_artifact_id,
                    "document_version": "skin-v1",
                    "approval_revision": analysis.artifact_revision,
                }]
            return ToolResult(tool_name=self.name, status="success", data=data)
        result = self._service.execute(image, request_id=request.request_id)
        return ToolResult(tool_name=self.name, status="success", data=result.to_dict())
