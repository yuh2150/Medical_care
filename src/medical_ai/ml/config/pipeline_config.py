from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict


class PipelineSection(BaseModel):
    model_config = ConfigDict(extra="allow")


class PipelineConfig(BaseModel):
    """Typed aggregate pipeline configuration with fail-fast validation."""

    model_config = ConfigDict(extra="allow")

    data_ingestion: PipelineSection
    data_validation: PipelineSection
    data_transformation: PipelineSection
    model_trainer: PipelineSection
    model_evaluation: PipelineSection
    model_registry: PipelineSection
    model_packaging: PipelineSection
    model_deployment: PipelineSection
    model_prediction: PipelineSection

    data_schema_enforcement: PipelineSection | None = None
    data_drift: PipelineSection | None = None
    data_lineage: PipelineSection | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PipelineConfig:
        return cls.model_validate(payload)
