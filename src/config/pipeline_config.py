from __future__ import annotations

from typing import Any, Dict, Optional

from pydantic import BaseModel, ConfigDict, Field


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

    data_schema_enforcement: Optional[PipelineSection] = None
    data_drift: Optional[PipelineSection] = None
    data_lineage: Optional[PipelineSection] = None

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "PipelineConfig":
        return cls.model_validate(payload)
