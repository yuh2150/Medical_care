from dataclasses import dataclass

from medical_ai.core.result import ArtifactRef, MetricSet, RunContext, StageResult

__all__ = ["ArtifactRef", "MetricSet", "ModelDeploymentArtifact", "ModelRegistryArtifact", "RunContext", "StageResult"]


@dataclass
class ModelRegistryArtifact:
    """Outputs of model registry stage."""

    registry_result_path: str
    model_name: str
    model_version: str | None
    target_stage: str | None
    deployment_alias: str | None = None
    message: str = ""


@dataclass
class ModelDeploymentArtifact:
    """Outputs of deployment stage."""

    deployment_manifest_path: str
    model_uri: str
    target: str
    message: str = ""


@dataclass
class DataSchemaEnforcementArtifact:
    """Outputs of schema enforcement step."""

    report_path: str
    passed: bool
    message: str = ""


@dataclass
class DataDriftArtifact:
    """Outputs of data drift detection step."""

    report_json: str
    report_html: str | None
    drifted_columns_share: float
    passed: bool
    message: str = ""


@dataclass
class DataLineageArtifact:
    """Outputs of data lineage visualization step."""

    lineage_json: str
    lineage_md: str
    message: str = ""
