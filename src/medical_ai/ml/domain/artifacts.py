from dataclasses import dataclass

from medical_ai.core.result import ArtifactRef, MetricSet, RunContext, StageResult

__all__ = [
    "ArtifactRef",
    "DataDriftArtifact",
    "DataIngestionArtifact",
    "DataLineageArtifact",
    "DataSchemaEnforcementArtifact",
    "DataTransformationArtifact",
    "DataValidationArtifact",
    "MetricSet",
    "ModelDeploymentArtifact",
    "ModelEvaluationArtifact",
    "ModelPackagingArtifact",
    "ModelPredictionArtifact",
    "ModelRegistryArtifact",
    "ModelTrainerArtifact",
    "RunContext",
    "StageResult",
]


@dataclass
class DataIngestionArtifact:
    zip_file_path: str
    extracted_dir: str
    metadata_csv_path: str
    image_part_1_dir: str
    image_part_2_dir: str
    status_file: str
    message: str = ""


@dataclass
class DataValidationArtifact:
    """Outputs of data validation step."""

    metadata_csv_path: str
    report_file_path: str
    num_rows: int
    num_missing_by_column: dict
    num_images_expected: int
    num_images_found: int
    num_images_missing: int
    is_valid: bool
    message: str = ""


@dataclass
class DataTransformationArtifact:
    """Outputs of data transformation step (image splits and manifests)."""

    train_dir: str
    val_dir: str
    test_dir: str
    train_manifest_path: str
    val_manifest_path: str
    test_manifest_path: str
    message: str = ""


@dataclass
class ModelTrainerArtifact:
    """Outputs of model training stage."""

    best_model_path: str
    last_model_path: str
    metrics_path: str
    history_path: str
    trainer_run_id: str | None = None
    logged_model_artifact_path: str | None = None
    message: str = ""


@dataclass
class ModelEvaluationArtifact:
    """Outputs of model evaluation stage."""

    metrics_path: str
    per_class_metrics_path: str
    confusion_matrix_path: str
    calibration_path: str
    latency_path: str
    quality_gate_path: str
    predictions_path: str
    evidently_report_path: str | None = None
    comparison_path: str | None = None
    fairness_report_path: str | None = None
    message: str = ""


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
class ModelPackagingArtifact:
    """Outputs of model packaging stage."""

    package_dir: str
    metadata_path: str
    torchscript_path: str | None = None
    onnx_path: str | None = None
    mlflow_model_path: str | None = None
    bentoml_tag: str | None = None
    message: str = ""


@dataclass
class ModelDeploymentArtifact:
    """Outputs of deployment stage."""

    deployment_manifest_path: str
    model_uri: str
    target: str
    message: str = ""


@dataclass
class ModelPredictionArtifact:
    """Outputs of batch prediction stage."""

    predictions_csv_path: str
    num_images: int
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
