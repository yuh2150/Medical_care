from pathlib import Path

from pydantic import BaseModel, Field

from medical_ai.ml.skin.taxonomy import SKIN22_CLASSES


class ModelRegistryConfig(BaseModel):
    """Configuration for MLflow Model Registry lifecycle management."""

    root_dir: str = "artifacts/reports/model_registry"
    model_name: str = "skin22-efficientnet-b0"
    model_checkpoint_path: str = "artifacts/skin22/model/model.pt"
    transforms_config_path: str = "artifacts/skin22/model/metadata.json"
    evaluation_metrics_path: str = "artifacts/reports/model_evaluation/metrics.json"
    quality_gate_path: str = "artifacts/reports/model_evaluation/quality_gate.json"
    num_classes: int | None = None

    target_stage_on_pass: str = "staging"
    target_stage_on_fail: str = "archived"
    archive_existing_versions: bool = True
    fail_on_gate: bool = True
    registry_strategy: str = "alias_only"
    alias_on_pass: str = "champion"
    alias_on_fail: str = "candidate"
    alias_on_shadow: str = "shadow"
    shadow_mode: bool = False
    enable_stage_transition: bool = False
    auto_promote_enabled: bool = False
    auto_promote_min_accuracy: float = 0.0
    auto_promote_min_macro_f1: float = 0.0
    auto_promote_min_macro_recall: float = 0.0
    auto_promote_min_auc: float = 0.0

    enable_mlflow: bool = True
    mlflow_tracking_uri: str | None = None
    mlflow_experiment_name: str = "skin22-registry"
    mlflow_run_name: str | None = None
    mlflow_tags: dict[str, str] = Field(default_factory=dict)
    model_version_tags: dict[str, str] = Field(default_factory=dict)
    model_description: str | None = None
    trainer_run_id: str | None = None
    logged_model_artifact_path: str | None = None
    trainer_run_info_path: str | None = "artifacts/skin22/model/mlflow_run.json"

    def resolve_dir(self) -> Path:
        root = Path(self.root_dir)
        root.mkdir(parents=True, exist_ok=True)
        return root


class ModelDeploymentConfig(BaseModel):
    """Configuration for deployment pipeline."""

    root_dir: str = "deployments/dev"
    target: str = "fastapi"
    environment: str = "dev"
    model_name: str = "skin22-efficientnet-b0"
    model_stage: str = "Production"
    model_version: str | None = None
    model_alias: str | None = None
    mlflow_tracking_uri: str | None = None
    mlflow_experiment_name: str = "skin22-deploy"
    mlflow_run_name: str | None = None
    mlflow_tags: dict[str, str] = Field(default_factory=dict)

    image_name: str = "medicalcare-fastapi"
    image_tag: str = "latest"
    service_port: int = 8000
    kserve_namespace: str = "medicalcare"
    kserve_service_name: str = "skin22-v1"
    kserve_storage_uri: str | None = None

    def resolve_dir(self) -> Path:
        root = Path(self.root_dir)
        root.mkdir(parents=True, exist_ok=True)
        return root


class DataSchemaEnforcementConfig(BaseModel):
    """Configuration for schema enforcement on incoming data."""

    input_metadata_path: str = "artifacts/skin22/prepared/manifest.csv"
    report_path: str = "artifacts/reports/schema_enforcement_report.json"
    required_columns: tuple[str, ...] = ("image_path", "label", "split", "image_sha256", "group_id")
    allowed_labels: tuple[str, ...] = SKIN22_CLASSES
    allowed_sex: tuple[str, ...] = ("male", "female", "unknown")
    age_min: int = 0
    age_max: int = 120
    strict: bool = True
    enable_mlflow: bool = True
    mlflow_tracking_uri: str | None = None
    mlflow_experiment_name: str = "scin-schema"
    mlflow_run_name: str | None = None
    mlflow_tags: dict[str, str] = Field(default_factory=dict)


class DataDriftConfig(BaseModel):
    """Configuration for data drift detection."""

    reference_metadata_path: str = "artifacts/drift/reference.csv"
    current_metadata_path: str = "artifacts/drift/current.csv"
    report_dir: str = "artifacts/drift"
    report_json: str = "artifacts/drift/drift_report.json"
    report_html: str = "artifacts/drift/drift_report.html"
    max_share_drifted_columns: float = 0.3
    min_rows: int = 100
    enable: bool = True
    enable_mlflow: bool = True
    mlflow_tracking_uri: str | None = None
    mlflow_experiment_name: str = "scin-drift"
    mlflow_run_name: str | None = None
    mlflow_tags: dict[str, str] = Field(default_factory=dict)


class DataLineageConfig(BaseModel):
    """Configuration for data lineage visualization."""

    output_dir: str = "artifacts/lineage"
    lineage_json: str = "artifacts/lineage/lineage.json"
    lineage_md: str = "artifacts/lineage/lineage.md"
    include_paths: bool = True
    enable_mlflow: bool = True
    mlflow_tracking_uri: str | None = None
    mlflow_experiment_name: str = "scin-lineage"
    mlflow_run_name: str | None = None
    mlflow_tags: dict[str, str] = Field(default_factory=dict)
