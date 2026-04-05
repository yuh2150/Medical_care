from pydantic import BaseModel, Field
from pathlib import Path
from typing import Dict, Optional, Tuple


class DataIngestionConfig(BaseModel):
    root_dir: str = "artifacts/data_ingestion"
    dataset_name: str = "kmader/skin-cancer-mnist-ham10000"
    local_data_file: str = "artifacts/data_ingestion/skin_cancer_mnist_ham10000.zip"
    unzip_dir: str = "artifacts/data_ingestion/raw"
    status_file: str = "artifacts/data_ingestion/ingestion_status.json"
    enable_mlflow: bool = False
    mlflow_tracking_uri: Optional[str] = None
    mlflow_experiment_name: str = "ham10000-ingestion"
    mlflow_run_name: Optional[str] = None
    mlflow_tags: Dict[str, str] = Field(default_factory=dict)


class DataValidationConfig(BaseModel):
    """Configuration for validating HAM10000 metadata and images."""

    root_dir: str = "artifacts/data_validation"
    report_file: str = "artifacts/data_validation/validation_report.json"
    # Schema expectations
    required_columns: Tuple[str, ...] = (
        "image_id",
        "dx",
        "dx_type",
        "age",
        "sex",
        "localization",
    )
    image_extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png")
    enable_mlflow: bool = False
    mlflow_tracking_uri: Optional[str] = None
    mlflow_experiment_name: str = "ham10000-validation"
    mlflow_run_name: Optional[str] = None
    mlflow_tags: Dict[str, str] = Field(default_factory=dict)


class DataTransformationConfig(BaseModel):
    """Configuration for transforming HAM10000 images into model-ready splits."""

    root_dir: str = "artifacts/data_transformation"
    processed_image_size: Tuple[int, int] = (224, 224)
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    random_seed: int = 42
    enable_mlflow: bool = False
    mlflow_tracking_uri: Optional[str] = None
    mlflow_experiment_name: str = "ham10000-transformation"
    mlflow_run_name: Optional[str] = None
    mlflow_tags: Dict[str, str] = Field(default_factory=dict)


class ModelTrainerConfig(BaseModel):
    """Configuration for training ViT on HAM10000."""

    root_dir: str = "artifacts/experiments/vit_ham10000"
    transforms_config_path: str = "artifacts/data_transformation/transforms_config.json"
    model_name: str = "ham10000-vit"
    pretrained_model_name: str = "google/vit-base-patch16-224-in21k"
    pretrained: bool = True
    image_size: Tuple[int, int] = (224, 224)
    num_classes: int = 7
    batch_size: int = 32
    num_epochs: int = 20
    learning_rate: float = 3e-4
    weight_decay: float = 0.05
    warmup_epochs: int = 2
    scheduler: str = "cosine"
    step_size: int = 8
    step_gamma: float = 0.1
    label_smoothing: float = 0.1
    num_workers: int = 4
    pin_memory: bool = True
    seed: int = 42
    amp_enabled: bool = True
    gradient_clip_norm: float = 1.0
    early_stopping_patience: int = 5
    use_weighted_sampler: bool = False
    use_class_weights: bool = True
    log_every_n_steps: int = 50
    deterministic: bool = True
    enable_mlflow: bool = False
    mlflow_tracking_uri: Optional[str] = None
    mlflow_experiment_name: str = "ham10000-vit"
    mlflow_run_name: Optional[str] = None
    mlflow_tags: Dict[str, str] = Field(default_factory=dict)
    mlflow_log_models: bool = True

    def resolve_dir(self) -> Path:
        root = Path(self.root_dir)
        root.mkdir(parents=True, exist_ok=True)
        return root


class ModelEvaluationConfig(BaseModel):
    """Configuration for evaluation and quality gate checks."""

    root_dir: str = "artifacts/reports/model_evaluation"
    transforms_config_path: str = "artifacts/data_transformation/transforms_config.json"
    model_checkpoint_path: str = "artifacts/experiments/vit_ham10000/model_best.pt"
    pretrained_model_name: str = "google/vit-base-patch16-224-in21k"
    production_model_path: Optional[str] = None
    reference_manifest_path: Optional[str] = None

    batch_size: int = 32
    num_workers: int = 4
    pin_memory: bool = True
    seed: int = 42

    calibration_bins: int = 15
    latency_warmup_batches: int = 5
    latency_num_batches: int = 30

    min_accuracy: float = 0.75
    min_macro_f1: float = 0.65
    min_macro_recall: float = 0.65
    min_auc: float = 0.75
    max_ece: float = 0.08
    max_latency_ms: float = 120.0
    # Allow a small absolute tolerance (ms) for latency benchmarking jitter.
    # Example: if max_latency_ms=120 and latency_tolerance_ms=2, then 121.9ms still fails.
    latency_tolerance_ms: float = 2.0
    max_allowed_regression: float = 0.02

    enable_mlflow: bool = True
    mlflow_tracking_uri: Optional[str] = None
    mlflow_experiment_name: str = "ham10000-evaluation"
    mlflow_run_name: Optional[str] = None
    mlflow_tags: Dict[str, str] = Field(default_factory=dict)

    def resolve_dir(self) -> Path:
        root = Path(self.root_dir)
        root.mkdir(parents=True, exist_ok=True)
        return root


class ModelRegistryConfig(BaseModel):
    """Configuration for MLflow Model Registry lifecycle management."""

    root_dir: str = "artifacts/reports/model_registry"
    model_name: str = "ham10000-vit"
    model_checkpoint_path: str = "artifacts/experiments/vit_ham10000/model_best.pt"
    transforms_config_path: str = "artifacts/data_transformation/transforms_config.json"
    evaluation_metrics_path: str = "artifacts/reports/model_evaluation/metrics.json"
    quality_gate_path: str = "artifacts/reports/model_evaluation/quality_gate.json"
    num_classes: int = 7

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
    mlflow_tracking_uri: Optional[str] = None
    mlflow_experiment_name: str = "ham10000-registry"
    mlflow_run_name: Optional[str] = None
    mlflow_tags: Dict[str, str] = Field(default_factory=dict)
    model_version_tags: Dict[str, str] = Field(default_factory=dict)
    model_description: Optional[str] = None
    trainer_run_id: Optional[str] = None
    logged_model_artifact_path: Optional[str] = None
    trainer_run_info_path: Optional[str] = "artifacts/experiments/vit_ham10000/mlflow_run.json"

    def resolve_dir(self) -> Path:
        root = Path(self.root_dir)
        root.mkdir(parents=True, exist_ok=True)
        return root


class ModelPackagingConfig(BaseModel):
    """Configuration for model packaging and export."""

    root_dir: str = "artifacts/packages/model"
    model_name: str = "ham10000-vit"
    model_checkpoint_path: str = "artifacts/experiments/vit_ham10000/model_best.pt"
    transforms_config_path: str = "artifacts/data_transformation/transforms_config.json"
    pretrained_model_name: str = "google/vit-base-patch16-224-in21k"
    num_classes: int = 7

    export_torchscript: bool = True
    export_onnx: bool = False
    onnx_opset: int = 17
    export_mlflow_pyfunc: bool = True
    export_bentoml: bool = False

    enable_mlflow: bool = True
    mlflow_tracking_uri: Optional[str] = None
    mlflow_experiment_name: str = "ham10000-packaging"
    mlflow_run_name: Optional[str] = None
    mlflow_tags: Dict[str, str] = Field(default_factory=dict)

    def resolve_dir(self) -> Path:
        root = Path(self.root_dir)
        root.mkdir(parents=True, exist_ok=True)
        return root


class ModelDeploymentConfig(BaseModel):
    """Configuration for deployment pipeline."""

    root_dir: str = "deployments/dev"
    target: str = "fastapi"
    environment: str = "dev"
    model_name: str = "ham10000-vit"
    model_stage: str = "Production"
    model_version: Optional[str] = None
    model_alias: Optional[str] = None
    mlflow_tracking_uri: Optional[str] = None
    mlflow_experiment_name: str = "ham10000-deploy"
    mlflow_run_name: Optional[str] = None
    mlflow_tags: Dict[str, str] = Field(default_factory=dict)

    image_name: str = "medicalcare-fastapi"
    image_tag: str = "latest"
    service_port: int = 8000
    kserve_namespace: str = "medicalcare"
    kserve_service_name: str = "ham10000-v1"
    kserve_storage_uri: Optional[str] = None

    def resolve_dir(self) -> Path:
        root = Path(self.root_dir)
        root.mkdir(parents=True, exist_ok=True)
        return root


class ModelPredictionConfig(BaseModel):
    """Configuration for batch prediction."""

    root_dir: str = "artifacts/predictions/batch"
    input_dir: str = "artifacts/predictions/input"
    output_csv: str = "artifacts/predictions/batch/predictions.csv"
    model_checkpoint_path: str = "artifacts/experiments/vit_ham10000/model_best.pt"
    transforms_config_path: str = "artifacts/data_transformation/transforms_config.json"
    pretrained_model_name: str = "google/vit-base-patch16-224-in21k"
    num_classes: int = 7
    top_k: int = 3
    batch_size: int = 16
    device: str = "auto"
    include_probs: bool = False
    image_extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png")
    reference_predictions_path: Optional[str] = None
    prediction_drift_report_json: str = "artifacts/drift/prediction_drift.json"
    prediction_drift_method: str = "psi"
    prediction_drift_threshold: float = 0.2

    def resolve_dir(self) -> Path:
        root = Path(self.root_dir)
        root.mkdir(parents=True, exist_ok=True)
        return root


class DataSchemaEnforcementConfig(BaseModel):
    """Configuration for schema enforcement on incoming data."""

    input_metadata_path: str = "artifacts/data_ingestion/raw/HAM10000_metadata.csv"
    report_path: str = "artifacts/data_validation/schema_enforcement_report.json"
    required_columns: Tuple[str, ...] = (
        "image_id",
        "dx",
        "dx_type",
        "age",
        "sex",
        "localization",
    )
    allowed_labels: Tuple[str, ...] = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
    allowed_sex: Tuple[str, ...] = ("male", "female", "unknown")
    age_min: int = 0
    age_max: int = 120
    strict: bool = True
    enable_mlflow: bool = True
    mlflow_tracking_uri: Optional[str] = None
    mlflow_experiment_name: str = "ham10000-schema"
    mlflow_run_name: Optional[str] = None
    mlflow_tags: Dict[str, str] = Field(default_factory=dict)


class DataDriftConfig(BaseModel):
    """Configuration for data drift detection."""

    reference_metadata_path: str = "artifacts/data_transformation/train/manifest.csv"
    current_metadata_path: str = "artifacts/data_transformation/test/manifest.csv"
    report_dir: str = "artifacts/drift"
    report_json: str = "artifacts/drift/drift_report.json"
    report_html: str = "artifacts/drift/drift_report.html"
    max_share_drifted_columns: float = 0.3
    min_rows: int = 100
    enable: bool = True
    enable_mlflow: bool = True
    mlflow_tracking_uri: Optional[str] = None
    mlflow_experiment_name: str = "ham10000-drift"
    mlflow_run_name: Optional[str] = None
    mlflow_tags: Dict[str, str] = Field(default_factory=dict)


class DataLineageConfig(BaseModel):
    """Configuration for data lineage visualization."""

    output_dir: str = "artifacts/lineage"
    lineage_json: str = "artifacts/lineage/lineage.json"
    lineage_md: str = "artifacts/lineage/lineage.md"
    include_paths: bool = True
    enable_mlflow: bool = True
    mlflow_tracking_uri: Optional[str] = None
    mlflow_experiment_name: str = "ham10000-lineage"
    mlflow_run_name: Optional[str] = None
    mlflow_tags: Dict[str, str] = Field(default_factory=dict)