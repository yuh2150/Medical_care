from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class DataIngestionConfig:
    root_dir: str = "artifacts/data_ingestion"
    dataset_name: str = "kmader/skin-cancer-mnist-ham10000"
    local_data_file: str = "artifacts/data_ingestion/skin_cancer_mnist_ham10000.zip"
    unzip_dir: str = "artifacts/data_ingestion/raw"
    status_file: str = "artifacts/data_ingestion/ingestion_status.json"


@dataclass
class DataValidationConfig:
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


@dataclass
class DataTransformationConfig:
    """Configuration for transforming HAM10000 images into model-ready splits."""

    root_dir: str = "artifacts/data_transformation"
    processed_image_size: Tuple[int, int] = (224, 224)
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    random_seed: int = 42