from dataclasses import dataclass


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