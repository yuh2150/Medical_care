import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from zipfile import ZipFile

from medical_ai.ml.config.entities import DataIngestionConfig
from medical_ai.ml.domain.artifacts import DataIngestionArtifact

from ...platform.observability.logging_config import get_logger
from ...platform.observability.tracing import trace_function
from ..mlflow import log_artifacts, log_metrics, log_params
from ..mlflow.run_lifecycle import managed_run

logger = get_logger(__name__)


class DataIngestion:
    def __init__(self, config: DataIngestionConfig):
        self.config = config

    def _retry(self, fn, retries: int = 3, backoff: int = 2):
        """Simple retry helper with exponential backoff."""
        last_exc = None
        for i in range(retries):
            try:
                return fn()
            except Exception as e:  # noqa: BLE001 - retain existing third-party failure boundary
                last_exc = e
                logger.warning("Dataset download attempt failed", attempt=i + 1, retries=retries,
                               error_type=type(e).__name__)
                if i < retries - 1:
                    time.sleep(backoff ** i)
        raise last_exc

    def _create_directories(self):
        os.makedirs(self.config.root_dir, exist_ok=True)
        os.makedirs(self.config.unzip_dir, exist_ok=True)
        # ensure parent directory for status_file exists
        try:
            status_parent = os.path.dirname(self.config.status_file)
            if status_parent:
                os.makedirs(status_parent, exist_ok=True)
        except OSError:
            # non-fatal: if status_file path invalid, let later writes surface the error
            logger.debug("Could not ensure status file directory exists (will attempt later)")

    @trace_function("download_kaggle_dataset", attributes={"component": "data_ingestion", "stage": "download"})
    def download_file(self) -> str:
        """
        Download Kaggle dataset zip file to local_data_file.
        """
        self._create_directories()

        if os.path.exists(self.config.local_data_file):
            logger.info(f"Zip already exists: {self.config.local_data_file}")
            return self.config.local_data_file

        def _action():
            # Kaggle authenticates at package import time; keep the network/credential
            # boundary inside the explicit download path, not module import or API boot.
            from kaggle.api.kaggle_api_extended import KaggleApi

            logger.info("Authenticating Kaggle API...")
            api = KaggleApi()
            api.authenticate()

            logger.info(f"Downloading dataset: {self.config.dataset_name}")

            # Download as zip (not unzip yet)
            api.dataset_download_files(
                dataset=self.config.dataset_name,
                path=self.config.root_dir,
                unzip=False
            )

            expected_zip_name = f"{self.config.dataset_name.split('/')[-1]}.zip"
            downloaded_zip_path = os.path.join(self.config.root_dir, expected_zip_name)

            # If the Kaggle client wrote the expected file, move it to the configured path atomically
            if downloaded_zip_path != self.config.local_data_file:
                if os.path.exists(downloaded_zip_path):
                    # move via temporary name then replace
                    tmp_target = f"{self.config.local_data_file}.tmp"
                    shutil.move(downloaded_zip_path, tmp_target)
                    os.replace(tmp_target, self.config.local_data_file)
                else:
                    raise FileNotFoundError(f"Downloaded zip not found: {downloaded_zip_path}")

            logger.info(f"Dataset downloaded to: {self.config.local_data_file}")
            return self.config.local_data_file

        try:
            return self._retry(_action, retries=3, backoff=2)
        except Exception:
            logger.exception("Failed to download dataset from Kaggle after retries")
            raise

    @trace_function("extract_zip_file", attributes={"component": "data_ingestion", "stage": "extract"})
    def extract_zip_file(self) -> str:
        """
        Extract zip file into unzip_dir, preserving Kaggle dataset structure.
        """
        try:
            if not os.path.exists(self.config.local_data_file):
                raise FileNotFoundError(f"Zip file not found: {self.config.local_data_file}")

            logger.info(f"Extracting zip file: {self.config.local_data_file}")
            with ZipFile(self.config.local_data_file, "r") as zip_ref:
                zip_ref.extractall(self.config.unzip_dir)

            logger.info(f"Extraction completed: {self.config.unzip_dir}")
            return self.config.unzip_dir

        except Exception:
            logger.exception("Failed to extract zip file")
            raise

    @trace_function("validate_extracted_structure", attributes={"component": "data_ingestion", "stage": "validate"})
    def validate_extracted_structure(self) -> dict:
        """
        Validate that extracted dataset contains expected folders/files.
        """
        try:
            expected_paths = {
                "image_part_1_dir": os.path.join(self.config.unzip_dir, "HAM10000_images_part_1"),
                "image_part_2_dir": os.path.join(self.config.unzip_dir, "HAM10000_images_part_2"),
                "metadata_csv_path": os.path.join(self.config.unzip_dir, "HAM10000_metadata.csv"),
                "hmnist_8_8_l_csv": os.path.join(self.config.unzip_dir, "hmnist_8_8_L.csv"),
                "hmnist_8_8_rgb_csv": os.path.join(self.config.unzip_dir, "hmnist_8_8_RGB.csv"),
                "hmnist_28_28_l_csv": os.path.join(self.config.unzip_dir, "hmnist_28_28_L.csv"),
                "hmnist_28_28_rgb_csv": os.path.join(self.config.unzip_dir, "hmnist_28_28_RGB.csv"),
            }

            missing = []
            for name, path in expected_paths.items():
                if not os.path.exists(path):
                    missing.append({"name": name, "path": path})

            image_count_part_1 = 0
            image_count_part_2 = 0

            if os.path.exists(expected_paths["image_part_1_dir"]):
                image_count_part_1 = len([
                    f for f in os.listdir(expected_paths["image_part_1_dir"])
                    if f.lower().endswith((".jpg", ".jpeg", ".png"))
                ])

            if os.path.exists(expected_paths["image_part_2_dir"]):
                image_count_part_2 = len([
                    f for f in os.listdir(expected_paths["image_part_2_dir"])
                    if f.lower().endswith((".jpg", ".jpeg", ".png"))
                ])

            status = {
                "dataset_name": self.config.dataset_name,
                "zip_file": self.config.local_data_file,
                "extract_dir": self.config.unzip_dir,
                "image_count_part_1": image_count_part_1,
                "image_count_part_2": image_count_part_2,
                "missing_items": missing,
                "is_valid": len(missing) == 0
            }

            logger.info(f"Validation status: {status}")
            return status

        except Exception:
            logger.exception("Failed to validate extracted structure")
            raise

    @trace_function("save_ingestion_status", attributes={"component": "data_ingestion", "stage": "status_save"})
    def save_status_file(self, status: dict) -> str:
        try:
            # atomic write: write to tmp then replace
            status_path = Path(self.config.status_file)
            status_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile("w", delete=False, encoding="utf-8", dir=str(status_path.parent)) as tmpf:
                json.dump(status, tmpf, indent=4, ensure_ascii=False)
                tmp_name = tmpf.name
            os.replace(tmp_name, str(status_path))

            logger.info(f"Saved ingestion status file: {self.config.status_file}")
            return self.config.status_file

        except Exception:
            logger.exception("Failed to save ingestion status")
            raise

    @trace_function("initiate_data_ingestion", attributes={"component": "data_ingestion", "stage": "orchestrate"})
    def initiate_data_ingestion(self) -> DataIngestionArtifact:
        """
        Full ingestion flow:
        1. Download dataset zip from Kaggle
        2. Extract dataset
        3. Validate extracted structure
        4. Save status
        5. Return artifact
        """
        with managed_run(
            enable_mlflow=self.config.enable_mlflow,
            tracking_uri=self.config.mlflow_tracking_uri,
            experiment_name=self.config.mlflow_experiment_name,
            run_name=self.config.mlflow_run_name or "data-ingestion",
            tags=self.config.mlflow_tags,
        ) as mlflow:
            try:
                zip_file_path = self.download_file()
                extracted_dir = self.extract_zip_file()
                status = self.validate_extracted_structure()
                status_file = self.save_status_file(status)

                if not status["is_valid"]:
                    raise ValueError(
                        f"Extracted dataset structure is invalid. Missing items: {status['missing_items']}"
                    )

                artifact = DataIngestionArtifact(
                    zip_file_path=zip_file_path,
                    extracted_dir=extracted_dir,
                    metadata_csv_path=os.path.join(extracted_dir, "HAM10000_metadata.csv"),
                    image_part_1_dir=os.path.join(extracted_dir, "HAM10000_images_part_1"),
                    image_part_2_dir=os.path.join(extracted_dir, "HAM10000_images_part_2"),
                    status_file=status_file,
                    message="HAM10000 data ingestion completed successfully."
                )

                if mlflow is not None:
                    log_params(
                        mlflow,
                        {
                            "dataset_name": self.config.dataset_name,
                            "local_data_file": self.config.local_data_file,
                            "unzip_dir": self.config.unzip_dir,
                        },
                    )
                    log_metrics(
                        mlflow,
                        {
                            "image_count_part_1": float(status.get("image_count_part_1", 0)),
                            "image_count_part_2": float(status.get("image_count_part_2", 0)),
                            "missing_items_count": float(len(status.get("missing_items", []))),
                            "is_valid": 1.0 if status.get("is_valid") else 0.0,
                        },
                    )
                    log_artifacts(mlflow, [status_file])

                logger.info(f"Data ingestion artifact created: {artifact}")
                return artifact

            except Exception:
                logger.exception("Error during data ingestion")
                raise
