import json
import os
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd

from ..entity.artifact_entity import DataIngestionArtifact, DataValidationArtifact
from ..entity.config_entity import DataValidationConfig
from ..observability.logging_config import get_logger
from ..observability.tracing import trace_function

logger = get_logger(__name__)


class DataValidation:
    """Validate HAM10000 metadata CSV and corresponding image files."""

    def __init__(self, config: DataValidationConfig, ingestion_artifact: DataIngestionArtifact):
        self.config = config
        self.ingestion_artifact = ingestion_artifact

        Path(self.config.root_dir).mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _collect_image_index(image_dir: str, extensions: Tuple[str, ...]) -> Dict[str, str]:
        index: Dict[str, str] = {}
        if not os.path.isdir(image_dir):
            return index
        for fname in os.listdir(image_dir):
            lower = fname.lower()
            if any(lower.endswith(ext) for ext in extensions):
                stem = os.path.splitext(fname)[0]
                index[stem] = os.path.join(image_dir, fname)
        return index

    @trace_function("validate_metadata")
    def _validate_metadata_schema(self, df: pd.DataFrame) -> Dict:
        missing_columns = [c for c in self.config.required_columns if c not in df.columns]
        num_missing_by_column = {col: int(df[col].isna().sum()) for col in df.columns}
        schema_ok = len(missing_columns) == 0
        return {
            "schema_ok": schema_ok,
            "missing_columns": missing_columns,
            "num_missing_by_column": num_missing_by_column,
        }

    @trace_function("validate_images")
    def _validate_images(self, df: pd.DataFrame) -> Dict:
        image_index = {}
        # build index from both image part directories
        for d in [self.ingestion_artifact.image_part_1_dir, self.ingestion_artifact.image_part_2_dir]:
            image_index.update(self._collect_image_index(d, self.config.image_extensions))

        expected_ids = df["image_id"].astype(str).tolist()
        found, missing = [], []
        for img_id in expected_ids:
            if img_id in image_index:
                found.append(img_id)
            else:
                missing.append(img_id)

        return {
            "num_images_expected": len(expected_ids),
            "num_images_found": len(found),
            "num_images_missing": len(missing),
            "missing_image_ids_sample": missing[:50],
        }

    @trace_function("run_data_validation", attributes={"component": "data_validation"})
    def initiate_data_validation(self) -> DataValidationArtifact:
        metadata_path = self.ingestion_artifact.metadata_csv_path
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Metadata CSV not found: {metadata_path}")

        logger.info("Loading metadata CSV", path=metadata_path)
        df = pd.read_csv(metadata_path)

        schema_report = self._validate_metadata_schema(df)
        image_report = self._validate_images(df)

        is_valid = bool(
            schema_report["schema_ok"]
            and image_report["num_images_missing"] == 0
        )

        report = {
            "metadata_path": metadata_path,
            "num_rows": int(len(df)),
            **schema_report,
            **image_report,
            "is_valid": is_valid,
        }

        report_path = Path(self.config.report_file)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=4, ensure_ascii=False)

        logger.info("Data validation report written", report_file=str(report_path), is_valid=is_valid)

        return DataValidationArtifact(
            metadata_csv_path=metadata_path,
            report_file_path=str(report_path),
            num_rows=int(len(df)),
            num_missing_by_column=schema_report["num_missing_by_column"],
            num_images_expected=image_report["num_images_expected"],
            num_images_found=image_report["num_images_found"],
            num_images_missing=image_report["num_images_missing"],
            is_valid=is_valid,
            message="HAM10000 data validation completed.",
        )
