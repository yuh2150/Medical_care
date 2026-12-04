import json
import os
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import pandas as pd
from PIL import Image, UnidentifiedImageError

from src.entity.artifact_entity import DataIngestionArtifact, DataValidationArtifact
from src.entity.config_entity import DataValidationConfig
from ..mlflow import log_artifacts, log_metrics, log_params
from ..mlflow.run_lifecycle import managed_run
from ...platform.observability.logging_config import get_logger
from ...platform.observability.tracing import trace_function
from src.utils.artifacts_root import get_local_artifacts_root

logger = get_logger(__name__)

VALID_HAM10000_LABELS: Set[str] = {"akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"}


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

    @staticmethod
    def _normalize_series(values: pd.Series) -> pd.Series:
        return values.astype(str).str.strip()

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

    @trace_function("validate_critical_fields")
    def _validate_critical_fields(self, df: pd.DataFrame) -> Dict[str, Any]:
        image_id_raw = self._normalize_series(df["image_id"]) if "image_id" in df.columns else pd.Series(dtype=str)
        dx_raw = self._normalize_series(df["dx"]) if "dx" in df.columns else pd.Series(dtype=str)

        missing_image_id_count = int((df["image_id"].isna() | image_id_raw.eq("")) .sum()) if "image_id" in df.columns else -1
        missing_dx_count = int((df["dx"].isna() | dx_raw.eq("")) .sum()) if "dx" in df.columns else -1

        return {
            "missing_image_id_count": missing_image_id_count,
            "missing_dx_count": missing_dx_count,
        }

    @trace_function("validate_labels")
    def _validate_labels(self, df: pd.DataFrame) -> Dict[str, Any]:
        if "dx" not in df.columns:
            return {
                "valid_labels": sorted(VALID_HAM10000_LABELS),
                "unknown_labels": [],
                "unknown_label_count": -1,
                "class_distribution": {},
            }

        normalized_dx = self._normalize_series(df["dx"]).str.lower()
        non_empty_dx = normalized_dx[normalized_dx.ne("")]
        unknown_labels = sorted(set(non_empty_dx.unique()) - VALID_HAM10000_LABELS)

        # Distribution includes only valid labels to avoid skew from noisy values.
        class_distribution = {
            label: int((non_empty_dx == label).sum())
            for label in sorted(VALID_HAM10000_LABELS)
        }

        return {
            "valid_labels": sorted(VALID_HAM10000_LABELS),
            "unknown_labels": unknown_labels,
            "unknown_label_count": int(sum((non_empty_dx == l).sum() for l in unknown_labels)),
            "class_distribution": class_distribution,
        }

    @trace_function("validate_duplicates")
    def _validate_duplicates(self, df: pd.DataFrame) -> Dict[str, Any]:
        if "image_id" not in df.columns:
            return {
                "duplicate_image_id_count": -1,
                "duplicate_image_ids_sample": [],
            }

        image_ids = self._normalize_series(df["image_id"])
        non_empty_image_ids = image_ids[image_ids.ne("")]
        dup_mask = non_empty_image_ids.duplicated(keep=False)
        duplicate_ids = sorted(non_empty_image_ids[dup_mask].unique().tolist())

        return {
            "duplicate_image_id_count": int(len(duplicate_ids)),
            "duplicate_image_ids_sample": duplicate_ids[:50],
        }

    @trace_function("validate_images")
    def _validate_images(self, df: pd.DataFrame) -> Dict[str, Any]:
        if "image_id" not in df.columns:
            return {
                "num_images_expected": 0,
                "num_images_found": 0,
                "num_images_missing": 0,
                "missing_image_ids_sample": [],
                "zero_byte_files_count": 0,
                "unreadable_files_count": 0,
                "unreadable_files_sample": [],
                "invalid_dimension_count": 0,
                "invalid_dimension_sample": [],
                "image_width_min": None,
                "image_width_max": None,
                "image_height_min": None,
                "image_height_max": None,
            }

        image_index = {}
        # build index from both image part directories
        for d in [self.ingestion_artifact.image_part_1_dir, self.ingestion_artifact.image_part_2_dir]:
            image_index.update(self._collect_image_index(d, self.config.image_extensions))

        normalized_ids = self._normalize_series(df["image_id"])
        expected_ids = sorted(set(normalized_ids[normalized_ids.ne("")].tolist()))
        found, missing = [], []
        for img_id in expected_ids:
            if img_id in image_index:
                found.append(img_id)
            else:
                missing.append(img_id)

        zero_byte_files = 0
        unreadable_files: List[str] = []
        invalid_dimensions: List[str] = []
        widths: List[int] = []
        heights: List[int] = []

        for img_id in found:
            img_path = image_index[img_id]
            try:
                if os.path.getsize(img_path) == 0:
                    zero_byte_files += 1
                    continue
                with Image.open(img_path) as img:
                    img.verify()
                with Image.open(img_path) as img:
                    width, height = img.size
                if width <= 0 or height <= 0:
                    invalid_dimensions.append(img_id)
                    continue
                widths.append(int(width))
                heights.append(int(height))
            except (UnidentifiedImageError, OSError, ValueError):
                unreadable_files.append(img_id)

        return {
            "num_images_expected": len(expected_ids),
            "num_images_found": len(found),
            "num_images_missing": len(missing),
            "missing_image_ids_sample": missing[:50],
            "zero_byte_files_count": int(zero_byte_files),
            "unreadable_files_count": int(len(unreadable_files)),
            "unreadable_files_sample": unreadable_files[:50],
            "invalid_dimension_count": int(len(invalid_dimensions)),
            "invalid_dimension_sample": invalid_dimensions[:50],
            "image_width_min": min(widths) if widths else None,
            "image_width_max": max(widths) if widths else None,
            "image_height_min": min(heights) if heights else None,
            "image_height_max": max(heights) if heights else None,
        }

    @trace_function("validate_split_leakage")
    def _validate_split_leakage(self) -> Dict[str, Any]:
        root = get_local_artifacts_root()
        train_manifest = root / "data_transformation/train/manifest.csv"
        val_manifest = root / "data_transformation/val/manifest.csv"
        test_manifest = root / "data_transformation/test/manifest.csv"
        manifests = {
            "train": train_manifest,
            "val": val_manifest,
            "test": test_manifest,
        }

        if not all(p.exists() for p in manifests.values()):
            return {
                "split_leakage_checked": False,
                "split_leakage_count": 0,
                "split_leakage_image_ids_sample": [],
            }

        split_ids: Dict[str, Set[str]] = {}
        split_groups: Dict[str, Set[str]] = {}
        for split, path in manifests.items():
            frame = pd.read_csv(path)
            if "image_id" in frame.columns:
                ids = set(self._normalize_series(frame["image_id"]).tolist())
            elif "image_path" in frame.columns:
                ids = set(frame["image_path"].astype(str).map(lambda x: Path(x).stem).tolist())
            else:
                ids = set()
            split_ids[split] = {x for x in ids if x}
            if "lesion_id" in frame.columns:
                groups = set(self._normalize_series(frame["lesion_id"]).tolist())
            else:
                groups = set()
            split_groups[split] = {x for x in groups if x}

        leakage_ids = set()
        train_ids = split_ids.get("train", set())
        val_ids = split_ids.get("val", set())
        test_ids = split_ids.get("test", set())
        leakage_ids.update(train_ids.intersection(val_ids))
        leakage_ids.update(train_ids.intersection(test_ids))
        leakage_ids.update(val_ids.intersection(test_ids))
        group_leakage_ids = set()
        group_leakage_ids.update(split_groups["train"].intersection(split_groups["val"]))
        group_leakage_ids.update(split_groups["train"].intersection(split_groups["test"]))
        group_leakage_ids.update(split_groups["val"].intersection(split_groups["test"]))

        leakage_sorted = sorted(leakage_ids)
        return {
            "split_leakage_checked": True,
            "split_leakage_count": int(len(leakage_sorted)),
            "split_leakage_image_ids_sample": leakage_sorted[:50],
            "split_leakage_group_count": int(len(group_leakage_ids)),
            "split_leakage_group_ids_sample": sorted(group_leakage_ids)[:50],
        }

    @trace_function("run_data_validation", attributes={"component": "data_validation"})
    def initiate_data_validation(self) -> DataValidationArtifact:
        with managed_run(
            enable_mlflow=self.config.enable_mlflow,
            tracking_uri=self.config.mlflow_tracking_uri,
            experiment_name=self.config.mlflow_experiment_name,
            run_name=self.config.mlflow_run_name or "data-validation",
            tags=self.config.mlflow_tags,
        ) as mlflow:
            metadata_path = self.ingestion_artifact.metadata_csv_path
            if not os.path.exists(metadata_path):
                raise FileNotFoundError(f"Metadata CSV not found: {metadata_path}")

            image_dirs_exist = all(
                os.path.isdir(d)
                for d in [self.ingestion_artifact.image_part_1_dir, self.ingestion_artifact.image_part_2_dir]
            )
            if not image_dirs_exist:
                raise FileNotFoundError(
                    "One or more image directories are missing: "
                    f"{self.ingestion_artifact.image_part_1_dir}, {self.ingestion_artifact.image_part_2_dir}"
                )

            logger.info("Loading metadata CSV", path=metadata_path)
            df = pd.read_csv(metadata_path)

            schema_report = self._validate_metadata_schema(df)
            critical_report = self._validate_critical_fields(df)
            labels_report = self._validate_labels(df)
            duplicates_report = self._validate_duplicates(df)
            image_report = self._validate_images(df)
            leakage_report = self._validate_split_leakage()

            class_distribution = labels_report.get("class_distribution", {})
            non_zero_classes = [v for v in class_distribution.values() if v > 0]
            class_imbalance_ratio = (
                float(max(non_zero_classes) / min(non_zero_classes))
                if len(non_zero_classes) >= 2
                else None
            )

            failure_reasons: List[str] = []
            if not schema_report["schema_ok"]:
                failure_reasons.append("Missing required metadata columns")
            if critical_report["missing_image_id_count"] not in (0, -1):
                failure_reasons.append("Missing image_id values")
            if critical_report["missing_dx_count"] not in (0, -1):
                failure_reasons.append("Missing dx values")
            if labels_report["unknown_label_count"] not in (0, -1):
                failure_reasons.append("Unknown/invalid diagnosis labels detected")
            if duplicates_report["duplicate_image_id_count"] not in (0, -1):
                failure_reasons.append("Duplicate image_id detected")
            if image_report["num_images_missing"] > 0:
                failure_reasons.append("Missing image files for some metadata rows")
            if image_report["zero_byte_files_count"] > 0:
                failure_reasons.append("Zero-byte image files detected")
            if image_report["unreadable_files_count"] > 0:
                failure_reasons.append("Unreadable/corrupted image files detected")
            if image_report["invalid_dimension_count"] > 0:
                failure_reasons.append("Invalid image dimensions detected")
            if leakage_report.get("split_leakage_checked") and (
                leakage_report.get("split_leakage_count", 0) > 0 or leakage_report.get("split_leakage_group_count", 0) > 0
            ):
                failure_reasons.append("Split leakage detected across train/val/test")

            is_valid = len(failure_reasons) == 0

            report = {
                "metadata_path": metadata_path,
                "image_dirs": [
                    self.ingestion_artifact.image_part_1_dir,
                    self.ingestion_artifact.image_part_2_dir,
                ],
                "num_rows": int(len(df)),
                **schema_report,
                **critical_report,
                **labels_report,
                **duplicates_report,
                **image_report,
                **leakage_report,
                "class_imbalance_ratio": class_imbalance_ratio,
                "failure_reasons": failure_reasons,
                "is_valid": is_valid,
            }

            report_path = Path(self.config.report_file)
            report_path.parent.mkdir(parents=True, exist_ok=True)
            with report_path.open("w", encoding="utf-8") as f:
                json.dump(report, f, indent=4, ensure_ascii=False)

            logger.info("Data validation report written", report_file=str(report_path), is_valid=is_valid)

            if mlflow is not None:
                log_params(
                    mlflow,
                    {
                        "metadata_path": metadata_path,
                        "image_part_1_dir": self.ingestion_artifact.image_part_1_dir,
                        "image_part_2_dir": self.ingestion_artifact.image_part_2_dir,
                        "required_columns": list(self.config.required_columns),
                        "image_extensions": list(self.config.image_extensions),
                    },
                )
                log_metrics(
                    mlflow,
                    {
                        "num_rows": float(report.get("num_rows", 0)),
                        "missing_image_id_count": float(report.get("missing_image_id_count", 0)),
                        "missing_dx_count": float(report.get("missing_dx_count", 0)),
                        "unknown_label_count": float(report.get("unknown_label_count", 0)),
                        "duplicate_image_id_count": float(report.get("duplicate_image_id_count", 0)),
                        "num_images_expected": float(report.get("num_images_expected", 0)),
                        "num_images_found": float(report.get("num_images_found", 0)),
                        "num_images_missing": float(report.get("num_images_missing", 0)),
                        "zero_byte_files_count": float(report.get("zero_byte_files_count", 0)),
                        "unreadable_files_count": float(report.get("unreadable_files_count", 0)),
                        "invalid_dimension_count": float(report.get("invalid_dimension_count", 0)),
                        "split_leakage_count": float(report.get("split_leakage_count", 0)),
                        "class_imbalance_ratio": float(report.get("class_imbalance_ratio") or 0.0),
                        "is_valid": 1.0 if report.get("is_valid") else 0.0,
                    },
                )
                log_artifacts(mlflow, [str(report_path)])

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
