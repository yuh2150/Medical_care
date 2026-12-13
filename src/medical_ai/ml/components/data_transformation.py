import json
import os
import random
from pathlib import Path
from typing import ClassVar

import pandas as pd
from PIL import Image

from medical_ai.ml.config.entities import DataTransformationConfig
from medical_ai.ml.domain.artifacts import DataIngestionArtifact, DataTransformationArtifact, DataValidationArtifact

from ...platform.observability.logging_config import get_logger
from ...platform.observability.tracing import trace_function
from ..mlflow import log_artifacts, log_metrics, log_params
from ..mlflow.run_lifecycle import managed_run

logger = get_logger(__name__)

# ImageNet normalization standard (used by models like ResNet, ViT)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class DataTransformation:
    """Resize HAM10000 images and create stratified train/val/test splits on disk."""

    # Augmentation configuration for training
    TRAIN_AUGMENTATION_CONFIG: ClassVar[dict] = {
        "horizontal_flip": {"enabled": True, "probability": 0.5},
        "vertical_flip": {"enabled": True, "probability": 0.3},
        "rotation": {"enabled": True, "degrees": 30},
        "resized_crop": {"enabled": True, "scale": [0.95, 1.05]},
        "color_jitter": {
            "enabled": True,
            "brightness": 0.1,
            "contrast": 0.1,
            "saturation": 0.05,
        },
        "random_erasing": {"enabled": True, "probability": 0.2, "scale": [0.02, 0.15]},
    }

    # Val/test has minimal transforms (resize + normalize only)
    VAL_TEST_AUGMENTATION_CONFIG: ClassVar[dict] = {
        "horizontal_flip": {"enabled": False},
        "vertical_flip": {"enabled": False},
        "rotation": {"enabled": False},
        "resized_crop": {"enabled": False},
        "color_jitter": {"enabled": False},
        "random_erasing": {"enabled": False},
    }

    def __init__(
        self,
        config: DataTransformationConfig,
        ingestion_artifact: DataIngestionArtifact,
        validation_artifact: DataValidationArtifact,
    ):
        self.config = config
        self.ingestion_artifact = ingestion_artifact
        self.validation_artifact = validation_artifact
        Path(self.config.root_dir).mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _load_metadata(path: str) -> pd.DataFrame:
        df = pd.read_csv(path)
        # Normalize metadata: strip whitespace, standardize dtypes
        if "image_id" in df.columns:
            df["image_id"] = df["image_id"].astype(str).str.strip()
        if "dx" in df.columns:
            df["dx"] = df["dx"].astype(str).str.strip().str.lower()
        for col in df.columns:
            if df[col].dtype == "object":
                df[col] = df[col].astype(str).str.strip()
        return df

    @staticmethod
    def _stratified_group_split(
        df: pd.DataFrame,
        label_col: str,
        group_col: str,
        train_ratio: float,
        val_ratio: float,
        seed: int,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        rng = random.Random(seed)
        train_idx: list[int] = []
        val_idx: list[int] = []
        test_idx: list[int] = []

        for _, group in df.groupby(label_col):
            group_ids = group[group_col].fillna(group["image_id"]).astype(str).unique().tolist()
            rng.shuffle(group_ids)
            n = len(group_ids)
            n_train = int(n * train_ratio)
            n_val = int(n * val_ratio)
            train_groups = set(group_ids[:n_train])
            val_groups = set(group_ids[n_train : n_train + n_val])
            test_groups = set(group_ids[n_train + n_val :])
            normalized = group[group_col].fillna(group["image_id"]).astype(str)
            train_idx.extend(group.index[normalized.isin(train_groups)].tolist())
            val_idx.extend(group.index[normalized.isin(val_groups)].tolist())
            test_idx.extend(group.index[normalized.isin(test_groups)].tolist())

        return df.loc[train_idx].copy(), df.loc[val_idx].copy(), df.loc[test_idx].copy()

    def _find_image_path(self, image_id: str) -> str:
        candidates: list[str] = []
        for d in [self.ingestion_artifact.image_part_1_dir, self.ingestion_artifact.image_part_2_dir]:
            for ext in [".jpg", ".jpeg", ".png"]:
                candidate = os.path.join(d, image_id + ext)
                if os.path.exists(candidate):
                    candidates.append(candidate)
                    break
        if not candidates:
            raise FileNotFoundError(f"No image found for id={image_id}")
        return candidates[0]

    def _prepare_split_dir(self, split_name: str) -> Path:
        path = Path(self.config.root_dir) / split_name
        path.mkdir(parents=True, exist_ok=True)
        return path

    @staticmethod
    def _save_image(src_path: str, dst_path: str, size: tuple[int, int]):
        with Image.open(src_path) as img:
            img = img.convert("RGB")
            img = img.resize(size)
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(dst_path, format="JPEG", quality=95)

    @trace_function("run_data_transformation", attributes={"component": "data_transformation"})
    def initiate_data_transformation(self) -> DataTransformationArtifact:
        with managed_run(
            enable_mlflow=self.config.enable_mlflow,
            tracking_uri=self.config.mlflow_tracking_uri,
            experiment_name=self.config.mlflow_experiment_name,
            run_name=self.config.mlflow_run_name or "data-transformation",
            tags=self.config.mlflow_tags,
        ) as mlflow:
            if not self.validation_artifact.is_valid:
                logger.warning(
                    "Skipping transformation because validation failed",
                    validation_report=self.validation_artifact.report_file_path,
                )

            df = self._load_metadata(self.validation_artifact.metadata_csv_path)

            if not self.validation_artifact.is_valid:
                raise ValueError("Data validation failed; refusing to create training splits")

            group_col = "lesion_id" if "lesion_id" in df.columns else "image_id"
            train_df, val_df, test_df = self._stratified_group_split(
                df,
                label_col="dx",
                group_col=group_col,
                train_ratio=self.config.train_ratio,
                val_ratio=self.config.val_ratio,
                seed=self.config.random_seed,
            )

            logger.info(
                "Split dataset",
                train_rows=len(train_df),
                val_rows=len(val_df),
                test_rows=len(test_df),
            )

            splits = {"train": train_df, "val": val_df, "test": test_df}
            split_groups = {
                name: set(frame[group_col].fillna(frame["image_id"]).astype(str))
                for name, frame in splits.items()
            }
            if split_groups["train"] & split_groups["val"] or split_groups["train"] & split_groups["test"] or split_groups["val"] & split_groups["test"]:
                raise RuntimeError(f"Group leakage detected for split key '{group_col}'")
            manifests = {}

            for split_name, split_df in splits.items():
                base_dir = self._prepare_split_dir(split_name)
                records = []

                for _, row in split_df.iterrows():
                    image_id = str(row["image_id"])
                    label = str(row["dx"])
                    src_path = self._find_image_path(image_id)

                    dst_dir = base_dir / label
                    dst_path = dst_dir / f"{image_id}.jpg"
                    self._save_image(src_path, dst_path, self.config.processed_image_size)

                    record = {**row.to_dict(), "image_path": str(dst_path)}
                    records.append(record)

                manifest_df = pd.DataFrame.from_records(records)
                manifest_path = base_dir / "manifest.csv"
                manifest_df.to_csv(manifest_path, index=False)
                manifests[split_name] = str(manifest_path)

                logger.info(
                    "Wrote split",
                    split=split_name,
                    base_dir=str(base_dir),
                    manifest=str(manifest_path),
                    num_images=len(records),
                )

            split_counts = {
                "train": len(train_df),
                "val": len(val_df),
                "test": len(test_df),
            }

            # Export augmentation/normalization config for downstream training
            transforms_config = {
                "image_size": list(self.config.processed_image_size),
                "normalization": {
                    "type": "imagenet",
                    "mean": IMAGENET_MEAN,
                    "std": IMAGENET_STD,
                },
                "augmentation_by_split": {
                    "train": self.TRAIN_AUGMENTATION_CONFIG,
                    "val": self.VAL_TEST_AUGMENTATION_CONFIG,
                    "test": self.VAL_TEST_AUGMENTATION_CONFIG,
                },
                "class_labels": sorted(df["dx"].unique().tolist()),
                "split_group_key": group_col,
                "split_seed": self.config.random_seed,
            }

            transforms_config_path = Path(self.config.root_dir) / "transforms_config.json"
            with transforms_config_path.open("w", encoding="utf-8") as f:
                json.dump(transforms_config, f, indent=4, ensure_ascii=False)

            logger.info(
                "Exported transforms config",
                config_file=str(transforms_config_path),
                augmentation_enabled_train=True,
                augmentation_enabled_val_test=False,
            )

            if mlflow is not None:
                log_params(
                    mlflow,
                    {
                        "processed_image_size": list(self.config.processed_image_size),
                        "train_ratio": self.config.train_ratio,
                        "val_ratio": self.config.val_ratio,
                        "random_seed": self.config.random_seed,
                    },
                )
                log_metrics(
                    mlflow,
                    {
                        "train_rows": float(split_counts["train"]),
                        "val_rows": float(split_counts["val"]),
                        "test_rows": float(split_counts["test"]),
                    },
                )
                log_artifacts(
                    mlflow,
                    [
                        str(transforms_config_path),
                        manifests["train"],
                        manifests["val"],
                        manifests["test"],
                    ],
                )

            return DataTransformationArtifact(
                train_dir=str(self._prepare_split_dir("train")),
                val_dir=str(self._prepare_split_dir("val")),
                test_dir=str(self._prepare_split_dir("test")),
                train_manifest_path=manifests["train"],
                val_manifest_path=manifests["val"],
                test_manifest_path=manifests["test"],
                message="HAM10000 data transformation completed.",
            )
