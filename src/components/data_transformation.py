import os
import random
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import List, Tuple

import pandas as pd
from PIL import Image

from ..entity.artifact_entity import DataIngestionArtifact, DataTransformationArtifact, DataValidationArtifact
from ..entity.config_entity import DataTransformationConfig
from ..observability.logging_config import get_logger
from ..observability.tracing import trace_function

logger = get_logger(__name__)


class DataTransformation:
    """Resize HAM10000 images and create stratified train/val/test splits on disk."""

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
        return pd.read_csv(path)

    @staticmethod
    def _stratified_split(
        df: pd.DataFrame,
        label_col: str,
        train_ratio: float,
        val_ratio: float,
        seed: int,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        rng = random.Random(seed)
        train_idx: List[int] = []
        val_idx: List[int] = []
        test_idx: List[int] = []

        for _, group in df.groupby(label_col):
            indices = list(group.index)
            rng.shuffle(indices)
            n = len(indices)
            n_train = int(n * train_ratio)
            n_val = int(n * val_ratio)
            t_idx = indices[:n_train]
            v_idx = indices[n_train : n_train + n_val]
            u_idx = indices[n_train + n_val :]
            train_idx.extend(t_idx)
            val_idx.extend(v_idx)
            test_idx.extend(u_idx)

        return df.loc[train_idx].copy(), df.loc[val_idx].copy(), df.loc[test_idx].copy()

    def _find_image_path(self, image_id: str) -> str:
        candidates: List[str] = []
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
    def _save_image(src_path: str, dst_path: str, size: Tuple[int, int]):
        with Image.open(src_path) as img:
            img = img.convert("RGB")
            img = img.resize(size)
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(dst_path, format="JPEG", quality=95)

    @trace_function("run_data_transformation", attributes={"component": "data_transformation"})
    def initiate_data_transformation(self) -> DataTransformationArtifact:
        if not self.validation_artifact.is_valid:
            logger.warning(
                "Skipping transformation because validation failed",
                validation_report=self.validation_artifact.report_file_path,
            )

        df = self._load_metadata(self.validation_artifact.metadata_csv_path)

        train_df, val_df, test_df = self._stratified_split(
            df,
            label_col="dx",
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

        return DataTransformationArtifact(
            train_dir=str(self._prepare_split_dir("train")),
            val_dir=str(self._prepare_split_dir("val")),
            test_dir=str(self._prepare_split_dir("test")),
            train_manifest_path=manifests["train"],
            val_manifest_path=manifests["val"],
            test_manifest_path=manifests["test"],
            message="HAM10000 data transformation completed.",
        )
