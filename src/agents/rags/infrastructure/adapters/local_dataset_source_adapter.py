from __future__ import annotations

import os
from pathlib import Path

from src.agents.rags.domain.exceptions import DatasetSourceError
from src.agents.rags.domain.interfaces import DatasetSourcePort


class LocalDatasetSourceAdapter(DatasetSourcePort):
    """Resolve source files from a local dataset folder."""

    def resolve(self, dataset_name: str, target_folder: str) -> list[str]:
        dataset_root = Path(target_folder)
        dataset_root.mkdir(parents=True, exist_ok=True)

        if not dataset_root.exists() or not dataset_root.is_dir():
            raise DatasetSourceError(f"Dataset folder does not exist: {target_folder}")

        files: list[str] = []
        for path in dataset_root.iterdir():
            if not path.is_file():
                continue
            if path.suffix.lower() not in {".pdf", ".txt", ".md", ".docx"}:
                continue
            files.append(os.fspath(path))

        if not files:
            raise DatasetSourceError(
                f"No supported source documents found for dataset '{dataset_name}' in '{target_folder}'"
            )

        return sorted(files)
