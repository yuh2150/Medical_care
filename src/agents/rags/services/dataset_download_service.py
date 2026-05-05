from __future__ import annotations

from src.agents.rags.infrastructure.adapters.local_dataset_source_adapter import LocalDatasetSourceAdapter


class DatasetDownloadService:
    """Compatibility facade for resolving source documents.

    This class is kept for backward compatibility with previous imports,
    but now delegates to an adapter implementing DatasetSourcePort.
    """

    def __init__(self) -> None:
        self._source = LocalDatasetSourceAdapter()

    def download_dataset(self, dataset_name: str, target_folder: str) -> dict:
        files = self._source.resolve(dataset_name=dataset_name, target_folder=target_folder)
        return {
            "status": "completed",
            "folder_path": target_folder,
            "dataset": dataset_name,
            "total_files": len(files),
            "source_files": files,
        }