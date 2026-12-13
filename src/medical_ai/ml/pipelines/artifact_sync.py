from __future__ import annotations

import shutil
from pathlib import Path

from medical_ai.ml.config.artifacts import get_local_artifacts_root
from medical_ai.platform.observability.pipeline_logging import logger
from medical_ai.platform.storage.s3_artifacts import get_s3_store_from_env


def sync_artifacts_to_s3(*, local_root: Path | None = None, cleanup: bool = False) -> bool:
    """Upload the entire local artifacts root to S3/MinIO.

    Returns True when sync occurred, False when S3 store is not configured.
    """
    store = get_s3_store_from_env()
    if store is None:
        logger.warning("S3/MinIO artifact store is not configured. Skipping artifact sync.")
        return False

    root = Path(local_root) if local_root is not None else get_local_artifacts_root()
    root = root.resolve()

    logger.info(f"Artifact sync root: {root}")

    if not root.exists():
        logger.warning(f"Artifact sync skipped because local root does not exist: {root}")
        return False

    files = [p for p in root.rglob("*") if p.is_file()]
    logger.info(f"Found {len(files)} files under artifact root before sync.")

    for p in files[:20]:
        logger.info(f"Artifact file: {p}")

    if len(files) > 20:
        logger.info(f"... and {len(files) - 20} more files")

    store.upload_dir(root, key_prefix="artifacts/")
    logger.info("Artifact sync to S3/MinIO completed successfully.")

    if cleanup and root.exists():
        shutil.rmtree(root, ignore_errors=True)
        logger.info(f"Cleaned up local artifact root: {root}")

    return True