from __future__ import annotations

import shutil
from pathlib import Path
from typing import Optional

from .artifact_store import get_s3_store_from_env
from .artifacts_root import get_local_artifacts_root


def sync_artifacts_to_s3(*, local_root: Optional[Path] = None, cleanup: bool = False) -> bool:
    """Upload the entire local artifacts root to S3/MinIO.

    Returns True when sync occurred, False when S3 store is not configured.
    """

    store = get_s3_store_from_env()
    if store is None:
        return False

    root = Path(local_root) if local_root is not None else get_local_artifacts_root()
    root = root.resolve()

    store.upload_dir(root, key_prefix="")

    if cleanup and root.exists():
        shutil.rmtree(root, ignore_errors=True)

    return True
