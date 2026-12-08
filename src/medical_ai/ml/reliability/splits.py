"""Strict, reproducible lesion-level partitions; never infer a missing lesion ID."""

from __future__ import annotations

import numpy as np
import pandas as pd


def lesion_partitions(frame: pd.DataFrame, *, seed: int = 42) -> dict[str, pd.DataFrame]:
    required = {"lesion_id", "image_id", "dx"}
    if not required.issubset(frame.columns) or frame[list(required)].isna().any().any():
        raise ValueError("Complete lesion_id, image_id and dx metadata is required")
    if frame.image_id.duplicated().any() or frame.lesion_id.astype(str).str.strip().eq("").any():
        raise ValueError("Duplicate image identity or empty lesion identity")
    if frame.groupby("lesion_id").dx.nunique().max() != 1:
        raise ValueError("Conflicting diagnoses within a lesion")
    rng = np.random.default_rng(seed)
    groups = {name: [] for name in ("train", "val", "test")}
    for _, part in frame.groupby("dx", sort=True):
        lesions = np.array(sorted(part.lesion_id.unique()))
        if len(lesions) < 3:
            raise ValueError("Each class needs at least three independent lesions")
        rng.shuffle(lesions)
        n_val = max(1, int(len(lesions) * 0.1))
        n_test = max(1, int(len(lesions) * 0.1))
        groups["val"].extend(lesions[:n_val])
        groups["test"].extend(lesions[n_val : n_val + n_test])
        groups["train"].extend(lesions[n_val + n_test :])
    result = {
        name: frame.loc[frame.lesion_id.isin(ids)].sort_values("image_id").reset_index(drop=True)
        for name, ids in groups.items()
    }
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        for field in ("lesion_id", "image_id", "image_sha256"):
            if field in frame and set(result[left][field]) & set(result[right][field]):
                raise ValueError(f"Cross-split overlap in {field}")
    if sum(map(len, result.values())) != len(frame):
        raise ValueError("Split coverage mismatch")
    return result
