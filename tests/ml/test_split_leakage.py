from __future__ import annotations

import pandas as pd

from medical_ai.ml.components.data_transformation import DataTransformation


def test_group_split_keeps_a_lesion_in_only_one_split():
    frame = pd.DataFrame(
        {
            "image_id": ["a1", "a2", "b1", "b2", "c1", "c2", "d1", "d2", "e1", "e2"],
            "lesion_id": ["a", "a", "b", "b", "c", "c", "d", "d", "e", "e"],
            "dx": ["nv", "nv", "nv", "nv", "mel", "mel", "mel", "mel", "mel", "mel"],
        }
    )
    train, val, test = DataTransformation._stratified_group_split(
        frame, label_col="dx", group_col="lesion_id", train_ratio=0.5, val_ratio=0.25, seed=7
    )
    groups = [set(split["lesion_id"]) for split in (train, val, test)]
    assert not groups[0] & groups[1]
    assert not groups[0] & groups[2]
    assert not groups[1] & groups[2]
