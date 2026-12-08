from __future__ import annotations

import pandas as pd
import pytest

from medical_ai.ml.reliability.splits import lesion_partitions


def source():
    return pd.DataFrame(
        [
            {"image_id": f"{label}-{i}-{j}", "lesion_id": f"{label}-{i}", "dx": label}
            for label in ("nv", "mel")
            for i in range(20)
            for j in range(2)
        ]
    )


def test_complete_reproducible_disjoint_lesion_partitions():
    first = lesion_partitions(source())
    second = lesion_partitions(source().sample(frac=1, random_state=17))
    for name in first:
        assert first[name].equals(second[name])
        assert set(first[name].dx) == {"nv", "mel"}
    assert sum(map(len, first.values())) == len(source())
    assert not set(first["train"].lesion_id) & set(first["test"].lesion_id)


@pytest.mark.parametrize("problem", ["missing", "conflicting", "duplicate", "hash_overlap"])
def test_reject_unverifiable_or_leaking_source(problem):
    frame = source()
    if problem == "missing":
        frame.loc[0, "lesion_id"] = None
    elif problem == "conflicting":
        frame.loc[0, "dx"] = "mel"
    elif problem == "duplicate":
        frame.loc[0, "image_id"] = frame.loc[1, "image_id"]
    else:
        frame["image_sha256"] = "a" * 64
    with pytest.raises(ValueError):
        lesion_partitions(frame)
