from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from scripts.evaluate_skin_v2 import logits_for
from scripts.validate_skin_v2 import cross_overlap, near_pairs


def test_near_pairs_matches_brute_force_across_splits():
    rng = np.random.default_rng(42)
    hashes = [int(x) for x in rng.integers(0, 2**63, size=40)]
    hashes += [hashes[0], hashes[0] ^ 3, hashes[0] ^ 7, hashes[1] ^ (1 << 48) ^ (1 << 16)]
    splits = ["train"] * 40 + ["val", "test", "test", "val"]
    expected = [(a, b, (hashes[a] ^ hashes[b]).bit_count())
                for b in range(len(hashes)) for a in range(b)
                if splits[a] != splits[b] and (hashes[a] ^ hashes[b]).bit_count() <= 2]
    assert near_pairs(hashes, splits) == expected


def test_cross_overlap_detects_pixels_even_when_ids_differ():
    frame = pd.DataFrame({"split": ["train", "val", "test"], "pixel": ["a", "b", "a"]})
    assert cross_overlap(frame, "pixel") == {"train_val": 0, "train_test": 1, "val_test": 0}


def test_fresh_logits_cpu_preserves_order_and_disables_grad(tmp_path):
    paths = []
    for value in (10, 20, 30):
        path = tmp_path / f"{value}.png"
        Image.new("RGB", (4, 4), (value, value, value)).save(path)
        paths.append(str(path))

    class Model:
        def __call__(self, *, pixel_values):
            assert not torch.is_grad_enabled()
            assert pixel_values.device.type == "cpu"
            return SimpleNamespace(logits=pixel_values.mean(dim=(1, 2, 3)).unsqueeze(1))

    def transform(image):
        return torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float()

    progress = []
    result = logits_for(Model(), paths, transform, device="cpu", batch_size=2,
                        progress=lambda done, total: progress.append((done, total)))
    np.testing.assert_array_equal(result[:, 0], [10, 20, 30])
    assert progress == [(2, 3), (3, 3)]
    with pytest.raises(ValueError):
        logits_for(Model(), paths, transform, device="cpu", batch_size=0)
