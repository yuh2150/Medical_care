from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

from medical_ai.ml.skin.data import file_sha256, save
from medical_ai.ml.skin.pipeline import train


@pytest.fixture(scope="module")
def candidate(tmp_path_factory):
    root = tmp_path_factory.mktemp("scin-contract")
    dataset = root / "dataset"
    dataset.mkdir()
    rows = []
    rng = np.random.default_rng(42)
    for label in ["ECZEMA", "URTICARIA"]:
        for i in range(12):
            split = "test" if i == 0 else "calibration" if i == 1 else "val" if i < 4 else "train"
            for view in range(2):
                path = root / f"{label}-{i}-{view}.png"
                Image.fromarray(rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)).save(path)
                rows.append(
                    {
                        "case_id": f"{label}-{i}",
                        "group_id": f"{label}-{i}",
                        "label": label,
                        "split": split,
                        "image_path": str(path),
                        "image_sha256": file_sha256(path),
                        "pixel_sha256": f"{label}-{i}-{view}",
                        "near_group": f"{label}-{i}",
                    }
                )
    frame = pd.DataFrame(rows)
    frame.to_csv(dataset / "manifest.csv", index=False)
    save(
        dataset / "validation.json",
        {
            "status": "VALIDATED",
            "dataset": "SYNTHETIC_CONTRACT_FIXTURE",
            "classes": ["ECZEMA", "URTICARIA"],
            "images": len(frame),
            "minimum_cases": 10,
            "max_cases": 12,
            "manifest_sha256": file_sha256(dataset / "manifest.csv"),
        },
    )
    config = yaml.safe_load(Path("configs/skin_scin.yaml").read_text())
    config["training"].update(pretrained=False, smoke_steps=1, cpu_threads=2)
    model = root / "model"
    receipt = train(dataset, model, config, smoke=True)
    return dataset, model, config, receipt
