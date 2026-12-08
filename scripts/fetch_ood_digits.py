"""Retain licensed real, writer-disjoint OOD digit cohorts; not clinical OOD validation."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from hashlib import sha256
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image


def main() -> None:
    output = Path("artifacts/skin_v2/ood_digits")
    output.mkdir(parents=True, exist_ok=True)
    records, seen = [], set()
    for split, filename in (("val", "optdigits.tra"), ("test", "optdigits.tes")):
        url = f"https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits/{filename}"
        response = requests.get(url, timeout=(10, 60))
        response.raise_for_status()
        (output / filename).write_bytes(response.content)
        frame = pd.read_csv(StringIO(response.text), header=None)
        count = 0
        for label, part in frame.groupby(64):
            for index, row in part.sample(frac=1, random_state=42).iterrows():
                pixels = np.uint8(np.asarray(row[:64], dtype=float).reshape(8, 8) * 255 / 16)
                digest = sha256(pixels.tobytes()).hexdigest()
                if digest in seen:
                    continue
                seen.add(digest)
                path = output / split / f"digit-{label}-{index}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(pixels).convert("RGB").save(path)
                records.append(
                    {
                        "split": split,
                        "row": int(index),
                        "source": url,
                        "label": int(label),
                        "path": str(path),
                        "pixels_sha256": digest,
                        "file_sha256": sha256(path.read_bytes()).hexdigest(),
                        "source_sha256": sha256(response.content).hexdigest(),
                    }
                )
                count += 1
                if sum(r["split"] == split and r["label"] == int(label) for r in records) >= 30:
                    break
        print(f"{split}: {count} real OOD digit images", flush=True)
    manifest = {
        "schema_version": 1,
        "source": "UCI Optical Recognition of Handwritten Digits",
        "doi": "https://doi.org/10.24432/C50P49",
        "license": "CC-BY-4.0",
        "license_source": "https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits",
        "attribution": "E. Alpaydin and C. Kaynak (1998), UCI ML Repository",
        "retrieved_at": datetime.now(UTC).isoformat(),
        "scope": "non-dermatology handwritten-digit images only",
        "writer_disjoint_source_splits": True,
        "cross_split_pixel_overlap": 0,
        "clinical_ood_validated": False,
        "records": records,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
