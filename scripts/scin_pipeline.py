"""Explicit historical SCIN command; the primary CLI defaults to SKIN22."""

import sys

from medical_ai.ml.skin.cli import main

if __name__ == "__main__":
    if "--config" not in sys.argv:
        sys.argv[1:1] = ["--config", "configs/skin_scin.yaml"]
    main()
