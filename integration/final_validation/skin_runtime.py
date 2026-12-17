"""Loopback-only operator launcher for the existing full AI API, with research weights."""

import argparse
import os
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parents[2]


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=ROOT / ".cache/rag-staging/api.env")
    path = parser.parse_args().env_file
    values = dict(line.split("=", 1) for line in path.read_text(encoding="utf-8").splitlines() if "=" in line)
    values.update(
        {
            "SERVICE_NAME": "medicalcare-skin-research",
            "ENVIRONMENT": "staging",
            "SKIN_MODEL_PROVIDER": "local",
            "SKIN_MODEL_RUNTIME": "onnx",
            "SKIN_MODEL_CHECKPOINT": str(ROOT / "artifacts/skin22/research-b0-5plus45/model.pt"),
            "SKIN_MODEL_METADATA": str(ROOT / "artifacts/skin22/research-b0-5plus45/metadata.json"),
            "SKIN_MODEL_ONNX": str(ROOT / "artifacts/skin22/research-b0-5plus45/model.onnx"),
            "SKIN_CALIBRATION_ARTIFACT": str(ROOT / "artifacts/skin22/research-b0-5plus45/calibration.json"),
            "SKIN_OOD_THRESHOLD_ARTIFACT": str(ROOT / "artifacts/skin22/not-qualified-ood.json"),
            "MODEL_NAME": "skin22-efficientnet-b0-research",
            "MODEL_PRELOAD_ON_STARTUP": "true",
            "DATABASE_INIT_ON_STARTUP": "false",
            "MEDICALCARE_TRAINING_ENABLED": "false",
            "RAG_MEDICAL_QUERY_ENABLED": "false",
            "KG_STORAGE_ENABLED": "false",
            "RAG_OUTBOUND_LLM_POLICY": "blocked",
            "DEV_AUTH_BYPASS": "false",
            "MODEL_RELEASE_OPERATIONS_ENABLED": "false",
            "OTEL_TRACING_ENABLED": "false",
        }
    )
    os.environ.update(values)
    torch.set_num_threads(4)
    uvicorn.run("medical_ai.api.main:app", host="127.0.0.1", port=18808, access_log=False)


if __name__ == "__main__":
    main()
