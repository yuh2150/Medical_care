from __future__ import annotations

from pathlib import Path

from .backend import DeploymentBackend


class FastAPIDeploymentBackend(DeploymentBackend):
    def __init__(self, service_port: int = 8000):
        self.service_port = int(service_port)

    def build_manifest(self, *, model_uri: str, output_dir: Path) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / "fastapi.env"
        path.write_text(
            f"MODEL_URI={model_uri}\nSERVICE_PORT={self.service_port}\n",
            encoding="utf-8",
        )
        return path
