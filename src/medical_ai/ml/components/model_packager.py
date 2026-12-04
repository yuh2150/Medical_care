import json
import shutil
from pathlib import Path
from typing import Dict, Optional

import torch
from transformers import ViTForImageClassification

from src.entity.artifact_entity import ModelPackagingArtifact
from src.entity.config_entity import ModelPackagingConfig
from ..mlflow import log_artifacts, log_params, setup_mlflow
from ...platform.observability.logging_config import get_logger
from ...platform.observability.tracing import trace_function
import torch.nn as nn
logger = get_logger(__name__)


class _Ham10000PyFuncModel:
    def __init__(self):
        self.model = None
        self.transforms = None
        self.class_labels = None

    def load_context(self, context):
        import json
        from PIL import Image
        import torch
        from torchvision import transforms
        from transformers import ViTForImageClassification

        self._image_loader = Image
        artifacts = context.artifacts
        with open(artifacts["transforms"], "r", encoding="utf-8") as f:
            cfg = json.load(f)
        with open(artifacts["metadata"], "r", encoding="utf-8") as f:
            meta = json.load(f)

        size = cfg.get("image_size", [224, 224])
        mean = cfg.get("normalization", {}).get("mean", [0.485, 0.456, 0.406])
        std = cfg.get("normalization", {}).get("std", [0.229, 0.224, 0.225])
        self.transforms = transforms.Compose(
            [
                transforms.Resize(size),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
        self.class_labels = meta.get("class_labels", [])
        pretrained_model_name = meta.get("pretrained_model_name")
        if not pretrained_model_name:
            raise ValueError("pretrained_model_name missing from metadata")

        model = ViTForImageClassification.from_pretrained(
            pretrained_model_name,
            num_labels=len(self.class_labels),
            ignore_mismatched_sizes=True,
        )

        state = torch.load(artifacts["weights"], map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.eval()
        self.model = model

    def predict(self, context, model_input):
        import numpy as np
        import pandas as pd
        import torch

        if isinstance(model_input, dict):
            model_input = pd.DataFrame(model_input)
        if not isinstance(model_input, pd.DataFrame):
            raise ValueError("model_input must be a pandas DataFrame with image_path column")
        if "image_path" not in model_input.columns:
            raise ValueError("model_input must include image_path column")

        probs_list = []
        for path in model_input["image_path"].astype(str).tolist():
            with self._image_loader.open(path) as img:
                img = img.convert("RGB")
                tensor = self.transforms(img).unsqueeze(0)
            with torch.inference_mode():
                output = self.model(tensor)
                logits = output.logits if hasattr(output, "logits") else output
                probs = torch.softmax(logits, dim=1).cpu().numpy()
            probs_list.append(probs[0])

        probs_arr = np.stack(probs_list, axis=0)
        result = {
            f"prob_{label}": probs_arr[:, idx]
            for idx, label in enumerate(self.class_labels)
        }
        result["pred_label"] = [
            self.class_labels[idx] for idx in probs_arr.argmax(axis=1)
        ]
        return pd.DataFrame(result)


class ModelPackager:
    def __init__(self, config: ModelPackagingConfig):
        self.config = config
        self.root_dir = self.config.resolve_dir()
        self.metadata_path = self.root_dir / "metadata.json"
        self.torchscript_path = self.root_dir / "model.ts.pt"
        self.onnx_path = self.root_dir / "model.onnx"
        self.mlflow_model_path = self.root_dir / "mlflow_model"
        self.weights_path = self.root_dir / "weights.pt"
        self.transforms_path = self.root_dir / "transforms_config.json"

    @staticmethod
    def _load_transforms(path: str) -> Dict:
        path_obj = Path(path)
        if not path_obj.exists():
            return {}
        with path_obj.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _resolve_num_classes(self, cfg: Dict) -> int:
        labels = cfg.get("class_labels") or []
        return len(labels) if labels else self.config.num_classes

    def _build_model(self, num_classes: int):
        return ViTForImageClassification.from_pretrained(
            self.config.pretrained_model_name,
            num_labels=num_classes,
            ignore_mismatched_sizes=True,
        )

    def _export_torchscript(self, model: nn.Module, image_size: int) -> Optional[str]:
        if not self.config.export_torchscript:
            return None
        model.eval()
        example = torch.randn(1, 3, image_size, image_size)
        traced = torch.jit.trace(model, example)
        traced.save(str(self.torchscript_path))
        return str(self.torchscript_path)

    def _export_onnx(self, model: nn.Module, image_size: int) -> Optional[str]:
        if not self.config.export_onnx:
            return None
        try:
            import onnx  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            logger.warning("onnx_export_skipped", error=str(exc))
            return None

        model.eval()
        example = torch.randn(1, 3, image_size, image_size)
        torch.onnx.export(
            model,
            example,
            str(self.onnx_path),
            opset_version=self.config.onnx_opset,
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        )
        return str(self.onnx_path)

    def _export_mlflow(self, transforms_cfg: Dict) -> Optional[str]:
        if not self.config.export_mlflow_pyfunc:
            return None

        mlflow = setup_mlflow(
            tracking_uri=self.config.mlflow_tracking_uri,
            experiment_name=self.config.mlflow_experiment_name,
            tags=self.config.mlflow_tags,
        )
        if mlflow is None:
            raise RuntimeError("MLflow is not available for packaging.")

        active_run = mlflow.active_run()
        if active_run is None:
            mlflow.start_run(run_name=self.config.mlflow_run_name or "model-packaging")
        else:
            mlflow.start_run(run_name=self.config.mlflow_run_name or "model-packaging", nested=True)

        try:
            meta = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            log_params(
                mlflow,
                {
                    "model_name": self.config.model_name,
                    "num_classes": meta.get("num_classes"),
                    "export_torchscript": self.config.export_torchscript,
                    "export_onnx": self.config.export_onnx,
                },
            )

            artifacts = {
                "weights": str(self.weights_path),
                "transforms": str(self.transforms_path),
                "metadata": str(self.metadata_path),
            }

            import pandas as pd
            from mlflow.models import infer_signature

            input_example = pd.DataFrame({"image_path": ["/path/to/image.jpg"]})
            signature = infer_signature(input_example, pd.DataFrame({"pred_label": ["nv"]}))

            mlflow.pyfunc.log_model(
                artifact_path="pyfunc_model",
                python_model=_Ham10000PyFuncModel(),
                artifacts=artifacts,
                signature=signature,
                input_example=input_example,
            )
            model_uri = f"runs:/{mlflow.active_run().info.run_id}/pyfunc_model"
            log_artifacts(mlflow, [str(self.metadata_path)])
        finally:
            mlflow.end_run()

        self.mlflow_model_path.mkdir(parents=True, exist_ok=True)
        self.mlflow_model_path.joinpath("model_uri.txt").write_text(model_uri, encoding="utf-8")
        return str(self.mlflow_model_path)

    def _export_bentoml(self, model: nn.Module) -> Optional[str]:
        if not self.config.export_bentoml:
            return None
        try:
            import bentoml
        except Exception as exc:  # noqa: BLE001
            logger.warning("bentoml_export_skipped", error=str(exc))
            return None

        tag = bentoml.pytorch.save_model(
            self.config.model_name,
            model,
            metadata={"model_name": self.config.model_name},
        )
        return str(tag)

    @trace_function("run_model_packaging", attributes={"component": "model_packager"})
    def initiate_model_packaging(self) -> ModelPackagingArtifact:
        transforms_cfg = self._load_transforms(self.config.transforms_config_path)
        class_labels = transforms_cfg.get("class_labels", [])
        image_size = transforms_cfg.get("image_size", [224, 224])[0]
        num_classes = self._resolve_num_classes(transforms_cfg)

        model = self._build_model(num_classes)
        state = torch.load(self.config.model_checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)

        shutil.copy2(self.config.model_checkpoint_path, self.weights_path)
        shutil.copy2(self.config.transforms_config_path, self.transforms_path)

        metadata = {
            "model_name": self.config.model_name,
            "num_classes": num_classes,
            "class_labels": class_labels,
            "image_size": image_size,
            "weights_path": str(self.weights_path),
            "transforms_config": str(self.transforms_path),
            "pretrained_model_name": self.config.pretrained_model_name,
            "preprocessing_version": "transforms-config-v1",
        }
        self.metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        requirements_path = self.root_dir / "requirements.txt"
        requirements_path.write_text(
            "\n".join(
                [
                    "torch",
                    "torchvision",
                    "transformers",
                    "pillow",
                    "pandas",
                    "numpy",
                    "mlflow",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        torchscript_path = self._export_torchscript(model, image_size)
        onnx_path = self._export_onnx(model, image_size)
        mlflow_path = self._export_mlflow(transforms_cfg) if self.config.export_mlflow_pyfunc else None
        bento_tag = self._export_bentoml(model) if self.config.export_bentoml else None

        return ModelPackagingArtifact(
            package_dir=str(self.root_dir),
            metadata_path=str(self.metadata_path),
            torchscript_path=torchscript_path,
            onnx_path=onnx_path,
            mlflow_model_path=mlflow_path,
            bentoml_tag=bento_tag,
            message="Model packaging completed.",
        )
