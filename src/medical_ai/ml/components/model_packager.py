"""MLflow adapter for the SCIN model; publishing never grants clinical qualification."""

from pathlib import Path

import pandas as pd
import torch

from medical_ai.ml.skin.pipeline import export_onnx


class ScinPyFuncModel:
    def predict(self, context, model_input):
        if not isinstance(model_input, pd.DataFrame):
            raise TypeError("model_input must be a pandas DataFrame with image_path column")
        if "image_path" not in model_input:
            raise ValueError("model_input must include image_path column")
        rows = []
        self.model.eval()
        with torch.inference_mode():
            for path in model_input.image_path:
                with self._image_loader.open(path) as image:
                    tensor = self.transforms(image.convert("RGB")).unsqueeze(0)
                logits = self.model(tensor)
                probabilities = torch.softmax(logits, 1)[0].tolist()
                index = max(range(len(probabilities)), key=probabilities.__getitem__)
                rows.append(
                    {
                        "pred_label": self.class_labels[index],
                        "pred_confidence": probabilities[index],
                        "status": "ABSTAINED",
                        "calibration_status": "CALIBRATION_UNAVAILABLE",
                        **{"prob_" + label: p for label, p in zip(self.class_labels, probabilities, strict=True)},
                    }
                )
        return pd.DataFrame(rows)


class ModelPackager:
    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)

    def initiate_model_packaging(self):
        return export_onnx(self.model_dir)
