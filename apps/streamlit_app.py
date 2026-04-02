import json
import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Reduce noisy Transformers advisory warnings in app logs.
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

warnings.filterwarnings(
    "ignore",
    message=r"Accessing `__path__` from `\.models\..+\.image_processing.*`\.",
    category=UserWarning,
)

try:
    from transformers import logging as hf_logging

    hf_logging.set_verbosity_error()
except Exception:
    pass

import streamlit as st
import torch
from PIL import Image
from torchvision import transforms
from transformers import ViTForImageClassification

from src.config.configuration import ConfigurationManager


@st.cache_resource
def load_config() -> Dict:
    config = ConfigurationManager().get_model_prediction_config()
    return {
        "model_checkpoint_path": config.model_checkpoint_path,
        "transforms_config_path": config.transforms_config_path,
        "pretrained_model_name": config.pretrained_model_name,
        "top_k": config.top_k,
        "device": config.device,
        "num_classes": config.num_classes,
    }


def load_transforms_cfg(path: str) -> Dict:
    cfg_path = Path(path)
    if cfg_path.exists():
        return json.loads(cfg_path.read_text(encoding="utf-8"))
    return {
        "image_size": [224, 224],
        "normalization": {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "class_labels": [],
    }


def build_transforms(cfg: Dict) -> transforms.Compose:
    size = cfg.get("image_size", [224, 224])
    mean = cfg.get("normalization", {}).get("mean", [0.485, 0.456, 0.406])
    std = cfg.get("normalization", {}).get("std", [0.229, 0.224, 0.225])
    return transforms.Compose(
        [
            transforms.Resize(size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def extract_state_dict(checkpoint: object) -> Dict:
    if isinstance(checkpoint, dict):
        for key in ["state_dict", "model_state_dict", "model", "model_state", "net", "net_state_dict"]:
            state = checkpoint.get(key)
            if isinstance(state, dict):
                return state
    return checkpoint  # type: ignore[return-value]


@st.cache_resource
def load_model_assets() -> Tuple[ViTForImageClassification, transforms.Compose, List[str], torch.device]:
    cfg = load_config()
    transforms_cfg = load_transforms_cfg(cfg["transforms_config_path"])
    class_labels = transforms_cfg.get("class_labels") or [str(i) for i in range(cfg["num_classes"])]
    transform = build_transforms(transforms_cfg)

    device = resolve_device(cfg["device"])
    model = ViTForImageClassification.from_pretrained(
        cfg["pretrained_model_name"],
        num_labels=len(class_labels),
        ignore_mismatched_sizes=True,
    )
    checkpoint = torch.load(cfg["model_checkpoint_path"], map_location=device)
    state_dict = extract_state_dict(checkpoint)
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()

    return model, transform, class_labels, device


def predict_image(image: Image.Image, top_k: int) -> List[Tuple[str, float]]:
    model, transform, class_labels, device = load_model_assets()
    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(tensor)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs
        probs = torch.softmax(logits, dim=1).cpu()

    top_scores, top_indices = torch.topk(probs, k=min(top_k, probs.shape[1]), dim=1)
    results = []
    for score, idx in zip(top_scores[0].tolist(), top_indices[0].tolist()):
        results.append((class_labels[int(idx)], float(score)))
    return results


st.set_page_config(page_title="MedicalCare - Skin Lesion Classifier", layout="centered")

st.title("Skin Lesion Classifier")
st.caption("Upload an image to get top-k predictions from the ViT model.")

cfg = load_config()

top_k = st.slider(
    "Top-k predictions",
    min_value=1,
    max_value=int(cfg["num_classes"]),
    value=int(cfg["top_k"]),
)

uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    image = Image.open(uploaded)
    st.image(image, caption="Uploaded image", use_container_width=True)

    if st.button("Run prediction"):
        with st.spinner("Running inference..."):
            results = predict_image(image, top_k=top_k)
        st.subheader("Predictions")
        for label, score in results:
            st.write(f"{label}: {score:.4f}")

st.markdown("---")
st.caption("Model: ViTForImageClassification (HAM10000)")
