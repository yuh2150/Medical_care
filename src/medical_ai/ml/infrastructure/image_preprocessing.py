"""Shared checkpoint decoding and deterministic evaluation image transforms."""
from torchvision import transforms


def extract_state_dict(checkpoint: object) -> dict:
    if isinstance(checkpoint, dict):
        for key in ["state_dict", "model_state_dict", "model", "model_state", "net", "net_state_dict"]:
            state = checkpoint.get(key)
            if isinstance(state, dict):
                return state
    return checkpoint  # type: ignore[return-value]


def build_evaluation_transforms(cfg: dict) -> transforms.Compose:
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
