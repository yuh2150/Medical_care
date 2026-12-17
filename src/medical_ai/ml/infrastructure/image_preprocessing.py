"""Shared SCIN preprocessing for training, calibration, ONNX and Grad-CAM."""

import json

from torchvision import transforms

NORMALIZATION = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
PREPROCESSING_VERSION = "scin-rgb224-v1"


def preprocessing_hash(metadata: dict) -> str:
    from hashlib import sha256

    return sha256(
        json.dumps(
            {k: metadata[k] for k in ("architecture", "image_size", "normalization", "class_labels")}, sort_keys=True
        ).encode()
    ).hexdigest()


def transform(augment: bool = False, *, rotation: float = 15, color_jitter: float = 1.0):
    if not 0 <= rotation <= 180 or not 0 <= color_jitter <= 2:
        raise ValueError("Invalid training augmentation strength")
    operations = [transforms.Resize((224, 224))]
    if augment:
        operations += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(rotation),
            transforms.ColorJitter(
                brightness=0.1 * color_jitter, contrast=0.1 * color_jitter, saturation=0.05 * color_jitter
            ),
        ]
    return transforms.Compose([*operations, transforms.ToTensor(), transforms.Normalize(**NORMALIZATION)])
