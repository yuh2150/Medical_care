"""Independently defined timm model; no upstream application code is imported."""

import torch
from torch import nn

ARCHITECTURES = ("efficientnet_b0", "mobilenetv3_large_100", "resnet18")


class SkinCNN(nn.Module):
    def __init__(
        self,
        num_classes: int,
        *,
        pretrained: bool = False,
        architecture: str = "efficientnet_b0",
        binary_head: bool = False,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        import timm

        if architecture not in ARCHITECTURES:
            raise ValueError("Unsupported skin CNN architecture")
        if not 0 <= dropout < 1:
            raise ValueError("Classifier dropout must be in [0, 1)")
        self.architecture = architecture
        self.backbone = timm.create_model(architecture, pretrained=pretrained, num_classes=0, global_pool="avg")
        # MobileNet's pooled convolutional head expands num_features to head_hidden_size.
        features = getattr(self.backbone, "head_hidden_size", self.backbone.num_features)
        self.head = nn.Sequential(nn.Linear(features, 512), nn.ReLU(), nn.Dropout(dropout), nn.Linear(512, num_classes))
        self.binary_head = nn.Linear(features, 1) if binary_head else None

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(pixel_values))

    def forward_tasks(self, images):
        features = self.backbone(images)
        return self.head(features), self.binary_head(features).squeeze(1) if self.binary_head is not None else None

    @property
    def gradcam_layer(self):
        if self.architecture == "resnet18":
            return self.backbone.layer4[-1]
        if self.architecture == "mobilenetv3_large_100":
            return self.backbone.blocks[-1]
        return self.backbone.conv_head


class EfficientNetSkin(SkinCNN):
    """Retain the existing SCIN checkpoint layout and import contract."""
