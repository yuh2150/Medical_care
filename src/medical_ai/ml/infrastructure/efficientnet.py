"""Independently defined timm model; no upstream application code is imported."""

import torch
from torch import nn


class EfficientNetSkin(nn.Module):
    def __init__(self, num_classes: int, *, pretrained: bool = False) -> None:
        super().__init__()
        import timm

        self.backbone = timm.create_model("efficientnet_b0", pretrained=pretrained,
                                          num_classes=0, global_pool="avg")
        self.head = nn.Sequential(nn.Linear(self.backbone.num_features, 512), nn.ReLU(),
                                  nn.Dropout(0.3), nn.Linear(512, num_classes))

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(pixel_values))
