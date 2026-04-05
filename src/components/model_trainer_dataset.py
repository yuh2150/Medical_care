from __future__ import annotations

from typing import Dict

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class HAM10000Dataset(Dataset):
    """Reusable dataset class extracted from trainer for smaller module boundaries."""

    def __init__(self, df: pd.DataFrame, label_to_index: Dict[str, int], transform: transforms.Compose):
        self.df = df.reset_index(drop=True)
        self.label_to_index = label_to_index
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        image_path = row["image_path"]
        label = row["label"]
        with Image.open(image_path) as img:
            img = img.convert("RGB")
            image = self.transform(img)
        return image, self.label_to_index[label], idx
