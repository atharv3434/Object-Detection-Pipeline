"""PyTorch Dataset for box-annotated detection data.

Images are kept at their original resolution and boxes in original-image
coordinates — torchvision's detection models (via their internal
GeneralizedRCNNTransform) handle resizing and box rescaling themselves during
both training and inference, so we deliberately don't resize here.
"""
from __future__ import annotations

import random
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as F

from detection_pipeline.config import AugmentationConfig, DataConfig


class DetectionDataset(Dataset):
    def __init__(
        self,
        annotations_df: pd.DataFrame,
        image_ids: list[str],
        image_dir: str | Path,
        data_cfg: DataConfig,
        augment: bool = False,
        aug_cfg: AugmentationConfig | None = None,
    ):
        self.image_ids = image_ids
        self.image_dir = Path(image_dir)
        self.data_cfg = data_cfg
        self.augment = augment
        self.aug_cfg = aug_cfg or AugmentationConfig()

        # Group once up front so __getitem__ is O(1) instead of filtering the
        # full dataframe on every access.
        self.boxes_by_image = {
            image_id: group[["xmin", "ymin", "xmax", "ymax", data_cfg.class_id_column]].to_numpy()
            for image_id, group in annotations_df.groupby(data_cfg.image_id_column)
        }

    def __len__(self) -> int:
        return len(self.image_ids)

    def _resolve_path(self, image_id: str) -> Path:
        direct = self.image_dir / str(image_id)
        if direct.exists():
            return direct
        for ext in (".jpg", ".jpeg", ".png"):
            candidate = self.image_dir / f"{image_id}{ext}"
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"Could not find image for id '{image_id}' in {self.image_dir}")

    def __getitem__(self, idx: int):
        image_id = self.image_ids[idx]
        path = self._resolve_path(image_id)
        image = Image.open(path).convert("RGB")

        boxes_arr = self.boxes_by_image.get(image_id)
        if boxes_arr is None or len(boxes_arr) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor(boxes_arr[:, :4], dtype=torch.float32)
            labels = torch.tensor(boxes_arr[:, 4], dtype=torch.int64)

        if self.augment and random.random() < self.aug_cfg.horizontal_flip_p:
            width = image.width
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            if len(boxes) > 0:
                new_xmin = width - boxes[:, 2]
                new_xmax = width - boxes[:, 0]
                boxes[:, 0] = new_xmin
                boxes[:, 2] = new_xmax

        image_tensor = F.to_tensor(image)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": image_id,
        }
        return image_tensor, target


def collate_fn(batch):
    """Detection batches have variable numbers of boxes per image, so we can't
    stack targets into a single tensor — just return the list of (image, target) pairs."""
    images = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    return images, targets


class InferenceDetectionDataset(Dataset):
    """Dataset for inference: no annotations, just images + their ids."""

    def __init__(self, image_ids: list[str], image_dir: str | Path):
        self.image_ids = image_ids
        self.image_dir = Path(image_dir)

    def __len__(self) -> int:
        return len(self.image_ids)

    def _resolve_path(self, image_id: str) -> Path:
        direct = self.image_dir / str(image_id)
        if direct.exists():
            return direct
        for ext in (".jpg", ".jpeg", ".png"):
            candidate = self.image_dir / f"{image_id}{ext}"
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"Could not find image for id '{image_id}' in {self.image_dir}")

    def __getitem__(self, idx: int):
        image_id = self.image_ids[idx]
        path = self._resolve_path(image_id)
        image = Image.open(path).convert("RGB")
        return F.to_tensor(image), image_id


def test_collate_fn(batch):
    images = [item[0] for item in batch]
    image_ids = [item[1] for item in batch]
    return images, image_ids
