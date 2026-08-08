"""Faster R-CNN model factory: a pretrained COCO backbone with the classification
head replaced to match this task's number of classes (standard transfer-learning
pattern for detection, just like swapping the final layer for image classification)."""
from __future__ import annotations

import torch.nn as nn
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from detection_pipeline.config import ModelConfig


def build_model(config: ModelConfig, num_classes: int) -> nn.Module:
    """Build a Faster R-CNN model. `num_classes` includes the background class."""
    if config.backbone != "resnet50_fpn":
        raise ValueError(
            f"Unknown backbone '{config.backbone}'. Currently supported: resnet50_fpn"
        )

    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT if config.pretrained else None
    weights_backbone = "DEFAULT" if config.pretrained else None
    model = fasterrcnn_resnet50_fpn(
        weights=weights,
        weights_backbone=weights_backbone,
        trainable_backbone_layers=config.trainable_backbone_layers,
        min_size=config.min_size,
        max_size=config.max_size,
    )

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    return model
