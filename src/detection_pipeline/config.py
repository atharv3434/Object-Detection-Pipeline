"""Configuration loading for the object detection pipeline."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)


@dataclass
class DataConfig:
    train_csv: str
    test_csv: str
    train_image_dir: str
    test_image_dir: str
    image_id_column: str = "image_id"
    class_id_column: str = "class_id"
    num_classes: int = 3
    val_split: float = 0.2
    random_state: int = 42


@dataclass
class ModelConfig:
    backbone: str = "resnet50_fpn"
    pretrained: bool = True
    trainable_backbone_layers: int = 3
    min_size: int = 800   # shorter side is resized to this internally (torchvision COCO default)
    max_size: int = 1333  # longer side is capped at this internally


@dataclass
class TrainingConfig:
    epochs: int = 10
    batch_size: int = 4
    num_workers: int = 1
    lr: float = 0.005
    momentum: float = 0.9
    weight_decay: float = 5e-4
    scheduler: str = "step"
    step_size: int = 3
    gamma: float = 0.1
    early_stopping_patience: int = 5
    device: str = "auto"


@dataclass
class AugmentationConfig:
    horizontal_flip_p: float = 0.5


@dataclass
class InferenceConfig:
    score_threshold: float = 0.5
    checkpoint_path: str = "checkpoints/best_model.pt"


@dataclass
class OutputConfig:
    checkpoint_dir: str = "checkpoints"
    metrics_path: str = "checkpoints/metrics.json"
    submission_path: str = "submissions/submission.csv"


@dataclass
class PipelineConfig:
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    augmentation: AugmentationConfig
    inference: InferenceConfig
    output: OutputConfig
    log_level: str = "INFO"

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PipelineConfig":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path, "r") as f:
            raw = yaml.safe_load(f)

        return cls(
            data=DataConfig(**raw.get("data", {})),
            model=ModelConfig(**raw.get("model", {})),
            training=TrainingConfig(**raw.get("training", {})),
            augmentation=AugmentationConfig(**raw.get("augmentation", {})),
            inference=InferenceConfig(**raw.get("inference", {})),
            output=OutputConfig(**raw.get("output", {})),
            log_level=raw.get("logging", {}).get("level", "INFO"),
        )


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
