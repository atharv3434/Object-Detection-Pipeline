"""Training and mAP-based validation loop for the detection pipeline."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from torchmetrics.detection.mean_ap import MeanAveragePrecision

from detection_pipeline.config import PipelineConfig
from detection_pipeline.data.dataset import DetectionDataset, collate_fn
from detection_pipeline.data.loader import load_annotations, split_train_val
from detection_pipeline.models.factory import build_model
from detection_pipeline.utils.common import (
    EarlyStopping,
    resolve_device,
    save_checkpoint,
    save_metrics,
    set_seed,
)

logger = logging.getLogger(__name__)


def _build_optimizer(model: torch.nn.Module, config: PipelineConfig) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.SGD(
        params, lr=config.training.lr, momentum=config.training.momentum,
        weight_decay=config.training.weight_decay,
    )


def _build_scheduler(optimizer: torch.optim.Optimizer, config: PipelineConfig):
    if config.training.scheduler == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=config.training.step_size, gamma=config.training.gamma
        )
    return None


def _train_one_epoch(model, loader: DataLoader, optimizer, device: torch.device) -> float:
    model.train()
    total_loss = 0.0
    n_batches = 0

    for images, targets in loader:
        images = [img.to(device) for img in images]
        targets = [{"boxes": t["boxes"].to(device), "labels": t["labels"].to(device)} for t in targets]

        loss_dict = model(images, targets)
        loss = sum(loss_dict.values())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def _evaluate_map(model, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    metric = MeanAveragePrecision()

    for images, targets in loader:
        images = [img.to(device) for img in images]
        predictions = model(images)

        preds_cpu = [
            {"boxes": p["boxes"].cpu(), "scores": p["scores"].cpu(), "labels": p["labels"].cpu()}
            for p in predictions
        ]
        targets_cpu = [{"boxes": t["boxes"].cpu(), "labels": t["labels"].cpu()} for t in targets]
        metric.update(preds_cpu, targets_cpu)

    result = metric.compute()
    return {
        "map": float(result["map"]),
        "map_50": float(result["map_50"]),
        "map_75": float(result["map_75"]),
    }


def train_and_evaluate(config: PipelineConfig) -> dict[str, Any]:
    """Train Faster R-CNN and evaluate mAP on a held-out image-level validation split."""
    set_seed(config.data.random_state)
    device = resolve_device(config.training.device)
    logger.info(f"Using device: {device}")

    annotations_df = load_annotations(config.data)
    train_ids, val_ids = split_train_val(annotations_df, config.data)

    train_ds = DetectionDataset(
        annotations_df, train_ids, config.data.train_image_dir, config.data,
        augment=True, aug_cfg=config.augmentation,
    )
    val_ds = DetectionDataset(
        annotations_df, val_ids, config.data.train_image_dir, config.data, augment=False,
    )

    train_loader = DataLoader(
        train_ds, batch_size=config.training.batch_size, shuffle=True,
        num_workers=config.training.num_workers, collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds, batch_size=config.training.batch_size, shuffle=False,
        num_workers=config.training.num_workers, collate_fn=collate_fn,
    )

    model = build_model(config.model, config.data.num_classes).to(device)
    optimizer = _build_optimizer(model, config)
    scheduler = _build_scheduler(optimizer, config)
    early_stopping = EarlyStopping(patience=config.training.early_stopping_patience)

    checkpoint_path = Path(config.output.checkpoint_dir) / "best_model.pt"
    history = []
    best_map = 0.0

    for epoch in range(config.training.epochs):
        t0 = time.time()
        train_loss = _train_one_epoch(model, train_loader, optimizer, device)
        val_metrics = _evaluate_map(model, val_loader, device)

        if scheduler is not None:
            scheduler.step()

        elapsed = time.time() - t0
        logger.info(
            f"Epoch {epoch + 1}/{config.training.epochs} | train_loss={train_loss:.4f} | "
            f"mAP={val_metrics['map']:.4f} mAP@50={val_metrics['map_50']:.4f} ({elapsed:.1f}s)"
        )
        history.append({"epoch": epoch + 1, "train_loss": train_loss, **val_metrics})

        is_best = early_stopping.step(val_metrics["map"])
        if is_best:
            best_map = val_metrics["map"]
            save_checkpoint(model, checkpoint_path)

        if early_stopping.should_stop:
            logger.info(f"Early stopping triggered after epoch {epoch + 1}")
            break

    metrics = {
        "best_map": best_map,
        "history": history,
        "backbone": config.model.backbone,
        "num_classes": config.data.num_classes,
        "checkpoint_path": str(checkpoint_path),
    }
    save_metrics(metrics, config.output.metrics_path)
    return metrics
