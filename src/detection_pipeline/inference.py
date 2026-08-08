"""Run inference on the test set and write a Kaggle-style detection submission.

Output format: one row per image, with a `PredictionString` column encoding all
predicted boxes for that image as "label score xmin ymin xmax ymax" quadruples
separated by spaces — the format used by several real Kaggle detection
competitions (e.g. Global Wheat Detection uses this exact shape).
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from detection_pipeline.config import PipelineConfig
from detection_pipeline.data.dataset import InferenceDetectionDataset, test_collate_fn
from detection_pipeline.models.factory import build_model
from detection_pipeline.utils.common import load_checkpoint, resolve_device

logger = logging.getLogger(__name__)


def _format_prediction_string(boxes, scores, labels, score_threshold: float) -> str:
    parts = []
    for box, score, label in zip(boxes, scores, labels):
        if score < score_threshold:
            continue
        xmin, ymin, xmax, ymax = box.tolist()
        parts.append(f"{int(label)} {score:.4f} {xmin:.1f} {ymin:.1f} {xmax:.1f} {ymax:.1f}")
    return " ".join(parts)


@torch.no_grad()
def run_inference(config: PipelineConfig) -> pd.DataFrame:
    device = resolve_device(config.training.device)

    test_df = pd.read_csv(config.data.test_csv)
    image_ids = test_df[config.data.image_id_column].tolist()

    model = build_model(config.model, config.data.num_classes).to(device)
    model = load_checkpoint(model, config.inference.checkpoint_path, device)
    model.eval()

    ds = InferenceDetectionDataset(image_ids, config.data.test_image_dir)
    loader = DataLoader(
        ds, batch_size=config.training.batch_size, shuffle=False,
        num_workers=config.training.num_workers, collate_fn=test_collate_fn,
    )

    rows = []
    for images, batch_ids in loader:
        images = [img.to(device) for img in images]
        predictions = model(images)

        for image_id, pred in zip(batch_ids, predictions):
            pred_string = _format_prediction_string(
                pred["boxes"].cpu(), pred["scores"].cpu(), pred["labels"].cpu(),
                config.inference.score_threshold,
            )
            rows.append({config.data.image_id_column: image_id, "PredictionString": pred_string})

    submission = pd.DataFrame(rows)
    out_path = Path(config.output.submission_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(out_path, index=False)
    logger.info(f"Wrote submission to {out_path} ({len(submission)} rows)")

    return submission
