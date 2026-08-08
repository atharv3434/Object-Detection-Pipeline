"""Load box-annotation CSVs and split into train/val by image (never by box, to
avoid the same image's boxes leaking across the split)."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from detection_pipeline.config import DataConfig

logger = logging.getLogger(__name__)


def load_annotations(config: DataConfig) -> pd.DataFrame:
    """Load the box-annotation CSV: one row per box, columns image_id/xmin/ymin/xmax/ymax/class_id."""
    df = pd.read_csv(config.train_csv)
    required = [config.image_id_column, "xmin", "ymin", "xmax", "ymax", config.class_id_column]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required column(s) {missing} in {config.train_csv}. "
            f"Available columns: {list(df.columns)}"
        )

    invalid = df[(df["xmax"] <= df["xmin"]) | (df["ymax"] <= df["ymin"])]
    if len(invalid) > 0:
        logger.warning(f"Dropping {len(invalid)} rows with degenerate boxes (xmax<=xmin or ymax<=ymin)")
        df = df[~df.index.isin(invalid.index)]

    logger.info(
        f"Loaded {len(df)} boxes across {df[config.image_id_column].nunique()} images "
        f"from {config.train_csv}"
    )
    return df


def split_train_val(df: pd.DataFrame, config: DataConfig) -> tuple[list[str], list[str]]:
    """Split unique image ids into train/val sets (box-level rows for the same image
    always stay together)."""
    image_ids = df[config.image_id_column].unique().tolist()
    rng = np.random.default_rng(config.random_state)
    rng.shuffle(image_ids)

    n_val = max(1, int(len(image_ids) * config.val_split))
    val_ids = image_ids[:n_val]
    train_ids = image_ids[n_val:]

    logger.info(f"Split {len(image_ids)} images: train={len(train_ids)} val={len(val_ids)}")
    return train_ids, val_ids
