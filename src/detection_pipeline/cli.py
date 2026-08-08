"""Command-line interface for the Kaggle object detection pipeline."""
from __future__ import annotations

import json
import logging

import click

from detection_pipeline.config import PipelineConfig, setup_logging
from detection_pipeline.engine import train_and_evaluate
from detection_pipeline.inference import run_inference

logger = logging.getLogger(__name__)


@click.group()
def cli() -> None:
    """Kaggle-style object detection pipeline (Faster R-CNN via torchvision)."""


@cli.command()
@click.option("--config", "config_path", default="configs/default.yaml", show_default=True)
def train(config_path: str) -> None:
    """Train Faster R-CNN and evaluate mAP on a held-out validation split."""
    config = PipelineConfig.from_yaml(config_path)
    setup_logging(config.log_level)
    metrics = train_and_evaluate(config)
    click.echo(json.dumps({"best_map": metrics["best_map"]}, indent=2))


@cli.command()
@click.option("--config", "config_path", default="configs/default.yaml", show_default=True)
def predict(config_path: str) -> None:
    """Run inference on the test set and write a submission CSV."""
    config = PipelineConfig.from_yaml(config_path)
    setup_logging(config.log_level)
    submission = run_inference(config)
    click.echo(f"Wrote {len(submission)} rows to {config.output.submission_path}")
    click.echo(submission.head().to_string(index=False))


if __name__ == "__main__":
    cli()
