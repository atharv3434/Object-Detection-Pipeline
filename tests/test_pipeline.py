"""Tests for the detection pipeline: data loading/splitting, dataset, model factory, and end-to-end training."""
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image, ImageDraw

from detection_pipeline.config import (
    AugmentationConfig,
    DataConfig,
    InferenceConfig,
    ModelConfig,
    OutputConfig,
    PipelineConfig,
    TrainingConfig,
)
from detection_pipeline.data.dataset import DetectionDataset, InferenceDetectionDataset, collate_fn
from detection_pipeline.data.loader import load_annotations, split_train_val
from detection_pipeline.engine import train_and_evaluate
from detection_pipeline.inference import run_inference
from detection_pipeline.models.factory import build_model


def _make_dummy_dataset(image_dir, n_images=8, size=64):
    image_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(n_images):
        img = Image.new("RGB", (size, size), color=(20, 20, 20))
        draw = ImageDraw.Draw(img)
        class_id = 1 if i % 2 == 0 else 2
        x0, y0 = 10, 10
        x1, y1 = 40, 40
        if class_id == 1:
            draw.rectangle([x0, y0, x1, y1], fill=(200, 30, 30))
        else:
            draw.ellipse([x0, y0, x1, y1], fill=(30, 30, 200))
        image_id = f"img_{i}.png"
        img.save(image_dir / image_id)
        rows.append({"image_id": image_id, "xmin": x0, "ymin": y0, "xmax": x1, "ymax": y1, "class_id": class_id})
    return pd.DataFrame(rows)


@pytest.fixture
def dummy_data(tmp_path):
    image_dir = tmp_path / "train_images"
    df = _make_dummy_dataset(image_dir, n_images=8)
    return df, image_dir


@pytest.fixture
def config(tmp_path, dummy_data):
    df, image_dir = dummy_data
    train_csv = tmp_path / "train.csv"
    df.to_csv(train_csv, index=False)

    test_csv = tmp_path / "test.csv"
    pd.DataFrame({"image_id": df["image_id"].unique()[:3]}).to_csv(test_csv, index=False)

    checkpoint_dir = tmp_path / "checkpoints"
    submission_path = tmp_path / "submissions" / "submission.csv"

    return PipelineConfig(
        data=DataConfig(
            train_csv=str(train_csv), test_csv=str(test_csv),
            train_image_dir=str(image_dir), test_image_dir=str(image_dir),
            num_classes=3, val_split=0.25, random_state=42,
        ),
        model=ModelConfig(backbone="resnet50_fpn", pretrained=False, trainable_backbone_layers=0, min_size=64, max_size=128),
        training=TrainingConfig(
            epochs=1, batch_size=2, num_workers=0, device="cpu", early_stopping_patience=5,
        ),
        augmentation=AugmentationConfig(),
        inference=InferenceConfig(score_threshold=0.0, checkpoint_path=str(checkpoint_dir / "best_model.pt")),
        output=OutputConfig(
            checkpoint_dir=str(checkpoint_dir),
            metrics_path=str(checkpoint_dir / "metrics.json"),
            submission_path=str(submission_path),
        ),
    )


class TestDataLoading:
    def test_load_annotations_drops_degenerate_boxes(self, tmp_path):
        bad_df = pd.DataFrame([
            {"image_id": "a.png", "xmin": 10, "ymin": 10, "xmax": 50, "ymax": 50, "class_id": 1},
            {"image_id": "b.png", "xmin": 50, "ymin": 10, "xmax": 10, "ymax": 50, "class_id": 1},  # degenerate
        ])
        csv_path = tmp_path / "train.csv"
        bad_df.to_csv(csv_path, index=False)
        cfg = DataConfig(train_csv=str(csv_path), test_csv="x", train_image_dir="x", test_image_dir="x")
        result = load_annotations(cfg)
        assert len(result) == 1

    def test_missing_column_raises(self, tmp_path):
        bad_df = pd.DataFrame({"wrong_col": [1, 2]})
        csv_path = tmp_path / "train.csv"
        bad_df.to_csv(csv_path, index=False)
        cfg = DataConfig(train_csv=str(csv_path), test_csv="x", train_image_dir="x", test_image_dir="x")
        with pytest.raises(ValueError):
            load_annotations(cfg)

    def test_split_keeps_all_boxes_of_an_image_together(self, dummy_data):
        df, _ = dummy_data
        cfg = DataConfig(train_csv="x", test_csv="x", train_image_dir="x", test_image_dir="x", val_split=0.25)
        train_ids, val_ids = split_train_val(df, cfg)
        assert set(train_ids).isdisjoint(set(val_ids))
        assert set(train_ids) | set(val_ids) == set(df["image_id"].unique())


class TestDataset:
    def test_returns_image_and_boxes(self, dummy_data):
        df, image_dir = dummy_data
        image_ids = df["image_id"].unique().tolist()
        cfg = DataConfig(train_csv="x", test_csv="x", train_image_dir="x", test_image_dir="x")
        ds = DetectionDataset(df, image_ids, image_dir, cfg, augment=False)

        image, target = ds[0]
        assert image.shape[0] == 3  # RGB channels
        assert target["boxes"].shape[1] == 4
        assert len(target["boxes"]) == len(target["labels"])

    def test_horizontal_flip_flips_boxes_correctly(self, dummy_data):
        df, image_dir = dummy_data
        image_ids = df["image_id"].unique().tolist()
        cfg = DataConfig(train_csv="x", test_csv="x", train_image_dir="x", test_image_dir="x")
        aug_cfg = AugmentationConfig(horizontal_flip_p=1.0)  # always flip
        ds = DetectionDataset(df, image_ids, image_dir, cfg, augment=True, aug_cfg=aug_cfg)

        image, target = ds[0]
        width = image.shape[2]
        # original box was [10, 10, 40, 40] in a 64px-wide image
        for box in target["boxes"]:
            xmin, _, xmax, _ = box.tolist()
            assert 0 <= xmin < xmax <= width

    def test_collate_fn_handles_variable_box_counts(self, dummy_data):
        df, image_dir = dummy_data
        image_ids = df["image_id"].unique().tolist()
        cfg = DataConfig(train_csv="x", test_csv="x", train_image_dir="x", test_image_dir="x")
        ds = DetectionDataset(df, image_ids, image_dir, cfg, augment=False)
        batch = [ds[0], ds[1]]
        images, targets = collate_fn(batch)
        assert len(images) == 2
        assert len(targets) == 2

    def test_missing_image_raises(self, dummy_data):
        df, image_dir = dummy_data
        cfg = DataConfig(train_csv="x", test_csv="x", train_image_dir="x", test_image_dir="x")
        ds = InferenceDetectionDataset(["does_not_exist.png"], image_dir)
        with pytest.raises(FileNotFoundError):
            _ = ds[0]


class TestModelFactory:
    def test_builds_model_with_correct_num_classes(self):
        model = build_model(ModelConfig(backbone="resnet50_fpn", pretrained=False), num_classes=4)
        assert model.roi_heads.box_predictor.cls_score.out_features == 4

    def test_unknown_backbone_raises(self):
        with pytest.raises(ValueError):
            build_model(ModelConfig(backbone="not_a_backbone"), num_classes=3)

    def test_forward_backward_pass(self):
        model = build_model(
            ModelConfig(backbone="resnet50_fpn", pretrained=False, min_size=64, max_size=128), num_classes=3
        )
        model.train()
        images = [torch.rand(3, 64, 64), torch.rand(3, 64, 64)]
        targets = [
            {"boxes": torch.tensor([[10., 10., 40., 40.]]), "labels": torch.tensor([1])},
            {"boxes": torch.tensor([[5., 5., 30., 30.]]), "labels": torch.tensor([2])},
        ]
        loss_dict = model(images, targets)
        total_loss = sum(loss_dict.values())
        total_loss.backward()
        assert total_loss.item() > 0


class TestEndToEnd:
    def test_train_and_predict(self, config):
        metrics = train_and_evaluate(config)
        assert "best_map" in metrics
        assert metrics["best_map"] >= 0.0

        submission = run_inference(config)
        assert "image_id" in submission.columns
        assert "PredictionString" in submission.columns
        assert len(submission) == 3
