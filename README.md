# Kaggle Object Detection Pipeline

A Kaggle-style object detection pipeline built on torchvision's Faster R-CNN:
config-driven training, image-level train/val splitting (never leaking a single
image's boxes across the split), mAP evaluation via torchmetrics, and a CLI for
training and generating a Kaggle-format submission.

## Features

- **Faster R-CNN with a pretrained COCO backbone** — the classification head is
  swapped to match your number of classes, the standard transfer-learning
  pattern for detection (same idea as swapping the final layer for image
  classification, just for a detection head instead)

- **Proper mAP evaluation** via `torchmetrics` — mAP, mAP@50, mAP@75 computed
  every epoch on a held-out validation split

- **Image-level splitting** — all boxes belonging to one image always stay
  together on the same side of the train/val split

- **Horizontal flip augmentation** with correct box coordinate flipping

- **Handles variable images-per-batch and boxes-per-image** via a custom collate
  function (detection batches can't be stacked into a single tensor like
  classification batches can)

- **Kaggle-format submission**: `image_id,PredictionString` with
  `"label score xmin ymin xmax ymax"` quadruples — the format used by real
  competitions like Global Wheat Detection
  
- **Tests** covering data loading/splitting, the dataset (including flip
  augmentation correctness), model factory, and a full end-to-end train→predict run

## Project Structure

```
detection-kaggle/
├── configs/
│   └── default.yaml            # all data/model/training/augmentation config
├── data/raw/                   # train_images/, test_images/, train.csv, test.csv
├── checkpoints/                # best model weights + metrics
├── submissions/                # generated submission.csv
├── scripts/
│   └── make_sample_data.py     # generates synthetic images with drawn boxes
├── src/detection_pipeline/
│   ├── config.py                # config dataclasses + YAML loading
│   ├── cli.py                    # `detection-pipeline` command line entrypoint
│   ├── engine.py                 # training loop + mAP validation
│   ├── inference.py              # run detection on test images, write submission
│   ├── data/
│   │   ├── loader.py             # box-CSV loading, image-level train/val split
│   │   └── dataset.py            # PyTorch Dataset + custom collate function
│   ├── models/factory.py        # Faster R-CNN model factory
│   └── utils/common.py          # seeding, checkpointing, early stopping
├── tests/
├── Dockerfile
└── pyproject.toml
```

## Quick Start

```bash
# 1. Install (editable, with dev deps)
pip install -e ".[dev]"

# 2. Generate a synthetic dataset (images with drawn red squares / blue circles
#    at random positions — real, learnable spatial signal)
python scripts/make_sample_data.py

# 3. Train
detection-pipeline train --config configs/default.yaml

# 4. Generate predictions + submission.csv
detection-pipeline predict --config configs/default.yaml
```

## Using Your Own Competition Data

Drop your data into `data/raw/`:

```
data/raw/
├── train_images/       # all training images
├── test_images/        # all test images
├── train.csv           # one row PER BOX: image_id, xmin, ymin, xmax, ymax, class_id
└── test.csv            # columns: image_id
```

- `class_id` must be 1-indexed — class `0` is reserved for background
  (torchvision's convention). `model.num_classes` in the config must equal
  your number of real classes **plus 1** for background.
- Images with no objects can simply have no rows in `train.csv` — the loader
  handles this (empty boxes/labels tensors), which most detection Kaggle
  competitions include as valid "negative" examples.

## Configuration Reference

```yaml
model:
  pretrained: true
  trainable_backbone_layers: 3   # 0-5; how much of the backbone gets fine-tuned
  min_size: 800                   # internal resize — shorter side target
  max_size: 1333                  # internal resize — longer side cap

training:
  batch_size: 4                   # detection models are memory-heavy
  lr: 0.005

inference:
  score_threshold: 0.5            # drop low-confidence predicted boxes
```

`min_size`/`max_size` control torchvision's internal resize (applied inside the
model itself, not in the dataset) — lower these if you're memory-constrained or
working with small images; raise them for competitions with high-resolution
images where small objects matter (e.g. aerial or medical imagery).

## Testing

```bash
pytest tests/ -v --cov=detection_pipeline
```

Tests use `pretrained=False` and small `min_size`/`max_size` values so the full
suite runs quickly on CPU without internet access — full-resolution settings
would internally upsample even tiny test images to ~800px and risk exhausting
memory on constrained hardware.

## Running with Docker

```bash
docker build -t detection-kaggle .
docker run -v $(pwd)/data:/app/data -v $(pwd)/checkpoints:/app/checkpoints detection-kaggle train
docker run -v $(pwd)/checkpoints:/app/checkpoints -v $(pwd)/submissions:/app/submissions detection-kaggle predict
```

## Extending

- **Different backbones**: swap in `fasterrcnn_mobilenet_v3_large_fpn` (faster,
  lighter) or a RetinaNet/FCOS model for a single-stage detector — add a new
  branch to `models/factory.py`'s backbone registry
- **Test-time augmentation**: average predictions across multiple scales or a
  horizontal flip, similar to the TTA pattern in this workspace's image
  classification pipeline
- **Weighted Box Fusion (WBF)**: for ensembling multiple models/checkpoints,
  WBF generally outperforms simple NMS-based merging in Kaggle detection
  competitions — a natural addition to `inference.py`
- **Class imbalance**: if some classes are rare, consider oversampling images
  containing them, or tuning per-class score thresholds instead of one global
  `score_threshold`
