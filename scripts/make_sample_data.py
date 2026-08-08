"""Generate a tiny synthetic object detection dataset: images with drawn colored
rectangles (2 classes: red squares, blue circles-as-boxes) at random positions —
enough real, learnable signal to sanity-check the full train -> predict ->
submission loop. Replace with your real competition's images + box CSV when ready.
"""
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

random.seed(42)
np.random.seed(42)

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "data" / "raw" / "train_images"
TEST_DIR = ROOT / "data" / "raw" / "test_images"

IMG_SIZE = 256


def make_image_with_boxes(n_objects: int):
    img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), color=(30, 30, 30))
    draw = ImageDraw.Draw(img)
    boxes = []

    for _ in range(n_objects):
        class_id = random.choice([1, 2])  # 1 = red square, 2 = blue circle
        size = random.randint(20, 45)
        x0 = random.randint(0, IMG_SIZE - size)
        y0 = random.randint(0, IMG_SIZE - size)
        x1, y1 = x0 + size, y0 + size

        if class_id == 1:
            draw.rectangle([x0, y0, x1, y1], fill=(220, 40, 40))
        else:
            draw.ellipse([x0, y0, x1, y1], fill=(40, 90, 220))

        boxes.append((x0, y0, x1, y1, class_id))

    return img, boxes


def generate(n_train: int = 40, n_test: int = 10) -> None:
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    TEST_DIR.mkdir(parents=True, exist_ok=True)

    train_rows = []
    for i in range(n_train):
        n_objects = random.randint(1, 4)
        img, boxes = make_image_with_boxes(n_objects)
        image_id = f"train_{i}.png"
        img.save(TRAIN_DIR / image_id)
        for xmin, ymin, xmax, ymax, class_id in boxes:
            train_rows.append({
                "image_id": image_id, "xmin": xmin, "ymin": ymin,
                "xmax": xmax, "ymax": ymax, "class_id": class_id,
            })

    train_df = pd.DataFrame(train_rows)
    train_df.to_csv(ROOT / "data" / "raw" / "train.csv", index=False)

    test_rows = []
    for i in range(n_test):
        n_objects = random.randint(1, 4)
        img, _ = make_image_with_boxes(n_objects)
        image_id = f"test_{i}.png"
        img.save(TEST_DIR / image_id)
        test_rows.append({"image_id": image_id})

    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(ROOT / "data" / "raw" / "test.csv", index=False)

    print(f"Wrote {n_train} train images ({len(train_df)} boxes) to {TRAIN_DIR}")
    print(f"Wrote {n_test} test images to {TEST_DIR}")


if __name__ == "__main__":
    generate()
