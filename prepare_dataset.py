
import os
import random
from pathlib import Path

import cv2
from sklearn.model_selection import train_test_split

# ============================================================
# CONFIGURATION
# ============================================================

SOURCE_DIR = Path("dataset")
OUTPUT_DIR = Path("processed_dataset")

CLASSES = ["sitting", "standing", "lying"]

VAL_SIZE = 0.20
RANDOM_SEED = 42

random.seed(RANDOM_SEED)


# ============================================================
# CREATE OUTPUT FOLDERS
# ============================================================

for split in ["train", "val", "test"]:
    for class_name in CLASSES:
        (OUTPUT_DIR / split / class_name).mkdir(
            parents=True, exist_ok=True
        )


# ============================================================
# CROP DOG USING YOLO BOUNDING BOX
# ============================================================

def crop_dog(image_path, label_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    height, width = image.shape[:2]

    with open(label_path, "r") as file:
        values = file.read().strip().split()

    if len(values) != 77:
        raise ValueError(
            f"Unexpected annotation length: {label_path}"
        )

    # First five values contain class and bounding box.
    _, cx, cy, bw, bh = map(float, values[:5])

    # Convert normalized YOLO coordinates to pixels.
    x_center = cx * width
    y_center = cy * height

    box_width = bw * width
    box_height = bh * height

    x1 = max(0, int(x_center - box_width / 2))
    y1 = max(0, int(y_center - box_height / 2))

    x2 = min(width, int(x_center + box_width / 2))
    y2 = min(height, int(y_center + box_height / 2))

    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid bounding box: {label_path}")

    cropped = image[y1:y2, x1:x2]

    return cropped


# ============================================================
# PROCESS EACH CLASS
# ============================================================

total_counts = {}

for class_name in CLASSES:

    print(f"\nProcessing: {class_name}")

    train_image_dir = SOURCE_DIR / class_name / "train" / "images"
    train_label_dir = SOURCE_DIR / class_name / "train" / "labels"

    test_image_dir = SOURCE_DIR / class_name / "test" / "images"
    test_label_dir = SOURCE_DIR / class_name / "test" / "labels"

    # Collect original training images.
    image_paths = sorted(train_image_dir.glob("*.jpg"))

    train_paths, val_paths = train_test_split(
        image_paths,
        test_size=VAL_SIZE,
        random_state=RANDOM_SEED
    )

    splits = {
        "train": train_paths,
        "val": val_paths,
        "test": sorted(test_image_dir.glob("*.jpg"))
    }

    for split_name, paths in splits.items():

        for image_path in paths:

            label_dir = (
                test_label_dir if split_name == "test"
                else train_label_dir
            )

            label_path = label_dir / (image_path.stem + ".txt")

            if not label_path.exists():
                raise FileNotFoundError(label_path)

            cropped = crop_dog(image_path, label_path)

            output_path = (
                OUTPUT_DIR / split_name / class_name
                / image_path.name
            )

            success = cv2.imwrite(str(output_path), cropped)

            if not success:
                raise RuntimeError(f"Failed to save {output_path}")

        print(f"{split_name}: {len(paths)} images")

    total_counts[class_name] = {
        split: len(paths) for split, paths in splits.items()
    }


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n================================")
print("DATASET PREPARATION COMPLETED")
print("================================")

for class_name, counts in total_counts.items():
    print(class_name, counts)

print("\nProcessed dataset saved at:", OUTPUT_DIR)
