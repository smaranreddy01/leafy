#!/usr/bin/env python3
"""Download and normalize a small Chili leaf dataset for local demos."""

import argparse
import shutil
from pathlib import Path

import kagglehub


DATASET_HANDLE = "dhenyd/chili-plant-disease"
CLASS_NAME_MAP = {
    "healthy": "Chili__healthy",
    "leaf curl": "Chili__leaf curl",
    "leaf_curl": "Chili__leaf curl",
    "leaf spot": "Chili__leaf spot",
    "leaf_spot": "Chili__leaf spot",
    "whitefly": "Chili__whitefly",
    "yellowish": "Chili__yellowish",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def parse_args():
    parser = argparse.ArgumentParser(description="Download the small Chili demo dataset")
    parser.add_argument("--output-dir", default="./data", help="Where class folders are written")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the output directory if it already exists",
    )
    return parser.parse_args()


def normalize_name(name):
    return name.strip().lower().replace("-", " ").replace("_", " ")


def find_dataset_root(download_path):
    root = Path(download_path)
    children = [path for path in root.iterdir() if path.is_dir()]
    if len(children) == 1:
        return children[0]
    return root


def copy_class(source_dir, destination_dir, class_name):
    destination_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for image_path in source_dir.rglob("*"):
        if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
            target_path = destination_dir / image_path.name
            if target_path.exists():
                target_path = destination_dir / f"{image_path.parent.name}_{image_path.name}"
            shutil.copy2(image_path, target_path)
            copied += 1
    print(f"{class_name}: copied {copied} images")
    return copied


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Output directory already exists: {output_dir}. Use --overwrite to replace it."
            )
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading Kaggle dataset: {DATASET_HANDLE}")
    downloaded_path = kagglehub.dataset_download(DATASET_HANDLE)
    source_root = find_dataset_root(downloaded_path)
    print(f"Downloaded to: {downloaded_path}")
    print(f"Scanning source root: {source_root}")

    total = 0
    matched = set()
    for source_dir in sorted(path for path in source_root.rglob("*") if path.is_dir()):
        normalized = normalize_name(source_dir.name)
        if normalized in CLASS_NAME_MAP:
            class_name = CLASS_NAME_MAP[normalized]
            matched.add(class_name)
            total += copy_class(source_dir, output_dir / class_name, class_name)

    missing = sorted(set(CLASS_NAME_MAP.values()) - matched)
    if missing:
        print("Missing expected class folders:")
        for class_name in missing:
            print(f"  {class_name}")

    print(f"Done. Copied {total} images into: {output_dir}")
    print("Next: run data_preparation\\prepare_dataset.py")


if __name__ == "__main__":
    main()
