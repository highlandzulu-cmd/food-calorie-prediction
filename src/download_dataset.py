"""
Module 3a - Dataset acquisition.

Downloads the public "Indian Food Images" dataset (20 classes, ~6.2k images)
from Hugging Face and extracts it into a folder-per-class layout:

    data/images/train/<class_name>/*.jpg
    data/images/test/<class_name>/*.jpg

Images are downscaled to at most 256 px on the long side to save disk space
(the model only needs 224 x 224 anyway).

Usage:
    python src/download_dataset.py
"""
import io
import json
import os
import sys

import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from config import IMAGES_DIR, DATA_DIR  # noqa: E402

REPO = "rajistics/indian_food_images"
FILES = {
    "train": "data/train-00000-of-00001-dbae6752a5d31c49.parquet",
    "test": "data/test-00000-of-00001-899c7c7e401d279b.parquet",
}
MAX_SIDE = 256


def class_names():
    path = hf_hub_download(REPO, "dataset_infos.json", repo_type="dataset",
                           cache_dir=os.path.join(DATA_DIR, ".hf_cache"))
    with open(path) as f:
        info = json.load(f)
    return next(iter(info.values()))["features"]["label"]["names"]


def extract(split, parquet_file, names):
    print(f"[{split}] downloading {parquet_file} ...")
    path = hf_hub_download(REPO, parquet_file, repo_type="dataset",
                           cache_dir=os.path.join(DATA_DIR, ".hf_cache"))
    df = pd.read_parquet(path)
    print(f"[{split}] {len(df)} rows - extracting images")
    counts = {}
    for i, row in enumerate(df.itertuples(index=False)):
        label = names[int(row.label)]
        out_dir = os.path.join(IMAGES_DIR, split, label)
        os.makedirs(out_dir, exist_ok=True)
        try:
            img = Image.open(io.BytesIO(row.image["bytes"])).convert("RGB")
        except Exception as exc:  # skip corrupt images
            print("  skipped corrupt image:", exc)
            continue
        img.thumbnail((MAX_SIDE, MAX_SIDE))
        img.save(os.path.join(out_dir, f"{split}_{i:05d}.jpg"), quality=92)
        counts[label] = counts.get(label, 0) + 1
    for k in sorted(counts):
        print(f"   {k:15s} {counts[k]}")


if __name__ == "__main__":
    names = class_names()
    for split, f in FILES.items():
        extract(split, f, names)
    print("Done. Images saved under", IMAGES_DIR)
    print("You can delete data/.hf_cache to reclaim ~1.7 GB.")
