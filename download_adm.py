"""
Download ADM-FFHQ-256 images for cross-generator generalization experiments.

This script downloads batches of 100 synthetic facial images from
the FFHQ Image Attribution dataset hosted on Hugging Face, using
a previously downloaded metadata file.

Main features:
- Sequential image selection with reproducible dataset indices.
- SHA256 checksum verification and image format validation.
- Resumable downloads by skipping already verified images.
- Automatic retries for temporary HTTP errors.
- Manifest containing dataset indices, generation seeds and file paths.

Usage:
    python download_adm.py 0
    python download_adm.py 100
    python download_adm.py 200

Images are saved in data/adm_ffhq_256/images/.
"""




import argparse
import csv
import hashlib
import json
import random
import time
from io import BytesIO
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests
from PIL import Image

DATASET = "kaikaiyao/ffhq-image-attribution"
PARQUET = Path("/tmp/adm_metadata.parquet")
OUT = Path("data/adm_ffhq_256")
IMG_DIR = OUT / "images"
SELECTION = OUT / "selected_rows.json"
MANIFEST = OUT / "manifest.csv"

N_IMAGES = 100
N_TOTAL_IMAGES = 10000

IMG_DIR.mkdir(parents=True, exist_ok=True)

# Check available disk space
import shutil
free_gb = shutil.disk_usage(OUT).free / 1024**3
print(f"Available disk space: {free_gb:.2f} GB")

if free_gb < 0.1:
    raise RuntimeError("Insufficient disk space.")

# Select requested batch
parser = argparse.ArgumentParser()
parser.add_argument("start", nargs="?", type=int, default=0)
start = parser.parse_args().start

if start < 0 or start >= N_TOTAL_IMAGES or start % 100 != 0:
    parser.error("Use 0, 100, 200, ... 9900")

end = min(start + N_IMAGES, N_TOTAL_IMAGES)

selected = list(range(start, end))

(OUT / f"selected_rows_{start+1}_{end}.json").write_text(
    json.dumps(selected, indent=2)
)

# Load metadata
df = pd.read_parquet(PARQUET)

if len(df) != 10000:
    raise ValueError("Unexpected metadata length.")

session = requests.Session()
manifest_rows = {}

if MANIFEST.exists():
    with MANIFEST.open(newline="") as f:
        for row in csv.DictReader(f):
            manifest_rows[int(row["sample_position"])] = row


def save_manifest():
    fields = [
        "sample_position", "dataset_row_index",
        "seed", "image_path", "sha256"
    ]

    tmp = MANIFEST.with_suffix(".tmp")

    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            manifest_rows[k] for k in sorted(manifest_rows)
        )

    tmp.replace(MANIFEST)


def download(url):
    for attempt in range(8):
        r = session.get(url, timeout=90)

        if r.status_code == 429 or r.status_code >= 500:
            wait = min(300, 15 * (2 ** attempt))
            print(f"HTTP {r.status_code}. Waiting {wait}s...")
            time.sleep(wait)
            continue

        r.raise_for_status()
        return r.content

    raise RuntimeError("Maximum retries exceeded.")


print(f"\nDownloading images {start+1}-{end}...\n")

for position, idx in enumerate(selected, start=start+1):

    row = df.iloc[int(idx)]

    image_path = row["image_path"]
    expected_hash = row["sha256"]
    seed = int(row["seed"])

    if int(row["image_size"]) != 256:
        raise ValueError(f"Unexpected metadata size at row {idx}")

    filename = IMG_DIR / f"adm_{position:04d}.png"

    # Skip already downloaded and verified files
    if filename.exists():
        content = filename.read_bytes()
        if hashlib.sha256(content).hexdigest() == expected_hash:
            manifest_rows[position] = {
                "sample_position": position,
                "dataset_row_index": int(idx),
                "seed": seed,
                "image_path": str(filename),
                "sha256": expected_hash,
            }
            save_manifest()
            print(f"[{position}/{N_TOTAL_IMAGES}] Already verified.")
            continue

    url = (
        f"https://huggingface.co/datasets/{DATASET}"
        f"/resolve/main/{quote(image_path, safe='/')}"
    )

    content = download(url)

    actual_hash = hashlib.sha256(content).hexdigest()

    if actual_hash != expected_hash:
        raise ValueError(f"SHA256 mismatch at image {position}")

    with Image.open(BytesIO(content)) as image:
        if image.size != (256, 256):
            raise ValueError(
                f"Invalid dimensions at image {position}: {image.size}"
            )
        if image.format != "PNG":
            raise ValueError(f"Unexpected format at image {position}")
        image.verify()

    tmp = filename.with_suffix(".tmp")
    tmp.write_bytes(content)
    tmp.replace(filename)

    manifest_rows[position] = {
        "sample_position": position,
        "dataset_row_index": int(idx),
        "seed": seed,
        "image_path": str(filename),
        "sha256": actual_hash,
    }

    save_manifest()

    print(
        f"[{position}/{N_TOTAL_IMAGES}] Saved {filename.name} "
        f"| seed={seed} | verified"
    )

    time.sleep(0.2)

print("\nDOWNLOAD COMPLETED")
print("Images:", len(list(IMG_DIR.glob("*.png"))))
print("Directory:", IMG_DIR)
print("Manifest:", MANIFEST)
print("Size:", sum(p.stat().st_size for p in IMG_DIR.glob("*.png")) / 1024**2, "MB")
