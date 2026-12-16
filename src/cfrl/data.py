"""Load the prepared CFRL dataset from original images or a transfer bundle."""

import csv
import numpy as np
from PIL import Image
from torchvision import datasets, transforms

from src.config import (
    CFRL_BUNDLE_DIR,
    CFRL_TRAINING_LATENTS_PATH,
    DATA_DIR,
    IMAGE_SIZE,
    CLASS_NAMES,
)


def load_cfrl_data(max_images=None):
    """Load CFRL images, labels and cached VAE latents."""

    root = CFRL_BUNDLE_DIR

    # Select the latent archive according to the data source.
    if root is None:
        latent_path = CFRL_TRAINING_LATENTS_PATH
    else:
        latent_path = root / "results" / "cfrl_training_latents.npz"

    with np.load(latent_path, allow_pickle=False) as data:
        indices = data["indices"].astype(np.int64)
        labels = data["labels"].astype(np.int64)
        latents = data["latents"].astype(np.float32)
        center = data["center"].astype(np.float32).flatten()
        scale = data["scale"].astype(np.float32).flatten()

    latents = latents.reshape(len(labels), -1)

    if len(indices) != len(labels) or len(labels) != len(latents):
        raise ValueError("Inconsistent CFRL dataset dimensions.")

    if latents.shape[1] != center.size or scale.shape != center.shape:
        raise ValueError("Invalid latent normalization dimensions.")

    if not np.isfinite(latents).all() or not np.isfinite(center).all():
        raise ValueError("Invalid latent values.")

    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Invalid latent scales.")

    if np.any(labels < 0) or np.any(labels >= len(CLASS_NAMES)):
        raise ValueError("Invalid class labels.")

    n = len(labels)

    if max_images is not None:
        if not 1 <= max_images <= n:
            raise ValueError("Invalid max_images value.")
        n = max_images

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])

    # Select image loading mode.
    if root is None:

        dataset = datasets.ImageFolder(root=DATA_DIR)

        if dataset.classes != list(CLASS_NAMES):
            raise ValueError(
                f"Unexpected class mapping: {dataset.classes}"
            )

        if np.any(indices < 0) or np.any(indices >= len(dataset)):
            raise ValueError("Invalid original dataset indices.")

    else:

        with open(root / "manifest.csv", newline="") as file:
            rows = list(csv.DictReader(file))

        rows.sort(key=lambda row: int(row["latent_row"]))

        if len(rows) != len(labels):
            raise ValueError("Manifest length mismatch.")

    images = []
    valid_rows = []
    skipped = 0

    for i in range(n):

        label = int(labels[i])

        if root is None:

            image_path, original_label = dataset.samples[int(indices[i])]

            if original_label != label:
                raise ValueError(f"Dataset label mismatch at row {i}.")

        else:

            row = rows[i]

            if (
                int(row["latent_row"]) != i
                or int(row["original_index"]) != indices[i]
                or int(row["label"]) != label
                or row["class_name"] != CLASS_NAMES[label]
            ):
                raise ValueError(f"Manifest mismatch at row {i}.")

            image_path = root / row["image_path"]

        try:
            with Image.open(image_path) as image:
                image = transform(image.convert("RGB"))

        except OSError:
            print(f"Skipping unreadable image: {image_path}")
            skipped += 1
            continue

        images.append(image.permute(1, 2, 0).numpy())
        valid_rows.append(i)

    if not images:
        raise ValueError("No valid CFRL images found.")

    valid_rows = np.asarray(valid_rows, dtype=np.int64)

    X = np.asarray(images, dtype=np.float32)
    y = labels[valid_rows]
    z_cached = latents[valid_rows]

    print(f"CFRL dataset: {len(X)} valid images, {skipped} skipped.")

    return X, y, z_cached, center, scale