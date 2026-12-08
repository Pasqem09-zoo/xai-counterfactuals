
"""
Dataset loading for Counterfactual Reinforcement Learning.
"""

import csv
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision import datasets, transforms

from src.config import DATA_DIR, RESULTS_DIR, IMAGE_SIZE, CLASS_NAMES


def load_cfrl_data(bundle_dir=None, max_images=None):
    """
    Load selected CFRL training images.

    bundle_dir:
        Optional directory containing transferred data.
        If None, use the standard project directories.

    max_images:
        Optional number of images to load for testing.

    Returns:
        X: RGB images, NHWC, values in [0, 1]
        y: class labels
        center: latent normalization centers
        scale: latent normalization scales
    """

    # --------------------------------------------------
    # 1. Load latent metadata
    # --------------------------------------------------

    if bundle_dir is not None:
        root = Path(bundle_dir)
        latent_path = root / "results/cfrl_training_latents.npz"
    else:
        root = None
        latent_path = RESULTS_DIR / "cfrl_training_latents.npz"

    with np.load(latent_path) as data:
        indices = data["indices"]
        labels = data["labels"]
        latents_shape = data["latents"].shape
        center = data["center"].astype(np.float32)
        scale = data["scale"].astype(np.float32)

    n = len(indices)

    if not (n == len(labels) == latents_shape[0]):
        raise ValueError("Inconsistent CFRL dataset lengths.")

    if center.size != np.prod(latents_shape[1:]):
        raise ValueError("Invalid latent normalization dimensions.")

    if scale.shape != center.shape or not np.all(
        np.isfinite(center)
    ) or not np.all(np.isfinite(scale)) or not np.all(scale > 0):
        raise ValueError("Invalid latent normalization parameters.")

    if max_images is not None:
        if not 1 <= max_images <= n:
            raise ValueError("Invalid max_images value.")
        n = max_images

    # --------------------------------------------------
    # 2. Recover original image paths
    # --------------------------------------------------

    if root is not None:

        # Transferred dataset: use manifest
        with open(root / "manifest.csv", newline="") as f:
            rows = sorted(
                csv.DictReader(f),
                key=lambda row: int(row["latent_row"])
            )

        if len(rows) != len(indices):
            raise ValueError("Manifest length mismatch.")

        paths = []

        for i in range(n):
            row = rows[i]

            if (
                int(row["latent_row"]) != i
                or int(row["original_index"]) != int(indices[i])
                or int(row["label"]) != int(labels[i])
                or row["class_name"] != CLASS_NAMES[int(labels[i])]
            ):
                raise ValueError(f"Manifest mismatch at row {i}.")

            paths.append(root / row["image_path"])

    else:

        # Original dataset: recover images using saved indices
        dataset = datasets.ImageFolder(DATA_DIR)

        if dataset.classes != CLASS_NAMES:
            raise ValueError("Unexpected class mapping.")

        paths = []

        for idx, label in zip(indices[:n], labels[:n]):
            path, original_label = dataset.samples[int(idx)]

            if original_label != int(label):
                raise ValueError("Dataset label mismatch.")

            paths.append(Path(path))

    # --------------------------------------------------
    # 3. Load RGB images
    # --------------------------------------------------

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor()
    ])


    X = np.empty(
        (n, IMAGE_SIZE, IMAGE_SIZE, 3),
        dtype=np.float32
    )

    valid_rows = []
    skipped = []

    for i, path in enumerate(paths):
        try:
            with Image.open(path) as image:
                x = transform(image.convert("RGB"))

        except OSError as e:
            skipped.append(str(path))
            print(f"Skipping unreadable image: {path} ({e})", flush=True)
            continue

        X[len(valid_rows)] = x.permute(1, 2, 0).numpy()
        valid_rows.append(i)

    if not valid_rows:
        raise ValueError("No valid CFRL images found.")

    # Preserve the correspondence between images and labels.
    X = X[:len(valid_rows)]
    y = labels[np.asarray(valid_rows, dtype=np.int64)].copy()

    print(
        f"CFRL dataset: {len(X)} valid images, "
        f"{len(skipped)} skipped.",
        flush=True
    )

    return X, y, center, scale
