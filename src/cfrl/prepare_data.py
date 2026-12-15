"""Prepare the single CFRL training archive from the original FFHQ folders.

Run from the project root:
    python -m src.cfrl.prepare_data

The script reproduces the VAE reconstruction audit used in CFRL_FFHQ.ipynb,
selects correctly classified and reconstruction-stable training images, balances
the two classes, and writes only results/cfrl_training_latents.npz.
Original images remain in data/fake and data/real; they are not copied.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from src.config import (
    CHECKPOINT_PATH,
    CLASS_NAMES,
    DATA_DIR,
    IMAGE_SIZE,
    RANDOM_SEED,
    RESULTS_DIR,
    VAE_AUDIT_BATCH_SIZE,
    VAE_MODEL_NAME,
)
from src.models import ResNet50Classifier


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit VAE reconstructions and prepare CFRL training latents."
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite results/cfrl_training_latents.npz if it already exists.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(CHECKPOINT_PATH),
        help="Path to the trained ResNet50 checkpoint.",
    )

    # Parse arguments BEFORE accessing args.
    args = parser.parse_args()

    output_path = Path(RESULTS_DIR) / "cfrl_training_latents.npz"
    if output_path.exists() and not args.overwrite:
        parser.error(
            f"{output_path} already exists. Use --overwrite only if you intend to replace it."
        )

    checkpoint_path = args.checkpoint.expanduser().resolve()

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"ResNet50 checkpoint not found: {checkpoint_path}"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("CFRL data preparation", flush=True)
    print(f"Dataset: {DATA_DIR}", flush=True)
    print(f"ResNet checkpoint: {checkpoint_path}", flush=True)
    print(f"VAE: {VAE_MODEL_NAME}", flush=True)
    print(f"Device: {device}", flush=True)

    # Same deterministic preprocessing and ImageFolder class order as training.
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])
    dataset = datasets.ImageFolder(root=DATA_DIR, transform=transform)
    if dataset.classes != list(CLASS_NAMES):
        raise ValueError(
            f"Unexpected class mapping: {dataset.class_to_idx}; expected {CLASS_NAMES}."
        )
    if len(dataset) == 0:
        raise ValueError(f"No images found in {DATA_DIR}.")

    # Reproduce exactly the original 70/15/15 stratified split in src/dataset.py.
    all_indices = np.arange(len(dataset))
    all_labels = np.asarray(dataset.targets, dtype=np.int64)
    train_indices, temp_indices = train_test_split(
        all_indices,
        test_size=0.30,
        stratify=all_labels,
        random_state=RANDOM_SEED,
    )
    temp_labels = all_labels[temp_indices]
    _val_indices, _test_indices = train_test_split(
        temp_indices,
        test_size=0.50,
        stratify=temp_labels,
        random_state=RANDOM_SEED,
    )

    audit_loader = DataLoader(
        Subset(dataset, train_indices.tolist()),
        batch_size=VAE_AUDIT_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    print(
        f"Images: {len(dataset)} | training split to audit: {len(train_indices)} "
        f"| batches: {len(audit_loader)}",
        flush=True,
    )

    # Load the exact trained ResNet50 checkpoint and frozen pretrained VAE.
    resnet = ResNet50Classifier(pretrained=False)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    resnet.load_state_dict(state, strict=True)
    resnet.to(device).eval().requires_grad_(False)

    vae = AutoencoderKL.from_pretrained(VAE_MODEL_NAME)
    vae.to(device).eval().requires_grad_(False)

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    latent_batches: list[np.ndarray] = []
    label_batches: list[np.ndarray] = []
    pred_before_batches: list[np.ndarray] = []
    pred_after_batches: list[np.ndarray] = []

    started = time.perf_counter()
    with torch.inference_mode():
        for batch_idx, (images, labels) in enumerate(audit_loader, start=1):
            images = images.to(device, non_blocking=True)  # RGB [0, 1], NCHW
            vae_input = images * 2.0 - 1.0

            posterior = vae.encode(vae_input).latent_dist
            latents = posterior.mode()
            reconstructed = ((vae.decode(latents).sample + 1.0) / 2.0).clamp(0, 1)

            probs_original = torch.softmax(resnet((images - mean) / std), dim=1)
            probs_reconstructed = torch.softmax(
                resnet((reconstructed - mean) / std), dim=1
            )

            latent_batches.append(latents.float().cpu().numpy())
            label_batches.append(labels.cpu().numpy().astype(np.int64, copy=False))
            pred_before_batches.append(probs_original.argmax(dim=1).cpu().numpy())
            pred_after_batches.append(probs_reconstructed.argmax(dim=1).cpu().numpy())

            if batch_idx % 25 == 0 or batch_idx == len(audit_loader):
                done = min(batch_idx * VAE_AUDIT_BATCH_SIZE, len(train_indices))
                print(f"VAE/ResNet audit: {done}/{len(train_indices)}", flush=True)

    latents_all = np.concatenate(latent_batches, axis=0)
    labels_all = np.concatenate(label_batches, axis=0)
    pred_before = np.concatenate(pred_before_batches, axis=0)
    pred_after = np.concatenate(pred_after_batches, axis=0)

    if len(latents_all) != len(train_indices):
        raise RuntimeError("Audit output does not match the training split length.")

    stable_and_correct = (pred_before == pred_after) & (pred_before == labels_all)
    usable_indices = np.asarray(train_indices, dtype=np.int64)[stable_and_correct]
    usable_labels = labels_all[stable_and_correct]
    usable_latents = latents_all[stable_and_correct]

    fake_positions = np.flatnonzero(usable_labels == 0)
    real_positions = np.flatnonzero(usable_labels == 1)
    n_per_class = min(len(fake_positions), len(real_positions))
    if n_per_class == 0:
        raise RuntimeError(
            "No balanced CFRL data can be created: one class has no correctly "
            "classified and reconstruction-stable training images."
        )

    # Same seeded balanced sampling used in the notebook.
    rng = np.random.default_rng(RANDOM_SEED)
    selected_positions = np.concatenate([
        rng.choice(fake_positions, n_per_class, replace=False),
        rng.choice(real_positions, n_per_class, replace=False),
    ])
    rng.shuffle(selected_positions)

    selected_indices = usable_indices[selected_positions]
    selected_labels = usable_labels[selected_positions].astype(np.int64, copy=False)
    selected_latents = usable_latents[selected_positions].astype(np.float32, copy=False)

    # Per-latent-feature min/max normalization, matching notebook cell 19.
    latent_matrix = selected_latents.reshape(len(selected_latents), -1)
    z_min = latent_matrix.min(axis=0)
    z_max = latent_matrix.max(axis=0)
    center = ((z_min + z_max) / 2.0).astype(np.float32)
    scale = ((z_max - z_min) / 2.0).astype(np.float32)
    scale[scale == 0] = 1.0

    Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        indices=selected_indices,
        labels=selected_labels,
        latents=selected_latents,
        center=center,
        scale=scale,
    )

    elapsed = time.perf_counter() - started
    print("\nCFRL training data prepared", flush=True)
    print(f"Training images audited: {len(train_indices)}", flush=True)
    print(f"Correct and stable: {int(stable_and_correct.sum())}", flush=True)
    print(f"Selected images: {len(selected_indices)}", flush=True)
    print(f"Fake: {int((selected_labels == 0).sum())}", flush=True)
    print(f"Real: {int((selected_labels == 1).sum())}", flush=True)
    print(f"Latents shape: {selected_latents.shape}", flush=True)
    print(f"Saved: {output_path}", flush=True)
    print(f"Archive size: {output_path.stat().st_size / 1024**2:.1f} MB", flush=True)
    print(f"Elapsed: {elapsed / 60:.1f} min", flush=True)
    print("Original images were not copied or duplicated.", flush=True)


if __name__ == "__main__":
    main()