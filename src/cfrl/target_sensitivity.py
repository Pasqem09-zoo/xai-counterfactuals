"""Check whether a trained CFRL Actor responds to the requested target class.

Usage from the project root:
    python -m src.cfrl.target_sensitivity

No training is performed. Requires cfrl_exp01 and its evaluation results.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from alibi.explainers import CounterfactualRL

from src.config import (
    CHECKPOINT_NAME,
    CFRL_COEFF_CONSISTENCY,
    CFRL_COEFF_SPARSITY,
    CFRL_DEVICE,
    RANDOM_SEED,
    RESULTS_DIR,
    VAE_LATENT_DIM,
    VAE_MODEL_NAME,
)
from src.cfrl.models import (
    NormalizedDecoder,
    NormalizedEncoder,
    VAEDecoder,
    VAEEncoder,
    load_vae,
)
from src.cfrl.predictor import ResNetPredictor
from src.cfrl.train import encoder_preprocessor, decoder_inv_preprocessor


RUN_NAME = "cfrl_exp01"
BUNDLE_DIR = Path("cfrl_transfer_20261130")
N_EXAMPLES = 8
BATCH_SIZE = 4


def main():
    actor_path = Path("checkpoints") / RUN_NAME / "actor.pth"
    validation_path = RESULTS_DIR / "cfrl_evaluation" / RUN_NAME / "counterfactuals.npz"
    latent_path = BUNDLE_DIR / "results" / "cfrl_training_latents.npz"
    checkpoint_path = BUNDLE_DIR / "checkpoints" / CHECKPOINT_NAME
    output_dir = RESULTS_DIR / "cfrl_evaluation" / RUN_NAME / "target_sensitivity"

    for path in (actor_path, validation_path, latent_path, checkpoint_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing required file: {path}")

    # Reuse the held-out images from the existing evaluation.
    with np.load(validation_path, allow_pickle=False) as data:
        X = np.asarray(data["originals"][:N_EXAMPLES], dtype=np.float32)
    with np.load(latent_path, allow_pickle=False) as data:
        center = data["center"].astype(np.float32)
        scale = data["scale"].astype(np.float32)

    predictor = ResNetPredictor(checkpoint_path=checkpoint_path, device=CFRL_DEVICE)
    vae = load_vae(VAE_MODEL_NAME, device=CFRL_DEVICE)
    encoder = NormalizedEncoder(VAEEncoder(vae), center, scale).to(CFRL_DEVICE).eval()
    decoder = NormalizedDecoder(VAEDecoder(vae), center, scale).to(CFRL_DEVICE).eval()
    encoder.requires_grad_(False)
    decoder.requires_grad_(False)

    # Build exactly the same Alibi components as in training, without fit().
    explainer = CounterfactualRL(
        predictor=predictor,
        encoder=encoder,
        decoder=decoder,
        latent_dim=VAE_LATENT_DIM,
        coeff_sparsity=CFRL_COEFF_SPARSITY,
        coeff_consistency=CFRL_COEFF_CONSISTENCY,
        backend="pytorch",
        seed=RANDOM_SEED,
        encoder_preprocessor=encoder_preprocessor,
        decoder_inv_preprocessor=decoder_inv_preprocessor,
        batch_size=BATCH_SIZE,
    )

    state = torch.load(actor_path, map_location="cpu", weights_only=True)
    actor = explainer.params["actor"]
    actor.load_state_dict(state, strict=True)
    actor.eval()
    print("Actor checkpoint loaded successfully. No training will be performed.", flush=True)

    # The *same* inputs, changing only the target label.
    target_fake = np.zeros(len(X), dtype=np.int64)
    target_real = np.ones(len(X), dtype=np.int64)
    with torch.inference_mode():
        X_fake = np.asarray(
            explainer.explain(X=X, Y_t=target_fake, batch_size=BATCH_SIZE).data["cf"]["X"],
            dtype=np.float32,
        )
        X_real = np.asarray(
            explainer.explain(X=X, Y_t=target_real, batch_size=BATCH_SIZE).data["cf"]["X"],
            dtype=np.float32,
        )

    p_original = predictor(X)
    p_fake = predictor(X_fake)
    p_real = predictor(X_real)
    d_target = np.abs(X_fake - X_real).mean(axis=(1, 2, 3))

    print("\nSame image, opposite target: fake=0, real=1")
    print("Image | Orig | Pred(target=0) | Pred(target=1) | p_real(t=0) | p_real(t=1) | target L1")
    for i in range(len(X)):
        print(
            f"{i:>5} | {int(p_original[i].argmax()):>4} | "
            f"{int(p_fake[i].argmax()):>14} | {int(p_real[i].argmax()):>14} | "
            f"{p_fake[i, 1]:>11.4f} | {p_real[i, 1]:>11.4f} | {d_target[i]:.5f}"
        )
    print(f"\nMean CF(target=0) vs CF(target=1) pixel L1: {d_target.mean():.6f}")
    print(f"Predicted real with target=0: {int((p_fake.argmax(1) == 1).sum())}/{len(X)}")
    print(f"Predicted real with target=1: {int((p_real.argmax(1) == 1).sum())}/{len(X)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "outputs.npz",
        originals=X,
        cf_target_fake=X_fake,
        cf_target_real=X_real,
        probabilities_original=p_original,
        probabilities_target_fake=p_fake,
        probabilities_target_real=p_real,
        target_l1=d_target,
    )

    fig, axes = plt.subplots(len(X), 4, figsize=(12, 2.7 * len(X)), squeeze=False)
    for i in range(len(X)):
        panels = (X[i], X_fake[i], X_real[i], np.clip(3 * np.abs(X_fake[i] - X_real[i]), 0, 1))
        titles = (
            f"Original (pred={int(p_original[i].argmax())})",
            f"Target fake (pred={int(p_fake[i].argmax())})",
            f"Target real (pred={int(p_real[i].argmax())})",
            f"|fake - real| x3 (L1={d_target[i]:.3f})",
        )
        for ax, panel, title in zip(axes[i], panels, titles):
            ax.imshow(np.clip(panel, 0, 1))
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_dir / "comparison.png", dpi=120)
    plt.close(fig)
    print(f"Saved results in: {output_dir}")


if __name__ == "__main__":
    main()
