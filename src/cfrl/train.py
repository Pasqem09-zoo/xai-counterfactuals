"""Train Alibi CFRL on selected, reconstruction-stable real/fake faces."""

import argparse
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
import wandb

from alibi.explainers import CounterfactualRL
from tqdm.auto import tqdm
from sklearn.model_selection import train_test_split

from src.config import *
from src.cfrl.data import load_cfrl_data
from src.cfrl.models import (
    VAEEncoder,
    VAEDecoder,
    NormalizedEncoder,
    NormalizedDecoder,
    load_vae,
)
from src.cfrl.predictor import ResNetPredictor
from src.cfrl.evaluate import evaluate_explainer
from src.cfrl.utils import get_cfrl_reward, latent_consistency_loss


def encoder_preprocessor(X):
    """Convert NHWC RGB [0,1] to NCHW RGB [-1,1]."""
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 3:
        X = X[None]
    return np.transpose(X, (0, 3, 1, 2)) * 2.0 - 1.0


def decoder_inv_preprocessor(X):
    """Convert NCHW RGB [-1,1] to NHWC RGB [0,1]."""
    X = np.asarray(X, dtype=np.float32)
    return np.transpose(np.clip((X + 1.0) / 2.0, 0.0, 1.0), (0, 2, 3, 1))



class TrainingLogger:
    """Log CFRL losses, reward and image distance."""

    def __init__(self, path, every, wandb_enabled, predictor):
        self.path = Path(path)
        self.every = every
        self.wandb_enabled = wandb_enabled
        self.predictor = predictor
        self.calls = 0

    def __call__(self, step, update, model, sample, losses):
        self.calls += 1

        if self.calls != 1 and self.calls % self.every != 0:
            return

        metrics = {}

        # Actor, critic, sparsity and consistency losses
        for key, value in losses.items():
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().numpy()

            array = np.asarray(value)
            if array.size == 1:
                number = float(array.item())
                if np.isfinite(number):
                    metrics[f"train/{key}"] = number

        # Convert counterfactuals back to NHWC RGB [0, 1]
        X_cf = model.params["decoder_inv_preprocessor"](sample["X_cf"])
        Y_t = sample["Y_t"]

        # reward is computed in the latent space, but we log the reward and target probability for the generated counterfactuals in the original image space.
        predictions = self.predictor(X_cf)
        rewards = model.params["reward_func"](predictions, Y_t)
        metrics["train/reward"] = float(np.mean(rewards))
        metrics["train/target_probability"] = float(
            np.mean(np.sum(predictions * Y_t, axis=1))
        )
        metrics["train/hit_rate"] = float(
            np.mean(predictions.argmax(axis=1) == Y_t.argmax(axis=1))
        )

        # Compute pixel distance in the original image space
        X_original = model.params["decoder_inv_preprocessor"](sample["X"])
        metrics["train/pixel_l1"] = float(
            np.mean(np.abs(X_original - X_cf))
        )

        # Print training progress
        if self.calls == 1 or self.calls % CFRL_PRINT_EVERY == 0:
            tqdm.write(
                f"u={self.calls:>4} | "
                f"Actor={metrics['train/actor_loss']:+.3f} | "
                f"Critic={metrics['train/critic_loss']:.3f} | "
                f"Reward={metrics['train/reward']:.4f} | "
                f"L1={metrics['train/pixel_l1']:.3f}"
            )

        # Save locally
        record = {"update": self.calls, "step": int(step), **metrics}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        # Log to Weights & Biases
        if self.wandb_enabled:
            wandb.log(metrics, step=self.calls)


def main():
    parser = argparse.ArgumentParser(description="Train CFRL on FFHQ faces.")
    parser.add_argument(
        "--bundle",
        type=Path,
        default=CFRL_BUNDLE_DIR,
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--steps", type=int, default=CFRL_TRAIN_STEPS)
    parser.add_argument("--batch-size", type=int, default=CFRL_TRAIN_BATCH_SIZE)
    parser.add_argument("--buffer-size", type=int, default=CFRL_TRAIN_BUFFER_SIZE)
    parser.add_argument("--sparsity", type=float, default=CFRL_COEFF_SPARSITY)
    parser.add_argument("--consistency", type=float, default=CFRL_COEFF_CONSISTENCY)
    parser.add_argument("--run-name", default=CFRL_RUN_NAME)
    parser.add_argument(
        "--wandb",
        action=argparse.BooleanOptionalAction,
        default=CFRL_USE_WANDB
    )
    args = parser.parse_args()

    if args.steps < 1 or args.batch_size < 1 or args.buffer_size < args.batch_size:
        parser.error("Require steps >= 1 and buffer-size >= batch-size >= 1.")
    if CFRL_LOG_EVERY < 1 or CFRL_EVAL_SAMPLES < 1:
        parser.error("CFRL_LOG_EVERY and CFRL_EVAL_SAMPLES must be >= 1.")

    if args.bundle is None:
        checkpoint_path = args.checkpoint or CHECKPOINT_PATH
        latent_path = CFRL_TRAINING_LATENTS_PATH
    else:
        checkpoint_path = args.checkpoint or args.bundle / "checkpoints" / CHECKPOINT_NAME
        latent_path = args.bundle / "results" / CFRL_TRAINING_LATENTS_PATH.name

    for path in (checkpoint_path, latent_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required input not found: {path}")

    # Alibi 0.9.6 PyTorch CFRL chooses CUDA or CPU internally; fall back
    # to CPU on MPS-only machines to keep VAE, predictor, actor and critic aligned.
    device = DEVICE if DEVICE.type != "mps" else torch.device("cpu")
    print("CFRL device:", device, flush=True)

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)

    print("Loading CFRL images...", flush=True)
    X, y, center, scale = load_cfrl_data(
        bundle_dir=args.bundle,
        max_images=args.max_images,
    )
    print("Images:", X.shape, "Fake:", int((y == 0).sum()),
          "Real:", int((y == 1).sum()), flush=True)
    print("Image memory (GiB):", round(X.nbytes / 1024**3, 2), flush=True)
    if len(X) < args.batch_size:
        raise ValueError("Fewer examples than the batch size.")

    predictor = ResNetPredictor(checkpoint_path=checkpoint_path, device=device)
    vae = load_vae(VAE_MODEL_NAME, device=device)
    encoder = NormalizedEncoder(VAEEncoder(vae), center, scale).to(device).eval()
    decoder = NormalizedDecoder(VAEDecoder(vae), center, scale).to(device).eval()
    encoder.requires_grad_(False)
    decoder.requires_grad_(False)

    # Check compatibility of the VAE and the stored latent representations.
    n_probe = min(2, len(X))
    probe = torch.from_numpy(encoder_preprocessor(X[:n_probe])).to(device)
    with torch.inference_mode():
        actual = encoder.base_encoder(probe).cpu().numpy()
        reconstructed = decoder(encoder(probe)).cpu().numpy()
    with np.load(latent_path, allow_pickle=False) as data:
        cached = data["latents"][:n_probe].reshape(n_probe, -1)
    latent_mae = float(np.mean(np.abs(actual - cached)))
    rec_mae = float(np.mean(np.abs(X[:n_probe] - decoder_inv_preprocessor(reconstructed))))
    print(f"Cached latent agreement MAE: {latent_mae:.6g}", flush=True)
    print(f"VAE reconstruction MAE ({n_probe} images): {rec_mae:.4f}", flush=True)
    if not np.isfinite(latent_mae) or latent_mae > 1e-2:
        raise ValueError("Cached latents do not match the loaded VAE.")
    del probe, actual, reconstructed, cached


    # ============================================================
    # STRATIFIED TRAIN / VALIDATION SPLIT
    # ============================================================

    if not 0 < CFRL_VAL_FRACTION < 1:
        raise ValueError("CFRL_VAL_FRACTION must be between 0 and 1.")

    train_idx, val_idx = train_test_split(
        np.arange(len(y)),
        test_size=CFRL_VAL_FRACTION,
        random_state=RANDOM_SEED,
        stratify=y,
    )

    # Keep validation images separate from CFRL training.
    X_val = X[val_idx].copy()
    y_val = y[val_idx].copy()

    # From this point, X and y contain ONLY training images.
    X = X[train_idx].copy()
    y = y[train_idx].copy()

    print(
        f"CFRL split | Train: {len(X)} | Validation: {len(X_val)}",
        flush=True,
    )


    out_dir = CHECKPOINT_DIR / args.run_name
    if out_dir.exists():
        raise FileExistsError(f"Run directory already exists: {out_dir}")
    out_dir.mkdir(parents=True)
    np.savez_compressed(
        out_dir / "split_indices.npz",
        train_indices=train_idx,
        val_indices=val_idx,
    )

    run_config = {
        "run_name": args.run_name,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "buffer_size": args.buffer_size,
        "coeff_sparsity": args.sparsity,
        "coeff_consistency": args.consistency,
        "exploration_steps": CFRL_EXPLORATION_STEPS,
        "update_after": CFRL_UPDATE_AFTER,
        "num_workers": CFRL_NUM_WORKERS,
        "log_every": CFRL_LOG_EVERY,
        "n_images": len(X),
        "device": str(device),
        "checkpoint_path": str(checkpoint_path),
        "latents_path": str(latent_path),
        "vae_name": VAE_MODEL_NAME,
        "seed": RANDOM_SEED,
        "n_validation": len(X_val),
        "val_fraction": CFRL_VAL_FRACTION,
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    use_wandb = args.wandb
    try:
        if use_wandb:
            wandb.init(
                project=WANDB_PROJECT,
                name=args.run_name,
                group=CFRL_WANDB_GROUP,
                job_type="cfrl_training",
                config=run_config,
            )
        logger = TrainingLogger(
            path=out_dir / "losses.jsonl",
            every=CFRL_LOG_EVERY,
            wandb_enabled=use_wandb,
            predictor=predictor,
        )
        explainer = CounterfactualRL(
            predictor=predictor,
            encoder=encoder,
            decoder=decoder,
            latent_dim=VAE_LATENT_DIM,
            coeff_sparsity=args.sparsity,
            coeff_consistency=args.consistency,
            consistency_loss=latent_consistency_loss,
            reward_func=get_cfrl_reward(CFRL_REWARD_TYPE),
            backend="pytorch",
            seed=RANDOM_SEED,
            encoder_preprocessor=encoder_preprocessor,
            decoder_inv_preprocessor=decoder_inv_preprocessor,
            batch_size=args.batch_size,
            train_steps=args.steps,
            replay_buffer_size=args.buffer_size,
            exploration_steps=CFRL_EXPLORATION_STEPS,
            update_after=CFRL_UPDATE_AFTER,
            num_workers=CFRL_NUM_WORKERS,
            callbacks=[logger],
        )
        print("Alibi device:", explainer.params.get("device"), flush=True)
        print(
            "CFRL reward function:",
            explainer.params["reward_func"].__name__,
            flush=True
        )
        print("Starting CFRL.fit...", flush=True)
        started = time.perf_counter()
        explainer.fit(X=X)
        elapsed = time.perf_counter() - started
        print(f"Training finished in {elapsed:.1f}s", flush=True)

        # Save only the trained Actor
        actor = explainer.params["actor"]
        torch.save(
            actor.state_dict(),
            out_dir / "actor.pth"
        )
        print("Actor saved successfully.", flush=True)


        # ============================================================
        # HELD-OUT VALIDATION
        # ============================================================

        print("Evaluating CFRL on validation set...", flush=True)

        n_eval = min(CFRL_VAL_EVAL_SAMPLES, len(X_val))
        eval_dir = RESULTS_DIR / "cfrl_evaluation" / args.run_name

        val_metrics = evaluate_explainer(
            explainer=explainer,
            predictor=predictor,
            X_eval=X_val[:n_eval],
            batch_size=args.batch_size,
            output_dir=eval_dir,
            pixel_threshold=CFRL_EVAL_PIXEL_THRESHOLD,
            max_examples=CFRL_EVAL_SAMPLES,
        )

        print(
            f"Validation ({n_eval} images) | "
            f"Validity: {val_metrics['validity']:.1%} | "
            f"Pixel L1: {val_metrics['pixel_l1']:.4f} | "
            f"Target confidence: {val_metrics['target_confidence']:.4f}",
            flush=True,
        )

        if use_wandb:
            wandb_metrics = {
                f"val/{key}": value
                for key, value in val_metrics.items()
                if isinstance(value, (int, float))
            }

            wandb_metrics["val/examples"] = wandb.Image(
                str(eval_dir / "examples.png")
            )

            wandb.log(wandb_metrics)
    finally:
        if use_wandb:
            wandb.finish()


if __name__ == "__main__":
    main()
