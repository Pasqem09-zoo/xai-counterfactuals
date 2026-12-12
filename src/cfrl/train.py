"""Addestra CounterfactualRL e valuta i controfattuali su immagini mai viste."""

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import wandb
from alibi.explainers import CounterfactualRL
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

from src.config import (
    CHECKPOINT_DIR,
    CHECKPOINT_NAME,
    CHECKPOINT_PATH,
    CLASS_NAMES,
    CFRL_BUNDLE_DIR,
    CFRL_COEFF_CONSISTENCY,
    CFRL_COEFF_SPARSITY,
    CFRL_DEVICE,
    CFRL_EVAL_PIXEL_THRESHOLD,
    CFRL_EVAL_SAMPLES,
    CFRL_EXPLORATION_STEPS,
    CFRL_LOG_EVERY,
    CFRL_NUM_WORKERS,
    CFRL_PRINT_EVERY,
    CFRL_REWARD_TYPE,
    CFRL_RUN_NAME,
    CFRL_TRAIN_BATCH_SIZE,
    CFRL_TRAIN_BUFFER_SIZE,
    CFRL_TRAIN_STEPS,
    CFRL_TRAINING_LATENTS_PATH,
    CFRL_UPDATE_AFTER,
    CFRL_USE_WANDB,
    CFRL_VAL_EVAL_SAMPLES,
    CFRL_VAL_FRACTION,
    CFRL_WANDB_GROUP,
    RANDOM_SEED,
    RESULTS_DIR,
    VAE_LATENT_DIM,
    VAE_MODEL_NAME,
    WANDB_PROJECT,
)
from src.cfrl.data import load_cfrl_data
from src.cfrl.evaluate import evaluate_explainer
from src.cfrl.models import (
    NormalizedDecoder,
    NormalizedEncoder,
    VAEDecoder,
    VAEEncoder,
    load_vae,
)
from src.cfrl.predictor import ResNetPredictor
from src.cfrl.utils import get_cfrl_reward, latent_consistency_loss


def encoder_preprocessor(images):
    """Da immagini NHWC [0,1] al formato NCHW [-1,1] del VAE."""
    images = np.asarray(images, dtype=np.float32)
    if images.ndim == 3:
        images = images[None]
    return images.transpose(0, 3, 1, 2) * 2.0 - 1.0


def decoder_inv_preprocessor(images):
    """Da immagini NCHW [-1,1] al formato NHWC [0,1] di Alibi."""
    images = np.asarray(images, dtype=np.float32)
    return np.clip((images + 1.0) / 2.0, 0.0, 1.0).transpose(0, 2, 3, 1)


class TrainingLogger:
    """Registra loss, reward, validita per target e distanza tra immagini."""

    def __init__(self, path, predictor):
        self.path = Path(path)
        self.predictor = predictor
        self.calls = 0

    def __call__(self, step, update, model, sample, losses):
        self.calls += 1
        if self.calls != 1 and self.calls % CFRL_LOG_EVERY:
            return

        metrics = {}
        for name, value in losses.items():
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().numpy()
            array = np.asarray(value)
            if array.size == 1 and np.isfinite(array.item()):
                metrics[f"train/{name}"] = float(array.item())

        # Le metriche seguenti riguardano il counterfactual generato dall'Actor.
        cf_images = decoder_inv_preprocessor(sample["X_cf"])
        original_images = decoder_inv_preprocessor(sample["X"])
        targets = np.asarray(sample["Y_t"])
        probabilities = self.predictor(cf_images)
        target_ids = targets.argmax(axis=1)
        predicted_ids = probabilities.argmax(axis=1)

        metrics["train/reward"] = float(
            np.mean(model.params["reward_func"](probabilities, targets))
        )
        metrics["train/target_probability"] = float(
            np.mean(probabilities[np.arange(len(target_ids)), target_ids])
        )
        metrics["train/hit_rate"] = float(np.mean(predicted_ids == target_ids))
        metrics["train/pixel_l1"] = float(
            np.mean(np.abs(original_images - cf_images))
        )

        # Senza questa distinzione, una validity media ~50% puo nascondere
        # il collasso verso una sola classe (come nella run da 10k step).
        for class_id, class_name in enumerate(CLASS_NAMES):
            selected = target_ids == class_id
            if selected.any():
                metrics[f"train/hit_rate_{class_name}"] = float(
                    np.mean(predicted_ids[selected] == class_id)
                )
                metrics[f"train/target_probability_{class_name}"] = float(
                    np.mean(probabilities[selected, class_id])
                )

        record = {"update": self.calls, "step": int(step), **metrics}
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")

        if self.calls == 1 or self.calls % CFRL_PRINT_EVERY == 0:
            tqdm.write(
                f"u={self.calls:>4} | "
                f"Actor={metrics.get('train/actor_loss', float('nan')):+.3f} | "
                f"Critic={metrics.get('train/critic_loss', float('nan')):.3f} | "
                f"Reward={metrics['train/reward']:.3f} | "
                f"Hit={metrics['train/hit_rate']:.1%} | "
                f"L1={metrics['train/pixel_l1']:.3f}"
            )

        if CFRL_USE_WANDB:
            wandb.log(metrics, step=self.calls)


def main():
    # Tutti gli iperparametri si impostano in src/config.py.
    if CFRL_TRAIN_STEPS < 1 or CFRL_TRAIN_BATCH_SIZE < 1:
        raise ValueError("Training steps e batch size devono essere positivi.")
    if CFRL_TRAIN_BUFFER_SIZE < CFRL_TRAIN_BATCH_SIZE:
        raise ValueError("Il replay buffer deve contenere almeno un batch.")
    if CFRL_LOG_EVERY < 1 or CFRL_EVAL_SAMPLES < 1 or CFRL_PRINT_EVERY < 1:
        raise ValueError("Le frequenze di logging e gli esempi devono essere positivi.")
    if not 0 < CFRL_VAL_FRACTION < 1:
        raise ValueError("CFRL_VAL_FRACTION deve essere tra 0 e 1.")

    run_dir = CHECKPOINT_DIR / CFRL_RUN_NAME
    if run_dir.exists():
        raise FileExistsError(
            f"La run '{CFRL_RUN_NAME}' esiste gia: cambia CFRL_RUN_NAME."
        )

    # Il bundle e provvisorio: quando automatizzeremo la preparazione,
    # CFRL_BUNDLE_DIR potra diventare None per usare i percorsi standard.
    if CFRL_BUNDLE_DIR is None:
        checkpoint_path = CHECKPOINT_PATH
        latent_path = CFRL_TRAINING_LATENTS_PATH
    else:
        checkpoint_path = CFRL_BUNDLE_DIR / "checkpoints" / CHECKPOINT_NAME
        latent_path = CFRL_BUNDLE_DIR / "results" / CFRL_TRAINING_LATENTS_PATH.name

    for path in (checkpoint_path, latent_path):
        if not path.is_file():
            raise FileNotFoundError(f"File di input mancante: {path}")

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)

    print("CFRL device:", CFRL_DEVICE, flush=True)
    print("Loading CFRL images...", flush=True)
    images, labels, center, scale = load_cfrl_data(bundle_dir=CFRL_BUNDLE_DIR)
    print(
        f"Images: {images.shape} | "
        f"Fake: {(labels == 0).sum()} | Real: {(labels == 1).sum()}",
        flush=True,
    )
    print(f"Image memory (GiB): {images.nbytes / 1024**3:.2f}", flush=True)
    if len(images) < CFRL_TRAIN_BATCH_SIZE:
        raise ValueError("Il dataset contiene meno immagini del batch size.")

    predictor = ResNetPredictor(checkpoint_path=checkpoint_path, device=CFRL_DEVICE)
    vae = load_vae(VAE_MODEL_NAME, device=CFRL_DEVICE)
    encoder = NormalizedEncoder(VAEEncoder(vae), center, scale).to(CFRL_DEVICE).eval()
    decoder = NormalizedDecoder(VAEDecoder(vae), center, scale).to(CFRL_DEVICE).eval()
    encoder.requires_grad_(False)
    decoder.requires_grad_(False)

    # Evita di addestrare con un archivio di latenti generato da un altro VAE.
    n_probe = min(2, len(images))
    probe = torch.from_numpy(encoder_preprocessor(images[:n_probe])).to(CFRL_DEVICE)
    with torch.inference_mode():
        actual = encoder.base_encoder(probe).cpu().numpy()
        reconstruction = decoder(encoder(probe)).cpu().numpy()
    with np.load(latent_path, allow_pickle=False) as data:
        cached = data["latents"][:n_probe].reshape(n_probe, -1)
    latent_mae = float(np.mean(np.abs(actual - cached)))
    reconstruction_mae = float(np.mean(
        np.abs(images[:n_probe] - decoder_inv_preprocessor(reconstruction))
    ))
    print(f"Cached latent agreement MAE: {latent_mae:.6g}", flush=True)
    print(f"VAE reconstruction MAE ({n_probe} images): {reconstruction_mae:.4f}", flush=True)
    if not np.isfinite(latent_mae) or latent_mae > 1e-2:
        raise ValueError("I latenti salvati non corrispondono al VAE caricato.")
    del probe, actual, reconstruction, cached

    train_idx, val_idx = train_test_split(
        np.arange(len(labels)),
        test_size=CFRL_VAL_FRACTION,
        random_state=RANDOM_SEED,
        stratify=labels,
    )
    train_images = images[train_idx].copy()
    val_images = images[val_idx].copy()
    del images, labels  # Libera la copia completa del dataset (circa 2.47 GiB).
    print(f"CFRL split | Train: {len(train_images)} | Validation: {len(val_images)}", flush=True)

    run_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        run_dir / "split_indices.npz", train_indices=train_idx, val_indices=val_idx
    )
    run_config = {
        "run_name": CFRL_RUN_NAME,
        "steps": CFRL_TRAIN_STEPS,
        "batch_size": CFRL_TRAIN_BATCH_SIZE,
        "buffer_size": CFRL_TRAIN_BUFFER_SIZE,
        "coeff_sparsity": CFRL_COEFF_SPARSITY,
        "coeff_consistency": CFRL_COEFF_CONSISTENCY,
        "reward_type": CFRL_REWARD_TYPE,
        "exploration_steps": CFRL_EXPLORATION_STEPS,
        "update_after": CFRL_UPDATE_AFTER,
        "n_train": len(train_images),
        "n_validation": len(val_images),
        "val_fraction": CFRL_VAL_FRACTION,
        "seed": RANDOM_SEED,
        "device": str(CFRL_DEVICE),
        "vae_name": VAE_MODEL_NAME,
        "checkpoint_path": str(checkpoint_path),
        "latents_path": str(latent_path),
    }
    (run_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2), encoding="utf-8"
    )

    try:
        if CFRL_USE_WANDB:
            wandb.init(
                project=WANDB_PROJECT,
                name=CFRL_RUN_NAME,
                group=CFRL_WANDB_GROUP,
                job_type="cfrl_training",
                config=run_config,
            )

        explainer = CounterfactualRL(
            predictor=predictor,
            encoder=encoder,
            decoder=decoder,
            latent_dim=VAE_LATENT_DIM,
            coeff_sparsity=CFRL_COEFF_SPARSITY,
            coeff_consistency=CFRL_COEFF_CONSISTENCY,
            consistency_loss=latent_consistency_loss,
            reward_func=get_cfrl_reward(CFRL_REWARD_TYPE),
            backend="pytorch",
            seed=RANDOM_SEED,
            encoder_preprocessor=encoder_preprocessor,
            decoder_inv_preprocessor=decoder_inv_preprocessor,
            batch_size=CFRL_TRAIN_BATCH_SIZE,
            train_steps=CFRL_TRAIN_STEPS,
            replay_buffer_size=CFRL_TRAIN_BUFFER_SIZE,
            exploration_steps=CFRL_EXPLORATION_STEPS,
            update_after=CFRL_UPDATE_AFTER,
            num_workers=CFRL_NUM_WORKERS,
            callbacks=[TrainingLogger(run_dir / "losses.jsonl", predictor)],
        )
        print("Alibi device:", explainer.params.get("device"), flush=True)
        print("CFRL reward function:", CFRL_REWARD_TYPE, flush=True)
        print("Starting CFRL.fit...", flush=True)
        started = time.perf_counter()
        explainer.fit(X=train_images)
        print(f"Training finished in {time.perf_counter() - started:.1f}s", flush=True)

        # Salva Actor e Critic per le analisi successive.
        torch.save(explainer.params["actor"].state_dict(), run_dir / "actor.pth")
        torch.save(explainer.params["critic"].state_dict(), run_dir / "critic.pth")
        print("Actor and Critic saved successfully.", flush=True)

        print("Evaluating CFRL on validation set...", flush=True)
        eval_dir = RESULTS_DIR / "cfrl_evaluation" / CFRL_RUN_NAME
        val_metrics = evaluate_explainer(
            explainer=explainer,
            predictor=predictor,
            X_eval=val_images[:CFRL_VAL_EVAL_SAMPLES],
            batch_size=CFRL_TRAIN_BATCH_SIZE,
            output_dir=eval_dir,
            pixel_threshold=CFRL_EVAL_PIXEL_THRESHOLD,
            max_examples=CFRL_EVAL_SAMPLES,
        )
        print(
            f"Validation | Validity: {val_metrics['validity']:.1%} | "
            f"Pixel L1: {val_metrics['pixel_l1']:.4f} | "
            f"Target confidence: {val_metrics['target_confidence']:.4f}",
            flush=True,
        )
        if CFRL_USE_WANDB:
            wandb_metrics = {
                f"val/{key}": value
                for key, value in val_metrics.items()
                if isinstance(value, (int, float))
            }
            wandb_metrics["val/examples"] = wandb.Image(str(eval_dir / "examples.png"))
            wandb.log(wandb_metrics)
    finally:
        if CFRL_USE_WANDB:
            wandb.finish()


if __name__ == "__main__":
    main()