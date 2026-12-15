
"""
Cross-Generator Generalization Experiment.

Evaluate the pretrained ResNet50 and CFRL Actor
on ADM-FFHQ-256 generated images.

No training is performed.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms

from alibi.explainers import CounterfactualRL

from src.config import (
    CHECKPOINT_DIR,
    RESULTS_DIR,
    IMAGE_SIZE,
    CLASS_NAMES,
    DEVICE,
    VAE_LATENT_DIM,
    CFRL_EVAL_PIXEL_THRESHOLD,
)

from src.cfrl.models import (
    VAEEncoder,
    VAEDecoder,
    NormalizedEncoder,
    NormalizedDecoder,
    load_vae,
)

from src.cfrl.predictor import ResNetPredictor

from src.cfrl.utils import (
    get_cfrl_reward,
    latent_consistency_loss,
)



# ============================================================
# CONFIGURATION
# ============================================================

RUN_NAME = "cfrl_spars7cons10_20k_exp02"

PROJECT_DIR = Path(__file__).resolve().parents[2]

RUN_DIR = CHECKPOINT_DIR / RUN_NAME

ACTOR_PATH = RUN_DIR / "actor.pth"
RUN_CONFIG_PATH = RUN_DIR / "run_config.json"

IMAGE_DIR = PROJECT_DIR / "data" / "adm_ffhq_256" / "images"

OUTPUT_DIR = (
    RESULTS_DIR / "cfrl_evaluation" / "cross_generator_adm"
)

RESNET_BATCH_SIZE = 32
EXAMPLES_TO_SAVE = 12
FAILURES_TO_SAVE = 4
EXAMPLES_PER_ROW = 4


# ============================================================
# PREPROCESSING
# Identical to train.py
# ============================================================

def encoder_preprocessor(X):
    """NHWC RGB [0,1] -> NCHW RGB [-1,1]."""

    X = np.asarray(X, dtype=np.float32)

    if X.ndim == 3:
        X = X[None]

    return np.transpose(X, (0, 3, 1, 2)) * 2.0 - 1.0


def decoder_inv_preprocessor(X):
    """NCHW RGB [-1,1] -> NHWC RGB [0,1]."""

    X = np.asarray(X, dtype=np.float32)

    return np.transpose(
        np.clip((X + 1.0) / 2.0, 0.0, 1.0),
        (0, 2, 3, 1),
    )


# ============================================================
# IMAGE LOADING
# ============================================================

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
])


def get_adm_files():

    files = sorted(
        IMAGE_DIR.glob("adm_*.png"),
        key=lambda p: int(p.stem.split("_")[-1]),
    )

    expected = [
        f"adm_{i:04d}.png"
        for i in range(1, 701)
    ]

    if [p.name for p in files] != expected:
        raise ValueError(
            "ADM dataset must contain exactly "
            "adm_0001.png ... adm_0700.png."
        )

    return files


def load_images(paths):
    """Load a small batch of RGB images in NHWC [0,1]."""

    images = []

    for path in paths:

        with Image.open(path) as image:

            if image.size != (256, 256):
                raise ValueError(
                    f"Unexpected dimensions: {path} {image.size}"
                )

            tensor = IMAGE_TRANSFORM(
                image.convert("RGB")
            )

            images.append(
                tensor.permute(1, 2, 0).numpy()
            )

    return np.asarray(images, dtype=np.float32)


def save_generalization_grid(
    originals,
    counterfactuals,
    targets,
    cf_probabilities,
    path,
    examples_per_row=EXAMPLES_PER_ROW,
):
    """Save successful examples first, followed by CFRL failures."""
    import math

    n_examples = len(originals)
    if n_examples == 0:
        return

    n_rows = math.ceil(n_examples / examples_per_row)
    n_cols = examples_per_row * 3

    # Landscape layout: several Original / CF / Difference triplets per row.
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(2.35 * n_cols, 2.9 * n_rows),
        squeeze=False,
    )

    predictions = cf_probabilities.argmax(axis=1)

    for i in range(n_examples):
        row = i // examples_per_row
        group = i % examples_per_row
        col = group * 3

        target = int(targets[i])
        prediction = int(predictions[i])
        is_valid = prediction == target
        difference = np.abs(originals[i] - counterfactuals[i])

        axes[row, col].imshow(np.clip(originals[i], 0, 1))
        axes[row, col].set_title("Original", fontsize=9)

        axes[row, col + 1].imshow(
            np.clip(counterfactuals[i], 0, 1)
        )
        status = "OK" if is_valid else "FAIL"
        axes[row, col + 1].set_title(
            f"CF: {status} | P(real)={cf_probabilities[i, target]:.2f}",
            fontsize=8,
        )

        axes[row, col + 2].imshow(
            np.clip(difference * 3, 0, 1)
        )
        axes[row, col + 2].set_title("Difference x3", fontsize=9)

        for j in range(3):
            axes[row, col + j].axis("off")

    # Hide cells not used in the last row.
    for i in range(n_examples, n_rows * examples_per_row):
        row = i // examples_per_row
        group = i % examples_per_row
        for j in range(3):
            axes[row, group * 3 + j].axis("off")

    fig.suptitle(
        "ADM-FFHQ-256 — CFRL counterfactual examples "
        "(successful examples first, failures last)",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _reservoir_add(
    originals,
    counterfactuals,
    probabilities,
    original,
    counterfactual,
    probability,
    seen,
    capacity,
    rng,
):
    """Keep a reproducible uniform sample using reservoir sampling."""
    seen += 1

    if len(originals) < capacity:
        originals.append(original.copy())
        counterfactuals.append(counterfactual.copy())
        probabilities.append(probability.copy())
    else:
        replacement = int(rng.integers(0, seen))
        if replacement < capacity:
            originals[replacement] = original.copy()
            counterfactuals[replacement] = counterfactual.copy()
            probabilities[replacement] = probability.copy()

    return seen


# ============================================================
# LOAD TRAINED CFRL ACTOR
# ============================================================

def load_explainer(predictor, run_config, device):

    latent_path = Path(run_config["latents_path"])

    if not latent_path.is_file():
        raise FileNotFoundError(latent_path)

    # Original latent normalization
    with np.load(latent_path, allow_pickle=False) as data:

        center = data["center"].astype(np.float32)
        scale = data["scale"].astype(np.float32)

    if center.shape != (VAE_LATENT_DIM,):
        raise ValueError("Invalid latent center dimensions.")

    if scale.shape != center.shape:
        raise ValueError("Invalid latent scale dimensions.")

    if not np.isfinite(center).all() or not np.isfinite(scale).all():
        raise ValueError("Non-finite latent normalization.")

    if np.any(scale <= 0):
        raise ValueError("Invalid latent scale.")

    # Load the same pretrained VAE
    print("Loading pretrained VAE...", flush=True)

    vae = load_vae(
        run_config["vae_name"],
        device=device,
    )

    encoder = NormalizedEncoder(
        VAEEncoder(vae),
        center,
        scale,
    ).to(device).eval()

    decoder = NormalizedDecoder(
        VAEDecoder(vae),
        center,
        scale,
    ).to(device).eval()

    encoder.requires_grad_(False)
    decoder.requires_grad_(False)

    # Reconstruct the original Alibi CFRL architecture.
    # No fit() call is performed.

    explainer = CounterfactualRL(
        predictor=predictor,
        encoder=encoder,
        decoder=decoder,
        latent_dim=VAE_LATENT_DIM,
        coeff_sparsity=float(run_config["coeff_sparsity"]),
        coeff_consistency=float(run_config["coeff_consistency"]),
        consistency_loss=latent_consistency_loss,
        reward_func=get_cfrl_reward(run_config["reward_type"]),
        backend="pytorch",
        seed=int(run_config["seed"]),
        encoder_preprocessor=encoder_preprocessor,
        decoder_inv_preprocessor=decoder_inv_preprocessor,
        batch_size=int(run_config["batch_size"]),
        train_steps=int(run_config["steps"]),
        replay_buffer_size=int(run_config["buffer_size"]),
        exploration_steps=int(run_config["exploration_steps"]),
        update_after=int(run_config["update_after"]),
        num_workers=int(run_config.get("num_workers", 0)),
    )

    # Restore the trained Actor.
    # PyTorch LazyLinear layers are initialized from the state dict.

    actor = explainer.params["actor"]

    state = torch.load(
        ACTOR_PATH,
        map_location="cpu",
        weights_only=True,
    )

    actor.load_state_dict(state, strict=True)

    actor.eval()
    actor.requires_grad_(False)

    print("CFRL Actor loaded successfully.", flush=True)

    return explainer




# ==============================================================
def _fmt_pct(x):
    if x is None:
        return "N/A"
    return f"{100.0 * x:.2f}%"

def _fmt_float(x, digits=4):
    if x is None:
        return "N/A"
    return f"{x:.{digits}f}"

def write_summary_report(
    output_path,
    experiment_name,
    generator_name,
    cfrl_run_name,
    resnet_metrics,
    cfrl_metrics,
):
    lines = []

    lines.append("=" * 62)
    lines.append(experiment_name)
    lines.append("=" * 62)
    lines.append("")

    lines.append("EXPERIMENT")
    lines.append("-" * 62)
    lines.append(f"Generator: {generator_name}")
    lines.append(f"CFRL run: {cfrl_run_name}")
    lines.append("")

    # =========================================================
    # RESNET SECTION
    # =========================================================

    lines.append("RESNET50 EVALUATION")
    lines.append("=" * 62)
    lines.append("")
    lines.append(f"Number of samples: {resnet_metrics['n_images']}")
    lines.append(f"Ground truth: {resnet_metrics['ground_truth']}")
    lines.append("")

    lines.append("OVERALL METRICS")
    lines.append("-" * 62)
    lines.append(f"{'Metric':<28}{'Value':>12}{'Best':>10}{'Worst':>10}")
    lines.append("-" * 62)
    lines.append(
        f"{'Fake detection rate':<28}"
        f"{_fmt_pct(resnet_metrics['fake_detection_rate']):>12}"
        f"{'100%':>10}"
        f"{'0%':>10}"
    )
    lines.append(
        f"{'False negative rate':<28}"
        f"{_fmt_pct(resnet_metrics['false_negative_rate']):>12}"
        f"{'0%':>10}"
        f"{'100%':>10}"
    )
    lines.append(
        f"{'Mean P(fake)':<28}"
        f"{_fmt_float(resnet_metrics['mean_p_fake']):>12}"
        f"{'1':>10}"
        f"{'0':>10}"
    )
    lines.append(
        f"{'Mean P(real)':<28}"
        f"{_fmt_float(resnet_metrics['mean_p_real']):>12}"
        f"{'0':>10}"
        f"{'1':>10}"
    )
    lines.append("")

    lines.append("COUNT SUMMARY")
    lines.append("-" * 62)
    lines.append(f"Predicted fake: {resnet_metrics['predicted_fake']}")
    lines.append(f"Predicted real: {resnet_metrics['predicted_real']}")
    lines.append("")

    lines.append("METRIC INTERPRETATION")
    lines.append("-" * 62)
    lines.append("Fake detection rate: percentage of fake images correctly classified as fake.")
    lines.append("False negative rate: percentage of fake images incorrectly classified as real.")
    lines.append("Mean P(fake): average predicted probability assigned to class fake.")
    lines.append("Mean P(real): average predicted probability assigned to class real.")
    lines.append("")

    # =========================================================
    # CFRL SECTION
    # =========================================================

    lines.append("CFRL COUNTERFACTUAL EVALUATION")
    lines.append("=" * 62)
    lines.append("")

    lines.append(f"Number of eligible samples: {cfrl_metrics['n_eligible']}")
    lines.append(f"Number of evaluated samples: {cfrl_metrics['n_evaluated']}")
    lines.append(f"Target class: {cfrl_metrics['target_class']}")
    lines.append("")

    lines.append("OVERALL METRICS")
    lines.append("-" * 62)
    lines.append(f"{'Metric':<28}{'Value':>12}{'Best':>10}{'Worst':>10}")
    lines.append("-" * 62)
    lines.append(
        f"{'Validity':<28}"
        f"{_fmt_pct(cfrl_metrics['validity']):>12}"
        f"{'100%':>10}"
        f"{'0%':>10}"
    )
    lines.append(
        f"{'Target confidence':<28}"
        f"{_fmt_pct(cfrl_metrics['target_confidence']):>12}"
        f"{'100%':>10}"
        f"{'0%':>10}"
    )
    lines.append(
        f"{'Pixel L1':<28}"
        f"{_fmt_float(cfrl_metrics['pixel_l1']):>12}"
        f"{'0':>10}"
        f"{'1':>10}"
    )
    lines.append(
        f"{'Pixel RMSE':<28}"
        f"{_fmt_float(cfrl_metrics['pixel_rmse']):>12}"
        f"{'0':>10}"
        f"{'1':>10}"
    )
    lines.append(
        f"{'Changed pixel fraction':<28}"
        f"{_fmt_pct(cfrl_metrics['changed_pixel_fraction']):>12}"
        f"{'0%':>10}"
        f"{'100%':>10}"
    )
    lines.append("")

    lines.append("CLASS-SPECIFIC RESULTS")
    lines.append("-" * 62)
    lines.append(f"{'Target':<12}{'Samples':>10}{'Validity':>14}{'Confidence':>14}")
    lines.append("-" * 62)
    lines.append(
        f"{cfrl_metrics['target_class']:<12}"
        f"{cfrl_metrics['n_evaluated']:>10}"
        f"{_fmt_pct(cfrl_metrics['validity']):>14}"
        f"{_fmt_pct(cfrl_metrics['target_confidence']):>14}"
    )
    lines.append("")

    lines.append("EVALUATION SETTINGS")
    lines.append("-" * 62)
    if cfrl_metrics.get("pixel_threshold") is not None:
        lines.append(f"Pixel threshold: {cfrl_metrics['pixel_threshold']:.3f}")
    lines.append("")

    lines.append("METRIC INTERPRETATION")
    lines.append("-" * 62)
    lines.append("Validity: percentage of counterfactuals reaching the target class.")
    lines.append("Target confidence: average probability assigned to the target class.")
    lines.append("Pixel L1: average absolute difference between original and CF images.")
    lines.append("Pixel RMSE: root mean squared difference between the images.")
    lines.append("Changed pixel fraction: percentage of pixels changed beyond the threshold.")
    lines.append("")
    lines.append("Reference values are theoretical bounds, not quality thresholds.")
    lines.append("Lower pixel differences are desirable, provided validity is maintained.")
    lines.append("")
    lines.append("=" * 62)

    output_path.write_text("\n".join(lines), encoding="utf-8")



# ============================================================
# MAIN EXPERIMENT
# ============================================================

def run_experiment(smoke_test=False):

    # --------------------------------------------------------
    # 1. Verify files and configuration
    # --------------------------------------------------------

    for path in (
        ACTOR_PATH,
        RUN_CONFIG_PATH,
        IMAGE_DIR,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    run_config = json.loads(
        RUN_CONFIG_PATH.read_text()
    )

    if run_config["steps"] != 20000:
        raise ValueError("Wrong CFRL checkpoint: expected 20k steps.")

    if run_config["run_name"] != RUN_NAME:
        raise ValueError("Run configuration mismatch.")

    checkpoint_path = Path(run_config["checkpoint_path"])

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    if CLASS_NAMES != ["fake", "real"]:
        raise ValueError("Unexpected class ordering.")

    fake_class = CLASS_NAMES.index("fake")
    real_class = CLASS_NAMES.index("real")

    device = (
        DEVICE
        if DEVICE.type != "mps"
        else torch.device("cpu")
    )

    files = get_adm_files()

    output_dir = (
        OUTPUT_DIR.parent / "cross_generator_adm_smoke"
        if smoke_test
        else OUTPUT_DIR
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    print("\nCROSS-GENERATOR EXPERIMENT", flush=True)
    print("Generator: ADM-FFHQ-256", flush=True)
    print("Images:", len(files), flush=True)
    print("CFRL:", RUN_NAME, flush=True)
    print("Device:", device, flush=True)

    # --------------------------------------------------------
    # 2. Load ResNet50
    # --------------------------------------------------------

    print("\nLoading ResNet50...", flush=True)

    predictor = ResNetPredictor(
        checkpoint_path=checkpoint_path,
        device=device,
    )

    # --------------------------------------------------------
    # 3. Evaluate ResNet50 on all 700 images
    # --------------------------------------------------------

    print("\nEvaluating ResNet50...", flush=True)

    probabilities = np.empty(
        (len(files), len(CLASS_NAMES)),
        dtype=np.float32,
    )

    for start in range(0, len(files), RESNET_BATCH_SIZE):

        end = min(start + RESNET_BATCH_SIZE, len(files))

        X = load_images(files[start:end])

        probabilities[start:end] = predictor(X)

        print(
            f"ResNet: {end}/{len(files)}",
            flush=True,
        )

    predictions = probabilities.argmax(axis=1)

    n_images = len(files)

    predicted_fake = int(
        (predictions == fake_class).sum()
    )

    predicted_real = int(
        (predictions == real_class).sum()
    )

    resnet_metrics = {
        "n_images": n_images,
        "ground_truth": "fake",
        "predicted_fake": predicted_fake,
        "predicted_real": predicted_real,
        "fake_detection_rate": predicted_fake / n_images,
        "false_negative_rate": predicted_real / n_images,
        "mean_p_fake": float(probabilities[:, fake_class].mean()),
        "mean_p_real": float(probabilities[:, real_class].mean()),
    }

    print("\nRESNET50 RESULTS")

    for key, value in resnet_metrics.items():
        print(f"{key}: {value}", flush=True)

    # --------------------------------------------------------
    # 4. Select correctly classified fake images
    # --------------------------------------------------------

    eligible = np.flatnonzero(
        predictions == fake_class
    )

    n_eligible = len(eligible)

    selected = (
        eligible[:8]
        if smoke_test
        else eligible
    )

    # Reproducible reservoir sampling for visual examples.
    # Keep up to 12 successful counterfactuals and up to 4 failures.
    rng = np.random.default_rng(42)

    print(
        f"\nCFRL eligible images: {n_eligible}",
        flush=True,
    )

    print(
        f"CFRL images selected: {len(selected)}",
        flush=True,
    )

    # --------------------------------------------------------
    # 5. CFRL evaluation
    # --------------------------------------------------------

    valid_count = 0
    confidence_sum = 0.0
    absolute_error_sum = 0.0
    squared_error_sum = 0.0
    changed_pixel_count = 0

    total_values = 0
    total_pixels = 0
    n_evaluated = 0

    example_originals = []
    example_counterfactuals = []
    example_probabilities = []
    successful_seen = 0

    failure_originals = []
    failure_counterfactuals = []
    failure_probabilities = []
    failures_seen = 0

    if len(selected) > 0:

        explainer = load_explainer(
            predictor,
            run_config,
            device,
        )

        batch_size = int(run_config["batch_size"])

        print("\nGenerating counterfactuals...", flush=True)

        for start in range(0, len(selected), batch_size):

            batch_indices = selected[start:start + batch_size]

            batch_paths = [
                files[i] for i in batch_indices
            ]

            X = load_images(batch_paths)

            targets = np.full(
                len(X),
                real_class,
                dtype=np.int64,
            )

            explanation = explainer.explain(
                X=X,
                Y_t=targets,
                batch_size=batch_size,
            )

            counterfactuals = np.asarray(
                explanation.data["cf"]["X"],
                dtype=np.float32,
            )

            if counterfactuals.shape != X.shape:
                raise ValueError(
                    "Unexpected counterfactual dimensions."
                )

            cf_probabilities = predictor(counterfactuals)

            cf_predictions = cf_probabilities.argmax(axis=1)

            difference = np.abs(X - counterfactuals)

            squared_difference = difference.astype(
                np.float64
            ) ** 2

            l1 = difference.mean(axis=(1, 2, 3))

            rmse = np.sqrt(
                squared_difference.mean(axis=(1, 2, 3))
            )

            changed = (
                difference.max(axis=-1)
                > CFRL_EVAL_PIXEL_THRESHOLD
            )

            valid = cf_predictions == real_class

            valid_count += int(valid.sum())

            confidence_sum += float(
                cf_probabilities[:, real_class].sum()
            )

            absolute_error_sum += float(
                difference.sum(dtype=np.float64)
            )

            squared_error_sum += float(
                squared_difference.sum()
            )

            changed_pixel_count += int(changed.sum())

            total_values += difference.size
            total_pixels += changed.size
            n_evaluated += len(X)

            # Keep a random, reproducible sample of successful CFs
            # and up to four failed CFs. No full images are saved to disk.
            for j in range(len(X)):
                if valid[j]:
                    successful_seen = _reservoir_add(
                        example_originals,
                        example_counterfactuals,
                        example_probabilities,
                        X[j],
                        counterfactuals[j],
                        cf_probabilities[j],
                        successful_seen,
                        EXAMPLES_TO_SAVE,
                        rng,
                    )
                else:
                    failures_seen = _reservoir_add(
                        failure_originals,
                        failure_counterfactuals,
                        failure_probabilities,
                        X[j],
                        counterfactuals[j],
                        cf_probabilities[j],
                        failures_seen,
                        FAILURES_TO_SAVE,
                        rng,
                    )

            print(
                f"CFRL: {n_evaluated}/{len(selected)}",
                flush=True,
            )

            del X, counterfactuals, explanation

    # --------------------------------------------------------
    # 6. Aggregate CFRL metrics
    # --------------------------------------------------------

    if n_evaluated > 0:

        cfrl_metrics = {
            "n_eligible": n_eligible,
            "n_evaluated": n_evaluated,
            "target_class": "real",
            "validity": valid_count / n_evaluated,
            "target_confidence": confidence_sum / n_evaluated,
            "pixel_l1": absolute_error_sum / total_values,
            "pixel_rmse": float(
                np.sqrt(squared_error_sum / total_values)
            ),
            "changed_pixel_fraction": (
                changed_pixel_count / total_pixels
            ),
            "pixel_threshold": CFRL_EVAL_PIXEL_THRESHOLD,
        }

    else:

        cfrl_metrics = {
            "n_eligible": n_eligible,
            "n_evaluated": 0,
            "target_class": "real",
            "validity": None,
            "target_confidence": None,
            "pixel_l1": None,
            "pixel_rmse": None,
            "changed_pixel_fraction": None,
        }
    
    # --------------------------------------------------------
    # 7. Save compact results
    # --------------------------------------------------------

    metrics = {
        "experiment": "cross_generator_generalization",
        "generator": "ADM-FFHQ-256",
        "cfrl_run": RUN_NAME,
        "resnet": resnet_metrics,
        "cfrl": cfrl_metrics,
    }

    # Machine-readable metrics and human-readable report.
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    # Visual examples: up to 12 random successes followed by up to 4 failures.
    visual_originals = example_originals + failure_originals
    visual_counterfactuals = (
        example_counterfactuals + failure_counterfactuals
    )
    visual_probabilities = (
        example_probabilities + failure_probabilities
    )

    if visual_originals:
        visual_targets = np.full(
            len(visual_originals),
            real_class,
            dtype=np.int64,
        )

        save_generalization_grid(
            np.asarray(visual_originals),
            np.asarray(visual_counterfactuals),
            visual_targets,
            np.asarray(visual_probabilities),
            output_dir / "examples.png",
            examples_per_row=EXAMPLES_PER_ROW,
        )

    print(
        f"\nVisual examples saved: "
        f"{len(example_originals)} successful + "
        f"{len(failure_originals)} failed",
        flush=True,
    )

    write_summary_report(
        output_path=output_dir / "summary.txt",
        experiment_name="CROSS-GENERATOR GENERALIZATION EVALUATION",
        generator_name="ADM-FFHQ-256",
        cfrl_run_name=RUN_NAME,
        resnet_metrics=resnet_metrics,
        cfrl_metrics=cfrl_metrics,
    )

    # --------------------------------------------------------
    # 8. Final summary
    # --------------------------------------------------------

    print("\n" + "=" * 45)
    print("CROSS-GENERATOR RESULTS")
    print("=" * 45)

    print("\nRESNET50")

    for key, value in resnet_metrics.items():
        print(f"{key}: {value}")

    print("\nCFRL")

    for key, value in cfrl_metrics.items():
        print(f"{key}: {value}")

    print("\nResults saved in:", output_dir, flush=True)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke-test",
        action="store_true",
    )

    args = parser.parse_args()

    run_experiment(smoke_test=args.smoke_test)