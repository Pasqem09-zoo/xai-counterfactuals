
"""Evaluation of CFRL counterfactual explanations.

This module measures counterfactual validity and image differences.
It also saves numerical results and visual comparisons.

Functions:
- calculate_metrics: compute validity, confidence and pixel distances.
- save_grid: create a visual comparison of original and counterfactual images.
- evaluate_arrays: calculate metrics and save evaluation results.
- evaluate_explainer: generate and evaluate counterfactuals on new images.
- evaluate_saved_counterfactuals: evaluate counterfactuals saved in a previous run.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import (
    CHECKPOINT_DIR,
    RESULTS_DIR,
    CLASS_NAMES,
    CFRL_RUN_NAME,
    CFRL_EVAL_PIXEL_THRESHOLD,
    CFRL_EVAL_SAMPLES,
)


def calculate_metrics(originals, counterfactuals, targets, cf_probabilities,
                      pixel_threshold=CFRL_EVAL_PIXEL_THRESHOLD):
    """Calculate validity, target confidence and pixel-level differences.

    Validity measures the fraction of counterfactuals classified as the
    requested target class. Pixel L1 and RMSE measure image differences,
    while changed_pixel_fraction measures how many pixels were modified.
    """

    originals = np.asarray(originals, dtype=np.float32)
    counterfactuals = np.asarray(counterfactuals, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.int64).reshape(-1)
    cf_probabilities = np.asarray(cf_probabilities, dtype=np.float32)

    if originals.shape != counterfactuals.shape:
        raise ValueError("Original and counterfactual shapes must match.")

    if originals.ndim != 4 or originals.shape[-1] != 3:
        raise ValueError("Expected NHWC RGB images.")

    n = len(originals)

    if n == 0 or targets.shape != (n,):
        raise ValueError("Invalid target labels.")

    if cf_probabilities.shape != (n, len(CLASS_NAMES)):
        raise ValueError("Invalid probability dimensions.")

    if not 0 <= pixel_threshold <= 1:
        raise ValueError("Pixel threshold must be between 0 and 1.")

    if not (
        np.isfinite(originals).all()
        and np.isfinite(counterfactuals).all()
        and np.isfinite(cf_probabilities).all()
    ):
        raise ValueError("Input arrays contain non-finite values.")

    if np.any((targets < 0) | (targets >= len(CLASS_NAMES))):
        raise ValueError("Invalid target class.")

    predictions = cf_probabilities.argmax(axis=1)
    valid = predictions == targets

    difference = np.abs(originals - counterfactuals)
    sample_l1 = difference.mean(axis=(1, 2, 3))

    metrics = {
        "n_samples": int(n),
        "validity": float(valid.mean()),
        "target_confidence": float(
            cf_probabilities[np.arange(n), targets].mean()
        ),
        "pixel_l1": float(sample_l1.mean()),
        "pixel_rmse": float(
            np.sqrt(np.mean((originals - counterfactuals) ** 2))
        ),
        "changed_pixel_fraction": float(
            (difference.max(axis=-1) > pixel_threshold).mean()
        ),
        "pixel_threshold": float(pixel_threshold),
        "pixel_l1_valid_only": (
            float(sample_l1[valid].mean()) if valid.any() else None
        ),
    }

    # Report validity separately for each target class.
    for target in np.unique(targets):
        selected = targets == target
        class_name = CLASS_NAMES[int(target)]

        metrics[f"validity_target_{class_name}"] = float(
            valid[selected].mean()
        )
        metrics[f"n_target_{class_name}"] = int(selected.sum())

    return metrics


def save_grid(originals, counterfactuals, targets, cf_probabilities, path,
              max_examples=CFRL_EVAL_SAMPLES):
    """Save a grid comparing original images and their counterfactuals.

    Each row contains the original image, the counterfactual and an
    amplified difference image to make visual changes easier to inspect.
    """

    count = min(max_examples, len(originals))

    if count < 1:
        return

    fig, axes = plt.subplots(
        count, 3, figsize=(10, 2.8 * count), squeeze=False
    )

    predictions = cf_probabilities.argmax(axis=1)

    for i in range(count):
        difference = np.abs(originals[i] - counterfactuals[i])

        axes[i, 0].imshow(np.clip(originals[i], 0, 1))
        axes[i, 0].set_title("Original")

        axes[i, 1].imshow(np.clip(counterfactuals[i], 0, 1))

        target = int(targets[i])
        prediction = int(predictions[i])
        result = "OK" if target == prediction else "FAIL"

        axes[i, 1].set_title(
            f"CF: {result} | Target: {CLASS_NAMES[target]} | "
            f"P: {cf_probabilities[i, target]:.2f}"
        )

        # Amplify differences for visualization only.
        axes[i, 2].imshow(np.clip(difference * 3, 0, 1))
        axes[i, 2].set_title("Difference x3")

        for ax in axes[i]:
            ax.axis("off")

    fig.tight_layout()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def evaluate_arrays(originals, counterfactuals, targets, cf_probabilities,
                    output_dir, pixel_threshold=CFRL_EVAL_PIXEL_THRESHOLD,
                    max_examples=CFRL_EVAL_SAMPLES):
    """Evaluate counterfactual arrays and save metrics and visual results."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = calculate_metrics(
        originals,
        counterfactuals,
        targets,
        cf_probabilities,
        pixel_threshold,
    )

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    save_grid(
        originals,
        counterfactuals,
        targets,
        cf_probabilities,
        output_dir / "examples.png",
        max_examples,
    )

    return metrics


def evaluate_explainer(explainer, predictor, X_eval, batch_size, output_dir,
                       pixel_threshold=CFRL_EVAL_PIXEL_THRESHOLD,
                       max_examples=CFRL_EVAL_SAMPLES):
    """Generate and evaluate counterfactuals using a fitted CFRL explainer.

    The evaluation images must be separate from the training set.
    Each target is the opposite of the classifier's original prediction,
    rather than necessarily the opposite of the ground-truth label.
    """

    X_eval = np.asarray(X_eval, dtype=np.float32)

    if len(X_eval) == 0:
        raise ValueError("Evaluation dataset is empty.")

    original_probabilities = predictor(X_eval)
    original_predictions = original_probabilities.argmax(axis=1)

    # The classifier is binary: fake = 0 and real = 1.
    targets = 1 - original_predictions

    explanation = explainer.explain(
        X=X_eval,
        Y_t=targets,
        batch_size=batch_size,
    )

    counterfactuals = np.asarray(
        explanation.data["cf"]["X"],
        dtype=np.float32,
    )

    cf_probabilities = predictor(counterfactuals)

    metrics = evaluate_arrays(
        X_eval,
        counterfactuals,
        targets,
        cf_probabilities,
        output_dir,
        pixel_threshold,
        max_examples,
    )

    # Save the images and predictions for later analysis.
    np.savez_compressed(
        Path(output_dir) / "counterfactuals.npz",
        originals=X_eval,
        counterfactuals=counterfactuals,
        original_predictions=original_predictions,
        target_labels=targets,
        counterfactual_probabilities=cf_probabilities,
    )

    return metrics


def evaluate_saved_counterfactuals(run_name=CFRL_RUN_NAME,
                                   pixel_threshold=CFRL_EVAL_PIXEL_THRESHOLD,
                                   max_examples=CFRL_EVAL_SAMPLES):
    """Recalculate metrics for counterfactuals saved in a previous run.

    This function does not require the Actor or Critic to be loaded.
    It uses the original predictions and target probabilities saved
    during the previous evaluation.
    """

    source = CHECKPOINT_DIR / run_name / "sample_counterfactuals.npz"

    if not source.is_file():
        raise FileNotFoundError(f"Saved counterfactuals not found: {source}")

    with np.load(source, allow_pickle=False) as data:
        originals = data["originals"]
        counterfactuals = data["counterfactuals"]
        targets = data["target_labels"]
        cf_probabilities = data["counterfactual_probabilities"]

    output_dir = RESULTS_DIR / "cfrl_evaluation" / run_name

    metrics = evaluate_arrays(
        originals,
        counterfactuals,
        targets,
        cf_probabilities,
        output_dir,
        pixel_threshold,
        max_examples,
    )

    print("Evaluation of saved counterfactuals:")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    print(f"Results saved in: {output_dir}")

    return metrics