"""Evaluate CFRL counterfactuals without retraining the Actor.

Two entry points:
- `python -m src.cfrl.evaluate`: inspect saved sample_counterfactuals.npz.
- `evaluate_explainer(...)`: evaluate a fitted explainer on a separate image set.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Safe on headless training servers.
import matplotlib.pyplot as plt
import numpy as np

from src.config import (
    CHECKPOINT_DIR, RESULTS_DIR, CLASS_NAMES, CFRL_RUN_NAME,
    CFRL_EVAL_PIXEL_THRESHOLD, CFRL_EVAL_SAMPLES,
)


def calculate_metrics(originals, counterfactuals, targets, cf_probabilities,
                      pixel_threshold=CFRL_EVAL_PIXEL_THRESHOLD):
    """Compute model validity and pixel distances for RGB images in [0, 1]."""
    originals = np.asarray(originals, dtype=np.float32)
    counterfactuals = np.asarray(counterfactuals, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.int64).reshape(-1)
    cf_probabilities = np.asarray(cf_probabilities, dtype=np.float32)

    if originals.shape != counterfactuals.shape or originals.ndim != 4 or originals.shape[-1] != 3:
        raise ValueError("Expected matching NHWC RGB image arrays.")
    n = len(originals)
    if n == 0 or targets.shape != (n,) or cf_probabilities.shape != (n, len(CLASS_NAMES)):
        raise ValueError("Inconsistent target or probability arrays.")
    if not (0 <= pixel_threshold <= 1):
        raise ValueError("pixel_threshold must be between 0 and 1.")
    if not (np.isfinite(originals).all() and np.isfinite(counterfactuals).all()
            and np.isfinite(cf_probabilities).all()):
        raise ValueError("Images/probabilities contain non-finite values.")
    if np.any((targets < 0) | (targets >= cf_probabilities.shape[1])):
        raise ValueError("Target class index is out of bounds.")

    predictions = cf_probabilities.argmax(axis=1)
    valid = predictions == targets
    diff = np.abs(originals - counterfactuals)
    sample_l1 = diff.mean(axis=(1, 2, 3))

    metrics = {
        "n_samples": int(n),
        "validity": float(valid.mean()),
        "target_confidence": float(cf_probabilities[np.arange(n), targets].mean()),
        "pixel_l1": float(sample_l1.mean()),
        "pixel_rmse": float(np.sqrt(np.mean((originals - counterfactuals) ** 2))),
        "changed_pixel_fraction": float((diff.max(axis=-1) > pixel_threshold).mean()),
        "pixel_threshold": float(pixel_threshold),
    }
    if valid.any():
        metrics["pixel_l1_valid_only"] = float(sample_l1[valid].mean())
    else:
        metrics["pixel_l1_valid_only"] = None

    for target in np.unique(targets):
        subset = targets == target
        metrics[f"validity_target_{CLASS_NAMES[int(target)]}"] = float(valid[subset].mean())
        metrics[f"n_target_{CLASS_NAMES[int(target)]}"] = int(subset.sum())

    return metrics


def save_grid(originals, counterfactuals, targets, cf_probabilities, path,
              max_examples=CFRL_EVAL_SAMPLES):
    """Save original / counterfactual / amplified absolute difference grid."""
    count = min(max_examples, len(originals))
    if count < 1:
        return
    fig, axes = plt.subplots(count, 3, figsize=(10, 2.8 * count), squeeze=False)
    predictions = cf_probabilities.argmax(axis=1)

    for i in range(count):
        difference = np.abs(originals[i] - counterfactuals[i])
        axes[i, 0].imshow(np.clip(originals[i], 0, 1))
        axes[i, 0].set_title("Original")
        axes[i, 1].imshow(np.clip(counterfactuals[i], 0, 1))
        target = int(targets[i])
        pred = int(predictions[i])
        result = "OK" if target == pred else "FAIL"
        axes[i, 1].set_title(
            f"CF: {result} | target={CLASS_NAMES[target]} | p={cf_probabilities[i, target]:.2f}"
        )
        axes[i, 2].imshow(np.clip(difference * 3, 0, 1))
        axes[i, 2].set_title("|Difference| x3 (visualization)")
        for ax in axes[i]:
            ax.axis("off")

    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def evaluate_arrays(originals, counterfactuals, targets, cf_probabilities,
                    output_dir, pixel_threshold=0.05, max_examples=CFRL_EVAL_SAMPLES):
    """Evaluate and save reproducible metrics + image comparison."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = calculate_metrics(originals, counterfactuals, targets,
                                cf_probabilities, pixel_threshold)
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    save_grid(originals, counterfactuals, targets, cf_probabilities,
              output_dir / "examples.png", max_examples=max_examples)
    return metrics


def evaluate_explainer(explainer, predictor, X_eval, batch_size, output_dir,
                       pixel_threshold=0.05, max_examples=CFRL_EVAL_SAMPLES):
    """Evaluate a FITTED explainer on X_eval, which must be disjoint from training data.

    Counterfactual target is the opposite of the classifier's ORIGINAL prediction,
    not necessarily the opposite of the ground-truth label.
    """
    X_eval = np.asarray(X_eval, dtype=np.float32)
    if len(X_eval) < 1:
        raise ValueError("X_eval is empty.")
    original_probabilities = predictor(X_eval)
    original_predictions = original_probabilities.argmax(axis=1)
    targets = 1 - original_predictions  # Binary fake/real classifier.

    explanation = explainer.explain(X=X_eval, Y_t=targets, batch_size=batch_size)
    counterfactuals = np.asarray(explanation.data["cf"]["X"], dtype=np.float32)
    cf_probabilities = predictor(counterfactuals)

    output_dir = Path(output_dir)
    metrics = evaluate_arrays(X_eval, counterfactuals, targets, cf_probabilities,
                              output_dir, pixel_threshold, max_examples)
    np.savez_compressed(
        output_dir / "counterfactuals.npz",
        originals=X_eval, counterfactuals=counterfactuals,
        original_predictions=original_predictions,
        target_labels=targets,
        counterfactual_probabilities=cf_probabilities,
    )
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate saved CFRL counterfactuals.")
    parser.add_argument("--run-name", default=CFRL_RUN_NAME)
    parser.add_argument("--pixel-threshold", type=float, default=CFRL_EVAL_PIXEL_THRESHOLD)
    parser.add_argument("--examples", type=int, default=CFRL_EVAL_SAMPLES)
    args = parser.parse_args()

    source = CHECKPOINT_DIR / args.run_name / "sample_counterfactuals.npz"
    if not source.exists():
        parser.error(f"Saved counterfactuals not found: {source}")
    with np.load(source, allow_pickle=False) as data:
        originals = data["originals"]
        counterfactuals = data["counterfactuals"]
        targets = data["target_labels"]
        cf_probabilities = data["counterfactual_probabilities"]

    output_dir = RESULTS_DIR / "cfrl_evaluation" / args.run_name
    metrics = evaluate_arrays(originals, counterfactuals, targets, cf_probabilities,
                              output_dir, args.pixel_threshold, args.examples)
    print("\nEvaluation of saved IN-SAMPLE examples (not held-out validation):")
    for key, value in metrics.items():
        print(f"  {key}: {value}")
    print(f"Metrics and comparison images saved in: {output_dir}")


if __name__ == "__main__":
    main()
