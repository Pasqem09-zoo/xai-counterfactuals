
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

from matplotlib.colors import LogNorm
from skimage.color import rgb2lab
from contextlib import redirect_stdout
from io import StringIO

from src.config import (
    CHECKPOINT_DIR,
    RESULTS_DIR,
    CLASS_NAMES,
    CFRL_RUN_NAME,
    CFRL_EVAL_PIXEL_THRESHOLD,
    CFRL_EVAL_SAMPLES,
    CFRL_COLOR_HIST_SAMPLES,
)
from src.cfrl.utils import print_evaluation_report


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
        subset = targets == target
        class_name = CLASS_NAMES[int(target)]

        metrics[f"validity_target_{class_name}"] = float(valid[subset].mean())

        metrics[f"target_confidence_{class_name}"] = float(
            cf_probabilities[subset, target].mean()
        )

        metrics[f"n_target_{class_name}"] = int(subset.sum())

    return metrics





def save_grid(
    originals,
    counterfactuals,
    targets,
    cf_probabilities,
    path,
    max_examples=CFRL_EVAL_SAMPLES,
    examples_per_row=4,
):
    """Save horizontal original / CF / difference comparison grid."""

    import math

    count = min(max_examples, len(originals))

    if count < 1:
        return

    examples_per_row = max(1, examples_per_row)
    n_rows = math.ceil(count / examples_per_row)

    fig, axes = plt.subplots(
        n_rows,
        examples_per_row * 3,
        figsize=(5.2 * examples_per_row, 3.2 * n_rows),
        squeeze=False,
    )

    predictions = cf_probabilities.argmax(axis=1)

    for i in range(count):

        row = i // examples_per_row
        group = i % examples_per_row
        col = group * 3

        difference = np.abs(
            originals[i] - counterfactuals[i]
        )

        axes[row, col].imshow(
            np.clip(originals[i], 0, 1)
        )
        axes[row, col].set_title(
            "Original", fontsize=9
        )

        axes[row, col + 1].imshow(
            np.clip(counterfactuals[i], 0, 1)
        )

        target = int(targets[i])
        pred = int(predictions[i])

        result = "OK" if target == pred else "FAIL"

        axes[row, col + 1].set_title(
            f"CF: {result} | P={cf_probabilities[i, target]:.2f}",
            fontsize=9,
        )

        axes[row, col + 2].imshow(
            np.clip(difference * 3, 0, 1)
        )

        axes[row, col + 2].set_title(
            "Difference x3", fontsize=9
        )

        for j in range(3):
            axes[row, col + j].axis("off")

    # Hide unused axes
    for ax in axes.flat:
        if not ax.has_data():
            ax.axis("off")

    fig.tight_layout()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)






def save_color_histogram_2d(originals, counterfactuals, path,
                            max_samples=CFRL_COLOR_HIST_SAMPLES, bins=64):
    """Compare original and counterfactual color distributions in CIELAB space.

    The a* and b* channels describe image chromaticity.
    Both histograms use the same bins and normalized frequency scale.
    """

    count = min(max_samples, len(originals))

    if count < 1:
        return

    # Select the same random images from both datasets.
    rng = np.random.default_rng(42)
    indices = rng.choice(len(originals), count, replace=False)

    lab_originals = rgb2lab(np.clip(originals[indices], 0, 1))
    lab_counterfactuals = rgb2lab(np.clip(counterfactuals[indices], 0, 1))

    # Extract chromatic channels.
    a_original = lab_originals[..., 1].ravel()
    b_original = lab_originals[..., 2].ravel()
    a_cf = lab_counterfactuals[..., 1].ravel()
    b_cf = lab_counterfactuals[..., 2].ravel()

    color_range = [[-110, 110], [-110, 110]]

    hist_original, a_edges, b_edges = np.histogram2d(
        a_original, b_original, bins=bins, range=color_range
    )

    hist_cf, _, _ = np.histogram2d(
        a_cf, b_cf, bins=[a_edges, b_edges]
    )

    # Normalize both histograms.
    hist_original /= hist_original.sum()
    hist_cf /= hist_cf.sum()

    positive = np.concatenate([
        hist_original[hist_original > 0],
        hist_cf[hist_cf > 0]
    ])

    vmax = positive.max()
    vmin = max(positive.min(), vmax * 1e-4)
    norm = LogNorm(vmin=vmin, vmax=vmax)

    # Create two plots and a separate colorbar area.
    fig = plt.figure(figsize=(13, 5), constrained_layout=True)
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.045])

    axes = [
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1])
    ]
    colorbar_ax = fig.add_subplot(grid[0, 2])

    histograms = [hist_original, hist_cf]
    titles = ["Original images", "Counterfactual images"]

    for ax, hist, title in zip(axes, histograms, titles):
        mesh = ax.pcolormesh(
            a_edges, b_edges, hist.T,
            cmap="magma",
            norm=norm,
            shading="auto"
        )

        ax.set_title(title)
        ax.set_xlabel("a* (green - red)")
        ax.set_ylabel("b* (blue - yellow)")
        ax.set_xlim(-110, 110)
        ax.set_ylim(-110, 110)
        ax.set_aspect("equal")

    fig.colorbar(
        mesh,
        cax=colorbar_ax,
        label="Relative frequency (log scale)"
    )

    fig.suptitle(f"CIELAB color distribution - {count} images")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)





def save_color_histogram_3d(originals, counterfactuals, path, max_samples=100, bins=20):
    """Save 3D color histograms in Lab space using the L*, a* and b* channels."""

    count = min(max_samples, len(originals))

    originals = np.asarray(originals[:count], dtype=np.float32)
    counterfactuals = np.asarray(counterfactuals[:count], dtype=np.float32)

    lab_originals = rgb2lab(originals).reshape(-1, 3)
    lab_counterfactuals = rgb2lab(counterfactuals).reshape(-1, 3)

    hist_orig, edges = np.histogramdd(lab_originals, bins=bins)
    hist_cf, _ = np.histogramdd(lab_counterfactuals, bins=edges)

    x_centers = (edges[0][:-1] + edges[0][1:]) / 2
    y_centers = (edges[1][:-1] + edges[1][1:]) / 2
    z_centers = (edges[2][:-1] + edges[2][1:]) / 2

    X, Y, Z = np.meshgrid(x_centers, y_centers, z_centers, indexing="ij")

    fig = plt.figure(figsize=(14, 6))

    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    mask1 = hist_orig.ravel() > 0
    ax1.scatter(
        X.ravel()[mask1],
        Y.ravel()[mask1],
        Z.ravel()[mask1],
        s=np.clip(hist_orig.ravel()[mask1], 1, 30),
        alpha=0.35,
    )
    ax1.set_title("Original images - Lab 3D histogram")
    ax1.set_xlabel("L*")
    ax1.set_ylabel("a*")
    ax1.set_zlabel("b*")

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    mask2 = hist_cf.ravel() > 0
    ax2.scatter(
        X.ravel()[mask2],
        Y.ravel()[mask2],
        Z.ravel()[mask2],
        s=np.clip(hist_cf.ravel()[mask2], 1, 30),
        alpha=0.35,
    )
    ax2.set_title("Counterfactual images - Lab 3D histogram")
    ax2.set_xlabel("L*")
    ax2.set_ylabel("a*")
    ax2.set_zlabel("b*")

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

    save_color_histogram_2d(
        originals,
        counterfactuals,
        output_dir / "color_histogram_2d_lab.png"
    )

    save_color_histogram_3d(
        originals,
        counterfactuals,
        output_dir / "color_histogram_3d_lab.png",
        max_samples=100,
    )

    # Generate and save the formatted evaluation report.
    report_buffer = StringIO()

    with redirect_stdout(report_buffer):
        print_evaluation_report(metrics)

    report = report_buffer.getvalue()

    report_path = output_dir / "evaluation_report.txt"
    report_path.write_text(report, encoding="utf-8")

    # Display the report in the terminal.
    print(report, end="")
    print(f"Evaluation report saved to: {report_path}")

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

    source = RESULTS_DIR / "cfrl_evaluation" / run_name / "counterfactuals.npz"

    if not source.is_file():
        raise FileNotFoundError(f"Saved counterfactuals not found: {source}")

    with np.load(source, allow_pickle=False) as data:
        originals = data["originals"]
        counterfactuals = data["counterfactuals"]
        targets = data["target_labels"]
        cf_probabilities = data["counterfactual_probabilities"]

    output_dir = source.parent

    metrics = evaluate_arrays(
        originals,
        counterfactuals,
        targets,
        cf_probabilities,
        output_dir,
        pixel_threshold,
        max_examples,
    )

    print(f"\nResults saved in: {output_dir}")

    return metrics