
"""Perceptual evaluation of saved CFRL counterfactuals.

Computes SSIM and LPIPS from a counterfactuals.npz archive.
Results are saved locally, without modifying the trained model.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from skimage.metrics import structural_similarity


def calculate_ssim(originals, counterfactuals):
    """Calculate SSIM for each original-counterfactual pair."""

    scores = []

    for original, counterfactual in zip(
        originals, counterfactuals
    ):
        score = structural_similarity(
            original,
            counterfactual,
            channel_axis=-1,
            data_range=1.0,
        )
        scores.append(score)

    return np.asarray(scores, dtype=np.float32)


def calculate_lpips(
    originals,
    counterfactuals,
    batch_size=8,
    device="auto",
):
    """Calculate LPIPS using a pretrained AlexNet backbone."""

    import lpips

    if device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(device)

    model = lpips.LPIPS(
        net="alex",
        verbose=False,
    ).to(device).eval()

    scores = []

    with torch.inference_mode():

        for start in range(0, len(originals), batch_size):

            end = min(start + batch_size, len(originals))

            # NHWC -> NCHW
            original_batch = torch.from_numpy(
                originals[start:end].transpose(0, 3, 1, 2).copy()
            ).to(device)

            cf_batch = torch.from_numpy(
                counterfactuals[start:end].transpose(0, 3, 1, 2).copy()
            ).to(device)

            # LPIPS expects RGB values in [-1, 1].
            original_batch = original_batch * 2.0 - 1.0
            cf_batch = cf_batch * 2.0 - 1.0

            distances = model(
                original_batch,
                cf_batch,
            ).reshape(-1)

            scores.extend(distances.cpu().numpy())

    return np.asarray(scores, dtype=np.float32), str(device)


def evaluate_perceptual(
    input_path,
    batch_size=8,
    device="auto",
):
    """Load counterfactuals, calculate metrics and save results."""

    input_path = Path(input_path).expanduser().resolve()

    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    with np.load(input_path, allow_pickle=False) as archive:

        if "originals" not in archive or "counterfactuals" not in archive:
            raise ValueError(
                "Archive must contain originals and counterfactuals."
            )

        originals = np.asarray(
            archive["originals"], dtype=np.float32
        )

        counterfactuals = np.asarray(
            archive["counterfactuals"], dtype=np.float32
        )

    if originals.shape != counterfactuals.shape:
        raise ValueError("Image arrays must have the same shape.")

    if originals.ndim != 4 or originals.shape[-1] != 3:
        raise ValueError("Expected NHWC RGB images.")

    if len(originals) == 0:
        raise ValueError("No images found.")

    if batch_size < 1:
        raise ValueError("Batch size must be positive.")

    if not (
        np.isfinite(originals).all()
        and np.isfinite(counterfactuals).all()
    ):
        raise ValueError("Images contain non-finite values.")

    if (
        originals.min() < 0 or originals.max() > 1
        or counterfactuals.min() < 0 or counterfactuals.max() > 1
    ):
        raise ValueError("Expected RGB values in [0, 1].")

    print(f"Loaded {len(originals)} image pairs.")
    print("Calculating SSIM...")

    ssim_scores = calculate_ssim(
        originals, counterfactuals
    )

    print("Calculating LPIPS...")

    lpips_scores, selected_device = calculate_lpips(
        originals,
        counterfactuals,
        batch_size=batch_size,
        device=device,
    )


    # Aggregate results.
    metrics = {
        "n_samples": int(len(originals)),
        "device": selected_device,

        "ssim": {
            "description": (
                "Structural similarity based on luminance, "
                "contrast and local image structure."
            ),
            "range": "[-1, 1] (theoretical)",
            "best": 1.0,
            "worst": -1.0,
            "mean": float(ssim_scores.mean()),
            "std": float(ssim_scores.std()),
        },

        "lpips": {
            "description": (
                "Perceptual distance between deep image features "
                "extracted by a pretrained AlexNet."
            ),
            "range": "[0, +infinity); no universal finite upper bound",
            "best": 0.0,
            "worst": "No fixed maximum",
            "mean": float(lpips_scores.mean()),
            "std": float(lpips_scores.std()),
            "backbone": "AlexNet",
        },
    }

    # Save results in a separate folder.
    output_dir = input_path.parent / "perceptual_evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(
        output_dir / "perceptual_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics, file, indent=4)

    # Save individual scores.
    np.savez_compressed(
        output_dir / "perceptual_metrics_per_image.npz",
        ssim=ssim_scores,
        lpips=lpips_scores,
    )

    # Human-readable evaluation summary.
    summary = f"""
============================================================
              PERCEPTUAL EVALUATION SUMMARY
============================================================

Number of image pairs: {metrics['n_samples']}

------------------------------------------------------------
1. SSIM - Structural Similarity Index
------------------------------------------------------------

Description:
Measures image similarity based on luminance, contrast
and local structural information.

Range:       [-1, 1] (theoretical)
Best value:  1 (identical images)
Worst value: -1 (maximum theoretical dissimilarity)

Observed mean: {metrics['ssim']['mean']:.4f}
Standard deviation: {metrics['ssim']['std']:.4f}

Interpretation:
Higher values indicate greater structural similarity.

------------------------------------------------------------
2. LPIPS - Learned Perceptual Image Patch Similarity
------------------------------------------------------------

Description:
Measures perceptual distance using deep features
extracted by a pretrained AlexNet.

Range:       [0, +infinity); no universal finite upper bound
Best value:  0 (identical images)
Worst value: No fixed maximum

Backbone: AlexNet

Observed mean: {metrics['lpips']['mean']:.4f}
Standard deviation: {metrics['lpips']['std']:.4f}

Interpretation:
Lower values indicate greater perceptual similarity.

------------------------------------------------------------
Device: {metrics['device']}
============================================================
"""

    summary_path = output_dir / "perceptual_summary.txt"

    with open(summary_path, "w", encoding="utf-8") as file:
        file.write(summary)

    print(summary)
    print(f"Results saved in: {output_dir}")

    return metrics


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate CFRL counterfactuals using SSIM and LPIPS."
    )

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to counterfactuals.npz.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
    )

    args = parser.parse_args()

    evaluate_perceptual(
        input_path=args.input,
        batch_size=args.batch_size,
        device=args.device,
    )


if __name__ == "__main__":
    main()
