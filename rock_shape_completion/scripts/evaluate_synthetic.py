#!/usr/bin/env python3

import argparse
import csv
import inspect
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from rock_shape_completion.model import PointCompletionNet


# ============================================================
# Utility functions
# ============================================================

def find_project_root() -> Path:
    """
    This script is expected at:
        rock_shape_completion/scripts/evaluate_synthetic.py

    Therefore the project root is one directory above scripts/.
    """
    return Path(__file__).resolve().parent.parent


def build_model(
    latent_dim: int,
    output_points: int,
    coarse_points: int,
) -> PointCompletionNet:
    """
    Construct PointCompletionNet while tolerating minor differences in
    constructor argument names.
    """
    signature = inspect.signature(PointCompletionNet)
    parameters = signature.parameters

    kwargs = {}

    if "latent_dim" in parameters:
        kwargs["latent_dim"] = latent_dim

    if "output_points" in parameters:
        kwargs["output_points"] = output_points
    elif "num_output_points" in parameters:
        kwargs["num_output_points"] = output_points
    elif "missing_points" in parameters:
        kwargs["missing_points"] = output_points

    if "coarse_points" in parameters:
        kwargs["coarse_points"] = coarse_points
    elif "coarse_size" in parameters:
        kwargs["coarse_size"] = coarse_points
    elif "num_coarse" in parameters:
        kwargs["num_coarse"] = coarse_points

    try:
        model = PointCompletionNet(**kwargs)
    except TypeError as exc:
        print("\nERROR: Could not construct PointCompletionNet.")
        print(f"Detected constructor signature: {signature}")
        print(f"Attempted arguments: {kwargs}")
        raise exc

    return model


def resolve_complete_path(
    partial_path: Path,
    complete_dir: Path,
) -> Path:
    """
    Find the matching complete cloud for a partial sample.

    Expected common pattern:
        rock_001_..._partial.npy
        rock_001_..._complete.npy
    """
    name = partial_path.name

    candidates = [
        complete_dir / name.replace("_partial.npy", "_complete.npy"),
        complete_dir / name.replace("partial.npy", "complete.npy"),
        complete_dir / name,
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"No matching complete cloud found for:\n"
        f"  {partial_path}\n"
        f"Checked:\n"
        + "\n".join(f"  {candidate}" for candidate in candidates)
    )


def extract_sample_id(partial_path: Path) -> str:
    name = partial_path.stem

    if name.endswith("_partial"):
        name = name[:-8]

    return name


def extract_rock_id(sample_id: str) -> str:
    """
    Extract rock_XXX from a sample name.
    """
    match = re.search(r"(rock_\d+)", sample_id)

    if match:
        return match.group(1)

    # Fallback: group by everything before the final view identifier.
    parts = sample_id.split("_")

    if len(parts) >= 2:
        return "_".join(parts[:2])

    return sample_id


# ============================================================
# Metrics
# ============================================================

@torch.no_grad()
def chamfer_distance_l2(
    predicted: torch.Tensor,
    target: torch.Tensor,
) -> float:
    """
    Symmetric Chamfer distance using Euclidean L2 distances.

    predicted: [N, 3]
    target:    [M, 3]

    CD = 0.5 * (
        mean_p min_q ||p-q||_2
        +
        mean_q min_p ||q-p||_2
    )
    """
    distances = torch.cdist(
        predicted.unsqueeze(0),
        target.unsqueeze(0),
        p=2,
    ).squeeze(0)

    pred_to_gt = distances.min(dim=1).values.mean()
    gt_to_pred = distances.min(dim=0).values.mean()

    return float(
        0.5 * (pred_to_gt + gt_to_pred)
    )


def centroid(points: np.ndarray) -> np.ndarray:
    return np.mean(points, axis=0)


def extent(points: np.ndarray) -> np.ndarray:
    return np.max(points, axis=0) - np.min(points, axis=0)


def euclidean_error(
    predicted: np.ndarray,
    ground_truth: np.ndarray,
) -> float:
    return float(
        np.linalg.norm(predicted - ground_truth)
    )


def relative_extent_error_percent(
    predicted_extent: np.ndarray,
    gt_extent: np.ndarray,
    epsilon: float = 1e-8,
) -> np.ndarray:
    denominator = np.maximum(
        np.abs(gt_extent),
        epsilon,
    )

    return (
        np.abs(predicted_extent - gt_extent)
        / denominator
        * 100.0
    )


def centroid_improvement_percent(
    predicted_error: float,
    visible_error: float,
    epsilon: float = 1e-12,
) -> float:
    """
    Positive:
        completed prediction improved centroid estimate.

    Zero:
        no improvement.

    Negative:
        completed prediction is worse than visible centroid.
    """
    if abs(visible_error) < epsilon:
        return float("nan")

    return (
        (visible_error - predicted_error)
        / visible_error
        * 100.0
    )


def safe_mean(values):
    arr = np.asarray(values, dtype=np.float64)
    return float(np.nanmean(arr))


def safe_std(values):
    arr = np.asarray(values, dtype=np.float64)
    return float(np.nanstd(arr, ddof=0))


def safe_median(values):
    arr = np.asarray(values, dtype=np.float64)
    return float(np.nanmedian(arr))


# ============================================================
# Main evaluation
# ============================================================

def evaluate(args):
    project_root = find_project_root()

    dataset_root = (
        project_root
        / "data"
        / "final_evaluation"
        / args.dataset_name
        / "val"
    )

    partial_dir = dataset_root / "partial"
    complete_dir = dataset_root / "complete"

    checkpoint_path = Path(args.checkpoint)

    if not checkpoint_path.is_absolute():
        checkpoint_path = project_root / checkpoint_path

    output_dir = (
        project_root
        / "evaluation"
        / "synthetic"
        / args.experiment_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not partial_dir.exists():
        raise FileNotFoundError(
            f"Partial directory not found:\n{partial_dir}"
        )

    if not complete_dir.exists():
        raise FileNotFoundError(
            f"Complete directory not found:\n{complete_dir}"
        )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found:\n{checkpoint_path}"
        )

    partial_files = sorted(
        partial_dir.glob("*.npy")
    )

    if not partial_files:
        raise RuntimeError(
            f"No .npy files found in:\n{partial_dir}"
        )

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(args.device)

    print()
    print("=" * 70)
    print("SYNTHETIC SHAPE-COMPLETION EVALUATION")
    print("=" * 70)
    print(f"Experiment       : {args.experiment_name}")
    print(f"Dataset          : {args.dataset_name}")
    print(f"Validation set   : {dataset_root}")
    print(f"Checkpoint       : {checkpoint_path}")
    print(f"Samples found    : {len(partial_files)}")
    print(f"Device           : {device}")
    print(f"Latent dimension : {args.latent_dim}")
    print(f"Missing output   : {args.output_points}")
    print(f"Coarse points    : {args.coarse_points}")
    print("=" * 70)
    print()

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = build_model(
        latent_dim=args.latent_dim,
        output_points=args.output_points,
        coarse_points=args.coarse_points,
    )

    state_dict = torch.load(
        checkpoint_path,
        map_location=device,
    )

    model.load_state_dict(state_dict)

    model = model.to(device)
    model.eval()

    # --------------------------------------------------------
    # Evaluation
    # --------------------------------------------------------

    sample_rows = []

    for index, partial_path in enumerate(
        partial_files,
        start=1,
    ):
        complete_path = resolve_complete_path(
            partial_path,
            complete_dir,
        )

        partial_np = np.load(partial_path).astype(
            np.float32
        )

        complete_gt_np = np.load(complete_path).astype(
            np.float32
        )

        if (
            partial_np.ndim != 2
            or partial_np.shape[1] != 3
        ):
            raise ValueError(
                f"Unexpected partial shape "
                f"{partial_np.shape}: {partial_path}"
            )

        if (
            complete_gt_np.ndim != 2
            or complete_gt_np.shape[1] != 3
        ):
            raise ValueError(
                f"Unexpected complete shape "
                f"{complete_gt_np.shape}: {complete_path}"
            )

        partial_tensor = torch.from_numpy(
            partial_np
        ).unsqueeze(0).to(device)

        with torch.no_grad():
            predicted_coarse, predicted_missing = model(
                partial_tensor
            )

            predicted_complete = torch.cat(
                [
                    partial_tensor,
                    predicted_missing,
                ],
                dim=1,
            )

        predicted_complete_tensor = (
            predicted_complete[0]
        )

        complete_gt_tensor = torch.from_numpy(
            complete_gt_np
        ).to(device)

        predicted_complete_np = (
            predicted_complete_tensor
            .detach()
            .cpu()
            .numpy()
        )

        # ----------------------------------------------------
        # Chamfer distance
        # ----------------------------------------------------

        chamfer = chamfer_distance_l2(
            predicted_complete_tensor,
            complete_gt_tensor,
        )

        # ----------------------------------------------------
        # Centroids
        # ----------------------------------------------------

        partial_centroid = centroid(partial_np)

        predicted_centroid = centroid(
            predicted_complete_np
        )

        gt_centroid = centroid(
            complete_gt_np
        )

        visible_centroid_error = euclidean_error(
            partial_centroid,
            gt_centroid,
        )

        predicted_centroid_error = euclidean_error(
            predicted_centroid,
            gt_centroid,
        )

        improvement_percent = (
            centroid_improvement_percent(
                predicted_centroid_error,
                visible_centroid_error,
            )
        )

        # ----------------------------------------------------
        # Extents
        # ----------------------------------------------------

        predicted_extent = extent(
            predicted_complete_np
        )

        gt_extent = extent(
            complete_gt_np
        )

        extent_errors = (
            relative_extent_error_percent(
                predicted_extent,
                gt_extent,
            )
        )

        extent_error_x = float(
            extent_errors[0]
        )

        extent_error_y = float(
            extent_errors[1]
        )

        extent_error_z = float(
            extent_errors[2]
        )

        mean_extent_error = float(
            np.mean(extent_errors)
        )

        # ----------------------------------------------------
        # Metadata
        # ----------------------------------------------------

        sample_id = extract_sample_id(
            partial_path
        )

        rock_id = extract_rock_id(
            sample_id
        )

        sample_rows.append(
            {
                "sample_id": sample_id,
                "rock_id": rock_id,

                "partial_points": int(
                    partial_np.shape[0]
                ),

                "predicted_complete_points": int(
                    predicted_complete_np.shape[0]
                ),

                "gt_complete_points": int(
                    complete_gt_np.shape[0]
                ),

                "chamfer_l2": chamfer,

                "visible_centroid_error": (
                    visible_centroid_error
                ),

                "predicted_centroid_error": (
                    predicted_centroid_error
                ),

                "centroid_improvement_percent": (
                    improvement_percent
                ),

                "predicted_extent_x": float(
                    predicted_extent[0]
                ),

                "predicted_extent_y": float(
                    predicted_extent[1]
                ),

                "predicted_extent_z": float(
                    predicted_extent[2]
                ),

                "gt_extent_x": float(
                    gt_extent[0]
                ),

                "gt_extent_y": float(
                    gt_extent[1]
                ),

                "gt_extent_z": float(
                    gt_extent[2]
                ),

                "extent_error_x_percent": (
                    extent_error_x
                ),

                "extent_error_y_percent": (
                    extent_error_y
                ),

                "extent_error_z_percent": (
                    extent_error_z
                ),

                "mean_extent_error_percent": (
                    mean_extent_error
                ),
            }
        )

        if (
            index == 1
            or index % args.print_every == 0
            or index == len(partial_files)
        ):
            print(
                f"[{index:4d}/{len(partial_files):4d}] "
                f"{sample_id} | "
                f"CD={chamfer:.6f} | "
                f"Centroid={predicted_centroid_error:.6f} | "
                f"Improve={improvement_percent:+.2f}% | "
                f"Extent={mean_extent_error:.2f}%"
            )

    # ========================================================
    # Save per-sample CSV
    # ========================================================

    samples_csv = output_dir / "samples.csv"

    with samples_csv.open(
        "w",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=sample_rows[0].keys(),
        )

        writer.writeheader()
        writer.writerows(sample_rows)

    # ========================================================
    # Per-rock aggregation / repeatability
    # ========================================================

    grouped = defaultdict(list)

    for row in sample_rows:
        grouped[row["rock_id"]].append(row)

    rock_rows = []

    for rock_id in sorted(grouped.keys()):
        rows = grouped[rock_id]

        centroid_errors = [
            row["predicted_centroid_error"]
            for row in rows
        ]

        visible_errors = [
            row["visible_centroid_error"]
            for row in rows
        ]

        improvements = [
            row["centroid_improvement_percent"]
            for row in rows
        ]

        chamfers = [
            row["chamfer_l2"]
            for row in rows
        ]

        extent_errors = [
            row["mean_extent_error_percent"]
            for row in rows
        ]

        rock_rows.append(
            {
                "rock_id": rock_id,
                "views": len(rows),

                "mean_chamfer_l2": safe_mean(
                    chamfers
                ),

                "std_chamfer_l2": safe_std(
                    chamfers
                ),

                "mean_visible_centroid_error": (
                    safe_mean(visible_errors)
                ),

                "mean_predicted_centroid_error": (
                    safe_mean(centroid_errors)
                ),

                # Repeatability:
                # variation of centroid error across views
                "centroid_repeatability_std": (
                    safe_std(centroid_errors)
                ),

                "centroid_improvement_percent": (
                    centroid_improvement_percent(
                        safe_mean(centroid_errors),
                        safe_mean(visible_errors),
                    )
                ),

                "mean_samplewise_centroid_improvement_percent": (
                    safe_mean(improvements)
                ),

                "mean_extent_error_percent": (
                    safe_mean(extent_errors)
                ),

                # Repeatability:
                # variation of extent error across views
                "extent_repeatability_std_percent": (
                    safe_std(extent_errors)
                ),
            }
        )

    rocks_csv = output_dir / "rocks.csv"

    with rocks_csv.open(
        "w",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=rock_rows[0].keys(),
        )

        writer.writeheader()
        writer.writerows(rock_rows)

    # ========================================================
    # Overall model summary
    # ========================================================

    chamfers = [
        row["chamfer_l2"]
        for row in sample_rows
    ]

    visible_errors = [
        row["visible_centroid_error"]
        for row in sample_rows
    ]

    centroid_errors = [
        row["predicted_centroid_error"]
        for row in sample_rows
    ]

    improvements = [
        row["centroid_improvement_percent"]
        for row in sample_rows
    ]

    extent_x_errors = [
        row["extent_error_x_percent"]
        for row in sample_rows
    ]

    extent_y_errors = [
        row["extent_error_y_percent"]
        for row in sample_rows
    ]

    extent_z_errors = [
        row["extent_error_z_percent"]
        for row in sample_rows
    ]

    mean_extent_errors = [
        row["mean_extent_error_percent"]
        for row in sample_rows
    ]

    centroid_repeatability = [
        row["centroid_repeatability_std"]
        for row in rock_rows
    ]

    extent_repeatability = [
        row["extent_repeatability_std_percent"]
        for row in rock_rows
    ]

    # How frequently completion improves centroid localization.
    improved_samples = sum(
        1
        for value in improvements
        if np.isfinite(value) and value > 0.0
    )

    valid_improvement_samples = sum(
        1
        for value in improvements
        if np.isfinite(value)
    )

    if valid_improvement_samples > 0:
        improved_fraction_percent = (
            improved_samples
            / valid_improvement_samples
            * 100.0
        )
    else:
        improved_fraction_percent = float("nan")

    summary = {
        "experiment_name": args.experiment_name,
        "dataset_name": args.dataset_name,
        "checkpoint": str(checkpoint_path),

        "num_samples": len(sample_rows),
        "num_rocks": len(rock_rows),

        "mean_chamfer_l2": safe_mean(chamfers),
        "std_chamfer_l2": safe_std(chamfers),
        "median_chamfer_l2": safe_median(chamfers),

        "mean_visible_centroid_error": (
            safe_mean(visible_errors)
        ),

        "std_visible_centroid_error": (
            safe_std(visible_errors)
        ),

        "mean_predicted_centroid_error": (
            safe_mean(centroid_errors)
        ),

        "std_predicted_centroid_error": (
            safe_std(centroid_errors)
        ),

        "median_predicted_centroid_error": (
            safe_median(centroid_errors)
        ),

        "centroid_improvement_percent": (
            centroid_improvement_percent(
                safe_mean(centroid_errors),
                safe_mean(visible_errors),
            )
        ),

        "mean_samplewise_centroid_improvement_percent": (
            safe_mean(improvements)
        ),
        
        "median_centroid_improvement_percent": (
            safe_median(improvements)
        ),

        "samples_improved_percent": (
            improved_fraction_percent
        ),

        "mean_extent_error_x_percent": (
            safe_mean(extent_x_errors)
        ),

        "mean_extent_error_y_percent": (
            safe_mean(extent_y_errors)
        ),

        "mean_extent_error_z_percent": (
            safe_mean(extent_z_errors)
        ),

        "mean_extent_error_percent": (
            safe_mean(mean_extent_errors)
        ),

        "std_extent_error_percent": (
            safe_std(mean_extent_errors)
        ),

        "mean_centroid_repeatability_std": (
            safe_mean(centroid_repeatability)
        ),

        "mean_extent_repeatability_std_percent": (
            safe_mean(extent_repeatability)
        ),
    }

    summary_csv = output_dir / "summary.csv"

    with summary_csv.open(
        "w",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=summary.keys(),
        )

        writer.writeheader()
        writer.writerow(summary)

    # ========================================================
    # Terminal summary
    # ========================================================

    print()
    print("=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)

    print(
        f"Validation samples                 : "
        f"{len(sample_rows)}"
    )

    print(
        f"Unique rocks                       : "
        f"{len(rock_rows)}"
    )

    print()

    print(
        f"Chamfer L2                         : "
        f"{summary['mean_chamfer_l2']:.6f} "
        f"± {summary['std_chamfer_l2']:.6f}"
    )

    print()

    print(
        f"Visible centroid error             : "
        f"{summary['mean_visible_centroid_error']:.6f}"
    )

    print(
        f"Predicted centroid error           : "
        f"{summary['mean_predicted_centroid_error']:.6f}"
    )

    print(
        f"Centroid improvement               : "
        f"{summary['centroid_improvement_percent']:+.2f}%"
    )

    print(
        f"Samples with centroid improvement  : "
        f"{summary['samples_improved_percent']:.2f}%"
    )

    print()

    print(
        f"Extent error X                     : "
        f"{summary['mean_extent_error_x_percent']:.2f}%"
    )

    print(
        f"Extent error Y                     : "
        f"{summary['mean_extent_error_y_percent']:.2f}%"
    )

    print(
        f"Extent error Z                     : "
        f"{summary['mean_extent_error_z_percent']:.2f}%"
    )

    print(
        f"Mean extent error                  : "
        f"{summary['mean_extent_error_percent']:.2f}%"
    )

    print()

    print(
        f"Centroid repeatability             : "
        f"{summary['mean_centroid_repeatability_std']:.6f}"
    )

    print(
        f"Extent repeatability               : "
        f"{summary['mean_extent_repeatability_std_percent']:.2f}%"
    )

    print("=" * 70)

    print()
    print("Saved:")
    print(f"  {samples_csv}")
    print(f"  {rocks_csv}")
    print(f"  {summary_csv}")
    print()


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a trained point-cloud completion model "
            "on a synthetic validation dataset."
        )
    )

    parser.add_argument(
        "--dataset-name",
        required=True,
        help=(
            "Dataset under data/final_evaluation/, "
            "for example generated_hpr20_i512_o1024"
        ),
    )

    parser.add_argument(
        "--checkpoint",
        required=True,
        help=(
            "Path to the trained best checkpoint. "
            "Can be absolute or relative to the project root."
        ),
    )

    parser.add_argument(
        "--experiment-name",
        required=True,
        help=(
            "Name used for the evaluation output directory."
        ),
    )

    parser.add_argument(
        "--latent-dim",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--output-points",
        type=int,
        default=1024,
        help="Number of predicted missing points.",
    )

    parser.add_argument(
        "--coarse-points",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--device",
        default="auto",
        help=(
            "'auto', 'cpu', 'cuda', or for example 'cuda:0'."
        ),
    )

    parser.add_argument(
        "--print-every",
        type=int,
        default=25,
        help=(
            "Print progress every N validation samples."
        ),
    )

    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
