#!/usr/bin/env python3

import json
from pathlib import Path

import numpy as np
import torch

from rock_shape_completion.model import PointCompletionNet


PROJECT_ROOT = Path(
    "/workspaces/isaac_ros-dev/src/rock_perception/"
    "rock_shape_completion"
)

OBSERVATION_ROOT = (
    PROJECT_ROOT
    / "evaluation"
    / "real"
    / "observations"
)

CHECKPOINT_ROOT = (
    PROJECT_ROOT
    / "checkpoints"
    / "final_evaluation"
)

ROCKS = ["PL", "IT", "IK"]

VIEWS = [
    "V01",
    "V03",
    "V04",
    "V05",
    "V06",
    "V09",
    "V10",
    "V11",
    "V12",
    "V13",
]


MODEL_CONFIGS = [
    {
        "name": "hpr20_i1024",
        "experiment": (
            "PCN_hpr20_i1024_o1024_"
            "c256_loss_coarse05_c1_e50"
        ),
        "input_points": 1024,
        "output_points": 1024,
    },
    {
        "name": "hpr40_i2048",
        "experiment": (
            "PCN_hpr40_i2048_o1024_"
            "c256_loss_coarse05_c1_e50"
        ),
        "input_points": 2048,
        "output_points": 1024,
    },
    {
        "name": "hpr80_i2048",
        "experiment": (
            "PCN_hpr80_i2048_o1024_"
            "c256_loss_coarse05_c1_e50"
        ),
        "input_points": 2048,
        "output_points": 1024,
    },
]


def save_ply(path, points):
    points = np.asarray(
        points,
        dtype=np.float32,
    )

    with open(path, "w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(
            f"element vertex {len(points)}\n"
        )
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("end_header\n")

        for x, y, z in points:
            f.write(
                f"{x:.8f} "
                f"{y:.8f} "
                f"{z:.8f}\n"
            )


def remove_invalid_points(points):
    points = np.asarray(
        points,
        dtype=np.float32,
    )

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(
            f"Expected Nx3 points, got "
            f"{points.shape}"
        )

    valid = np.all(
        np.isfinite(points),
        axis=1,
    )

    return points[valid]


def mad_filter_points(
    points,
    threshold=3.5,
):
    """
    Same radial MAD filtering used by the
    shape-completion preprocessing.

    1. Coordinate-wise median gives robust center.
    2. Compute radial distances.
    3. Compute MAD of radial distances.
    4. Reject points beyond:
       median_distance + threshold * robust_sigma
    """

    points = remove_invalid_points(points)

    if len(points) == 0:
        return points

    robust_center = np.median(
        points,
        axis=0,
    )

    distances = np.linalg.norm(
        points - robust_center,
        axis=1,
    )

    median_distance = np.median(
        distances
    )

    mad = np.median(
        np.abs(
            distances - median_distance
        )
    )

    if mad <= 1e-12:
        return points

    robust_sigma = 1.4826 * mad

    limit = (
        median_distance
        + threshold * robust_sigma
    )

    keep = distances <= limit

    return points[keep]


def deterministic_fps(points, n_points):
    """
    Deterministic farthest-point sampling.

    Initial point:
    point farthest from cloud centroid.

    Subsequent points:
    point with largest minimum squared distance
    to the already selected set.

    If the cloud contains fewer than n_points,
    points are repeated deterministically.
    """

    points = np.asarray(
        points,
        dtype=np.float32,
    )

    n = len(points)

    if n == 0:
        raise ValueError(
            "Cannot FPS an empty cloud."
        )

    if n < n_points:
        repeats = n_points // n
        remainder = n_points % n

        expanded = np.concatenate(
            [
                np.tile(
                    points,
                    (repeats, 1),
                ),
                points[:remainder],
            ],
            axis=0,
        )

        return expanded.astype(
            np.float32
        )

    if n == n_points:
        return points.copy()

    selected_indices = np.empty(
        n_points,
        dtype=np.int64,
    )

    cloud_centroid = np.mean(
        points,
        axis=0,
    )

    distance_from_centroid = np.sum(
        (
            points
            - cloud_centroid
        ) ** 2,
        axis=1,
    )

    first_index = int(
        np.argmax(
            distance_from_centroid
        )
    )

    selected_indices[0] = first_index

    min_distances = np.sum(
        (
            points
            - points[first_index]
        ) ** 2,
        axis=1,
    )

    for i in range(1, n_points):
        next_index = int(
            np.argmax(
                min_distances
            )
        )

        selected_indices[i] = next_index

        new_distances = np.sum(
            (
                points
                - points[next_index]
            ) ** 2,
            axis=1,
        )

        min_distances = np.minimum(
            min_distances,
            new_distances,
        )

    return points[
        selected_indices
    ].astype(np.float32)


def prepare_model_input(
    raw_points,
    input_points,
):
    """
    Real-cloud preprocessing:

    finite points
    -> radial MAD filtering
    -> mean centroid
    -> max-radius scaling
    -> normalized cloud
    -> deterministic FPS
    """

    filtered = mad_filter_points(
        raw_points,
        threshold=3.5,
    )

    if len(filtered) < 20:
        raise RuntimeError(
            f"Too few points after filtering: "
            f"{len(filtered)}"
        )

    # IMPORTANT:
    # Model normalization uses the mean of the
    # filtered partial cloud.
    centroid = np.mean(
        filtered,
        axis=0,
    )

    centered = (
        filtered
        - centroid
    )

    scale = np.max(
        np.linalg.norm(
            centered,
            axis=1,
        )
    )

    if not np.isfinite(scale) or scale <= 1e-12:
        raise RuntimeError(
            f"Invalid normalization scale: "
            f"{scale}"
        )

    normalized = (
        centered
        / scale
    ).astype(np.float32)

    sampled_normalized = (
        deterministic_fps(
            normalized,
            input_points,
        )
    )

    # Return the exact world-frame points represented
    # by the normalized model input.
    sampled_world = (
        sampled_normalized
        * scale
        + centroid
    ).astype(np.float32)

    return {
        "filtered_world": (
            filtered.astype(np.float32)
        ),
        "model_input_normalized": (
            sampled_normalized
        ),
        "model_input_world": (
            sampled_world
        ),
        "centroid": (
            centroid.astype(np.float32)
        ),
        "scale": float(scale),
    }


def find_checkpoint(experiment_name):
    folder = (
        CHECKPOINT_ROOT
        / experiment_name
    )

    if not folder.exists():
        raise FileNotFoundError(
            f"Checkpoint folder missing:\n"
            f"{folder}"
        )

    candidates = sorted(
        folder.glob("*.pt")
    )

    if len(candidates) == 0:
        raise FileNotFoundError(
            f"No .pt checkpoint found in:\n"
            f"{folder}"
        )

    if len(candidates) > 1:
        print(
            f"WARNING: multiple checkpoints "
            f"in {folder}"
        )

        for candidate in candidates:
            print(
                f"  {candidate.name}"
            )

        print(
            f"Using: {candidates[0].name}"
        )

    return candidates[0]


def load_model(
    checkpoint_path,
    input_points,
    output_points,
    device,
):
    model = PointCompletionNet(
        input_points=input_points,
        output_points=output_points,
        latent_dim=256,
    )

    state_dict = torch.load(
        checkpoint_path,
        map_location=device,
    )

    model.load_state_dict(
        state_dict
    )

    model.to(device)
    model.eval()

    return model


def run_inference(
    model,
    normalized_input,
    centroid,
    scale,
    device,
):
    input_tensor = (
        torch.from_numpy(
            normalized_input
        )
        .float()
        .unsqueeze(0)
        .to(device)
    )

    with torch.no_grad():
        model_output = model(
            input_tensor
        )

    # Final PCN returns:
    # predicted_coarse, predicted_missing
    if (
        isinstance(
            model_output,
            (tuple, list),
        )
        and len(model_output) >= 2
    ):
        predicted_coarse = (
            model_output[0]
        )

        predicted_missing = (
            model_output[1]
        )

    else:
        raise RuntimeError(
            "Unexpected PointCompletionNet "
            "output. Expected "
            "(predicted_coarse, "
            "predicted_missing)."
        )

    predicted_coarse_norm = (
        predicted_coarse[0]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )

    predicted_missing_norm = (
        predicted_missing[0]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )

    predicted_coarse_world = (
        predicted_coarse_norm
        * scale
        + centroid
    ).astype(np.float32)

    predicted_missing_world = (
        predicted_missing_norm
        * scale
        + centroid
    ).astype(np.float32)

    return (
        predicted_coarse_world,
        predicted_missing_world,
    )


def main():
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 78)
    print(
        "B2 — REAL-WORLD PCN INFERENCE"
    )
    print("=" * 78)
    print(
        f"Device: {device}"
    )
    print()

    model_cache = {}

    # --------------------------------------------------
    # Load all selected models once
    # --------------------------------------------------

    for config in MODEL_CONFIGS:
        checkpoint = find_checkpoint(
            config["experiment"]
        )

        print(
            f"Loading {config['name']}"
        )

        print(
            f"  checkpoint: "
            f"{checkpoint}"
        )

        model = load_model(
            checkpoint_path=checkpoint,
            input_points=(
                config[
                    "input_points"
                ]
            ),
            output_points=(
                config[
                    "output_points"
                ]
            ),
            device=device,
        )

        model_cache[
            config["name"]
        ] = {
            "model": model,
            "checkpoint": checkpoint,
        }

    print()
    print(
        "All selected models loaded."
    )
    print()

    total_outputs = 0

    # --------------------------------------------------
    # Process all 30 physical observations
    # --------------------------------------------------

    for rock_id in ROCKS:

        print("=" * 78)
        print(
            f"ROCK: {rock_id}"
        )
        print("=" * 78)

        for view_id in VIEWS:

            observation_dir = (
                OBSERVATION_ROOT
                / rock_id
                / view_id
            )

            raw_path = (
                observation_dir
                / "partial_raw.npy"
            )

            if not raw_path.exists():
                raise FileNotFoundError(
                    f"Missing raw partial cloud:\n"
                    f"{raw_path}"
                )

            raw_points = np.load(
                raw_path
            ).astype(np.float32)

            print()
            print(
                f"{rock_id} / {view_id}"
            )

            print(
                f"  raw points: "
                f"{len(raw_points)}"
            )

            # ------------------------------------------
            # Process each selected PCN model
            # ------------------------------------------

            for config in MODEL_CONFIGS:

                model_name = (
                    config["name"]
                )

                model = (
                    model_cache[
                        model_name
                    ]["model"]
                )

                checkpoint = (
                    model_cache[
                        model_name
                    ][
                        "checkpoint"
                    ]
                )

                input_points = (
                    config[
                        "input_points"
                    ]
                )

                prepared = (
                    prepare_model_input(
                        raw_points,
                        input_points,
                    )
                )

                (
                    predicted_coarse,
                    predicted_missing,
                ) = run_inference(
                    model=model,
                    normalized_input=(
                        prepared[
                            "model_input_normalized"
                        ]
                    ),
                    centroid=(
                        prepared[
                            "centroid"
                        ]
                    ),
                    scale=(
                        prepared[
                            "scale"
                        ]
                    ),
                    device=device,
                )

                model_input_world = (
                    prepared[
                        "model_input_world"
                    ]
                )

                # Same completion definition as
                # synthetic evaluation:
                #
                # completed =
                # partial + predicted_missing
                #
                # Here "partial" means the exact
                # FPS-resampled model input.
                predicted_complete = (
                    np.concatenate(
                        [
                            model_input_world,
                            predicted_missing,
                        ],
                        axis=0,
                    )
                    .astype(np.float32)
                )

                output_dir = (
                    observation_dir
                    / model_name
                )

                output_dir.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                # --------------------------------------
                # Save NumPy clouds
                # --------------------------------------

                np.save(
                    output_dir
                    / "partial_model_input.npy",
                    model_input_world,
                )

                np.save(
                    output_dir
                    / "predicted_coarse.npy",
                    predicted_coarse,
                )

                np.save(
                    output_dir
                    / "predicted_missing.npy",
                    predicted_missing,
                )

                np.save(
                    output_dir
                    / "predicted_complete.npy",
                    predicted_complete,
                )

                # --------------------------------------
                # Save PLY copies
                # --------------------------------------

                save_ply(
                    output_dir
                    / "partial_model_input.ply",
                    model_input_world,
                )

                save_ply(
                    output_dir
                    / "predicted_coarse.ply",
                    predicted_coarse,
                )

                save_ply(
                    output_dir
                    / "predicted_missing.ply",
                    predicted_missing,
                )

                save_ply(
                    output_dir
                    / "predicted_complete.ply",
                    predicted_complete,
                )

                metadata = {
                    "rock_id": rock_id,
                    "view_id": view_id,
                    "model_name": (
                        model_name
                    ),
                    "experiment": (
                        config[
                            "experiment"
                        ]
                    ),
                    "checkpoint": str(
                        checkpoint
                    ),
                    "device": str(
                        device
                    ),
                    "raw_partial_points": (
                        int(
                            len(
                                raw_points
                            )
                        )
                    ),
                    "filtered_partial_points": (
                        int(
                            len(
                                prepared[
                                    "filtered_world"
                                ]
                            )
                        )
                    ),
                    "model_input_points": (
                        int(
                            len(
                                model_input_world
                            )
                        )
                    ),
                    "predicted_missing_points": (
                        int(
                            len(
                                predicted_missing
                            )
                        )
                    ),
                    "predicted_complete_points": (
                        int(
                            len(
                                predicted_complete
                            )
                        )
                    ),
                    "normalization_centroid_m": (
                        prepared[
                            "centroid"
                        ].tolist()
                    ),
                    "normalization_scale_m": (
                        float(
                            prepared[
                                "scale"
                            ]
                        )
                    ),
                    "completion_definition": (
                        "partial_model_input + "
                        "predicted_missing"
                    ),
                    "centroid_offset_correction": (
                        False
                    ),
                }

                with open(
                    output_dir
                    / "inference_metadata.json",
                    "w",
                    encoding="utf-8",
                ) as f:
                    json.dump(
                        metadata,
                        f,
                        indent=2,
                    )

                print(
                    f"  {model_name}: "
                    f"input="
                    f"{len(model_input_world)}, "
                    f"missing="
                    f"{len(predicted_missing)}, "
                    f"complete="
                    f"{len(predicted_complete)}"
                )

                total_outputs += 1

    print()
    print("=" * 78)
    print(
        "REAL-WORLD PCN INFERENCE COMPLETE"
    )
    print("=" * 78)

    print(
        f"Physical observations : "
        f"{len(ROCKS) * len(VIEWS)}"
    )

    print(
        f"Models per observation: "
        f"{len(MODEL_CONFIGS)}"
    )

    print(
        f"Model evaluations     : "
        f"{total_outputs}"
    )


if __name__ == "__main__":
    main()
