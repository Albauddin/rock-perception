#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd
import open3d as o3d


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(
    "/workspaces/isaac_ros-dev/src/rock_perception/rock_shape_completion"
)

OBS_ROOT = PROJECT_ROOT / "evaluation/real/observations"
GT_ROOT = PROJECT_ROOT / "evaluation/real/ground_truth"

VIEW_TRANSFORM_ROOT = (
    PROJECT_ROOT
    / "evaluation/real/aligned/view_transforms"
)

OUTPUT_ROOT = PROJECT_ROOT / "evaluation/real/metrics"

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

MODELS = [
    "hpr20_i1024",
    "hpr40_i2048",
    "hpr80_i2048",
]

GT_FILES = {
    "PL": GT_ROOT / "PL" / "PL_poisson_l8.obj",
    "IT": GT_ROOT / "IT" / "IT_poisson_l8.obj",
    "IK": GT_ROOT / "IK" / "IK_poisson_l8.obj",
}

GT_SAMPLE_POINTS = 30000


# ============================================================
# FIXED GT -> V01 TRANSFORMS
#
# These are the manual CloudCompare registration transforms.
# The GT mesh is the moving object.
# V01 partial_raw is the fixed/reference object.
# ============================================================

GT_TO_V01 = {
    "PL": np.array([
        [-0.992181,  0.074298,  0.100284, -0.034724],
        [-0.112040, -0.884253, -0.453368,  0.296815],
        [ 0.054992, -0.461059,  0.885664,  0.552077],
        [ 0.000000,  0.000000,  0.000000,  1.000000],
    ], dtype=np.float64),

    "IT": np.array([
        [-0.935686, -0.059306, -0.347814,  0.205206],
        [ 0.079632, -0.995834, -0.044425,  0.199840],
        [-0.343730, -0.069265,  0.936511,  0.810137],
        [ 0.000000,  0.000000,  0.000000,  1.000000],
    ], dtype=np.float64),

    "IK": np.array([
        [-0.409944, -0.027036,  0.911710, -0.097879],
        [ 0.407171,  0.889013,  0.209445, -0.338663],
        [-0.816185,  0.457083, -0.353437,  0.486073],
        [ 0.000000,  0.000000,  0.000000,  1.000000],
    ], dtype=np.float64),
}


# ============================================================
# BASIC GEOMETRY
# ============================================================

def transform_points(points, T):
    points = np.asarray(points, dtype=np.float64)

    ones = np.ones((len(points), 1), dtype=np.float64)
    homogeneous = np.concatenate([points, ones], axis=1)

    transformed = (T @ homogeneous.T).T

    return transformed[:, :3]


def centroid(points):
    return np.mean(points, axis=0)


def extent(points):
    return np.max(points, axis=0) - np.min(points, axis=0)


def euclidean_distance(a, b):
    return float(np.linalg.norm(a - b))


def relative_extent_error_percent(
    estimated_extent,
    gt_extent,
):
    return (
        np.abs(estimated_extent - gt_extent)
        / gt_extent
        * 100.0
    )


# ============================================================
# CHAMFER
# ============================================================

def numpy_to_o3d(points):
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(
        np.asarray(points, dtype=np.float64)
    )
    return cloud


def symmetric_chamfer_l2(points_a, points_b):
    """
    Symmetric mean nearest-neighbour Euclidean distance.

    Returned in metres.
    """

    cloud_a = numpy_to_o3d(points_a)
    cloud_b = numpy_to_o3d(points_b)

    dist_a_to_b = np.asarray(
        cloud_a.compute_point_cloud_distance(cloud_b)
    )

    dist_b_to_a = np.asarray(
        cloud_b.compute_point_cloud_distance(cloud_a)
    )

    return float(
        0.5
        * (
            np.mean(dist_a_to_b)
            + np.mean(dist_b_to_a)
        )
    )


# ============================================================
# GT LOADING
# ============================================================

def load_gt(rock):
    path = GT_FILES[rock]

    if not path.exists():
        raise FileNotFoundError(path)

    mesh = o3d.io.read_triangle_mesh(str(path))

    if len(mesh.vertices) == 0:
        raise RuntimeError(
            f"Could not load GT mesh: {path}"
        )

    # Exact GT extent from mesh vertices
    vertices_original = np.asarray(
        mesh.vertices,
        dtype=np.float64,
    )

    vertices_v01 = transform_points(
        vertices_original,
        GT_TO_V01[rock],
    )

    gt_extent = extent(vertices_v01)

    # Dense surface sample for centroid + Chamfer
    sampled = mesh.sample_points_uniformly(
        number_of_points=GT_SAMPLE_POINTS
    )

    sampled_original = np.asarray(
        sampled.points,
        dtype=np.float64,
    )

    sampled_v01 = transform_points(
        sampled_original,
        GT_TO_V01[rock],
    )

    gt_centroid = centroid(sampled_v01)

    return {
        "vertices_v01": vertices_v01,
        "surface_v01": sampled_v01,
        "centroid_v01": gt_centroid,
        "extent_v01": gt_extent,
    }


# ============================================================
# VIEW TRANSFORMS
# ============================================================

def load_view_transform(view):
    if view == "V01":
        return np.eye(4, dtype=np.float64)

    path = (
        VIEW_TRANSFORM_ROOT
        / view
        / f"T_{view}_to_V01.txt"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    T = np.loadtxt(path)

    if T.shape != (4, 4):
        raise ValueError(
            f"Invalid transform shape {path}: {T.shape}"
        )

    return T


# ============================================================
# OBSERVATION LOADING
# ============================================================

def load_cloud(path):
    if not path.exists():
        raise FileNotFoundError(path)

    points = np.load(path)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(
            f"Invalid point cloud: {path}, {points.shape}"
        )

    points = points[
        np.isfinite(points).all(axis=1)
    ]

    if len(points) == 0:
        raise ValueError(
            f"Empty cloud after filtering: {path}"
        )

    return points.astype(np.float64)


# ============================================================
# SINGLE EVALUATION
# ============================================================

def evaluate_sample(
    rock,
    view,
    model,
    gt,
):
    model_dir = (
        OBS_ROOT
        / rock
        / view
        / model
    )

    partial_local = load_cloud(
        model_dir / "partial_model_input.npy"
    )

    completed_local = load_cloud(
        model_dir / "predicted_complete.npy"
    )

    T_view_to_v01 = load_view_transform(view)

    partial = transform_points(
        partial_local,
        T_view_to_v01,
    )

    completed = transform_points(
        completed_local,
        T_view_to_v01,
    )

    # --------------------------------------------------------
    # Centroids
    # --------------------------------------------------------

    partial_centroid = centroid(partial)
    completed_centroid = centroid(completed)
    gt_centroid = gt["centroid_v01"]

    partial_centroid_error_m = euclidean_distance(
        partial_centroid,
        gt_centroid,
    )

    completed_centroid_error_m = euclidean_distance(
        completed_centroid,
        gt_centroid,
    )

    if partial_centroid_error_m > 0:
        centroid_improvement_percent = (
            (
                partial_centroid_error_m
                - completed_centroid_error_m
            )
            / partial_centroid_error_m
            * 100.0
        )
    else:
        centroid_improvement_percent = np.nan

    centroid_improved = (
        completed_centroid_error_m
        < partial_centroid_error_m
    )

    # --------------------------------------------------------
    # Extents
    # --------------------------------------------------------

    partial_extent = extent(partial)
    completed_extent = extent(completed)
    gt_extent = gt["extent_v01"]

    partial_extent_error = (
        relative_extent_error_percent(
            partial_extent,
            gt_extent,
        )
    )

    completed_extent_error = (
        relative_extent_error_percent(
            completed_extent,
            gt_extent,
        )
    )

    partial_mean_extent_error = float(
        np.mean(partial_extent_error)
    )

    completed_mean_extent_error = float(
        np.mean(completed_extent_error)
    )

    if partial_mean_extent_error > 0:
        extent_improvement_percent = (
            (
                partial_mean_extent_error
                - completed_mean_extent_error
            )
            / partial_mean_extent_error
            * 100.0
        )
    else:
        extent_improvement_percent = np.nan

    # --------------------------------------------------------
    # Chamfer
    # --------------------------------------------------------

    completed_chamfer_m = symmetric_chamfer_l2(
        completed,
        gt["surface_v01"],
    )

    partial_chamfer_m = symmetric_chamfer_l2(
        partial,
        gt["surface_v01"],
    )

    return {
        "rock": rock,
        "view": view,
        "model": model,

        "partial_points": len(partial),
        "completed_points": len(completed),

        "gt_centroid_x_m": gt_centroid[0],
        "gt_centroid_y_m": gt_centroid[1],
        "gt_centroid_z_m": gt_centroid[2],

        "partial_centroid_x_m": partial_centroid[0],
        "partial_centroid_y_m": partial_centroid[1],
        "partial_centroid_z_m": partial_centroid[2],

        "completed_centroid_x_m": completed_centroid[0],
        "completed_centroid_y_m": completed_centroid[1],
        "completed_centroid_z_m": completed_centroid[2],

        "partial_centroid_error_m":
            partial_centroid_error_m,

        "partial_centroid_error_mm":
            partial_centroid_error_m * 1000.0,

        "completed_centroid_error_m":
            completed_centroid_error_m,

        "completed_centroid_error_mm":
            completed_centroid_error_m * 1000.0,

        "centroid_improvement_percent":
            centroid_improvement_percent,

        "centroid_improved":
            centroid_improved,

        "gt_extent_x_m": gt_extent[0],
        "gt_extent_y_m": gt_extent[1],
        "gt_extent_z_m": gt_extent[2],

        "partial_extent_x_m": partial_extent[0],
        "partial_extent_y_m": partial_extent[1],
        "partial_extent_z_m": partial_extent[2],

        "completed_extent_x_m": completed_extent[0],
        "completed_extent_y_m": completed_extent[1],
        "completed_extent_z_m": completed_extent[2],

        "partial_extent_error_x_percent":
            partial_extent_error[0],

        "partial_extent_error_y_percent":
            partial_extent_error[1],

        "partial_extent_error_z_percent":
            partial_extent_error[2],

        "partial_mean_extent_error_percent":
            partial_mean_extent_error,

        "completed_extent_error_x_percent":
            completed_extent_error[0],

        "completed_extent_error_y_percent":
            completed_extent_error[1],

        "completed_extent_error_z_percent":
            completed_extent_error[2],

        "completed_mean_extent_error_percent":
            completed_mean_extent_error,

        "extent_improvement_percent":
            extent_improvement_percent,

        "partial_chamfer_m":
            partial_chamfer_m,

        "partial_chamfer_mm":
            partial_chamfer_m * 1000.0,

        "completed_chamfer_m":
            completed_chamfer_m,

        "completed_chamfer_mm":
            completed_chamfer_m * 1000.0,
    }


# ============================================================
# AGGREGATION
# ============================================================

def aggregate_by_rock_model(df):
    rows = []

    for (rock, model), group in df.groupby(
        ["rock", "model"]
    ):
        partial_cent = group[
            "partial_centroid_error_mm"
        ]

        complete_cent = group[
            "completed_centroid_error_mm"
        ]

        partial_extent = group[
            "partial_mean_extent_error_percent"
        ]

        complete_extent = group[
            "completed_mean_extent_error_percent"
        ]

        rows.append({
            "rock": rock,
            "model": model,
            "views": len(group),

            "mean_partial_centroid_error_mm":
                partial_cent.mean(),

            "mean_completed_centroid_error_mm":
                complete_cent.mean(),

            "centroid_improvement_percent":
                (
                    (
                        partial_cent.mean()
                        - complete_cent.mean()
                    )
                    / partial_cent.mean()
                    * 100.0
                ),

            "views_centroid_improved_percent":
                group["centroid_improved"].mean()
                * 100.0,

            # Same repeatability definition used
            # in synthetic evaluation:
            # std of error magnitude across views.
            "centroid_repeatability_mm":
                complete_cent.std(ddof=0),

            "mean_partial_extent_error_percent":
                partial_extent.mean(),

            "mean_completed_extent_error_percent":
                complete_extent.mean(),

            "extent_improvement_percent":
                (
                    (
                        partial_extent.mean()
                        - complete_extent.mean()
                    )
                    / partial_extent.mean()
                    * 100.0
                ),

            "extent_repeatability_percent":
                complete_extent.std(ddof=0),

            "mean_partial_chamfer_mm":
                group["partial_chamfer_mm"].mean(),

            "mean_completed_chamfer_mm":
                group["completed_chamfer_mm"].mean(),

            "completed_chamfer_std_mm":
                group["completed_chamfer_mm"].std(
                    ddof=0
                ),
        })

    return pd.DataFrame(rows)


def aggregate_by_model(df):
    rows = []

    for model, group in df.groupby("model"):

        partial_cent_mean = group[
            "partial_centroid_error_mm"
        ].mean()

        complete_cent_mean = group[
            "completed_centroid_error_mm"
        ].mean()

        partial_extent_mean = group[
            "partial_mean_extent_error_percent"
        ].mean()

        complete_extent_mean = group[
            "completed_mean_extent_error_percent"
        ].mean()

        rows.append({
            "model": model,
            "samples": len(group),
            "rocks": group["rock"].nunique(),
            "views_per_rock":
                group.groupby("rock")["view"]
                .nunique()
                .mean(),

            "mean_partial_centroid_error_mm":
                partial_cent_mean,

            "mean_completed_centroid_error_mm":
                complete_cent_mean,

            "centroid_improvement_percent":
                (
                    (
                        partial_cent_mean
                        - complete_cent_mean
                    )
                    / partial_cent_mean
                    * 100.0
                ),

            "views_centroid_improved_percent":
                group["centroid_improved"].mean()
                * 100.0,

            "mean_partial_extent_error_percent":
                partial_extent_mean,

            "mean_completed_extent_error_percent":
                complete_extent_mean,

            "extent_improvement_percent":
                (
                    (
                        partial_extent_mean
                        - complete_extent_mean
                    )
                    / partial_extent_mean
                    * 100.0
                ),

            "mean_partial_chamfer_mm":
                group["partial_chamfer_mm"].mean(),

            "mean_completed_chamfer_mm":
                group[
                    "completed_chamfer_mm"
                ].mean(),

            "completed_chamfer_std_mm":
                group[
                    "completed_chamfer_mm"
                ].std(ddof=0),
        })

    return pd.DataFrame(rows)


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Loading ground-truth meshes...")

    gt_data = {}

    for rock in ROCKS:
        gt_data[rock] = load_gt(rock)

        print(
            f"{rock}: "
            f"GT extent = "
            f"{gt_data[rock]['extent_v01'] * 100.0} cm"
        )

    rows = []

    total = (
        len(ROCKS)
        * len(VIEWS)
        * len(MODELS)
    )

    count = 0

    for rock in ROCKS:
        for view in VIEWS:
            for model in MODELS:
                count += 1

                print(
                    f"[{count:02d}/{total}] "
                    f"{rock} / {view} / {model}"
                )

                row = evaluate_sample(
                    rock,
                    view,
                    model,
                    gt_data[rock],
                )

                rows.append(row)

    samples = pd.DataFrame(rows)

    rocks = aggregate_by_rock_model(samples)
    models = aggregate_by_model(samples)

    samples_path = (
        OUTPUT_ROOT
        / "real_samples.csv"
    )

    rocks_path = (
        OUTPUT_ROOT
        / "real_rocks.csv"
    )

    models_path = (
        OUTPUT_ROOT
        / "real_models.csv"
    )

    samples.to_csv(
        samples_path,
        index=False,
    )

    rocks.to_csv(
        rocks_path,
        index=False,
    )

    models.to_csv(
        models_path,
        index=False,
    )

    print()
    print("=" * 80)
    print("REAL-WORLD EVALUATION COMPLETE")
    print("=" * 80)

    print()
    print(models.to_string(index=False))

    print()
    print("Saved:")
    print(samples_path)
    print(rocks_path)
    print(models_path)


if __name__ == "__main__":
    main()
