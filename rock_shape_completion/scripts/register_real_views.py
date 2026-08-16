#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import open3d as o3d


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(
    "/workspaces/isaac_ros-dev/src/rock_perception/rock_shape_completion"
)

OBS_ROOT = PROJECT_ROOT / "evaluation/real/observations"
OUT_ROOT = PROJECT_ROOT / "evaluation/real/aligned/view_transforms"

REFERENCE_VIEW = "V01"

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

ROCKS = ["PL", "IT", "IK"]

# Registration parameters in metres
VOXEL_SIZE = 0.005

# Coarse ICP after landmark initialization
COARSE_MAX_CORRESPONDENCE = 0.030

# Fine ICP
FINE_MAX_CORRESPONDENCE = 0.015


# ============================================================
# IO
# ============================================================

def load_raw_cloud(rock: str, view: str) -> np.ndarray:
    path = OBS_ROOT / rock / view / "partial_raw.npy"

    if not path.exists():
        raise FileNotFoundError(path)

    points = np.load(path)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(
            f"Invalid shape for {path}: {points.shape}"
        )

    points = points[np.isfinite(points).all(axis=1)]

    if len(points) < 3:
        raise ValueError(
            f"Too few valid points in {path}: {len(points)}"
        )

    return points.astype(np.float64)


def numpy_to_o3d(points: np.ndarray) -> o3d.geometry.PointCloud:
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    return cloud


def save_matrix(path: Path, matrix: np.ndarray):
    np.savetxt(
        path,
        matrix,
        fmt="%.10f",
    )


# ============================================================
# INITIALIZATION USING THE THREE KNOWN ROCK IDENTITIES
# ============================================================

def rigid_transform_from_correspondences(
    source_points: np.ndarray,
    target_points: np.ndarray,
) -> np.ndarray:
    """
    Kabsch rigid registration.

    Finds T such that:

        target ~= T @ source

    source_points and target_points must contain corresponding
    points in the same order.
    """

    if source_points.shape != target_points.shape:
        raise ValueError("Source/target correspondence shapes differ.")

    source_centroid = source_points.mean(axis=0)
    target_centroid = target_points.mean(axis=0)

    src_centered = source_points - source_centroid
    tgt_centered = target_points - target_centroid

    H = src_centered.T @ tgt_centered

    U, _, Vt = np.linalg.svd(H)

    R = Vt.T @ U.T

    # Prevent reflection
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    t = target_centroid - R @ source_centroid

    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t

    return T


def rock_centroids_for_view(view: str):
    centroids = []
    clouds = {}

    for rock in ROCKS:
        points = load_raw_cloud(rock, view)

        clouds[rock] = points
        centroids.append(points.mean(axis=0))

    return np.asarray(centroids), clouds


# ============================================================
# SCENE CREATION
# ============================================================

def combine_clouds(cloud_dict):
    arrays = [cloud_dict[rock] for rock in ROCKS]
    return np.concatenate(arrays, axis=0)


def preprocess_for_icp(points: np.ndarray):
    cloud = numpy_to_o3d(points)

    cloud = cloud.voxel_down_sample(
        voxel_size=VOXEL_SIZE
    )

    return cloud


# ============================================================
# REGISTRATION
# ============================================================

def register_view_to_reference(
    source_view: str,
    reference_view: str,
):
    print()
    print("=" * 70)
    print(f"Registering {source_view} -> {reference_view}")
    print("=" * 70)

    # --------------------------------------------------------
    # Load individual rock clouds
    # --------------------------------------------------------

    source_centroids, source_rocks = rock_centroids_for_view(
        source_view
    )

    target_centroids, target_rocks = rock_centroids_for_view(
        reference_view
    )

    print("Source rock centroids:")
    for rock, centroid in zip(ROCKS, source_centroids):
        print(f"  {rock}: {centroid}")

    print("Target rock centroids:")
    for rock, centroid in zip(ROCKS, target_centroids):
        print(f"  {rock}: {centroid}")

    # --------------------------------------------------------
    # Initial transform from corresponding rock centroids
    # --------------------------------------------------------

    T_initial = rigid_transform_from_correspondences(
        source_centroids,
        target_centroids,
    )

    print()
    print("Initial landmark transform:")
    print(T_initial)

    # --------------------------------------------------------
    # Build combined three-rock scenes
    # --------------------------------------------------------

    source_scene_np = combine_clouds(source_rocks)
    target_scene_np = combine_clouds(target_rocks)

    source_scene = preprocess_for_icp(source_scene_np)
    target_scene = preprocess_for_icp(target_scene_np)

    print()
    print(
        f"Downsampled source scene: {len(source_scene.points)} points"
    )
    print(
        f"Downsampled target scene: {len(target_scene.points)} points"
    )

    # --------------------------------------------------------
    # Coarse ICP
    # --------------------------------------------------------

    coarse = o3d.pipelines.registration.registration_icp(
        source_scene,
        target_scene,
        COARSE_MAX_CORRESPONDENCE,
        T_initial,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        o3d.pipelines.registration.ICPConvergenceCriteria(
            max_iteration=100
        ),
    )

    print()
    print("Coarse ICP:")
    print(f"  fitness = {coarse.fitness:.6f}")
    print(f"  RMSE    = {coarse.inlier_rmse:.6f} m")

    # --------------------------------------------------------
    # Fine ICP
    # --------------------------------------------------------

    fine = o3d.pipelines.registration.registration_icp(
        source_scene,
        target_scene,
        FINE_MAX_CORRESPONDENCE,
        coarse.transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        o3d.pipelines.registration.ICPConvergenceCriteria(
            max_iteration=100
        ),
    )

    print()
    print("Fine ICP:")
    print(f"  fitness = {fine.fitness:.6f}")
    print(f"  RMSE    = {fine.inlier_rmse:.6f} m")

    print()
    print(f"Final T_{source_view}_to_{reference_view}:")
    print(fine.transformation)

    return {
        "initial": T_initial,
        "coarse": coarse.transformation,
        "final": fine.transformation,
        "coarse_fitness": float(coarse.fitness),
        "coarse_rmse_m": float(coarse.inlier_rmse),
        "fine_fitness": float(fine.fitness),
        "fine_rmse_m": float(fine.inlier_rmse),
        "source_scene": source_scene_np,
        "target_scene": target_scene_np,
    }


# ============================================================
# SAVE REGISTERED CLOUD FOR VISUAL CHECKING
# ============================================================

def save_registered_scene(
    source_points: np.ndarray,
    transform: np.ndarray,
    path: Path,
):
    cloud = numpy_to_o3d(source_points)

    cloud.transform(transform)

    o3d.io.write_point_cloud(
        str(path),
        cloud,
        write_ascii=False,
        compressed=False,
    )


# ============================================================
# MAIN
# ============================================================

def main():
    OUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Reference frame identity
    identity = np.eye(4)

    save_matrix(
        OUT_ROOT / f"T_{REFERENCE_VIEW}_to_{REFERENCE_VIEW}.txt",
        identity,
    )

    summary = {
        REFERENCE_VIEW: {
            "reference_view": REFERENCE_VIEW,
            "source_view": REFERENCE_VIEW,
            "fitness": 1.0,
            "rmse_m": 0.0,
            "transformation": identity.tolist(),
        }
    }

    for view in VIEWS:
        if view == REFERENCE_VIEW:
            continue

        result = register_view_to_reference(
            view,
            REFERENCE_VIEW,
        )

        view_dir = OUT_ROOT / view
        view_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Save every stage so nothing is lost
        save_matrix(
            view_dir / f"T_{view}_to_{REFERENCE_VIEW}_initial.txt",
            result["initial"],
        )

        save_matrix(
            view_dir / f"T_{view}_to_{REFERENCE_VIEW}_coarse.txt",
            result["coarse"],
        )

        save_matrix(
            view_dir / f"T_{view}_to_{REFERENCE_VIEW}.txt",
            result["final"],
        )

        save_registered_scene(
            result["source_scene"],
            result["final"],
            view_dir / f"{view}_scene_registered_to_{REFERENCE_VIEW}.ply",
        )

        metadata = {
            "source_view": view,
            "reference_view": REFERENCE_VIEW,
            "rocks": ROCKS,
            "voxel_size_m": VOXEL_SIZE,
            "coarse_max_correspondence_m":
                COARSE_MAX_CORRESPONDENCE,
            "fine_max_correspondence_m":
                FINE_MAX_CORRESPONDENCE,
            "coarse_fitness":
                result["coarse_fitness"],
            "coarse_rmse_m":
                result["coarse_rmse_m"],
            "fine_fitness":
                result["fine_fitness"],
            "fine_rmse_m":
                result["fine_rmse_m"],
            "initial_transform":
                result["initial"].tolist(),
            "final_transform":
                result["final"].tolist(),
        }

        with open(
            view_dir / "registration_metadata.json",
            "w",
        ) as f:
            json.dump(
                metadata,
                f,
                indent=2,
            )

        summary[view] = {
            "source_view": view,
            "reference_view": REFERENCE_VIEW,
            "fitness":
                result["fine_fitness"],
            "rmse_m":
                result["fine_rmse_m"],
            "transformation":
                result["final"].tolist(),
        }

    with open(
        OUT_ROOT / "view_registration_summary.json",
        "w",
    ) as f:
        json.dump(
            summary,
            f,
            indent=2,
        )

    print()
    print("=" * 70)
    print("Registration complete")
    print("=" * 70)
    print(f"Output: {OUT_ROOT}")


if __name__ == "__main__":
    main()
