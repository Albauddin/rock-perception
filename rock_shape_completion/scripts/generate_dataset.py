import sys
from pathlib import Path

import numpy as np
import open3d as o3d

import argparse


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PACKAGE_ROOT))

from rock_shape_completion.dataset_utils import (
    apply_random_rotation,
    load_mesh,
    normalize_point_cloud,
    resample_points,
    sample_complete_point_cloud,
    save_point_cloud_as_ply,
)


MESH_EXTENSIONS = {".obj", ".ply", ".stl", ".glb", ".gltf"}
MINIMUM_POINT_COUNT = 20
EPSILON = 1e-8


def read_split_file(split_path):
    split_path = Path(split_path)

    if not split_path.exists():
        raise FileNotFoundError(
            f"Missing split file: {split_path}"
        )

    names = [
        line.strip()
        for line in split_path.read_text().splitlines()
        if line.strip()
    ]

    return names


def create_partial_and_missing_from_virtual_camera(
    complete_points,
    camera_distance_range=(2.0, 3.5),
):
    """
    HPR v2 partial-view generation.

    Uses Open3D hidden point removal to simulate a virtual camera view.
    Visible points become the partial cloud, and non-visible points
    become the missing cloud.
    """
    complete_points = np.asarray(
        complete_points,
        dtype=np.float32,
    )

    if complete_points.ndim != 2 or complete_points.shape[1] != 3:
        raise ValueError(
            f"Expected complete_points with shape (N, 3), "
            f"received {complete_points.shape}."
        )

    view_direction = np.random.normal(size=3).astype(np.float32)
    view_direction = view_direction / (
        np.linalg.norm(view_direction) + EPSILON
    )

    camera_distance = np.random.uniform(
        camera_distance_range[0],
        camera_distance_range[1],
    )

    camera_location = (
        view_direction * camera_distance
    ).astype(np.float64)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(
        complete_points.astype(np.float64)
    )

    cloud_diameter = float(
        np.linalg.norm(
            complete_points.max(axis=0)
            - complete_points.min(axis=0)
        )
    )

    if cloud_diameter < EPSILON:
        raise ValueError(
            "Complete point cloud diameter is too small."
        )

    visibility_radius = cloud_diameter * 100.0

    _, visible_indices = pcd.hidden_point_removal(
        camera_location,
        visibility_radius,
    )

    visible_indices = np.asarray(
        visible_indices,
        dtype=np.int64,
    )

    if visible_indices.size == 0:
        raise ValueError(
            "Hidden point removal returned no visible points."
        )

    visible_mask = np.zeros(
        complete_points.shape[0],
        dtype=bool,
    )
    visible_mask[visible_indices] = True

    partial = complete_points[visible_mask]
    missing = complete_points[~visible_mask]

    visible_fraction = float(
        len(partial) / len(complete_points)
    )

    return partial, missing, visible_fraction


def add_depth_like_noise(
    partial,
    noise_std,
):
    """
    Add simple RGB-D-like noise.

    Most noise is applied along an approximate depth direction, with
    smaller lateral noise.
    """
    partial = np.asarray(
        partial,
        dtype=np.float32,
    )

    depth_direction = np.random.normal(size=3).astype(np.float32)
    depth_direction = depth_direction / (
        np.linalg.norm(depth_direction) + EPSILON
    )

    depth_noise = np.random.normal(
        loc=0.0,
        scale=noise_std,
        size=(partial.shape[0], 1),
    ).astype(np.float32)

    lateral_noise = np.random.normal(
        loc=0.0,
        scale=noise_std * 0.35,
        size=partial.shape,
    ).astype(np.float32)

    noisy_partial = (
        partial
        + depth_noise * depth_direction.reshape(1, 3)
        + lateral_noise
    )

    return noisy_partial.astype(np.float32)


def normalize_sample_using_partial_reference(
    partial,
    missing,
    complete,
):
    """
    Normalize partial, missing, and complete using the same partial-cloud
    reference.

    This matches ROS runtime inference, where only the partial cloud is
    available before prediction.
    """
    partial = np.asarray(
        partial,
        dtype=np.float32,
    )
    missing = np.asarray(
        missing,
        dtype=np.float32,
    )
    complete = np.asarray(
        complete,
        dtype=np.float32,
    )

    partial_centroid = partial.mean(axis=0)

    partial_centered = (
        partial - partial_centroid
    )

    radial_distances = np.linalg.norm(
        partial_centered,
        axis=1,
    )

    scale = float(
        np.max(radial_distances)
    )

    if scale < EPSILON:
        raise ValueError(
            "Partial-cloud scale is too small for normalization."
        )

    partial_normalized = (
        partial - partial_centroid
    ) / scale

    missing_normalized = (
        missing - partial_centroid
    ) / scale

    complete_normalized = (
        complete - partial_centroid
    ) / scale

    statistics = {
        "partial_centroid": partial_centroid,
        "scale": scale,
    }

    return (
        partial_normalized.astype(np.float32),
        missing_normalized.astype(np.float32),
        complete_normalized.astype(np.float32),
        statistics,
    )


def generate_for_split(
    root,
    dataset_root,
    split_name,
    mesh_names,
    views_per_mesh=40,
    complete_points=2048,
    partial_points=2048,
    missing_points=1024,
    visible_fraction_min=0.25,
    visible_fraction_max=0.70,
    max_attempts_per_view=200,
):
    mesh_dir = root / "data" / "meshes"

    out_root = dataset_root / split_name
    complete_dir = out_root / "complete"
    partial_dir = out_root / "partial"
    missing_dir = out_root / "missing"
    preview_dir = out_root / "preview_ply"

    complete_dir.mkdir(parents=True, exist_ok=True)
    partial_dir.mkdir(parents=True, exist_ok=True)
    missing_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nGenerating split: {split_name}")
    print("Dataset version: V2_HPR")
    print(f"Meshes: {len(mesh_names)}")
    print(f"Views per mesh: {views_per_mesh}")
    print(f"Complete points: {complete_points}")
    print(f"Partial input points: {partial_points}")
    print(f"Missing output points: {missing_points}")
    print("Partial-view method: Open3D hidden point removal")
    print(
        "Visible fraction range: "
        f"{visible_fraction_min:.2f} to {visible_fraction_max:.2f}"
    )
    print("Noise model: depth-like partial-cloud noise")
    print("Normalization: partial-based per sample")

    sample_count = 0
    skipped_visibility_count = 0
    failed = []

    for mesh_name in mesh_names:
        mesh_path = mesh_dir / mesh_name
        mesh_id = Path(mesh_name).stem

        try:
            mesh = load_mesh(mesh_path)

            dense_complete = sample_complete_point_cloud(
                mesh,
                num_points=8192,
            )

            dense_complete, _, _ = normalize_point_cloud(
                dense_complete
            )

            generated_for_mesh = 0

            for view_idx in range(views_per_mesh):
                sample_created = False

                for _ in range(max_attempts_per_view):
                    complete_aug = apply_random_rotation(
                        dense_complete
                    )

                    (
                        partial,
                        missing,
                        visible_fraction,
                    ) = create_partial_and_missing_from_virtual_camera(
                        complete_aug,
                    )

                    if (
                        visible_fraction < visible_fraction_min
                        or visible_fraction > visible_fraction_max
                    ):
                        skipped_visibility_count += 1
                        continue

                    if (
                        len(partial) < MINIMUM_POINT_COUNT
                        or len(missing) < MINIMUM_POINT_COUNT
                    ):
                        continue

                    noise_std = np.random.uniform(
                        0.001,
                        0.006,
                    )

                    dropout_ratio = np.random.uniform(
                        0.05,
                        0.30,
                    )

                    keep_count = max(
                        int(len(partial) * (1.0 - dropout_ratio)),
                        MINIMUM_POINT_COUNT,
                    )

                    selected_indices = np.random.choice(
                        len(partial),
                        size=keep_count,
                        replace=False,
                    )

                    partial = partial[selected_indices]

                    partial = add_depth_like_noise(
                        partial,
                        noise_std=noise_std,
                    )

                    if (
                        len(partial) < MINIMUM_POINT_COUNT
                        or len(missing) < MINIMUM_POINT_COUNT
                    ):
                        continue

                    (
                        partial_normalized,
                        missing_normalized,
                        complete_normalized,
                        normalization_statistics,
                    ) = normalize_sample_using_partial_reference(
                        partial=partial,
                        missing=missing,
                        complete=complete_aug,
                    )

                    complete_fixed = resample_points(
                        complete_normalized,
                        complete_points,
                    )

                    partial_fixed = resample_points(
                        partial_normalized,
                        partial_points,
                    )

                    missing_fixed = resample_points(
                        missing_normalized,
                        missing_points,
                    )

                    sample_id = f"{mesh_id}_view_{view_idx:03d}"

                    np.save(
                        complete_dir / f"{sample_id}_complete.npy",
                        complete_fixed,
                    )

                    np.save(
                        partial_dir / f"{sample_id}_partial.npy",
                        partial_fixed,
                    )

                    np.save(
                        missing_dir / f"{sample_id}_missing.npy",
                        missing_fixed,
                    )

                    if view_idx < 3:
                        save_point_cloud_as_ply(
                            complete_fixed,
                            preview_dir / f"{sample_id}_complete.ply",
                        )

                        save_point_cloud_as_ply(
                            partial_fixed,
                            preview_dir / f"{sample_id}_partial.ply",
                        )

                        save_point_cloud_as_ply(
                            missing_fixed,
                            preview_dir / f"{sample_id}_missing.ply",
                        )

                        fused_fixed = np.concatenate(
                            [
                                partial_fixed,
                                missing_fixed,
                            ],
                            axis=0,
                        )

                        save_point_cloud_as_ply(
                            fused_fixed,
                            preview_dir / f"{sample_id}_fused_complete.ply",
                        )

                        metadata_path = (
                            preview_dir
                            / f"{sample_id}_normalization.txt"
                        )

                        with open(metadata_path, "w") as f:
                            centroid = normalization_statistics[
                                "partial_centroid"
                            ]
                            scale = normalization_statistics[
                                "scale"
                            ]

                            f.write("Dataset version: V2_HPR\n")
                            f.write(
                                "Partial-view method: "
                                "Open3D hidden point removal\n"
                            )
                            f.write(
                                f"visible_fraction: "
                                f"{visible_fraction:.6f}\n"
                            )
                            f.write(
                                f"partial_centroid: "
                                f"{centroid[0]:.6f}, "
                                f"{centroid[1]:.6f}, "
                                f"{centroid[2]:.6f}\n"
                            )
                            f.write(
                                f"scale: {scale:.6f}\n"
                            )
                            f.write(
                                f"partial_count_before_resampling: "
                                f"{len(partial)}\n"
                            )
                            f.write(
                                f"missing_count_before_resampling: "
                                f"{len(missing)}\n"
                            )
                            f.write(
                                f"noise_std: {noise_std:.6f}\n"
                            )
                            f.write(
                                f"dropout_ratio: {dropout_ratio:.6f}\n"
                            )

                    sample_count += 1
                    generated_for_mesh += 1
                    sample_created = True
                    break

                if not sample_created:
                    print(
                        "WARNING: Could not create valid view "
                        f"{view_idx:03d} for {mesh_name}"
                        f"after {max_attempts_per_view} attempts."
                    )

            print(
                f"OK: {mesh_name} | generated={generated_for_mesh}"
            )

        except Exception as error:
            failed.append((mesh_name, str(error)))
            print(f"FAILED: {mesh_name} | {error}")

    print(f"\nFinished split: {split_name}")
    print(f"Generated samples: {sample_count}")
    print(
        "Skipped candidates due to visible-fraction filter: "
        f"{skipped_visibility_count}"
    )

    if failed:
        failed_path = out_root / "failed_meshes.txt"

        with open(failed_path, "w") as f:
            for name, error in failed:
                f.write(f"{name}: {error}\n")

        print(f"Failed meshes: {len(failed)}")
        print(f"Saved failure log: {failed_path}")


def main():
    np.random.seed(42)

    parser = argparse.ArgumentParser(
        description="Generate HPR rock shape-completion datasets."
    )

    parser.add_argument(
        "--dataset-name",
        type=str,
        required=True,
        help=(
            "Dataset directory name under data/final_evaluation/, "
            "for example generated_hpr20_i512_o1024."
        ),
    )

    parser.add_argument(
        "--train-views",
        type=int,
        required=True,
        help="Number of HPR views generated per training mesh.",
    )

    parser.add_argument(
        "--val-views",
        type=int,
        required=True,
        help="Number of HPR views generated per validation mesh.",
    )

    parser.add_argument(
        "--partial-points",
        type=int,
        required=True,
        help="Number of points in each partial input cloud.",
    )

    parser.add_argument(
        "--missing-points",
        type=int,
        default=1024,
        help="Number of points in each missing target cloud.",
    )

    parser.add_argument(
        "--complete-points",
        type=int,
        default=2048,
        help="Number of points in each complete reference cloud.",
    )

    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]

    split_dir = root / "data" / "splits"

    dataset_root = (
        root
        / "data"
        / "final_evaluation"
        / args.dataset_name
    )

    train_meshes = read_split_file(
        split_dir / "train.txt"
    )

    val_meshes = read_split_file(
        split_dir / "val.txt"
    )

    print("\n========================================")
    print("FINAL EVALUATION DATASET GENERATION")
    print("========================================")
    print(f"Dataset: {args.dataset_name}")
    print(f"Output: {dataset_root}")
    print(f"Training meshes: {len(train_meshes)}")
    print(f"Validation meshes: {len(val_meshes)}")
    print(f"Training views per mesh: {args.train_views}")
    print(f"Validation views per mesh: {args.val_views}")
    print(f"Partial points: {args.partial_points}")
    print(f"Missing points: {args.missing_points}")
    print(f"Complete points: {args.complete_points}")
    print(f"Split directory: {split_dir}")
    print("========================================")

    generate_for_split(
        root=root,
        dataset_root=dataset_root,
        split_name="train",
        mesh_names=train_meshes,
        views_per_mesh=args.train_views,
        complete_points=args.complete_points,
        partial_points=args.partial_points,
        missing_points=args.missing_points,
        visible_fraction_min=0.25,
        visible_fraction_max=0.70,
    )

    generate_for_split(
        root=root,
        dataset_root=dataset_root,
        split_name="val",
        mesh_names=val_meshes,
        views_per_mesh=args.val_views,
        complete_points=args.complete_points,
        partial_points=args.partial_points,
        missing_points=args.missing_points,
        visible_fraction_min=0.25,
        visible_fraction_max=0.70,
    )


if __name__ == "__main__":
    main()