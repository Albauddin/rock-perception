import sys
from pathlib import Path
import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PACKAGE_ROOT))

from rock_shape_completion.dataset_utils import (
    load_mesh,
    sample_complete_point_cloud,
    normalize_point_cloud,
    create_partial_point_cloud,
    resample_points,
    save_point_cloud_as_ply,
)


def main():
    root = Path(__file__).resolve().parents[1]

    mesh_path = root / "data" / "meshes" / "rock_001.obj"

    complete_dir = root / "data" / "complete_points"
    partial_dir = root / "data" / "partial_points"

    complete_dir.mkdir(parents=True, exist_ok=True)
    partial_dir.mkdir(parents=True, exist_ok=True)

    mesh = load_mesh(mesh_path)

    complete = sample_complete_point_cloud(mesh, num_points=4096)
    complete, centroid, scale = normalize_point_cloud(complete)

    partial = create_partial_point_cloud(
        complete,
        keep_ratio=0.5,
        view_axis=0,
        keep_positive=True,
    )

    complete_fixed = resample_points(complete, 2048)
    partial_fixed = resample_points(partial, 1024)

    np.save(complete_dir / "rock_001_complete.npy", complete_fixed)
    np.save(partial_dir / "rock_001_partial.npy", partial_fixed)

    save_point_cloud_as_ply(complete_fixed, complete_dir / "rock_001_complete.ply")
    save_point_cloud_as_ply(partial_fixed, partial_dir / "rock_001_partial.ply")

    print("Mesh:", mesh_path)
    print("Saved complete:", complete_fixed.shape)
    print("Saved partial:", partial_fixed.shape)
    print("Original centroid:", centroid)
    print("Original scale:", scale)


if __name__ == "__main__":
    main()
