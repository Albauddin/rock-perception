from pathlib import Path

import numpy as np
import open3d as o3d


def load_mesh(mesh_path):
    mesh_path = Path(mesh_path)

    if not mesh_path.exists():
        raise FileNotFoundError(f"Mesh file not found: {mesh_path}")

    mesh = o3d.io.read_triangle_mesh(str(mesh_path))

    if mesh.is_empty():
        raise ValueError(f"Could not load mesh or mesh is empty: {mesh_path}")

    # Some GLB/OBJ files may contain vertices but no normals.
    mesh.compute_vertex_normals()
    return mesh


def sample_complete_point_cloud(mesh, num_points=4096):
    """
    Sample a complete point cloud from the full mesh surface.
    """
    pcd = mesh.sample_points_uniformly(number_of_points=num_points)
    points = np.asarray(pcd.points, dtype=np.float32)

    if points.shape[0] == 0:
        raise ValueError("Sampled point cloud is empty.")

    return points


def normalize_point_cloud(points):
    """
    Center point cloud around origin and scale it to unit radius.
    """
    centroid = points.mean(axis=0)
    centered = points - centroid

    scale = np.max(np.linalg.norm(centered, axis=1))

    if scale < 1e-8:
        raise ValueError("Point cloud scale is too small.")

    normalized = centered / scale
    return normalized.astype(np.float32), centroid.astype(np.float32), float(scale)


def random_rotation_matrix():
    """
    Generate a random 3D rotation matrix.
    This is used as data augmentation so the network does not memorize one orientation.
    """
    angles = np.random.uniform(0.0, 2.0 * np.pi, size=3)
    ax, ay, az = angles

    rx = np.array([
        [1, 0, 0],
        [0, np.cos(ax), -np.sin(ax)],
        [0, np.sin(ax), np.cos(ax)],
    ], dtype=np.float32)

    ry = np.array([
        [np.cos(ay), 0, np.sin(ay)],
        [0, 1, 0],
        [-np.sin(ay), 0, np.cos(ay)],
    ], dtype=np.float32)

    rz = np.array([
        [np.cos(az), -np.sin(az), 0],
        [np.sin(az), np.cos(az), 0],
        [0, 0, 1],
    ], dtype=np.float32)

    return rz @ ry @ rx


def apply_random_rotation(points):
    r = random_rotation_matrix()
    return (points @ r.T).astype(np.float32)


def create_partial_point_cloud_random_view(points, visible_ratio=0.5):
    """
    Create an artificial partial observation from a random viewing direction.

    This simulates that the camera only sees one side / subset of the rock.

    Args:
        points:        (N, 3)
        visible_ratio: approximate fraction of the object kept, e.g. 0.5

    Returns:
        partial_points: (K, 3)
    """
    view_direction = np.random.normal(size=3).astype(np.float32)
    view_direction /= np.linalg.norm(view_direction) + 1e-8

    projection = points @ view_direction

    threshold = np.quantile(projection, 1.0 - visible_ratio)
    mask = projection >= threshold

    partial = points[mask]

    if partial.shape[0] == 0:
        raise ValueError("Partial point cloud is empty.")

    return partial.astype(np.float32)


def add_noise(points, noise_std=0.005):
    """
    Add small Gaussian noise to simulate depth sensor noise.
    """
    noise = np.random.normal(0.0, noise_std, size=points.shape).astype(np.float32)
    return (points + noise).astype(np.float32)


def resample_points(points, num_points):
    """
    Resample point cloud to fixed size.
    If there are too few points, points are duplicated.
    """
    replace = len(points) < num_points
    indices = np.random.choice(len(points), size=num_points, replace=replace)
    return points[indices].astype(np.float32)


def save_point_cloud_as_ply(points, output_path):
    """
    Save numpy point cloud as .ply for visualization in Open3D or CloudCompare.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    success = o3d.io.write_point_cloud(str(output_path), pcd)

    if not success:
        raise RuntimeError(f"Failed to write point cloud: {output_path}")