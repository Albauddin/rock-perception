#!/usr/bin/env python3

from pathlib import Path
import csv
import numpy as np
import open3d as o3d


PROJECT_ROOT = Path(
    "/workspaces/isaac_ros-dev/src/rock_perception/rock_shape_completion"
)

GROUND_TRUTH_ROOT = PROJECT_ROOT / "evaluation" / "real" / "ground_truth"
OUTPUT_CSV = GROUND_TRUTH_ROOT / "ground_truth_mesh_summary.csv"


def compute_surface_centroid(vertices: np.ndarray,
                             triangles: np.ndarray) -> np.ndarray:
    """
    Compute an area-weighted centroid of the triangular mesh surface.
    """

    tri_vertices = vertices[triangles]

    a = tri_vertices[:, 0]
    b = tri_vertices[:, 1]
    c = tri_vertices[:, 2]

    cross = np.cross(b - a, c - a)
    areas = 0.5 * np.linalg.norm(cross, axis=1)

    triangle_centroids = (a + b + c) / 3.0

    total_area = np.sum(areas)

    if total_area <= 0.0:
        raise ValueError("Mesh has zero total triangle area.")

    return np.sum(
        triangle_centroids * areas[:, None],
        axis=0,
    ) / total_area


def inspect_mesh(mesh_path: Path) -> dict:
    rock_id = mesh_path.parent.name

    print()
    print("=" * 70)
    print(f"Rock: {rock_id}")
    print(f"File: {mesh_path}")
    print("=" * 70)

    mesh = o3d.io.read_triangle_mesh(str(mesh_path))

    if mesh.is_empty():
        raise RuntimeError(f"Failed to load mesh: {mesh_path}")

    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)

    vertex_count = len(vertices)
    triangle_count = len(triangles)

    if vertex_count == 0:
        raise RuntimeError("Mesh contains no vertices.")

    if triangle_count == 0:
        raise RuntimeError("Mesh contains no triangles.")

    # ---------------------------------------------------------
    # Axis-aligned bounding box
    # ---------------------------------------------------------
    aabb = mesh.get_axis_aligned_bounding_box()

    aabb_min = np.asarray(aabb.min_bound)
    aabb_max = np.asarray(aabb.max_bound)
    aabb_extent = np.asarray(aabb.get_extent())
    aabb_center = np.asarray(aabb.get_center())

    # ---------------------------------------------------------
    # Mesh surface centroid
    # Area-weighted using triangle areas
    # ---------------------------------------------------------
    surface_centroid = compute_surface_centroid(
        vertices,
        triangles,
    )

    # ---------------------------------------------------------
    # Connected triangle components
    # ---------------------------------------------------------
    triangle_clusters, cluster_n_triangles, cluster_area = (
        mesh.cluster_connected_triangles()
    )

    triangle_clusters = np.asarray(triangle_clusters)
    cluster_n_triangles = np.asarray(cluster_n_triangles)
    cluster_area = np.asarray(cluster_area)

    connected_components = len(cluster_n_triangles)

    if connected_components > 0:
        largest_component_triangles = int(
            np.max(cluster_n_triangles)
        )

        largest_component_fraction = (
            largest_component_triangles / triangle_count
        )
    else:
        largest_component_triangles = 0
        largest_component_fraction = 0.0

    # ---------------------------------------------------------
    # Basic topology
    # ---------------------------------------------------------
    watertight = mesh.is_watertight()
    edge_manifold = mesh.is_edge_manifold()
    vertex_manifold = mesh.is_vertex_manifold()
    self_intersecting = mesh.is_self_intersecting()

    # ---------------------------------------------------------
    # Print result
    # ---------------------------------------------------------
    print(f"Vertices                 : {vertex_count:,}")
    print(f"Triangles                : {triangle_count:,}")
    print(f"Connected components     : {connected_components}")
    print(
        "Largest component        : "
        f"{largest_component_triangles:,} triangles "
        f"({largest_component_fraction * 100:.3f}%)"
    )

    print()
    print(f"Watertight               : {watertight}")
    print(f"Edge manifold            : {edge_manifold}")
    print(f"Vertex manifold          : {vertex_manifold}")
    print(f"Self-intersecting        : {self_intersecting}")

    print()
    print(
        "AABB extent [m]          : "
        f"[{aabb_extent[0]:.6f}, "
        f"{aabb_extent[1]:.6f}, "
        f"{aabb_extent[2]:.6f}]"
    )

    print(
        "AABB extent [cm]         : "
        f"[{aabb_extent[0] * 100:.3f}, "
        f"{aabb_extent[1] * 100:.3f}, "
        f"{aabb_extent[2] * 100:.3f}]"
    )

    print()
    print(
        "Surface centroid [m]     : "
        f"[{surface_centroid[0]:.6f}, "
        f"{surface_centroid[1]:.6f}, "
        f"{surface_centroid[2]:.6f}]"
    )

    print(
        "AABB center [m]          : "
        f"[{aabb_center[0]:.6f}, "
        f"{aabb_center[1]:.6f}, "
        f"{aabb_center[2]:.6f}]"
    )

    return {
        "rock_id": rock_id,
        "file": mesh_path.name,

        "vertices": vertex_count,
        "triangles": triangle_count,

        "connected_components": connected_components,
        "largest_component_triangles": largest_component_triangles,
        "largest_component_fraction_percent":
            largest_component_fraction * 100.0,

        "watertight": watertight,
        "edge_manifold": edge_manifold,
        "vertex_manifold": vertex_manifold,
        "self_intersecting": self_intersecting,

        "aabb_min_x_m": aabb_min[0],
        "aabb_min_y_m": aabb_min[1],
        "aabb_min_z_m": aabb_min[2],

        "aabb_max_x_m": aabb_max[0],
        "aabb_max_y_m": aabb_max[1],
        "aabb_max_z_m": aabb_max[2],

        "aabb_extent_x_m": aabb_extent[0],
        "aabb_extent_y_m": aabb_extent[1],
        "aabb_extent_z_m": aabb_extent[2],

        "aabb_extent_x_cm": aabb_extent[0] * 100.0,
        "aabb_extent_y_cm": aabb_extent[1] * 100.0,
        "aabb_extent_z_cm": aabb_extent[2] * 100.0,

        "surface_centroid_x_m": surface_centroid[0],
        "surface_centroid_y_m": surface_centroid[1],
        "surface_centroid_z_m": surface_centroid[2],

        "aabb_center_x_m": aabb_center[0],
        "aabb_center_y_m": aabb_center[1],
        "aabb_center_z_m": aabb_center[2],
    }


def main():
    mesh_paths = sorted(
        GROUND_TRUTH_ROOT.glob("*/*_poisson_l8.obj")
    )

    if not mesh_paths:
        raise RuntimeError(
            f"No *_poisson_l8.obj meshes found under "
            f"{GROUND_TRUTH_ROOT}"
        )

    print(f"Found {len(mesh_paths)} ground-truth meshes.")

    results = []

    for mesh_path in mesh_paths:
        results.append(inspect_mesh(mesh_path))

    OUTPUT_CSV.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = list(results[0].keys())

    with OUTPUT_CSV.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(results)

    print()
    print("=" * 70)
    print(f"Inspection complete.")
    print(f"Saved CSV: {OUTPUT_CSV}")
    print("=" * 70)


if __name__ == "__main__":
    main()
