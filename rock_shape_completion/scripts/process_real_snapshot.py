#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


DEFAULT_MODEL = (
    "/workspaces/isaac_ros-dev/src/rock_perception/"
    "rock_detection_yolo/models/"
    "general_rock_yolo11s_seg_best_4635imgs.pt"
)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def quaternion_to_rotation_matrix(x, y, z, w):
    return np.array(
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ],
            [
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ],
            [
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ],
        dtype=np.float64,
    )


def save_ply(path, points):
    points = np.asarray(points, dtype=np.float32)

    with open(path, "w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("end_header\n")

        for x, y, z in points:
            f.write(f"{x:.8f} {y:.8f} {z:.8f}\n")


def build_registered_cloud(
    depth,
    mask,
    depth_info,
    color_info,
    extrinsics,
    depth_scale=0.001,
    min_depth=0.1,
    max_depth=5.0,
    pixel_stride=2,
):
    # Depth intrinsics
    kd = np.asarray(depth_info["k"], dtype=np.float64)

    fx_d = kd[0]
    fy_d = kd[4]
    cx_d = kd[2]
    cy_d = kd[5]

    # Color intrinsics
    kc = np.asarray(color_info["k"], dtype=np.float64)

    fx_c = kc[0]
    fy_c = kc[4]
    cx_c = kc[2]
    cy_c = kc[5]

    # Depth -> color extrinsics
    t_data = extrinsics["translation_m"]
    q_data = extrinsics["rotation_xyzw"]

    translation = np.array(
        [
            t_data["x"],
            t_data["y"],
            t_data["z"],
        ],
        dtype=np.float64,
    )

    rotation = quaternion_to_rotation_matrix(
        q_data["x"],
        q_data["y"],
        q_data["z"],
        q_data["w"],
    )

    height, width = depth.shape[:2]

    v, u = np.mgrid[
        0:height:pixel_stride,
        0:width:pixel_stride,
    ]

    z = depth[
        0:height:pixel_stride,
        0:width:pixel_stride,
    ].astype(np.float64) * depth_scale

    u = u.reshape(-1)
    v = v.reshape(-1)
    z = z.reshape(-1)

    valid = (
        np.isfinite(z)
        & (z > min_depth)
        & (z < max_depth)
    )

    u = u[valid]
    v = v[valid]
    z = z[valid]

    # Deproject depth pixels into depth optical frame
    x = (u - cx_d) * z / fx_d
    y = (v - cy_d) * z / fy_d

    points_depth = np.stack(
        [x, y, z],
        axis=1,
    )

    # Transform depth optical frame -> color optical frame
    points_color = (
        points_depth @ rotation.T
    ) + translation

    zc = points_color[:, 2]

    valid_front = zc > 0

    points_color = points_color[valid_front]
    zc = zc[valid_front]

    # Project into color image
    uc = (
        fx_c * points_color[:, 0] / zc + cx_c
    )
    vc = (
        fy_c * points_color[:, 1] / zc + cy_c
    )

    uc = np.rint(uc).astype(np.int32)
    vc = np.rint(vc).astype(np.int32)

    mask_h, mask_w = mask.shape[:2]

    inside = (
        (uc >= 0)
        & (uc < mask_w)
        & (vc >= 0)
        & (vc < mask_h)
    )

    points_color = points_color[inside]
    uc = uc[inside]
    vc = vc[inside]

    selected = mask[vc, uc] > 0

    return points_color[selected].astype(np.float32)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--view",
        default="V01",
        help="Snapshot view, e.g. V01",
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=0.90,
    )

    parser.add_argument(
        "--image-size",
        type=int,
        default=640,
    )

    parser.add_argument(
        "--device",
        default="0",
    )

    parser.add_argument(
        "--pixel-stride",
        type=int,
        default=2,
    )

    args = parser.parse_args()

    project_root = Path(
        "/workspaces/isaac_ros-dev/src/rock_perception/"
        "rock_shape_completion"
    )

    snapshot_root = (
        project_root
        / "evaluation"
        / "real"
        / "snapshots"
    )

    view_dir = snapshot_root / args.view

    output_dir = (
        project_root
        / "evaluation"
        / "real"
        / "observations"
        / "_instance_check"
        / args.view
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    color_path = view_dir / "color.png"
    depth_path = view_dir / "depth.npy"

    color_info_path = (
        view_dir / "color_camera_info.json"
    )

    depth_info_path = (
        view_dir / "depth_camera_info.json"
    )

    extrinsics_path = (
        snapshot_root
        / "depth_to_color_extrinsics.json"
    )

    # --------------------------------------------------
    # Load snapshot data
    # --------------------------------------------------

    color = cv2.imread(str(color_path))

    if color is None:
        raise RuntimeError(
            f"Failed to load color image: {color_path}"
        )

    depth = np.load(depth_path)

    color_info = load_json(color_info_path)
    depth_info = load_json(depth_info_path)
    extrinsics = load_json(extrinsics_path)

    print()
    print(f"View             : {args.view}")
    print(f"Color shape      : {color.shape}")
    print(f"Depth shape      : {depth.shape}")
    print(f"Depth dtype      : {depth.dtype}")
    print(f"YOLO model       : {args.model}")
    print(f"Confidence       : {args.confidence}")
    print(f"Pixel stride     : {args.pixel_stride}")
    print()

    # --------------------------------------------------
    # YOLO segmentation
    # --------------------------------------------------

    model = YOLO(args.model)

    results = model.predict(
        source=color,
        conf=args.confidence,
        imgsz=args.image_size,
        device=args.device,
        verbose=False,
    )

    if not results:
        raise RuntimeError(
            "YOLO returned no result object."
        )

    result = results[0]

    if result.masks is None:
        raise RuntimeError(
            "YOLO detected no segmentation masks."
        )

    masks = result.masks.data.cpu().numpy()

    confidences = (
        result.boxes.conf.cpu().numpy()
        if result.boxes is not None
        else np.ones(len(masks))
    )

    print(
        f"Detected instances: {len(masks)}"
    )

    # --------------------------------------------------
    # Numbered debug image
    # --------------------------------------------------

    debug = color.copy()

    summary = []

    for index, raw_mask in enumerate(masks):
        mask = cv2.resize(
            raw_mask,
            (
                color.shape[1],
                color.shape[0],
            ),
            interpolation=cv2.INTER_NEAREST,
        )

        binary_mask = (
            mask > 0.5
        ).astype(np.uint8) * 255

        mask_path = (
            output_dir
            / f"instance_{index:02d}_mask.png"
        )

        cv2.imwrite(
            str(mask_path),
            binary_mask,
        )

        # ----------------------------------------------
        # RGB-D -> registered partial point cloud
        # ----------------------------------------------

        cloud = build_registered_cloud(
            depth=depth,
            mask=binary_mask,
            depth_info=depth_info,
            color_info=color_info,
            extrinsics=extrinsics,
            pixel_stride=args.pixel_stride,
        )

        npy_path = (
            output_dir
            / f"instance_{index:02d}_partial.npy"
        )

        ply_path = (
            output_dir
            / f"instance_{index:02d}_partial.ply"
        )

        np.save(
            npy_path,
            cloud,
        )

        save_ply(
            ply_path,
            cloud,
        )

        # ----------------------------------------------
        # Debug visualization
        # ----------------------------------------------

        contours, _ = cv2.findContours(
            binary_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        if contours:
            contour = max(
                contours,
                key=cv2.contourArea,
            )

            cv2.drawContours(
                debug,
                [contour],
                -1,
                (0, 255, 0),
                2,
            )

            moments = cv2.moments(contour)

            if moments["m00"] != 0:
                cx = int(
                    moments["m10"]
                    / moments["m00"]
                )

                cy = int(
                    moments["m01"]
                    / moments["m00"]
                )
            else:
                x, y, w, h = cv2.boundingRect(
                    contour
                )

                cx = x + w // 2
                cy = y + h // 2

            label = (
                f"{index:02d} "
                f"conf={confidences[index]:.2f}"
            )

            cv2.putText(
                debug,
                label,
                (cx, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        print(
            f"instance_{index:02d}: "
            f"confidence={confidences[index]:.4f}, "
            f"partial_points={len(cloud)}"
        )

        summary.append(
            {
                "instance_id": index,
                "confidence": float(
                    confidences[index]
                ),
                "partial_points": int(
                    len(cloud)
                ),
                "mask_file": (
                    f"instance_{index:02d}_mask.png"
                ),
                "partial_npy": (
                    f"instance_{index:02d}_partial.npy"
                ),
                "partial_ply": (
                    f"instance_{index:02d}_partial.ply"
                ),
            }
        )

    debug_path = (
        output_dir
        / "instances_debug.png"
    )

    cv2.imwrite(
        str(debug_path),
        debug,
    )

    summary_path = (
        output_dir
        / "instances_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            {
                "view_id": args.view,
                "model": args.model,
                "confidence_threshold": (
                    args.confidence
                ),
                "pixel_stride": (
                    args.pixel_stride
                ),
                "instances": summary,
            },
            f,
            indent=2,
        )

    print()
    print(
        f"Output directory:\n{output_dir}"
    )

    print(
        f"\nDebug image:\n{debug_path}"
    )


if __name__ == "__main__":
    main()
