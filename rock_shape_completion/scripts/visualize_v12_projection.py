#!/usr/bin/env python3

from pathlib import Path
import json
import cv2
import numpy as np


ROOT = Path(
    "/workspaces/isaac_ros-dev/src/rock_perception/rock_shape_completion"
)

SNAPSHOT = ROOT / "evaluation/real/snapshots/V12"

# PL in V12 = instance 01
MASK_PATH = (
    ROOT
    / "evaluation/real/observations/_instance_check/V12/instance_01_mask.png"
)

EXTRINSICS_PATH = (
    ROOT
    / "evaluation/real/snapshots/depth_to_color_extrinsics.json"
)

OUTPUT = SNAPSHOT / "V12_PL_projected_depth_on_color.png"


def load_camera_info(path):
    with open(path, "r") as f:
        data = json.load(f)

    # ROS CameraInfo is normally stored as K or k
    K = data.get("k", data.get("K"))

    if K is None:
        raise KeyError(f"No camera intrinsic matrix found in {path}")

    K = np.asarray(K, dtype=np.float64).reshape(3, 3)

    return K


def quaternion_to_rotation_matrix(qx, qy, qz, qw):
    n = np.sqrt(qx*qx + qy*qy + qz*qz + qw*qw)

    qx /= n
    qy /= n
    qz /= n
    qw /= n

    return np.array([
        [
            1 - 2*(qy*qy + qz*qz),
            2*(qx*qy - qz*qw),
            2*(qx*qz + qy*qw)
        ],
        [
            2*(qx*qy + qz*qw),
            1 - 2*(qx*qx + qz*qz),
            2*(qy*qz - qx*qw)
        ],
        [
            2*(qx*qz - qy*qw),
            2*(qy*qz + qx*qw),
            1 - 2*(qx*qx + qy*qy)
        ]
    ], dtype=np.float64)


# ------------------------------------------------------------
# Load V12 snapshot
# ------------------------------------------------------------

color = cv2.imread(str(SNAPSHOT / "color.png"))

if color is None:
    raise FileNotFoundError(SNAPSHOT / "color.png")

depth_raw = np.load(SNAPSHOT / "depth.npy").astype(np.float64)

mask = cv2.imread(str(MASK_PATH), cv2.IMREAD_GRAYSCALE)

if mask is None:
    raise FileNotFoundError(MASK_PATH)

Kd = load_camera_info(SNAPSHOT / "depth_camera_info.json")
Kc = load_camera_info(SNAPSHOT / "color_camera_info.json")


# ------------------------------------------------------------
# Load depth -> color extrinsics
# ------------------------------------------------------------

with open(EXTRINSICS_PATH, "r") as f:
    ext = json.load(f)

# Support the structure previously saved in the project.
t_data = ext["translation_m"]
q_data = ext["rotation_xyzw"]

t = np.array([
    t_data["x"],
    t_data["y"],
    t_data["z"],
], dtype=np.float64)

R = quaternion_to_rotation_matrix(
    q_data["x"],
    q_data["y"],
    q_data["z"],
    q_data["w"],
)


# ------------------------------------------------------------
# Camera parameters
# ------------------------------------------------------------

fx_d = Kd[0, 0]
fy_d = Kd[1, 1]
cx_d = Kd[0, 2]
cy_d = Kd[1, 2]

fx_c = Kc[0, 0]
fy_c = Kc[1, 1]
cx_c = Kc[0, 2]
cy_c = Kc[1, 2]

DEPTH_SCALE = 0.001
PIXEL_STRIDE = 2


# ------------------------------------------------------------
# Deproject depth -> depth-frame 3D
# ------------------------------------------------------------

h_d, w_d = depth_raw.shape

v, u = np.mgrid[
    0:h_d:PIXEL_STRIDE,
    0:w_d:PIXEL_STRIDE
]

z = depth_raw[
    0:h_d:PIXEL_STRIDE,
    0:w_d:PIXEL_STRIDE
] * DEPTH_SCALE

valid = np.isfinite(z) & (z > 0.0)

u = u[valid].astype(np.float64)
v = v[valid].astype(np.float64)
z = z[valid]

x = (u - cx_d) * z / fx_d
y = (v - cy_d) * z / fy_d

points_d = np.column_stack((x, y, z))


# ------------------------------------------------------------
# Transform depth-frame -> color-frame
# ------------------------------------------------------------

points_c = (R @ points_d.T).T + t

xc = points_c[:, 0]
yc = points_c[:, 1]
zc = points_c[:, 2]

front = zc > 0

points_c = points_c[front]
zc = zc[front]
xc = xc[front]
yc = yc[front]


# ------------------------------------------------------------
# Project onto color image
# ------------------------------------------------------------

uc = np.rint(fx_c * xc / zc + cx_c).astype(np.int32)
vc = np.rint(fy_c * yc / zc + cy_c).astype(np.int32)

h_c, w_c = color.shape[:2]

inside = (
    (uc >= 0) & (uc < w_c) &
    (vc >= 0) & (vc < h_c)
)

uc = uc[inside]
vc = vc[inside]
zc = zc[inside]


# ------------------------------------------------------------
# Keep only PL mask pixels
# ------------------------------------------------------------

inside_mask = mask[vc, uc] > 0

uc = uc[inside_mask]
vc = vc[inside_mask]
zc = zc[inside_mask]


# ------------------------------------------------------------
# Depth colorization: BLUE = NEAR, YELLOW = FAR
# ------------------------------------------------------------

z_min = np.percentile(zc, 2)
z_max = np.percentile(zc, 98)

z_vis = np.clip(zc, z_min, z_max)

norm = (z_vis - z_min) / max(z_max - z_min, 1e-9)

# Custom blue -> cyan -> yellow gradient in BGR
colors = np.zeros((len(norm), 3), dtype=np.uint8)

for i, a in enumerate(norm):
    if a < 0.5:
        b = 255
        g = int(510 * a)
        r = 0
    else:
        b = int(255 * (2 - 2*a))
        g = 255
        r = int(510 * (a - 0.5))

    colors[i] = [b, g, r]


# ------------------------------------------------------------
# Draw projected depth points on RGB image
# ------------------------------------------------------------

out = color.copy()

for px, py, col in zip(uc, vc, colors):
    cv2.circle(
        out,
        (int(px), int(py)),
        2,
        tuple(int(c) for c in col),
        -1,
        lineType=cv2.LINE_AA,
    )


# Optional mask contour
contours, _ = cv2.findContours(
    mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE,
)

cv2.drawContours(
    out,
    contours,
    -1,
    (255, 255, 255),
    2,
)


cv2.imwrite(str(OUTPUT), out)

print(f"Saved: {OUTPUT}")
print(f"Projected PL points: {len(uc)}")
print(f"Near depth: {z_min:.3f} m")
print(f"Far depth:  {z_max:.3f} m")
