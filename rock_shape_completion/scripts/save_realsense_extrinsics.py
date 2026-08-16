#!/usr/bin/env python3

import json
from pathlib import Path

import rclpy
from rclpy.node import Node
from tf2_ros import Buffer, TransformListener


OUTPUT_PATH = Path(
    "/workspaces/isaac_ros-dev/src/rock_perception/"
    "rock_shape_completion/evaluation/real/snapshots/"
    "depth_to_color_extrinsics.json"
)

TARGET_FRAME = "camera0_color_optical_frame"
SOURCE_FRAME = "camera0_depth_optical_frame"


class ExtrinsicsSaver(Node):
    def __init__(self):
        super().__init__("realsense_extrinsics_saver")

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(
            self.tf_buffer,
            self,
        )

        self.timer = self.create_timer(
            0.5,
            self.try_save_transform,
        )

    def try_save_transform(self):
        try:
            transform = self.tf_buffer.lookup_transform(
                TARGET_FRAME,
                SOURCE_FRAME,
                rclpy.time.Time(),
            )
        except Exception as exc:
            self.get_logger().info(
                f"Waiting for TF: {exc}",
                throttle_duration_sec=2.0,
            )
            return

        t = transform.transform.translation
        q = transform.transform.rotation

        data = {
            "target_frame": TARGET_FRAME,
            "source_frame": SOURCE_FRAME,
            "translation_m": {
                "x": float(t.x),
                "y": float(t.y),
                "z": float(t.z),
            },
            "rotation_xyzw": {
                "x": float(q.x),
                "y": float(q.y),
                "z": float(q.z),
                "w": float(q.w),
            },
        }

        OUTPUT_PATH.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        self.get_logger().info(
            f"Saved extrinsics to:\n{OUTPUT_PATH}"
        )

        print("\nDepth → Color transform")
        print(json.dumps(data, indent=2))

        rclpy.shutdown()


def main():
    rclpy.init()

    node = ExtrinsicsSaver()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()


if __name__ == "__main__":
    main()
