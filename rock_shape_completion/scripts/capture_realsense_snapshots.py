#!/usr/bin/env python3

import json
import os
import threading
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image


class RealsenseSnapshotCapture(Node):
    def __init__(self):
        super().__init__("realsense_snapshot_capture")

        self.declare_parameter(
            "color_topic",
            "/camera/camera0/color/image_raw",
        )
        self.declare_parameter(
            "depth_topic",
            "/camera/camera0/depth/image_rect_raw",
        )
        self.declare_parameter(
            "color_info_topic",
            "/camera/camera0/color/camera_info",
        )
        self.declare_parameter(
            "depth_info_topic",
            "/camera/camera0/depth/camera_info",
        )
        self.declare_parameter(
            "output_dir",
            "/workspaces/isaac_ros-dev/src/rock_perception/rock_shape_completion/evaluation/real/snapshots",
        )
        self.declare_parameter("start_index", 1)

        self.color_topic = self.get_parameter("color_topic").value
        self.depth_topic = self.get_parameter("depth_topic").value
        self.color_info_topic = self.get_parameter("color_info_topic").value
        self.depth_info_topic = self.get_parameter("depth_info_topic").value
        self.output_dir = Path(self.get_parameter("output_dir").value)
        self.snapshot_index = int(self.get_parameter("start_index").value)

        self.bridge = CvBridge()
        self.lock = threading.Lock()

        self.latest_color_msg = None
        self.latest_depth_msg = None
        self.latest_color_info = None
        self.latest_depth_info = None

        self.create_subscription(
            Image,
            self.color_topic,
            self.color_callback,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            Image,
            self.depth_topic,
            self.depth_callback,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            CameraInfo,
            self.color_info_topic,
            self.color_info_callback,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            CameraInfo,
            self.depth_info_topic,
            self.depth_info_callback,
            qos_profile_sensor_data,
        )

        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.get_logger().info("RealSense snapshot capture node started.")
        self.get_logger().info(
            f"Saving snapshots under: {self.output_dir}"
        )
        self.get_logger().info(
            "Press ENTER in the terminal to save a snapshot."
        )
        self.get_logger().info(
            "Type 'q' then ENTER to quit."
        )

    def color_callback(self, msg: Image):
        with self.lock:
            self.latest_color_msg = msg

    def depth_callback(self, msg: Image):
        with self.lock:
            self.latest_depth_msg = msg

    def color_info_callback(self, msg: CameraInfo):
        with self.lock:
            self.latest_color_info = msg

    def depth_info_callback(self, msg: CameraInfo):
        with self.lock:
            self.latest_depth_info = msg

    def camera_info_to_dict(self, msg: CameraInfo):
        return {
            "header": {
                "stamp_sec": int(msg.header.stamp.sec),
                "stamp_nanosec": int(msg.header.stamp.nanosec),
                "frame_id": msg.header.frame_id,
            },
            "height": int(msg.height),
            "width": int(msg.width),
            "distortion_model": msg.distortion_model,
            "d": list(msg.d),
            "k": list(msg.k),
            "r": list(msg.r),
            "p": list(msg.p),
            "binning_x": int(msg.binning_x),
            "binning_y": int(msg.binning_y),
        }

    def save_snapshot(self):
        with self.lock:
            color_msg = self.latest_color_msg
            depth_msg = self.latest_depth_msg
            color_info = self.latest_color_info
            depth_info = self.latest_depth_info

        if (
            color_msg is None
            or depth_msg is None
            or color_info is None
            or depth_info is None
        ):
            self.get_logger().warning(
                "Cannot save yet. Waiting for color, depth, and camera_info topics."
            )
            return

        view_name = f"V{self.snapshot_index:02d}"
        view_dir = self.output_dir / view_name
        view_dir.mkdir(parents=True, exist_ok=True)

        try:
            color_image = self.bridge.imgmsg_to_cv2(
                color_msg,
                desired_encoding="bgr8",
            )
            depth_image = self.bridge.imgmsg_to_cv2(
                depth_msg,
                desired_encoding="passthrough",
            )
        except Exception as exc:
            self.get_logger().error(f"CV conversion failed: {exc}")
            return

        color_path = view_dir / "color.png"
        depth_npy_path = view_dir / "depth.npy"
        depth_png_path = view_dir / "depth.png"
        color_info_path = view_dir / "color_camera_info.json"
        depth_info_path = view_dir / "depth_camera_info.json"
        metadata_path = view_dir / "metadata.json"

        cv2.imwrite(str(color_path), color_image)
        np.save(depth_npy_path, depth_image)

        # Save raw 16-bit depth as PNG when possible
        try:
            depth_to_save = depth_image
            if depth_to_save.dtype != np.uint16:
                depth_to_save = depth_to_save.astype(np.uint16)
            cv2.imwrite(str(depth_png_path), depth_to_save)
        except Exception as exc:
            self.get_logger().warning(
                f"Could not save depth PNG: {exc}"
            )

        with open(color_info_path, "w", encoding="utf-8") as f:
            json.dump(self.camera_info_to_dict(color_info), f, indent=2)

        with open(depth_info_path, "w", encoding="utf-8") as f:
            json.dump(self.camera_info_to_dict(depth_info), f, indent=2)

        metadata = {
            "view_id": view_name,
            "color_topic": self.color_topic,
            "depth_topic": self.depth_topic,
            "color_info_topic": self.color_info_topic,
            "depth_info_topic": self.depth_info_topic,
            "color_frame_id": color_msg.header.frame_id,
            "depth_frame_id": depth_msg.header.frame_id,
            "color_stamp_sec": int(color_msg.header.stamp.sec),
            "color_stamp_nanosec": int(color_msg.header.stamp.nanosec),
            "depth_stamp_sec": int(depth_msg.header.stamp.sec),
            "depth_stamp_nanosec": int(depth_msg.header.stamp.nanosec),
            "color_encoding": color_msg.encoding,
            "depth_encoding": depth_msg.encoding,
            "color_height": int(color_msg.height),
            "color_width": int(color_msg.width),
            "depth_height": int(depth_msg.height),
            "depth_width": int(depth_msg.width),
        }

        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        self.get_logger().info(f"Saved snapshot: {view_name}")
        self.snapshot_index += 1


def input_thread(node: RealsenseSnapshotCapture):
    while rclpy.ok():
        try:
            user_input = input().strip().lower()
        except EOFError:
            break

        if user_input == "q":
            node.get_logger().info("Quit requested.")
            rclpy.shutdown()
            break

        node.save_snapshot()


def main(args=None):
    rclpy.init(args=args)
    node = RealsenseSnapshotCapture()

    thread = threading.Thread(target=input_thread, args=(node,), daemon=True)
    thread.start()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
