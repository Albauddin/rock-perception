#!/usr/bin/env python3

from typing import Optional

import cv2
import message_filters
import numpy as np
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import TransformStamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from sensor_msgs_py import point_cloud2
from rock_msgs.msg import (
    RockMaskArray,
    RockPointCloud,
    RockPointCloudArray,
)
import tf2_ros


class MaskToPointCloudNode(Node):
    """
    Convert YOLO binary mask + depth image into a partial rock point cloud.

    Current mode:
      projection_mode = registered

    Logic:
      depth pixel -> 3D point in depth optical frame
      depth frame -> color optical frame using TF
      project into color image
      keep point if projected pixel is inside YOLO mask
      publish /rock/partial_cloud
    """

    def __init__(self) -> None:
        super().__init__("mask_to_pointcloud_node")

        self.declare_parameter("publish_debug_cloud", True)
        self.declare_parameter(
            "debug_cloud_topic",
            "/rock/partial_cloud_debug",
        )

        self.publish_debug_cloud = bool(
            self.get_parameter("publish_debug_cloud").value
        )

        self.debug_cloud_topic = str(
            self.get_parameter("debug_cloud_topic").value
        )
        # we are now using instance for multiobject segmentation, so we don't need to publish mask anymore
        # self.declare_parameter("mask_topic", "/rock/yolo_mask")
        self.declare_parameter("instances_topic", "/rock/segmentation_instances",)
        self.declare_parameter(
            "depth_topic",
            "/camera0/realsense_splitter_node/output/depth",
        )
        self.declare_parameter(
            "depth_camera_info_topic",
            "/camera0/depth/camera_info",
        )
        self.declare_parameter(
            "color_camera_info_topic",
            "/camera0/color/camera_info",
        )
        self.declare_parameter(
            "partial_cloud_topic",
            "/rock/partial_clouds",
        )

        self.declare_parameter("depth_scale", 0.001)
        self.declare_parameter("min_depth", 0.1)
        self.declare_parameter("max_depth", 5.0)
        self.declare_parameter("pixel_stride", 2)
        self.declare_parameter("projection_mode", "registered")

        # we are now using instance for multiobject segmentation, so we don't need to publish mask anymore
        # self.mask_topic = str(
        #     self.get_parameter("mask_topic").value
        # )
        self.instances_topic = str(
            self.get_parameter("instances_topic").value
        )
        self.depth_topic = str(
            self.get_parameter("depth_topic").value
        )
        self.depth_camera_info_topic = str(
            self.get_parameter("depth_camera_info_topic").value
        )
        self.color_camera_info_topic = str(
            self.get_parameter("color_camera_info_topic").value
        )
        self.partial_cloud_topic = str(
            self.get_parameter("partial_cloud_topic").value
        )

        self.depth_scale = float(
            self.get_parameter("depth_scale").value
        )
        self.min_depth = float(
            self.get_parameter("min_depth").value
        )
        self.max_depth = float(
            self.get_parameter("max_depth").value
        )
        self.pixel_stride = int(
            self.get_parameter("pixel_stride").value
        )
        self.projection_mode = str(
            self.get_parameter("projection_mode").value
        )

        if self.pixel_stride < 1:
            self.get_logger().warning(
                "pixel_stride must be >= 1. Setting pixel_stride=1."
            )
            self.pixel_stride = 1

        if self.projection_mode not in ["registered", "aligned"]:
            raise ValueError(
                "projection_mode must be either 'registered' or 'aligned'"
            )

        self.bridge = CvBridge()

        self.depth_camera_info: Optional[CameraInfo] = None
        self.color_camera_info: Optional[CameraInfo] = None

        self.tf_buffer = tf2_ros.Buffer(
            cache_time=Duration(seconds=10.0)
        )
        self.tf_listener = tf2_ros.TransformListener(
            self.tf_buffer,
            self,
        )

        # we are now using instance for multiobject segmentation, so we don't need to publish mask anymore
        self.debug_cloud_publisher = None

        if self.publish_debug_cloud:
            self.debug_cloud_publisher = self.create_publisher(
                PointCloud2,
                self.debug_cloud_topic,
                qos_profile_sensor_data,
            )

            self.get_logger().info(
                f"Debug cloud topic: {self.debug_cloud_topic}"
            )
        # ------------------------------------------------------------------------------------------------

        self.cloud_publisher = self.create_publisher(
            RockPointCloudArray,
            self.partial_cloud_topic,
            qos_profile_sensor_data,
        )

        self.depth_info_sub = self.create_subscription(
            CameraInfo,
            self.depth_camera_info_topic,
            self.depth_camera_info_callback,
            qos_profile_sensor_data,
        )

        self.color_info_sub = self.create_subscription(
            CameraInfo,
            self.color_camera_info_topic,
            self.color_camera_info_callback,
            qos_profile_sensor_data,
        )

        # we are now using instance for multiobject segmentation, so we don't need to publish mask anymore
        # self.mask_sub = message_filters.Subscriber(
        #     self,
        #     Image,
        #     self.mask_topic,
        #     qos_profile=qos_profile_sensor_data,
        # )
        self.instances_sub = message_filters.Subscriber(
            self,
            RockMaskArray,
            self.instances_topic,
            qos_profile=qos_profile_sensor_data,
        )

        self.depth_sub = message_filters.Subscriber(
            self,
            Image,
            self.depth_topic,
            qos_profile=qos_profile_sensor_data,
        )

        self.sync = message_filters.ApproximateTimeSynchronizer(
            [self.instances_sub, self.depth_sub],
            queue_size=10,
            slop=0.1,
        )

        self.sync.registerCallback(
            self.instances_depth_callback
        )

        self.get_logger().info("mask_to_pointcloud_node started")
        # we are now using instance for multiobject segmentation, so we don't need to publish mask anymore
        # self.get_logger().info(f"Mask topic: {self.mask_topic}")
        self.get_logger().info(
            f"Instances topic: {self.instances_topic}"
        )
        self.get_logger().info(f"Depth topic: {self.depth_topic}")
        self.get_logger().info(
            f"Depth camera info topic: {self.depth_camera_info_topic}"
        )
        self.get_logger().info(
            f"Color camera info topic: {self.color_camera_info_topic}"
        )
        self.get_logger().info(
            f"Partial cloud topic: {self.partial_cloud_topic}"
        )
        self.get_logger().info(
            f"projection_mode: {self.projection_mode}"
        )
        self.get_logger().info(
            f"depth_scale={self.depth_scale}, "
            f"min_depth={self.min_depth}, "
            f"max_depth={self.max_depth}, "
            f"pixel_stride={self.pixel_stride}"
        )

    def depth_camera_info_callback(
        self,
        message: CameraInfo,
    ) -> None:
        self.depth_camera_info = message

    def color_camera_info_callback(
        self,
        message: CameraInfo,
    ) -> None:
        self.color_camera_info = message

    def instances_depth_callback(
        self,
        instances_msg: RockMaskArray,
        depth_msg: Image,
    ) -> None:

        if self.depth_camera_info is None:
            self.get_logger().warning(
                "Waiting for depth camera_info",
                throttle_duration_sec=2.0,
            )
            return

        if self.color_camera_info is None:
            self.get_logger().warning(
                "Waiting for color camera_info",
                throttle_duration_sec=2.0,
            )
            return

        try:
            depth_image = self.bridge.imgmsg_to_cv2(
                depth_msg,
                desired_encoding="passthrough",
            )

        except CvBridgeError as exc:
            self.get_logger().error(
                f"Failed to convert depth image: {exc}"
            )
            return

        if depth_msg.encoding != "16UC1":
            self.get_logger().warning(
                f"Expected depth encoding 16UC1, got {depth_msg.encoding}",
                throttle_duration_sec=2.0,
            )

        # One output array corresponds to one input observation.
        output = RockPointCloudArray()
        output.header = instances_msg.header

        # ------------------------------------------------------
        # Collect points only for optional RViz visualization
        # ------------------------------------------------------
        debug_points = []

        # For registered projection, the depth→color transform
        # is the same for every rock instance in this frame.
        transform = None

        if self.projection_mode == "registered":
            transform = self.lookup_depth_to_color_transform(
                depth_msg
            )

            if transform is None:
                return

        output_frame = (
            self.color_camera_info.header.frame_id
        )

        # ------------------------------------------------------
        # Process every rock independently
        # ------------------------------------------------------

        for rock_instance in instances_msg.rocks:

            try:
                mask_image = self.bridge.imgmsg_to_cv2(
                    rock_instance.mask,
                    desired_encoding="mono8",
                )

            except CvBridgeError as exc:
                self.get_logger().error(
                    f"Failed to convert mask for "
                    f"instance {rock_instance.instance_id}: {exc}"
                )
                continue

            if self.projection_mode == "aligned":
                points = self.create_cloud_aligned(
                    mask_image,
                    depth_image,
                )

            else:
                points = self.create_cloud_registered(
                    mask_image,
                    depth_image,
                    transform,
                )

            cloud_header = self.make_cloud_header(
                depth_msg,
                output_frame,
            )

            cloud_msg = point_cloud2.create_cloud_xyz32(
                header=cloud_header,
                points=points,
            )

            rock_cloud = RockPointCloud()

            rock_cloud.header = cloud_header
            rock_cloud.instance_id = (
                rock_instance.instance_id
            )
            rock_cloud.cloud = cloud_msg

            output.rocks.append(
                rock_cloud
            )

            # ----------------------------------------------
            # Add this instance to the visualization cloud
            # ----------------------------------------------
            if self.publish_debug_cloud:
                debug_points.extend(points)

            self.get_logger().info(
                f"Instance {rock_instance.instance_id}: "
                f"{len(points)} partial points",
                throttle_duration_sec=2.0,
            )

        # ------------------------------------------------------
        # Publish all clouds together
        # ------------------------------------------------------

        self.cloud_publisher.publish(
            output
        )

        self.get_logger().info(
            f"Published {len(output.rocks)} "
            f"partial rock cloud(s)",
            throttle_duration_sec=2.0,
        )

        # ------------------------------------------------------
        # Publish optional combined PointCloud2 for RViz
        # ------------------------------------------------------

        if (
            self.publish_debug_cloud
            and self.debug_cloud_publisher is not None
            and len(debug_points) > 0
        ):
            debug_header = self.make_cloud_header(
                depth_msg,
                output_frame,
            )

            debug_cloud_msg = point_cloud2.create_cloud_xyz32(
                header=debug_header,
                points=debug_points,
            )

            self.debug_cloud_publisher.publish(
                debug_cloud_msg
            )       

    def lookup_depth_to_color_transform(
        self,
        depth_msg: Image,
    ) -> Optional[TransformStamped]:
        depth_frame = depth_msg.header.frame_id
        color_frame = self.color_camera_info.header.frame_id

        try:
            stamp = Time.from_msg(depth_msg.header.stamp)

            return self.tf_buffer.lookup_transform(
                color_frame,
                depth_frame,
                stamp,
                timeout=Duration(seconds=0.05),
            )

        except Exception as exc:
            self.get_logger().warning(
                "Failed to look up time-specific TF. "
                "Trying latest available static TF. "
                f"Reason: {type(exc).__name__}: {exc}",
                throttle_duration_sec=2.0,
            )

        try:
            return self.tf_buffer.lookup_transform(
                color_frame,
                depth_frame,
                Time(),
                timeout=Duration(seconds=0.2),
            )

        except Exception as exc:
            self.get_logger().error(
                "Failed to look up transform "
                f"{color_frame} <- {depth_frame}: "
                f"{type(exc).__name__}: {exc}",
                throttle_duration_sec=2.0,
            )
            return None

    def create_cloud_registered(
        self,
        mask_image: np.ndarray,
        depth_image: np.ndarray,
        transform: TransformStamped,
    ) -> list:
        depth_k = self.depth_camera_info.k
        color_k = self.color_camera_info.k

        fx_d = depth_k[0]
        fy_d = depth_k[4]
        cx_d = depth_k[2]
        cy_d = depth_k[5]

        fx_c = color_k[0]
        fy_c = color_k[4]
        cx_c = color_k[2]
        cy_c = color_k[5]

        mask_height, mask_width = mask_image.shape[:2]
        depth_height, depth_width = depth_image.shape[:2]

        rotation = self.quaternion_to_rotation_matrix(
            transform.transform.rotation.x,
            transform.transform.rotation.y,
            transform.transform.rotation.z,
            transform.transform.rotation.w,
        )

        translation = np.array(
            [
                transform.transform.translation.x,
                transform.transform.translation.y,
                transform.transform.translation.z,
            ],
            dtype=np.float64,
        )

        points = []

        for v_d in range(0, depth_height, self.pixel_stride):
            for u_d in range(0, depth_width, self.pixel_stride):
                raw_depth = int(depth_image[v_d, u_d])

                if raw_depth == 0:
                    continue

                z_d = raw_depth * self.depth_scale

                if z_d < self.min_depth or z_d > self.max_depth:
                    continue

                x_d = (u_d - cx_d) * z_d / fx_d
                y_d = (v_d - cy_d) * z_d / fy_d

                point_depth = np.array(
                    [x_d, y_d, z_d],
                    dtype=np.float64,
                )

                point_color = rotation @ point_depth + translation

                x_c = float(point_color[0])
                y_c = float(point_color[1])
                z_c = float(point_color[2])

                if z_c <= 0.0:
                    continue

                u_c = int(round(fx_c * x_c / z_c + cx_c))
                v_c = int(round(fy_c * y_c / z_c + cy_c))

                if (
                    u_c < 0
                    or u_c >= mask_width
                    or v_c < 0
                    or v_c >= mask_height
                ):
                    continue

                if mask_image[v_c, u_c] == 0:
                    continue

                points.append([x_c, y_c, z_c])

        return points

    def create_cloud_aligned(
        self,
        mask_image: np.ndarray,
        depth_image: np.ndarray,
    ) -> list:
        """
        Simpler mode for future aligned depth-to-color images.

        Assumption:
          mask pixel and depth pixel refer to the same color camera pixel.
        """

        color_k = self.color_camera_info.k

        fx = color_k[0]
        fy = color_k[4]
        cx = color_k[2]
        cy = color_k[5]

        mask_height, mask_width = mask_image.shape[:2]
        depth_height, depth_width = depth_image.shape[:2]

        height = min(mask_height, depth_height)
        width = min(mask_width, depth_width)

        points = []

        for v in range(0, height, self.pixel_stride):
            for u in range(0, width, self.pixel_stride):
                if mask_image[v, u] == 0:
                    continue

                raw_depth = int(depth_image[v, u])

                if raw_depth == 0:
                    continue

                z = raw_depth * self.depth_scale

                if z < self.min_depth or z > self.max_depth:
                    continue

                x = (u - cx) * z / fx
                y = (v - cy) * z / fy

                points.append([x, y, z])

        return points

    def make_cloud_header(
        self,
        depth_msg: Image,
        frame_id: str,
    ):
        header = depth_msg.header
        header.frame_id = frame_id
        return header

    @staticmethod
    def quaternion_to_rotation_matrix(
        x: float,
        y: float,
        z: float,
        w: float,
    ) -> np.ndarray:
        norm = np.sqrt(x * x + y * y + z * z + w * w)

        if norm == 0.0:
            return np.eye(3, dtype=np.float64)

        x /= norm
        y /= norm
        z /= norm
        w /= norm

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


def main(args=None) -> None:
    rclpy.init(args=args)

    node: Optional[MaskToPointCloudNode] = None

    try:
        node = MaskToPointCloudNode()
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    except Exception as exc:
        if node is not None:
            node.get_logger().fatal(str(exc))
        else:
            print(f"Failed to start mask_to_pointcloud_node: {exc}")
        raise

    finally:
        if node is not None:
            node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
