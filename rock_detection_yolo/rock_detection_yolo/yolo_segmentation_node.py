#!/usr/bin/env python3

from pathlib import Path
from typing import Optional
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from rclpy.node import Node
from rclpy.qos import (
    QoSProfile,
    ReliabilityPolicy,
    HistoryPolicy,
    DurabilityPolicy,
    qos_profile_sensor_data,
)
from sensor_msgs.msg import Image
from rock_msgs.msg import RockMask, RockMaskArray
from ultralytics import YOLO


DEFAULT_MODEL_PATH = (
    "/workspaces/isaac_ros-dev/src/rock_perception/"
    "rock_detection_yolo/models/minerals_yolo11s_seg_best.pt"
)


class YoloSegmentationNode(Node):
    """Run YOLO instance segmentation on ROS RGB images."""

    def __init__(self) -> None:
        super().__init__("yolo_segmentation_node")

        self.declare_parameter("model_path", DEFAULT_MODEL_PATH)
        self.declare_parameter("input_topic", "/camera0/color/image_raw")
        self.declare_parameter(
            "output_topic",
            "/rock/yolo_debug_image",
        )
        # self.declare_parameter("mask_topic", "/rock/yolo_mask")
        self.declare_parameter("instances_topic", "/rock/segmentation_instances")
        self.declare_parameter("confidence", 0.9)
        self.declare_parameter("image_size", 640)
        self.declare_parameter("device", "0")
        self.declare_parameter("processing_rate_hz", 5.0)
        self.declare_parameter("publish_debug_image", False)
        self.declare_parameter("debug_rate_hz", 2.0)

        self.model_path = str(
            self.get_parameter("model_path").value
        )
        self.input_topic = str(
            self.get_parameter("input_topic").value
        )
        self.output_topic = str(
            self.get_parameter("output_topic").value
        )
        # we are now using instance for multiobject segmentation, so we don't need to publish mask anymore
        # self.mask_topic = str(
        #     self.get_parameter("mask_topic").value
        # )
        self.instances_topic = str(
            self.get_parameter("instances_topic").value
        )
        self.confidence = float(
            self.get_parameter("confidence").value
        )
        self.image_size = int(
            self.get_parameter("image_size").value
        )
        self.device = str(
            self.get_parameter("device").value
        )

        self.processing_rate_hz = float(
            self.get_parameter("processing_rate_hz").value
        )
        self.publish_debug_image = bool(
            self.get_parameter("publish_debug_image").value
        )
        self.debug_rate_hz = float(
            self.get_parameter("debug_rate_hz").value
        )

        self.processing_interval = (
            1.0 / self.processing_rate_hz
            if self.processing_rate_hz > 0.0
            else 0.0
        )

        self.debug_interval = (
            1.0 / self.debug_rate_hz
            if self.debug_rate_hz > 0.0
            else 0.0
        )

        self.last_processing_time = 0.0
        self.last_debug_time = 0.0

        self.bridge = CvBridge()
        self.model: Optional[YOLO] = None

        self._load_model()

        self.debug_publisher = self.create_publisher(
            Image,
            self.output_topic,
            qos_profile_sensor_data,
        )
        
        # we are now using instance for multiobject segmentation, so we don't need to publish mask anymore
        # self.mask_publisher = self.create_publisher(
        #     Image,
        #     self.mask_topic,
        #     qos_profile_sensor_data,
        # )
        self.instances_publisher = self.create_publisher(
            RockMaskArray,
            self.instances_topic,
            qos_profile_sensor_data,
        )


        latest_image_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )

        self.image_subscription = self.create_subscription(
            Image,
            self.input_topic,
            self.image_callback,
            latest_image_qos,
        )

        self.get_logger().info("YOLO segmentation node started")
        self.get_logger().info(
            f"Input topic: {self.input_topic}"
        )
        self.get_logger().info(
            f"Debug output: {self.output_topic}"
        )
        # we are now using instance for multiobject segmentation, so we don't need to publish mask anymore
        # self.get_logger().info(
        #     f"Mask output: {self.mask_topic}"
        # )
        self.get_logger().info(
            f"Instance output: {self.instances_topic}"
        )
        self.get_logger().info(
            f"Confidence threshold: {self.confidence:.2f}"
        )
        self.get_logger().info(
            f"Image size: {self.image_size}"
        )
        self.get_logger().info(
            f"Device: {self.device}"
        )

    def _load_model(self) -> None:
        model_file = Path(self.model_path)

        if not model_file.is_file():
            raise FileNotFoundError(
                f"YOLO model was not found: {model_file}"
            )

        self.get_logger().info(
            f"Loading YOLO model: {model_file}"
        )

        try:
            self.model = YOLO(str(model_file))
        except Exception as exc:
            self.get_logger().fatal(
                f"Failed to load YOLO model: {exc}"
            )
            raise

        self.get_logger().info("YOLO model loaded successfully")

        if self.model.task != "segment":
            self.get_logger().warning(
                f"Loaded model task is '{self.model.task}', "
                "but a segmentation model was expected."
            )

    def image_callback(self, message: Image) -> None:
        if self.model is None:
            return

        current_time = time.monotonic()

        if (
            self.processing_interval > 0.0
            and current_time - self.last_processing_time
            < self.processing_interval
        ):
            return

        self.last_processing_time = current_time

        try:
            cv_image = self.bridge.imgmsg_to_cv2(
                message,
                desired_encoding="bgr8",
            )
        except CvBridgeError as exc:
            self.get_logger().error(
                f"Failed to convert ROS image to OpenCV: {exc}"
            )
            return

        try:
            results = self.model.predict(
                source=cv_image,
                conf=self.confidence,
                imgsz=self.image_size,
                device=self.device,
                verbose=False,
            )

            # we are now using instance for multiobject segmentation, so we don't need to publish mask anymore
            # mask_image = np.zeros(
            #     (cv_image.shape[0], cv_image.shape[1]),
            #     dtype=np.uint8,
            # )

            # if results and results[0].masks is not None:
            #     for mask_tensor in results[0].masks.data:
            #         mask = mask_tensor.detach().cpu().numpy()

            #         mask = cv2.resize(
            #             mask,
            #             (cv_image.shape[1], cv_image.shape[0]),
            #             interpolation=cv2.INTER_NEAREST,
            #         )

            #         mask_image[mask > 0.5] = 255

            # mask_message = self.bridge.cv2_to_imgmsg(
            #     mask_image,
            #     encoding="mono8",
            # )
            # mask_message.header = message.header
            # self.mask_publisher.publish(mask_message)

            instances_message = RockMaskArray()
            instances_message.header = message.header

            if (
                results
                and results[0].masks is not None
                and results[0].boxes is not None
            ):
                masks = results[0].masks.data
                confidences = results[0].boxes.conf

                for instance_id, (mask_tensor, confidence_tensor) in enumerate(
                    zip(masks, confidences)
                ):
                    confidence = float(confidence_tensor.item())

                    mask = mask_tensor.detach().cpu().numpy()

                    mask = cv2.resize(
                        mask,
                        (cv_image.shape[1], cv_image.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    )

                    binary_mask = np.zeros(
                        (cv_image.shape[0], cv_image.shape[1]),
                        dtype=np.uint8,
                    )

                    binary_mask[mask > 0.5] = 255

                    mask_message = self.bridge.cv2_to_imgmsg(
                        binary_mask,
                        encoding="mono8",
                    )
                    mask_message.header = message.header

                    rock_instance = RockMask()
                    rock_instance.header = message.header
                    rock_instance.instance_id = instance_id
                    rock_instance.confidence = confidence
                    rock_instance.mask = mask_message

                    instances_message.rocks.append(rock_instance)

                self.instances_publisher.publish(instances_message)

            should_publish_debug = (
                self.publish_debug_image
                and (
                    self.debug_interval <= 0.0
                    or current_time - self.last_debug_time
                    >= self.debug_interval
                )
            )

            if should_publish_debug:
                annotated_image = (
                    results[0].plot()
                    if results
                    else cv_image
                )

                debug_message = self.bridge.cv2_to_imgmsg(
                    annotated_image,
                    encoding="bgr8",
                )
                debug_message.header = message.header
                self.debug_publisher.publish(debug_message)

                self.last_debug_time = current_time

        except RuntimeError as exc:
            self.get_logger().error(
                f"YOLO runtime error: {exc}"
            )
        except CvBridgeError as exc:
            self.get_logger().error(
                f"Failed to create output Image message: {exc}"
            )
        except Exception as exc:
            self.get_logger().error(
                f"Unexpected inference error: "
                f"{type(exc).__name__}: {exc}"
            )


def main(args=None) -> None:
    rclpy.init(args=args)

    node: Optional[YoloSegmentationNode] = None

    try:
        node = YoloSegmentationNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()