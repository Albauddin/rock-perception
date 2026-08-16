import numpy as np
import torch

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import PointCloud2, PointField
from rock_msgs.msg import RockPointCloud, RockPointCloudArray
from std_msgs.msg import Header
import sensor_msgs_py.point_cloud2 as pc2

from rock_shape_completion.model import PointCompletionNet


MINIMUM_POINT_COUNT = 20
EPSILON = 1e-8
MAD_NORMAL_SCALE = 1.4826


def filter_radial_outliers_mad(points, threshold_factor=3.5):
    """
    Remove 3D points whose radial distance from the robust cloud center
    is unusually large according to the median absolute deviation (MAD).
    """
    points = np.asarray(points, dtype=np.float32)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(
            f"Expected point array with shape (N, 3), received {points.shape}."
        )

    if points.shape[0] < MINIMUM_POINT_COUNT:
        raise ValueError(
            f"At least {MINIMUM_POINT_COUNT} points are required for filtering."
        )

    robust_center = np.median(points, axis=0)

    radial_distances = np.linalg.norm(
        points - robust_center,
        axis=1,
    )

    median_distance = float(np.median(radial_distances))

    mad = float(
        np.median(
            np.abs(radial_distances - median_distance)
        )
    )

    if mad < EPSILON:
        statistics = {
            "robust_center": robust_center,
            "median_distance": median_distance,
            "mad": mad,
            "robust_sigma": 0.0,
            "distance_limit": float(radial_distances.max()),
            "original_count": int(points.shape[0]),
            "filtered_count": int(points.shape[0]),
        }

        return points.copy(), statistics

    robust_sigma = MAD_NORMAL_SCALE * mad

    distance_limit = (
        median_distance
        + threshold_factor * robust_sigma
    )

    inlier_mask = radial_distances <= distance_limit
    filtered_points = points[inlier_mask]

    statistics = {
        "robust_center": robust_center,
        "median_distance": median_distance,
        "mad": mad,
        "robust_sigma": robust_sigma,
        "distance_limit": float(distance_limit),
        "original_count": int(points.shape[0]),
        "filtered_count": int(filtered_points.shape[0]),
    }

    return filtered_points.astype(np.float32), statistics


def farthest_point_sample(points, num_points):
    """
    Deterministically select spatially distributed points using
    farthest-point sampling.

    If fewer than num_points are available, all available points are
    selected first and then duplicated deterministically.
    """
    points = np.asarray(points, dtype=np.float32)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(
            f"Expected point array with shape (N, 3), received {points.shape}."
        )

    number_of_available_points = points.shape[0]

    if number_of_available_points == 0:
        raise ValueError("Cannot sample an empty point cloud.")

    if num_points <= 0:
        raise ValueError("num_points must be greater than zero.")

    number_to_select = min(
        number_of_available_points,
        num_points,
    )

    selected_indices = np.empty(
        number_to_select,
        dtype=np.int64,
    )

    cloud_centroid = points.mean(axis=0)

    distances_from_centroid = np.sum(
        (points - cloud_centroid) ** 2,
        axis=1,
    )

    current_index = int(
        np.argmax(distances_from_centroid)
    )

    minimum_squared_distances = np.full(
        number_of_available_points,
        np.inf,
        dtype=np.float32,
    )

    for sample_index in range(number_to_select):
        selected_indices[sample_index] = current_index

        current_point = points[current_index]

        squared_distances = np.sum(
            (points - current_point) ** 2,
            axis=1,
        )

        minimum_squared_distances = np.minimum(
            minimum_squared_distances,
            squared_distances,
        )

        current_index = int(
            np.argmax(minimum_squared_distances)
        )

    sampled_points = points[selected_indices]

    if number_to_select < num_points:
        missing_count = num_points - number_to_select

        repeated_indices = (
            np.arange(missing_count, dtype=np.int64)
            % number_to_select
        )

        sampled_points = np.concatenate(
            [
                sampled_points,
                sampled_points[repeated_indices],
            ],
            axis=0,
        )

    return sampled_points.astype(np.float32)


class ShapeCompletionNode(Node):
    def __init__(self):
        super().__init__("shape_completion_node")

        self.declare_parameter(
            "checkpoint_path",
            "/workspaces/isaac_ros-dev/src/rock_perception/"
            "rock_shape_completion/checkpoints/"
            "pre_final_reference/V3_hpr80_i2048_o1024_pcn_coarse256_loss_coarse05_c1_e50/point_completion_best_V3_hpr80_i2048_o1024_pcn_coarse256_loss_coarse05_c1_e50.pt",
        )
        self.declare_parameter(
            "input_topic",
            "/rock/partial_clouds",
        )
        self.declare_parameter(
            "output_topic",
            "/rock/completed_clouds",
        )
        self.declare_parameter(
            "debug_output_topic",
            "/rock/completed_cloud_debug",
        )
        self.declare_parameter(
            "input_points",
            2048,
        )
        self.declare_parameter(
            "output_points",
            2048,
        )
        self.declare_parameter(
            "latent_dim",
            256,
        )
        self.declare_parameter(
            "mad_threshold_factor",
            3.5,
        )

        self.checkpoint_path = (
            self.get_parameter("checkpoint_path").value
        )
        self.input_topic = (
            self.get_parameter("input_topic").value
        )
        self.output_topic = (
            self.get_parameter("output_topic").value
        )
        self.debug_output_topic = (
            self.get_parameter("debug_output_topic").value
        )
        self.input_points = int(
            self.get_parameter("input_points").value
        )
        self.output_points = int(
            self.get_parameter("output_points").value
        )
        self.latent_dim = int(
            self.get_parameter("latent_dim").value
        )
        self.mad_threshold_factor = float(
            self.get_parameter(
                "mad_threshold_factor"
            ).value
        )

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        self.get_logger().info(
            f"Using device: {self.device}"
        )
        self.get_logger().info(
            f"Loading checkpoint: {self.checkpoint_path}"
        )
        self.get_logger().info(
            "MAD threshold factor: "
            f"{self.mad_threshold_factor:.2f}"
        )

        self.model = PointCompletionNet(
            input_points=self.input_points,
            output_points=self.output_points,
            latent_dim=self.latent_dim,
        ).to(self.device)

        state_dict = torch.load(
            self.checkpoint_path,
            map_location=self.device,
        )

        self.model.load_state_dict(state_dict)
        self.model.eval()

        self.subscription = self.create_subscription(
            RockPointCloudArray,
            self.input_topic,
            self.pointcloud_array_callback,
            qos_profile_sensor_data,
        )

        self.publisher = self.create_publisher(
            RockPointCloudArray,
            self.output_topic,
            10,
        )

        self.debug_publisher = self.create_publisher(
            PointCloud2,
            self.debug_output_topic,
            10,
        )

        self.get_logger().info(
            "Model configuration: "
            f"input_points={self.input_points}, "
            f"output_points={self.output_points}, "
            f"latent_dim={self.latent_dim}"
        )
        self.get_logger().info(
            f"Subscribed to: {self.input_topic}"
        )
        self.get_logger().info(
            f"Publishing instance-wise completed clouds to: {self.output_topic}"
        )
        self.get_logger().info(
            f"Publishing fused debug cloud to: {self.debug_output_topic}"
        )
        self.get_logger().info(
            "Runtime formulation: partial cloud -> predicted missing cloud; "
            "completed cloud = filtered partial cloud + predicted missing cloud."
        )
        self.get_logger().info(
            "Preprocessing: MAD filtering followed by farthest-point sampling."
        )
        self.get_logger().info(
            "Shape completion node is ready."
        )

    def pointcloud_array_callback(self, msg):
        output_array = RockPointCloudArray()
        output_array.header = msg.header

        if len(msg.rocks) == 0:
            self.get_logger().warn(
                "Received RockPointCloudArray with no rock instances."
            )
            self.publisher.publish(output_array)
            return

        successful_count = 0
        debug_points_list = []
        debug_header = None

        for rock in msg.rocks:
            instance_id = rock.instance_id
            points = self.pointcloud2_to_numpy(rock.cloud)

            if points.shape[0] < MINIMUM_POINT_COUNT:
                self.get_logger().warn(
                    "Skipping instance "
                    f"{instance_id}: too few points "
                    f"({points.shape[0]})."
                )
                continue

            try:
                (
                    completed_points,
                    preprocessing_statistics,
                ) = self.run_shape_completion(points)

                output_cloud = self.numpy_to_pointcloud2(
                    completed_points,
                    header=rock.cloud.header,
                )

                completed_rock = RockPointCloud()
                completed_rock.header = rock.cloud.header
                completed_rock.instance_id = instance_id
                completed_rock.cloud = output_cloud

                output_array.rocks.append(completed_rock)
                debug_points_list.append(completed_points)

                if debug_header is None:
                    debug_header = rock.cloud.header

                successful_count += 1

                partial_reference_centroid = (
                    preprocessing_statistics[
                        "partial_reference_centroid"
                    ]
                )

                completed_centroid = (
                    preprocessing_statistics[
                        "completed_centroid"
                    ]
                )

                self.get_logger().info(
                    "Completed instance "
                    f"{instance_id}: "
                    f"input={points.shape[0]}, "
                    f"filtered="
                    f"{preprocessing_statistics['filtered_count']}, "
                    f"sampled={self.input_points}, "
                    f"predicted_missing="
                    f"{preprocessing_statistics['predicted_missing_count']}, "
                    f"completed="
                    f"{completed_points.shape[0]}, "
                    f"MAD_limit="
                    f"{preprocessing_statistics['distance_limit']:.4f} m, "
                    f"partial_reference_centroid="
                    f"[{partial_reference_centroid[0]:.4f}, "
                    f"{partial_reference_centroid[1]:.4f}, "
                    f"{partial_reference_centroid[2]:.4f}] m, "
                    f"completed_centroid="
                    f"[{completed_centroid[0]:.4f}, "
                    f"{completed_centroid[1]:.4f}, "
                    f"{completed_centroid[2]:.4f}] m, "
                    f"scale="
                    f"{preprocessing_statistics['scale']:.4f} m"
                )

            except Exception as error:
                self.get_logger().error(
                    "Shape completion failed for instance "
                    f"{instance_id}: {error}"
                )

        self.publisher.publish(output_array)

        if len(debug_points_list) > 0 and debug_header is not None:
            debug_points = np.concatenate(
                debug_points_list,
                axis=0,
            )

            debug_cloud = self.numpy_to_pointcloud2(
                debug_points,
                header=debug_header,
            )

            self.debug_publisher.publish(debug_cloud)

        self.get_logger().info(
            "Published completed cloud array: "
            f"input_instances={len(msg.rocks)}, "
            f"completed_instances={successful_count}"
        )

    def pointcloud2_to_numpy(self, msg):
        points = []

        for point in pc2.read_points(
            msg,
            field_names=("x", "y", "z"),
            skip_nans=True,
        ):
            points.append(
                [
                    point[0],
                    point[1],
                    point[2],
                ]
            )

        points = np.asarray(
            points,
            dtype=np.float32,
        )

        if points.size == 0:
            return np.empty(
                (0, 3),
                dtype=np.float32,
            )

        points = points[
            np.isfinite(points).all(axis=1)
        ]

        return points

    def run_shape_completion(self, points):
        # Step 1: remove radial outliers using MAD.
        filtered_points, filter_statistics = (
            filter_radial_outliers_mad(
                points,
                threshold_factor=self.mad_threshold_factor,
            )
        )

        if filtered_points.shape[0] < MINIMUM_POINT_COUNT:
            raise ValueError(
                "Too few points remain after MAD outlier filtering: "
                f"{filtered_points.shape[0]}."
            )

        # Step 2: calculate the local reference frame from the
        # observed partial cloud.
        partial_reference_centroid = filtered_points.mean(axis=0)

        centered_points = (
            filtered_points - partial_reference_centroid
        )

        radial_distances = np.linalg.norm(
            centered_points,
            axis=1,
        )

        scale = float(
            np.max(radial_distances)
        )

        if scale < EPSILON:
            raise ValueError(
                "Input point-cloud scale is too small."
            )

        # Step 3: normalize the observed partial cloud.
        normalized_points = (
            centered_points / scale
        )

        # Step 4: sample the normalized partial cloud to the model
        # input size.
        sampled_normalized_points = farthest_point_sample(
            normalized_points,
            self.input_points,
        )

        partial_tensor = (
            torch.from_numpy(
                sampled_normalized_points
            )
            .float()
            .unsqueeze(0)
            .to(self.device)
        )

        # Step 5: predict only the missing part in normalized
        # coordinates.
        with torch.no_grad():
            model_output = self.model(partial_tensor)

            if isinstance(model_output, tuple):
                predicted_coarse, predicted_missing_normalized = model_output
            else:
                predicted_missing_normalized = model_output

        predicted_missing_normalized = (
            predicted_missing_normalized
            .squeeze(0)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        # Step 6: restore the predicted missing part to the metric
        # camera coordinate system.
        predicted_missing_camera = (
            predicted_missing_normalized * scale
            + partial_reference_centroid
        )

        # Step 7: preserve the measured visible surface and add the
        # predicted missing geometry.
        completed_points = np.concatenate(
            [
                filtered_points.astype(np.float32),
                predicted_missing_camera.astype(np.float32),
            ],
            axis=0,
        )

        partial_centroid_norm = normalized_points.mean(axis=0)
        missing_centroid_norm = predicted_missing_normalized.mean(axis=0)

        missing_centroid_camera = (
            missing_centroid_norm * scale
            + partial_reference_centroid
        )

        completed_centroid = completed_points.mean(axis=0)

        completed_centroid_shift = (
            completed_centroid - partial_reference_centroid
        )

        self.get_logger().info(
            "Missing-part prediction: "
            f"partial_norm_centroid="
            f"[{partial_centroid_norm[0]:.4f}, "
            f"{partial_centroid_norm[1]:.4f}, "
            f"{partial_centroid_norm[2]:.4f}], "
            f"missing_norm_centroid="
            f"[{missing_centroid_norm[0]:.4f}, "
            f"{missing_centroid_norm[1]:.4f}, "
            f"{missing_centroid_norm[2]:.4f}], "
            f"missing_centroid_camera="
            f"[{missing_centroid_camera[0]:.4f}, "
            f"{missing_centroid_camera[1]:.4f}, "
            f"{missing_centroid_camera[2]:.4f}] m, "
            f"completed_centroid_shift="
            f"[{completed_centroid_shift[0]:.4f}, "
            f"{completed_centroid_shift[1]:.4f}, "
            f"{completed_centroid_shift[2]:.4f}] m"
        )

        preprocessing_statistics = {
            **filter_statistics,
            "partial_reference_centroid": partial_reference_centroid,
            "centroid": partial_reference_centroid,
            "scale": scale,
            "sampled_count": int(
                sampled_normalized_points.shape[0]
            ),
            "predicted_missing_count": int(
                predicted_missing_camera.shape[0]
            ),
            "completed_count": int(
                completed_points.shape[0]
            ),
            "missing_centroid_camera": missing_centroid_camera,
            "completed_centroid": completed_centroid,
            "completed_centroid_shift": completed_centroid_shift,
        }

        return (
            completed_points.astype(np.float32),
            preprocessing_statistics,
        )

    def numpy_to_pointcloud2(
        self,
        points,
        header,
    ):
        output_header = Header()

        output_header.stamp = header.stamp
        output_header.frame_id = header.frame_id

        fields = [
            PointField(
                name="x",
                offset=0,
                datatype=PointField.FLOAT32,
                count=1,
            ),
            PointField(
                name="y",
                offset=4,
                datatype=PointField.FLOAT32,
                count=1,
            ),
            PointField(
                name="z",
                offset=8,
                datatype=PointField.FLOAT32,
                count=1,
            ),
        ]

        return pc2.create_cloud(
            output_header,
            fields,
            points.tolist(),
        )


def main(args=None):
    rclpy.init(args=args)

    node = ShapeCompletionNode()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()