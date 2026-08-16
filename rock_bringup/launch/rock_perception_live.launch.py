from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:

    # ------------------------------------------------------------
    # Shared arguments
    # ------------------------------------------------------------
    use_sim_time_arg = DeclareLaunchArgument(
        "use_sim_time",
        default_value="false",
        description="Use system time for live camera input",
    )

    # ------------------------------------------------------------
    # NvBlox live RealSense
    # ------------------------------------------------------------
    nvblox_mode_arg = DeclareLaunchArgument(
        "nvblox_mode",
        default_value="static",
        description="Nvblox operating mode",
    )

    nvblox_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [
                    FindPackageShare("nvblox_examples_bringup"),
                    "launch",
                    "realsense_example.launch.py",
                ]
            )
        ),
        launch_arguments={
            "mode": LaunchConfiguration("nvblox_mode"),
        }.items(),
    )

    # ------------------------------------------------------------
    # YOLO arguments
    # ------------------------------------------------------------
    model_path_arg = DeclareLaunchArgument(
        "yolo_model_path",
        default_value=(
            "/workspaces/isaac_ros-dev/src/rock_perception/"
            "rock_detection_yolo/models/"
            "general_rock_yolo11s_seg_best.pt"
        ),
        description="Path to the YOLO segmentation model",
    )

    rgb_topic_arg = DeclareLaunchArgument(
        "rgb_topic",
        default_value="/camera0/color/image_raw",
    )

    yolo_debug_topic_arg = DeclareLaunchArgument(
        "yolo_debug_topic",
        default_value="/rock/yolo_debug_image",
    )

    yolo_mask_topic_arg = DeclareLaunchArgument(
        "yolo_mask_topic",
        default_value="/rock/yolo_mask",
    )

    confidence_arg = DeclareLaunchArgument(
        "yolo_confidence",
        default_value="0.90",
    )

    image_size_arg = DeclareLaunchArgument(
        "yolo_image_size",
        default_value="640",
    )

    device_arg = DeclareLaunchArgument(
        "yolo_device",
        default_value="0",
    )

    # ------------------------------------------------------------
    # Mask-to-cloud arguments
    # ------------------------------------------------------------
    depth_topic_arg = DeclareLaunchArgument(
        "depth_topic",
        default_value="/camera0/realsense_splitter_node/output/depth",
    )

    depth_camera_info_topic_arg = DeclareLaunchArgument(
        "depth_camera_info_topic",
        default_value="/camera0/depth/camera_info",
    )

    color_camera_info_topic_arg = DeclareLaunchArgument(
        "color_camera_info_topic",
        default_value="/camera0/color/camera_info",
    )

    partial_cloud_topic_arg = DeclareLaunchArgument(
        "partial_cloud_topic",
        default_value="/rock/partial_cloud",
    )

    # ------------------------------------------------------------
    # Shape completion arguments
    # ------------------------------------------------------------
    checkpoint_path_arg = DeclareLaunchArgument(
        "checkpoint_path",
        default_value=(
            "/workspaces/isaac_ros-dev/src/rock_perception/"
            "rock_shape_completion/checkpoints/pre_final_reference/"
            "V3_hpr80_i2048_o1024_pcn_coarse256_loss_coarse05_c1_e50/"
            "point_completion_best_V3_hpr80_i2048_o1024_pcn_coarse256_loss_coarse05_c1_e50.pt"
        ),
    )

    completed_cloud_topic_arg = DeclareLaunchArgument(
        "completed_cloud_topic",
        default_value="/rock/completed_cloud",
    )

    # ------------------------------------------------------------
    # YOLO node
    # ------------------------------------------------------------
    yolo_node = Node(
        package="rock_detection_yolo",
        executable="yolo_segmentation_node",
        name="yolo_segmentation_node",
        output="screen",
        parameters=[
            {
                "model_path": LaunchConfiguration("yolo_model_path"),
                "input_topic": LaunchConfiguration("rgb_topic"),
                "output_topic": LaunchConfiguration("yolo_debug_topic"),
                "mask_topic": LaunchConfiguration("yolo_mask_topic"),
                "confidence": ParameterValue(
                    LaunchConfiguration("yolo_confidence"),
                    value_type=float,
                ),
                "image_size": ParameterValue(
                    LaunchConfiguration("yolo_image_size"),
                    value_type=int,
                ),
                "device": ParameterValue(
                    LaunchConfiguration("yolo_device"),
                    value_type=str,
                ),
                "use_sim_time": False,
            }
        ],
    )

    # ------------------------------------------------------------
    # Mask-to-cloud node
    # ------------------------------------------------------------
    mask_to_cloud_node = Node(
        package="rock_mask_to_cloud",
        executable="mask_to_pointcloud_node",
        name="mask_to_pointcloud_node",
        output="screen",
        parameters=[
            {
                "mask_topic": LaunchConfiguration("yolo_mask_topic"),
                "depth_topic": LaunchConfiguration("depth_topic"),
                "depth_camera_info_topic": LaunchConfiguration(
                    "depth_camera_info_topic"
                ),
                "color_camera_info_topic": LaunchConfiguration(
                    "color_camera_info_topic"
                ),
                "partial_cloud_topic": LaunchConfiguration(
                    "partial_cloud_topic"
                ),
                "depth_scale": 0.001,
                "min_depth": 0.1,
                "max_depth": 5.0,
                "pixel_stride": 2,
                "projection_mode": "registered",
                "use_sim_time": False,
            }
        ],
    )

    # ------------------------------------------------------------
    # Shape-completion node
    # ------------------------------------------------------------
    shape_completion_node = Node(
        package="rock_shape_completion",
        executable="shape_completion_node",
        name="shape_completion_node",
        output="screen",
        parameters=[
            {
                "checkpoint_path": LaunchConfiguration("checkpoint_path"),
                "input_topic": LaunchConfiguration("partial_cloud_topic"),
                "output_topic": LaunchConfiguration(
                    "completed_cloud_topic"
                ),
                "use_sim_time": False,
            }
        ],
    )

    return LaunchDescription(
        [
            use_sim_time_arg,
            nvblox_mode_arg,
            model_path_arg,
            rgb_topic_arg,
            yolo_debug_topic_arg,
            yolo_mask_topic_arg,
            confidence_arg,
            image_size_arg,
            device_arg,
            depth_topic_arg,
            depth_camera_info_topic_arg,
            color_camera_info_topic_arg,
            partial_cloud_topic_arg,
            checkpoint_path_arg,
            completed_cloud_topic_arg,

            nvblox_launch,
            yolo_node,
            mask_to_cloud_node,
            shape_completion_node,
        ]
    )