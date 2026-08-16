from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    # ------------------------------------------------------------
    # Rosbag + NvBlox arguments
    # ------------------------------------------------------------
    rosbag_name_arg = DeclareLaunchArgument(
        "rosbag_name",
        default_value="rosbag2_rock_test",
        description=(
            "Name of the rosbag folder inside "
            "/workspaces/isaac_ros-dev/data/bags"
        ),
    )

    default_rosbag_args = (
        "--loop --rate 1.0 "
        "--remap "
        "/camera/camera0/color/image_raw:=/camera0/color/image_raw "
        "/camera/camera0/color/camera_info:=/camera0/color/camera_info "
        "/camera/camera0/depth/image_rect_raw"
        ":=/camera0/realsense_splitter_node/output/depth "
        "/camera/camera0/depth/camera_info:=/camera0/depth/camera_info "
        "/camera/camera0/infra1/image_rect_raw"
        ":=/camera0/realsense_splitter_node/output/infra_1 "
        "/camera/camera0/infra1/camera_info:=/camera0/infra1/camera_info "
        "/camera/camera0/infra2/image_rect_raw"
        ":=/camera0/realsense_splitter_node/output/infra_2 "
        "/camera/camera0/infra2/camera_info:=/camera0/infra2/camera_info "
        "/camera/camera0/imu:=/camera0/imu"
    )

    rosbag_args_arg = DeclareLaunchArgument(
        "rosbag_args",
        default_value=default_rosbag_args,
        description=(
            "Arguments passed to ros2 bag play. "
            "The default remaps normal RealSense ROS topics to the "
            "Isaac ROS Nvblox topic interface."
        ),
    )

    nvblox_mode_arg = DeclareLaunchArgument(
        "nvblox_mode",
        default_value="static",
        description="Nvblox example mode",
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
            "rosbag": PathJoinSubstitution(
                [
                    "/workspaces/isaac_ros-dev/data/bags",
                    LaunchConfiguration("rosbag_name"),
                ]
            ),
            "rosbag_args": LaunchConfiguration("rosbag_args"),
            "mode": LaunchConfiguration("nvblox_mode"),
        }.items(),
    )

    # ------------------------------------------------------------
    # Shared argument
    # ------------------------------------------------------------
    use_sim_time_arg = DeclareLaunchArgument(
        "use_sim_time",
        default_value="true",
        description="Use the ROS clock published by rosbag playback",
    )

    # ------------------------------------------------------------
    # YOLO arguments
    # ------------------------------------------------------------
    model_path_arg = DeclareLaunchArgument(
        "yolo_model_path",
        default_value=(
            "/workspaces/isaac_ros-dev/src/rock_perception/"
            "rock_detection_yolo/models/"
            "general_rock_yolo11s_seg_best_4635imgs.pt"
        ),
        description="Path to the YOLO segmentation model",
    )

    rgb_topic_arg = DeclareLaunchArgument(
        "rgb_topic",
        default_value="/camera0/color/image_raw",
        description="RGB image topic",
    )

    yolo_debug_topic_arg = DeclareLaunchArgument(
        "yolo_debug_topic",
        default_value="/rock/yolo_debug_image",
        description="YOLO annotated debug image topic",
    )

    # we are now using instance for multiobject segmentation, so we don't need to publish mask anymore
    # yolo_mask_topic_arg = DeclareLaunchArgument(
    #     "yolo_mask_topic",
    #     default_value="/rock/yolo_mask",
    #     description="YOLO binary mask topic",
    # )
    instances_topic_arg = DeclareLaunchArgument(
        "yolo_instances_topic",
        default_value="/rock/segmentation_instances",
    )

    confidence_arg = DeclareLaunchArgument(
        "yolo_confidence",
        default_value="0.80",
        description="YOLO confidence threshold",
    )

    image_size_arg = DeclareLaunchArgument(
        "yolo_image_size",
        default_value="640",
        description="YOLO inference image size",
    )

    device_arg = DeclareLaunchArgument(
        "yolo_device",
        default_value="0",
        description="YOLO inference device, for example 0 or cpu",
    )

    publish_debug_image_arg = DeclareLaunchArgument(
        "publish_debug_image",
        default_value="true",
        description="Publish the annotated YOLO debug image",
    )

    debug_rate_hz_arg = DeclareLaunchArgument(
        "debug_rate_hz",
        default_value="2.0",
        description="YOLO debug-image publication rate",
    )

    processing_rate_hz_arg = DeclareLaunchArgument(
        "processing_rate_hz",
        default_value="30.0",
        description="Maximum YOLO inference processing rate",
    )

    # ------------------------------------------------------------
    # Mask-to-cloud arguments
    # ------------------------------------------------------------
    depth_topic_arg = DeclareLaunchArgument(
        "depth_topic",
        default_value="/camera0/realsense_splitter_node/output/depth",
        description="Raw depth image topic",
    )

    depth_camera_info_topic_arg = DeclareLaunchArgument(
        "depth_camera_info_topic",
        default_value="/camera0/depth/camera_info",
        description="Depth camera info topic",
    )

    color_camera_info_topic_arg = DeclareLaunchArgument(
        "color_camera_info_topic",
        default_value="/camera0/color/camera_info",
        description="Color camera info topic",
    )

    partial_clouds_topic_arg = DeclareLaunchArgument(
        "partial_clouds_topic",
        default_value="/rock/partial_clouds",
    )

    depth_scale_arg = DeclareLaunchArgument(
        "depth_scale",
        default_value="0.001",
        description="Depth scale factor from raw depth units to metres",
    )

    min_depth_arg = DeclareLaunchArgument(
        "min_depth",
        default_value="0.1",
        description="Minimum valid depth in metres",
    )

    max_depth_arg = DeclareLaunchArgument(
        "max_depth",
        default_value="5.0",
        description="Maximum valid depth in metres",
    )

    pixel_stride_arg = DeclareLaunchArgument(
        "pixel_stride",
        default_value="2",
        description="Depth pixel sampling stride",
    )

    projection_mode_arg = DeclareLaunchArgument(
        "projection_mode",
        default_value="registered",
        description="Projection mode: registered or aligned",
    )

    completed_clouds_topic_arg = DeclareLaunchArgument(
        "completed_clouds_topic",
        default_value="/rock/completed_clouds",
        description="Instance-wise completed rock point-cloud array topic",
    )

    # ------------------------------------------------------------
    # Shape-completion arguments
    # ------------------------------------------------------------
    shape_checkpoint_path_arg = DeclareLaunchArgument(
        "shape_checkpoint_path",
        default_value=(
            "/workspaces/isaac_ros-dev/src/rock_perception/"
            "rock_shape_completion/checkpoints/pre_final_reference/"
            "V3_hpr80_i2048_o1024_pcn_coarse256_loss_coarse05_c1_e50/"
            "point_completion_best_V3_hpr80_i2048_o1024_pcn_coarse256_loss_coarse05_c1_e50.pt"
        ),
        description="Path to the shape-completion checkpoint.",
    )

    shape_input_points_arg = DeclareLaunchArgument(
        "shape_input_points",
        default_value="2048",
        description="Number of points in the partial input cloud.",
    )

    shape_output_points_arg = DeclareLaunchArgument(
        "shape_output_points",
        default_value="2048",
        description="Number of points generated in the completed cloud.",
    )

    shape_latent_dim_arg = DeclareLaunchArgument(
        "shape_latent_dim",
        default_value="256",
        description="Latent dimension used by the completion model.",
    )

    completed_clouds_topic_arg = DeclareLaunchArgument(
        "completed_clouds_topic",
        default_value="/rock/completed_clouds",
        description="Instance-wise completed rock point-cloud array topic",
    )

    # ------------------------------------------------------------
    # YOLO segmentation node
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
                # "mask_topic": LaunchConfiguration("yolo_mask_topic"),
                "instances_topic": LaunchConfiguration("yolo_instances_topic"),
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
                "use_sim_time": ParameterValue(
                    LaunchConfiguration("use_sim_time"),
                    value_type=bool,
                ),
                "publish_debug_image": ParameterValue(
                    LaunchConfiguration("publish_debug_image"),
                    value_type=bool,
                ),

                "debug_rate_hz": ParameterValue(
                    LaunchConfiguration("debug_rate_hz"),
                    value_type=float,
                ),
                "processing_rate_hz": ParameterValue(
                    LaunchConfiguration("processing_rate_hz"),
                    value_type=float,
                ),
            }
        ],
    )

    # ------------------------------------------------------------
    # Mask-to-point-cloud node
    # ------------------------------------------------------------
    mask_to_cloud_node = Node(
        package="rock_mask_to_cloud",
        executable="mask_to_pointcloud_node",
        name="mask_to_pointcloud_node",
        output="screen",
        parameters=[
            {
                # "mask_topic": LaunchConfiguration("yolo_mask_topic"),
                "instances_topic": LaunchConfiguration(
                    "yolo_instances_topic"
                ),
                "depth_topic": LaunchConfiguration("depth_topic"),
                "depth_camera_info_topic": LaunchConfiguration(
                    "depth_camera_info_topic"
                ),
                "color_camera_info_topic": LaunchConfiguration(
                    "color_camera_info_topic"
                ),
                "partial_clouds_topic": LaunchConfiguration(
                    "partial_clouds_topic"
                ),
                "depth_scale": ParameterValue(
                    LaunchConfiguration("depth_scale"),
                    value_type=float,
                ),
                "min_depth": ParameterValue(
                    LaunchConfiguration("min_depth"),
                    value_type=float,
                ),
                "max_depth": ParameterValue(
                    LaunchConfiguration("max_depth"),
                    value_type=float,
                ),
                "pixel_stride": ParameterValue(
                    LaunchConfiguration("pixel_stride"),
                    value_type=int,
                ),
                "projection_mode": ParameterValue(
                    LaunchConfiguration("projection_mode"),
                    value_type=str,
                ),
                "use_sim_time": ParameterValue(
                    LaunchConfiguration("use_sim_time"),
                    value_type=bool,
                ),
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
                "checkpoint_path": LaunchConfiguration(
                    "shape_checkpoint_path"
                ),
                "input_points": ParameterValue(
                    LaunchConfiguration("shape_input_points"),
                    value_type=int,
                ),
                "output_points": ParameterValue(
                    LaunchConfiguration("shape_output_points"),
                    value_type=int,
                ),
                "latent_dim": ParameterValue(
                    LaunchConfiguration("shape_latent_dim"),
                    value_type=int,
                ),
                "input_topic": LaunchConfiguration(
                    "partial_clouds_topic"
                ),
                "output_topic": LaunchConfiguration(
                    "completed_clouds_topic"
                ),
                "use_sim_time": ParameterValue(
                    LaunchConfiguration("use_sim_time"),
                    value_type=bool,
                ),
            }
        ],
    )

    return LaunchDescription(
        [
            rosbag_name_arg,
            rosbag_args_arg,
            nvblox_mode_arg,

            nvblox_launch,
            
            use_sim_time_arg,
            model_path_arg,
            rgb_topic_arg,
            yolo_debug_topic_arg,
            # yolo_mask_topic_arg,
            instances_topic_arg,
            confidence_arg,
            image_size_arg,
            device_arg,
            publish_debug_image_arg,
            debug_rate_hz_arg,  
            processing_rate_hz_arg,

            depth_topic_arg,
            depth_camera_info_topic_arg,
            color_camera_info_topic_arg,
            partial_clouds_topic_arg,
            depth_scale_arg,
            min_depth_arg,
            max_depth_arg,
            pixel_stride_arg,
            projection_mode_arg,

            shape_checkpoint_path_arg,
            shape_input_points_arg,
            shape_output_points_arg,
            shape_latent_dim_arg,
            completed_clouds_topic_arg,

            yolo_node,
            mask_to_cloud_node,
            shape_completion_node,
        ]
    )