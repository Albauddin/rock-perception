from launch import LaunchDescription
from launch.actions import ExecuteProcess


def generate_launch_description():
    return LaunchDescription([
        ExecuteProcess(
            cmd=[
                "bash", "-c",
                "cd /workspaces/isaac_ros-dev && "
                "source .venv-yolo/bin/activate && "
                "yolo segment predict "
                "model=/workspaces/isaac_ros-dev/src/rock_perception/rock_detection_yolo/models/minerals_yolo11s_seg_best.pt "
                # "model=/workspaces/isaac_ros-dev/empty_models/yolo_training/minerals_yolo11s_seg-2/weights/best.pt "
                "source=0 "
                "conf=0.85 "
                "show=True"
            ],
            output="screen"
        )
    ])
