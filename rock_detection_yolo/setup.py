from setuptools import find_packages, setup

package_name = "rock_detection_yolo"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        (
            "share/ament_index/resource_index/packages",
            ["resource/" + package_name],
        ),
        (
            "share/" + package_name,
            ["package.xml"],
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Muhammad Imamuddin Al Baqir",
    maintainer_email="imamuddinbaqir@gmail.com",
    description=(
        "ROS 2 node for real-time rock instance segmentation "
        "using Ultralytics YOLO."
    ),
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            (
                "yolo_segmentation_node = "
                "rock_detection_yolo.yolo_segmentation_node:main"
            ),
        ],
    },
)
