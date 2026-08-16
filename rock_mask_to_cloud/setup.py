from setuptools import find_packages, setup

package_name = "rock_mask_to_cloud"

setup(
    name=package_name,
    version="0.0.1",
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
    maintainer="imam",
    maintainer_email="imam@example.com",
    description="Convert YOLO rock masks and depth images into partial rock point clouds.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "mask_to_pointcloud_node = rock_mask_to_cloud.mask_to_pointcloud_node:main",
        ],
    },
)