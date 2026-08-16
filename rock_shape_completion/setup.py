from setuptools import find_packages, setup

package_name = "rock_shape_completion"

setup(
    name=package_name,
    version="0.0.1",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="imam",
    maintainer_email="imamuddinbaqir@gmail.com",
    description="Point-cloud based rock shape completion node.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "shape_completion_node = rock_shape_completion.shape_completion_node:main",
        ],
    },
)
