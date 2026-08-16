# rock-perception

## Overview

`rock-perception` is a reusable ROS 2 perception framework for detecting, segmenting, and completing rock instances from RGB-D observations. The system combines YOLO-based instance segmentation with depth projection and point-cloud completion to produce reconstructed rock geometries from partial observations.

The project is organized as a ROS 2 package set and is intended to represent the reusable software framework rather than a thesis-only experimental archive.

## Pipeline architecture

The core runtime pipeline is:

1. RGB image input
2. YOLO11-Seg instance detection and mask generation
3. Depth-image and mask fusion into per-instance partial point clouds
4. Partial rock cloud refinement and filtering
5. Shape completion to recover a completed rock geometry
6. Output of completed point clouds and geometry statistics

This flow is implemented across the ROS 2 packages in this repository and is designed for deployment on an Intel RealSense D435i sensor stream in a ROS 2 Jazzy environment.

## ROS 2 packages

- `rock_bringup`: launch configuration and end-to-end startup
- `rock_detection_yolo`: YOLO-based instance mask generation for RGB images
- `rock_mask_to_cloud`: projection of depth and mask data into partial per-rock point clouds
- `rock_msgs`: custom ROS 2 message definitions for masks and point clouds
- `rock_shape_completion`: point-cloud completion model and inference node
- `rock_centroid_estimation`: placeholder package for centroid-related functionality (implementation is not the public release focus)

## Development environment

- Intel RealSense D435i
- ROS 2 Jazzy
- NVIDIA Isaac ROS development container
- Ubuntu 22.04/24.04 development environment with ROS 2 and Colcon tooling

The repository is built for use inside the Isaac ROS development container and assumes the standard ROS 2 workspace layout produced by Colcon.

## Installation

1. Clone or checkout this repository into a ROS 2 workspace.
2. Source the ROS 2 environment:

   ```bash
   source /opt/ros/jazzy/setup.bash
   ```

3. Build the workspace with Colcon:

   ```bash
   colcon build --symlink-install
   ```

4. Source the workspace:

   ```bash
   source install/setup.bash
   ```

## Dependency setup

Install the base ROS 2 packages and utility dependencies required for the perception stack, then install the Python dependencies listed in the package requirements files:

```bash
pip install -r requirements-yolo.txt
pip install -r requirements-shape.txt
```

The ROS 2 runtime packages themselves are expected to be installed through the NVIDIA Isaac ROS development container and the ROS 2 Jazzy distribution.

## Running the pipeline

From the workspace root, launch the rock perception stack:

```bash
ros2 launch rock_bringup rock_perception.launch.py
```

The launch configuration starts the segmentation, mask-to-point-cloud, and shape-completion pipeline for the configured RGB-D input stream.

## Training

Training and dataset-generation utilities are included in the repository for development and experimentation:

- YOLO-based segmentation training scripts
- synthetic dataset generation code
- real-data registration and preprocessing scripts
- shape-completion training and evaluation scripts

These scripts are part of the codebase, but the generated quantitative evaluation archive is intentionally not treated as the public repository content.

## Model weights

Pretrained model weights are not stored directly in the Git repository. Selected trained weights will be provided as GitHub Release assets, so the repository remains focused on the reusable ROS 2 framework and source code.

The release assets consist of:

- `general_rock_yolo11s_seg_best_4635imgs.pt`
- PCN HPR20/1024
- PCN HPR40/2048
- PCN HPR80/2048

Users should place downloaded YOLO weights in:

- `rock_detection_yolo/models/`

Users should place downloaded PCN weights in:

- `rock_shape_completion/checkpoints/`

This keeps the repository clean while allowing the final trained checkpoints to be distributed separately when needed.

## Data availability

The public repository intentionally does not include:

- project datasets
- rosbag recordings
- downloaded meshes
- generated synthetic datasets
- real-world snapshots
- real-world observation directories
- thesis metric CSV files
- thesis result figures

Third-party datasets and meshes are not redistributed as part of this GitHub repository.

## Licensing and publication notes

- Quantitative thesis evaluation results are not included in this public source repository.
- Third-party datasets and meshes are not redistributed.
- This repository is a reusable software framework, not the complete thesis benchmark archive.

## License

To be decided

## Citation

To be added
