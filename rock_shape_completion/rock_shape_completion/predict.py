from pathlib import Path
import argparse

import numpy as np
import open3d as o3d
import torch
from torch.utils.data import DataLoader

from rock_shape_completion.dataset import RockCompletionDataset
from rock_shape_completion.model import PointCompletionNet


def save_point_cloud(points, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    success = o3d.io.write_point_cloud(str(output_path), pcd)

    if not success:
        raise RuntimeError(
            f"Failed to save point cloud: {output_path}"
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Export missing-part prediction results for CloudCompare."
        )
    )

    parser.add_argument(
        "--checkpoint-path",
        type=str,
        required=True,
        help="Path to the trained missing-part prediction checkpoint.",
    )

    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["train", "val", "test"],
        help="Dataset split to export.",
    )

    parser.add_argument(
        "--input-points",
        type=int,
        default=2048,
        help="Number of points in the partial input cloud.",
    )

    parser.add_argument(
        "--output-points",
        type=int,
        default=2048,
        help="Number of points predicted for the missing cloud.",
    )

    parser.add_argument(
        "--latent-dim",
        type=int,
        default=256,
        help="Latent dimension used by the model.",
    )

    parser.add_argument(
        "--max-exports",
        type=int,
        default=20,
        help="Maximum number of samples exported.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    root = Path(__file__).resolve().parents[1]

    checkpoint_path = Path(args.checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    output_dir = (
        root
        / "data"
        / "predictions_cloudcompare"
        / checkpoint_path.parent.name
        / args.split
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Device:", device)
    print("Checkpoint:", checkpoint_path)
    print("Split:", args.split)
    print("Output folder:", output_dir)

    dataset = RockCompletionDataset(
        root,
        split=args.split,
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    model = PointCompletionNet(
        input_points=args.input_points,
        output_points=args.output_points,
        latent_dim=args.latent_dim,
    ).to(device)

    model.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location=device,
        )
    )

    model.eval()

    exported = 0

    with torch.no_grad():
        for partial, missing, complete, sample_names in loader:
            partial = partial.to(device)

            predicted_missing = model(partial)

            partial_np = (
                partial
                .squeeze(0)
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )

            missing_np = (
                missing
                .squeeze(0)
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )

            complete_np = (
                complete
                .squeeze(0)
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )

            predicted_missing_np = (
                predicted_missing
                .squeeze(0)
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )

            fused_completed_np = np.concatenate(
                [
                    partial_np,
                    predicted_missing_np,
                ],
                axis=0,
            )

            sample_name = sample_names[0].replace(
                "_partial.npy",
                "",
            )

            sample_dir = output_dir / sample_name
            sample_dir.mkdir(parents=True, exist_ok=True)

            save_point_cloud(
                partial_np,
                sample_dir / f"{sample_name}_01_partial_input.ply",
            )

            save_point_cloud(
                missing_np,
                sample_dir / f"{sample_name}_02_ground_truth_missing.ply",
            )

            save_point_cloud(
                predicted_missing_np,
                sample_dir / f"{sample_name}_03_predicted_missing.ply",
            )

            save_point_cloud(
                fused_completed_np,
                sample_dir / f"{sample_name}_04_fused_completed_prediction.ply",
            )

            save_point_cloud(
                complete_np,
                sample_dir / f"{sample_name}_05_ground_truth_complete.ply",
            )

            print(f"Exported: {sample_dir}")

            exported += 1

            if exported >= args.max_exports:
                break

    print(f"\nFinished. Exported {exported} predictions.")
    print("Output folder:")
    print(output_dir)


if __name__ == "__main__":
    main()