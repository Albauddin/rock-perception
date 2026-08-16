from pathlib import Path
import argparse

import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from rock_shape_completion.dataset import RockCompletionDataset
from rock_shape_completion.losses import chamfer_distance
from rock_shape_completion.model import PointCompletionNet


def attachment_loss(
    predicted_missing,
    partial,
    max_distance=0.35,
):
    """
    Penalize predicted missing points that are too far from the
    observed partial cloud.

    predicted_missing:
        Tensor with shape (B, M, 3)

    partial:
        Tensor with shape (B, N, 3)

    max_distance:
        Normalized distance threshold. Predicted points closer than
        this value to the partial cloud are not penalized.
    """
    distances = torch.cdist(
        predicted_missing,
        partial,
    )

    nearest_distances = torch.min(
        distances,
        dim=2,
    ).values

    excess_distance = torch.relu(
        nearest_distances - max_distance
    )

    return torch.mean(excess_distance)


def repulsion_loss(
    predicted_missing,
    min_distance=0.03,
):
    """
    Penalize predicted missing points that collapse too closely
    together.

    predicted_missing:
        Tensor with shape (B, M, 3)

    min_distance:
        Minimum desired normalized spacing between neighboring
        predicted points.
    """
    distances = torch.cdist(
        predicted_missing,
        predicted_missing,
    )

    batch_size, point_count, _ = distances.shape

    eye_mask = torch.eye(
        point_count,
        device=predicted_missing.device,
        dtype=torch.bool,
    ).unsqueeze(0)

    distances = distances.masked_fill(
        eye_mask,
        float("inf"),
    )

    nearest_distances = torch.min(
        distances,
        dim=2,
    ).values

    penalty = torch.relu(
        min_distance - nearest_distances
    )

    return torch.mean(penalty)


def spread_regularization_loss(
    predicted_points,
    radius_limit=1.25,
):
    """
    Optional safety loss. Penalizes predicted points that are too far
    outside the normalized partial-cloud reference frame.

    This is kept available, but its default weight is 0.0 because a
    strong spread loss can cause points to crowd near the center.
    """
    radial_distances = torch.linalg.norm(
        predicted_points,
        dim=2,
    )

    excess_distance = torch.relu(
        radial_distances - radius_limit
    )

    return torch.mean(excess_distance)

def extent_loss(predicted_completed, ground_truth_complete):
    """
    Penalize errors in the overall spatial extent of the completed rock.

    This helps prevent predictions that are too thin, too small,
    or too large compared with the complete ground-truth shape.
    """
    predicted_min = torch.min(
        predicted_completed,
        dim=1,
    ).values

    predicted_max = torch.max(
        predicted_completed,
        dim=1,
    ).values

    target_min = torch.min(
        ground_truth_complete,
        dim=1,
    ).values

    target_max = torch.max(
        ground_truth_complete,
        dim=1,
    ).values

    predicted_extent = predicted_max - predicted_min
    target_extent = target_max - target_min

    return torch.mean(
        torch.abs(predicted_extent - target_extent)
    )

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the rock missing-part prediction model."
    )

    parser.add_argument(
        "--dataset-name",
        type=str,
        default=None,
        help=(
            "Dataset name under data/final_evaluation/. "
            "If omitted, the dataset loader uses its default/legacy dataset path."
        ),
    )

    parser.add_argument(
        "--experiment-name",
        type=str,
        default="missing_input2048_output1024_partialnorm_attach01_repulse005_ep50",
        help="Name used for the checkpoint folder and checkpoint files.",
    )

    parser.add_argument(
        "--input-points",
        type=int,
        default=2048,
        help="Number of points in each partial input cloud.",
    )

    parser.add_argument(
        "--output-points",
        type=int,
        default=1024,
        help="Number of points in each predicted missing cloud.",
    )

    parser.add_argument(
        "--latent-dim",
        type=int,
        default=256,
        help="Size of the latent feature representation.",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Training and validation batch size.",
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-3,
        help="Adam optimizer learning rate.",
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Number of DataLoader worker processes.",
    )

    parser.add_argument(
        "--complete-loss-weight",
        type=float,
        default=1.0,
        help=(
            "Weight for the complete-shape consistency loss "
            "between partial + predicted_missing and complete target."
        ),
    )

    parser.add_argument(
        "--attachment-loss-weight",
        type=float,
        default=0.0,
        help=(
            "Weight for penalizing predicted missing points that are "
            "too far from the observed partial cloud."
        ),
    )

    parser.add_argument(
        "--attachment-max-distance",
        type=float,
        default=0.35,
        help=(
            "Normalized distance threshold for attachment loss. "
            "Predicted points closer than this to the partial cloud "
            "are not penalized."
        ),
    )

    parser.add_argument(
        "--repulsion-loss-weight",
        type=float,
        default=0.0,
        help=(
            "Weight for penalizing predicted missing points that "
            "collapse too closely together."
        ),
    )

    parser.add_argument(
        "--repulsion-min-distance",
        type=float,
        default=0.03,
        help=(
            "Minimum desired normalized spacing between neighboring "
            "predicted missing points."
        ),
    )

    parser.add_argument(
        "--spread-loss-weight",
        type=float,
        default=0.0,
        help=(
            "Optional weight for penalizing predicted missing points "
            "outside a normalized radius. Default is 0.0 because this "
            "loss can cause center crowding if used too strongly."
        ),
    )

    parser.add_argument(
        "--spread-radius-limit",
        type=float,
        default=1.25,
        help=(
            "Normalized radius limit for optional spread regularization."
        ),
    )

    parser.add_argument(
        "--extent-loss-weight",
        type=float,
        default=0.0,
        help="Weight for bounding-box extent loss.",
    )

    parser.add_argument(
        "--coarse-loss-weight",
        type=float,
        default=0.5,
        help="Weight for Chamfer loss on the coarse prediction.",
    )

    parser.add_argument(
        "--resume-checkpoint",
        type=str,
        default=None,
        help="Optional checkpoint path to fine-tune from.",
    )

    return parser.parse_args()


def run_epoch(
    model,
    dataloader,
    optimizer,
    device,
    complete_loss_weight,
    attachment_loss_weight,
    attachment_max_distance,
    repulsion_loss_weight,
    repulsion_min_distance,
    spread_loss_weight,
    spread_radius_limit,
    extent_loss_weight,
    coarse_loss_weight,
    training=True,
):
    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_missing_loss = 0.0
    total_coarse_loss = 0.0
    total_complete_loss = 0.0
    total_attachment_loss = 0.0
    total_repulsion_loss = 0.0
    total_spread_loss = 0.0
    total_extent_loss = 0.0
    total_samples = 0

    for partial, missing, complete, _ in dataloader:
        partial = partial.to(device, non_blocking=True)
        missing = missing.to(device, non_blocking=True)
        complete = complete.to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            # predicted_missing = model(partial)
            predicted_coarse, predicted_missing = model(partial)

            missing_loss = chamfer_distance(
                predicted_missing,
                missing,
            )

            fused_prediction = torch.cat(
                [
                    partial,
                    predicted_missing,
                ],
                dim=1,
            )

            complete_loss = chamfer_distance(
                fused_prediction,
                complete,
            )

            attach_loss = attachment_loss(
                predicted_missing,
                partial,
                max_distance=attachment_max_distance,
            )

            repel_loss = repulsion_loss(
                predicted_missing,
                min_distance=repulsion_min_distance,
            )

            spread_loss = spread_regularization_loss(
                predicted_missing,
                radius_limit=spread_radius_limit,
            )
            extent = extent_loss(
                fused_prediction,
                complete,
            )

            coarse_loss = chamfer_distance(
                predicted_coarse,
                missing,
            )

            loss = (
                missing_loss
                + coarse_loss_weight * coarse_loss
                + complete_loss_weight * complete_loss
                + attachment_loss_weight * attach_loss
                + repulsion_loss_weight * repel_loss
                + spread_loss_weight * spread_loss
                + extent_loss_weight * extent
            )

            if training:
                loss.backward()
                optimizer.step()

        batch_size = partial.shape[0]

        total_loss += loss.item() * batch_size
        total_coarse_loss += coarse_loss.item() * batch_size
        total_missing_loss += missing_loss.item() * batch_size
        total_complete_loss += complete_loss.item() * batch_size
        total_attachment_loss += attach_loss.item() * batch_size
        total_repulsion_loss += repel_loss.item() * batch_size
        total_spread_loss += spread_loss.item() * batch_size
        total_extent_loss += extent.item() * batch_size
        total_samples += batch_size

    if total_samples == 0:
        raise RuntimeError("The DataLoader returned no samples.")

    return {
        "loss": total_loss / total_samples,
        "coarse_loss": total_coarse_loss / total_samples,
        "extent_loss": total_extent_loss / total_samples,
        "missing_loss": total_missing_loss / total_samples,
        "complete_loss": total_complete_loss / total_samples,
        "attachment_loss": total_attachment_loss / total_samples,
        "repulsion_loss": total_repulsion_loss / total_samples,
        "spread_loss": total_spread_loss / total_samples,
    }


def validate_dataset_sample(
    dataset,
    split_name,
    input_points,
    output_points,
):
    if len(dataset) == 0:
        raise RuntimeError(f"The {split_name} dataset is empty.")

    partial, missing, complete, sample_id = dataset[0]

    expected_partial_shape = (input_points, 3)
    expected_missing_shape = (output_points, 3)

    if tuple(partial.shape) != expected_partial_shape:
        raise ValueError(
            f"{split_name} partial-cloud shape mismatch for "
            f"'{sample_id}'. Expected {expected_partial_shape}, "
            f"received {tuple(partial.shape)}."
        )

    if tuple(missing.shape) != expected_missing_shape:
        raise ValueError(
            f"{split_name} missing-cloud shape mismatch for "
            f"'{sample_id}'. Expected {expected_missing_shape}, "
            f"received {tuple(missing.shape)}."
        )

    if complete.ndim != 2 or complete.shape[1] != 3:
        raise ValueError(
            f"{split_name} complete-cloud shape mismatch for "
            f"'{sample_id}'. Expected shape (N, 3), "
            f"received {tuple(complete.shape)}."
        )

    if not torch.isfinite(partial).all():
        raise ValueError(
            f"Non-finite values found in partial cloud '{sample_id}'."
        )

    if not torch.isfinite(missing).all():
        raise ValueError(
            f"Non-finite values found in missing cloud '{sample_id}'."
        )

    if not torch.isfinite(complete).all():
        raise ValueError(
            f"Non-finite values found in complete cloud '{sample_id}'."
        )

    print(
        f"{split_name.capitalize()} sample verified: "
        f"partial={tuple(partial.shape)}, "
        f"missing={tuple(missing.shape)}, "
        f"complete={tuple(complete.shape)}"
    )


def main():
    args = parse_args()

    root = Path(__file__).resolve().parents[1]

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")
    print(f"Experiment: {args.experiment_name}")
    print(f"Input points: {args.input_points}")
    print(f"Output points: {args.output_points}")
    print(f"Latent dimension: {args.latent_dim}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.learning_rate}")

    print(f"Dataset: {args.dataset_name}")
    print(f"Complete loss weight: {args.complete_loss_weight}")
    print(f"Coarse loss weight: {args.coarse_loss_weight}")

    if args.attachment_loss_weight > 0:
        print(f"Attachment loss weight: {args.attachment_loss_weight}")
        print(f"Attachment max distance: {args.attachment_max_distance}")

    if args.repulsion_loss_weight > 0:
        print(f"Repulsion loss weight: {args.repulsion_loss_weight}")
        print(f"Repulsion min distance: {args.repulsion_min_distance}")

    if args.spread_loss_weight > 0:
        print(f"Spread loss weight: {args.spread_loss_weight}")
        print(f"Spread radius limit: {args.spread_radius_limit}")

    if args.extent_loss_weight > 0:
        print(f"Extent loss weight: {args.extent_loss_weight}")

    train_dataset = RockCompletionDataset(
        root,
        split="train",
        dataset_name=args.dataset_name,
    )

    val_dataset = RockCompletionDataset(
        root,
        split="val",
        dataset_name=args.dataset_name,
    )

    print(f"Train samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    validate_dataset_sample(
        train_dataset,
        split_name="train",
        input_points=args.input_points,
        output_points=args.output_points,
    )

    validate_dataset_sample(
        val_dataset,
        split_name="validation",
        input_points=args.input_points,
        output_points=args.output_points,
    )

    use_pin_memory = device.type == "cuda"

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=use_pin_memory,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=use_pin_memory,
        drop_last=False,
    )

    model = PointCompletionNet(
        input_points=args.input_points,
        output_points=args.output_points,
        latent_dim=args.latent_dim,
    ).to(device)

    if args.resume_checkpoint is not None:
        resume_checkpoint = Path(args.resume_checkpoint)

        if not resume_checkpoint.exists():
            raise FileNotFoundError(
                f"Resume checkpoint not found: {resume_checkpoint}"
            )

        model.load_state_dict(
            torch.load(
                resume_checkpoint,
                map_location=device,
            )
        )

        print(f"Loaded resume checkpoint: {resume_checkpoint}")

    optimizer = optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
    )

    checkpoint_dir = (
        root
        / "checkpoints"
        / "final_evaluation"
        / args.experiment_name
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_model_path = (
        checkpoint_dir
        / f"point_completion_best_{args.experiment_name}.pt"
    )

    final_model_path = (
        checkpoint_dir
        / f"point_completion_final_{args.experiment_name}.pt"
    )

    best_val_loss = float("inf")
    best_epoch = 0
    best_val_metrics = None

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            device=device,
            complete_loss_weight=args.complete_loss_weight,
            attachment_loss_weight=args.attachment_loss_weight,
            attachment_max_distance=args.attachment_max_distance,
            repulsion_loss_weight=args.repulsion_loss_weight,
            repulsion_min_distance=args.repulsion_min_distance,
            spread_loss_weight=args.spread_loss_weight,
            spread_radius_limit=args.spread_radius_limit,
            extent_loss_weight=args.extent_loss_weight,
            coarse_loss_weight=args.coarse_loss_weight,
            training=True,
        )

        val_metrics = run_epoch(
            model=model,
            dataloader=val_loader,
            optimizer=optimizer,
            device=device,
            complete_loss_weight=args.complete_loss_weight,
            attachment_loss_weight=args.attachment_loss_weight,
            attachment_max_distance=args.attachment_max_distance,
            repulsion_loss_weight=args.repulsion_loss_weight,
            repulsion_min_distance=args.repulsion_min_distance,
            spread_loss_weight=args.spread_loss_weight,
            spread_radius_limit=args.spread_radius_limit,
            extent_loss_weight=args.extent_loss_weight,
            coarse_loss_weight=args.coarse_loss_weight,
            training=False,
        )

        
        log_message = (
            f"Epoch {epoch:03d}/{args.epochs:03d} | "
            f"Train Total: {train_metrics['loss']:.6f} | "
            f"Train Missing: {train_metrics['missing_loss']:.6f} | "
        )

        if args.coarse_loss_weight > 0:
            log_message += (
                f"Train Coarse: {train_metrics['coarse_loss']:.6f} | "
            )

        log_message += (
            f"Train Complete: {train_metrics['complete_loss']:.6f} | "
        )

        if args.attachment_loss_weight > 0:
            log_message += (
                f"Train Attachment: {train_metrics['attachment_loss']:.6f} | "
            )

        if args.repulsion_loss_weight > 0:
            log_message += (
                f"Train Repulsion: {train_metrics['repulsion_loss']:.6f} | "
            )

        if args.spread_loss_weight > 0:
            log_message += (
                f"Train Spread: {train_metrics['spread_loss']:.6f} | "
            )

        if args.extent_loss_weight > 0:
            log_message += (
                f"Train Extent: {train_metrics['extent_loss']:.6f} | "
            )

        log_message += (
            f"Val Total: {val_metrics['loss']:.6f} | "
            f"Val Missing: {val_metrics['missing_loss']:.6f} | "
        )

        if args.coarse_loss_weight > 0:
            log_message += (
                f"Val Coarse: {val_metrics['coarse_loss']:.6f} | "
            )

        log_message += (
            f"Val Complete: {val_metrics['complete_loss']:.6f}"
        )

        if args.attachment_loss_weight > 0:
            log_message += (
                f" | Val Attachment: {val_metrics['attachment_loss']:.6f}"
            )

        if args.repulsion_loss_weight > 0:
            log_message += (
                f" | Val Repulsion: {val_metrics['repulsion_loss']:.6f}"
            )

        if args.spread_loss_weight > 0:
            log_message += (
                f" | Val Spread: {val_metrics['spread_loss']:.6f}"
            )

        if args.extent_loss_weight > 0:
            log_message += (
                f" | Val Extent: {val_metrics['extent_loss']:.6f}"
            )

        print(log_message)
        

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            best_val_metrics = val_metrics.copy()

            torch.save(
                model.state_dict(),
                best_model_path,
            )

            print(
                f"Saved best model at epoch {epoch}: "
                f"{best_model_path}"
            )

    torch.save(
        model.state_dict(), final_model_path
    )

    print("\nTraining finished.")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation loss: {best_val_loss:.6f}")

    if best_val_metrics is not None:
        print(
            f"Best validation missing: "
            f"{best_val_metrics['missing_loss']:.6f}"
        )
        print(
            f"Best validation coarse: "
            f"{best_val_metrics['coarse_loss']:.6f}"
        )
        print(
            f"Best validation complete: "
            f"{best_val_metrics['complete_loss']:.6f}"
        )

    print(f"Best model: {best_model_path}")
    print(f"Final model: {final_model_path}")


if __name__ == "__main__":
    main()