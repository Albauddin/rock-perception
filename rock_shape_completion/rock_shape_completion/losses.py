import torch


def chamfer_distance(pred, target):
    """
    Chamfer distance for point clouds.

    Args:
        pred:   Tensor of shape (B, N, 3)
        target: Tensor of shape (B, M, 3)

    Returns:
        Scalar Chamfer loss.
    """
    dist = torch.cdist(pred, target, p=2)

    pred_to_target = dist.min(dim=2).values.mean(dim=1)
    target_to_pred = dist.min(dim=1).values.mean(dim=1)

    return (pred_to_target + target_to_pred).mean()
