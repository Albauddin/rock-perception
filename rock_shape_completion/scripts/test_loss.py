import sys
from pathlib import Path

import torch

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PACKAGE_ROOT))

from rock_shape_completion.losses import chamfer_distance


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    pred = torch.rand(1, 1024, 3, device=device)
    gt = torch.rand(1, 2048, 3, device=device)

    loss = chamfer_distance(pred, gt)

    print("Device:", device)
    print("Pred shape:", pred.shape)
    print("GT shape:", gt.shape)
    print("Chamfer loss:", loss.item())


if __name__ == "__main__":
    main()
