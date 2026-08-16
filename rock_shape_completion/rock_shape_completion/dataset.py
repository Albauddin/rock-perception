from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class RockCompletionDataset(Dataset):
    """
    Dataset for partial-to-missing rock point-cloud completion.

    Expected structure:

    data/generated/train/
        partial/
            rock_001_view_000_partial.npy
        missing/
            rock_001_view_000_missing.npy
        complete/
            rock_001_view_000_complete.npy

    Learning formulation:

        input  = partial cloud
        target = missing cloud

    The complete cloud is still loaded as a reference so that training
    and evaluation can check whether:

        partial + predicted_missing

    approximates the complete rock.
    """

    def __init__(
        self,
        root_dir,
        split,
        dataset_name=None,
    ):
        self.root_dir = Path(root_dir)
        self.split = split
        self.dataset_name = dataset_name

        if dataset_name is None:
            generated_dir = (
                self.root_dir
                / "data"
                / "generated"
                / split
            )
        else:
            generated_dir = (
                self.root_dir
                / "data"
                / "final_evaluation"
                / dataset_name
                / split
            )

        self.partial_dir = generated_dir / "partial"
        self.missing_dir = generated_dir / "missing"
        self.complete_dir = generated_dir / "complete"

        if not self.partial_dir.exists():
            raise FileNotFoundError(
                f"Missing partial directory: {self.partial_dir}"
            )

        if not self.missing_dir.exists():
            raise FileNotFoundError(
                f"Missing missing directory: {self.missing_dir}"
            )

        if not self.complete_dir.exists():
            raise FileNotFoundError(
                f"Missing complete directory: {self.complete_dir}"
            )

        self.partial_files = sorted(
            self.partial_dir.glob("*_partial.npy")
        )

        if len(self.partial_files) == 0:
            raise RuntimeError(
                f"No partial files found in: {self.partial_dir}"
            )

    def __len__(self):
        return len(self.partial_files)

    def __getitem__(self, idx):
        partial_path = self.partial_files[idx]

        missing_name = partial_path.name.replace(
            "_partial.npy",
            "_missing.npy",
        )

        complete_name = partial_path.name.replace(
            "_partial.npy",
            "_complete.npy",
        )

        missing_path = self.missing_dir / missing_name
        complete_path = self.complete_dir / complete_name

        if not missing_path.exists():
            raise FileNotFoundError(
                f"Missing missing file: {missing_path}"
            )

        if not complete_path.exists():
            raise FileNotFoundError(
                f"Missing complete file: {complete_path}"
            )

        partial = np.load(partial_path).astype(np.float32)
        missing = np.load(missing_path).astype(np.float32)
        complete = np.load(complete_path).astype(np.float32)

        partial = torch.from_numpy(partial)    # (partial_points, 3)
        missing = torch.from_numpy(missing)    # (missing_points, 3)
        complete = torch.from_numpy(complete)  # (complete_points, 3)

        return partial, missing, complete, partial_path.name