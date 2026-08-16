import torch
import torch.nn as nn


class PointCompletionNet(nn.Module):
    """
    PointNet-style encoder with a PCN-style coarse-to-fine decoder.

    Input:
        partial point cloud: (B, input_points, 3)

    Output:
        predicted missing point cloud: (B, output_points, 3)

    The completed cloud is still formed outside the model:

        completed cloud = partial cloud ∪ predicted missing cloud
    """

    def __init__(
        self,
        input_points=2048,
        output_points=2048,
        latent_dim=256,
        coarse_points=256,
    ):
        super().__init__()

        self.output_points = output_points
        self.coarse_points = coarse_points

        if output_points % coarse_points != 0:
            raise ValueError(
                "output_points must be divisible by coarse_points"
            )

        self.points_per_coarse = output_points // coarse_points

        # -------------------------------------------------
        # Encoder
        # Keep your current encoder unchanged
        # -------------------------------------------------
        self.encoder = nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim),
            nn.ReLU(),
        )

        # -------------------------------------------------
        # Stage 1: coarse decoder
        # latent feature -> coarse point cloud
        # -------------------------------------------------
        self.coarse_decoder = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, coarse_points * 3),
        )

        # -------------------------------------------------
        # Fixed local 2D grid
        # Here we use 8 offsets per coarse point
        # -------------------------------------------------
        grid = self._make_grid(self.points_per_coarse)

        self.register_buffer(
            "grid",
            grid,
        )

        # -------------------------------------------------
        # Stage 2: fine decoder
        #
        # For each fine point:
        #   2D grid coordinate
        #   + coarse XYZ
        #   + global feature
        #
        # -> local XYZ offset
        # -------------------------------------------------
        fine_input_dim = 2 + 3 + latent_dim

        self.fine_decoder = nn.Sequential(
            nn.Linear(fine_input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 3),
        )

    def _make_grid(self, num_points):
        """
        Create a small 2D grid used for local folding/refinement.
        """

        side = int(num_points ** 0.5)

        if side * side == num_points:
            values = torch.linspace(-0.05, 0.05, side)

            grid_x, grid_y = torch.meshgrid(
                values,
                values,
                indexing="ij",
            )

            grid = torch.stack(
                [grid_x.reshape(-1), grid_y.reshape(-1)],
                dim=1,
            )

        else:
            # For cases such as 8 points
            angles = torch.linspace(
                0,
                2 * torch.pi,
                num_points + 1,
            )[:-1]

            grid = torch.stack(
                [
                    0.05 * torch.cos(angles),
                    0.05 * torch.sin(angles),
                ],
                dim=1,
            )

        return grid

    def forward(self, x):
        # x:
        # (B, input_points, 3)

        batch_size = x.shape[0]

        # -------------------------------------------------
        # Encode partial point cloud
        # -------------------------------------------------
        point_features = self.encoder(x)

        global_feature = torch.max(
            point_features,
            dim=1,
        ).values

        # global_feature:
        # (B, latent_dim)

        # -------------------------------------------------
        # Stage 1: coarse prediction
        # -------------------------------------------------
        coarse = self.coarse_decoder(global_feature)

        coarse = coarse.view(
            batch_size,
            self.coarse_points,
            3,
        )

        # coarse:
        # (B, coarse_points, 3)

        # -------------------------------------------------
        # Stage 2: expand each coarse point
        # -------------------------------------------------

        # Repeat every coarse point
        coarse_expanded = coarse.unsqueeze(2).repeat(
            1,
            1,
            self.points_per_coarse,
            1,
        )

        # Shape:
        # (B, coarse_points, points_per_coarse, 3)

        # Repeat global feature
        global_expanded = global_feature[:, None, None, :].repeat(
            1,
            self.coarse_points,
            self.points_per_coarse,
            1,
        )

        # Repeat local grid for every coarse point
        grid = self.grid[None, None, :, :].repeat(
            batch_size,
            self.coarse_points,
            1,
            1,
        )

        # -------------------------------------------------
        # Concatenate:
        #
        # grid position
        # + coarse point
        # + global latent feature
        # -------------------------------------------------
        fine_input = torch.cat(
            [
                grid,
                coarse_expanded,
                global_expanded,
            ],
            dim=-1,
        )

        # -------------------------------------------------
        # Predict local offsets
        # -------------------------------------------------
        offsets = self.fine_decoder(fine_input)

        # Add offsets around coarse centers
        fine = coarse_expanded + offsets

        fine = fine.reshape(
            batch_size,
            self.output_points,
            3,
        )

        return coarse, fine