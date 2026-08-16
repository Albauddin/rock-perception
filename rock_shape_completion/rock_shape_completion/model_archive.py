import torch
import torch.nn as nn


class PointCompletionNet(nn.Module):
    """
    Simple PointNet-style encoder with an MLP decoder.

    In the current missing-part prediction formulation, the network maps
    a partial rock point cloud to a predicted missing point cloud.

    Input:
        partial point cloud: (B, input_points, 3)

    Output:
        predicted missing point cloud: (B, output_points, 3)

    The final completed rock representation is formed outside the model by:

        completed cloud = partial cloud ∪ predicted missing cloud
    """

    def __init__(self, input_points=2048, output_points=2048, latent_dim=256):
        super().__init__()

        self.output_points = output_points

        self.encoder = nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim),
            nn.ReLU(),
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, output_points * 3),
        )

    def forward(self, x):
        # x: (B, input_points, 3)

        point_features = self.encoder(x)
        global_feature = torch.max(
            point_features,
            dim=1,
        ).values

        output = self.decoder(global_feature)
        output = output.view(
            -1,
            self.output_points,
            3,
        )

        return output