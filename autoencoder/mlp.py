from torch import nn

LATENT_DIM = 512


class PoseAutoencoder(nn.Module):
    """Reconstruct a fixed-length pose window with a fully connected network.

    Args:
        max_length (int): Number of frames per window.
        latent_dim (int): Number of features in each latent vector.
    """

    def __init__(self, max_length, latent_dim=LATENT_DIM):
        super().__init__()
        self.shape = (max_length, 88, 3)
        input_dim = max_length * 88 * 3

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, latent_dim),
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.ReLU(),
            nn.Linear(512, input_dim),
        )

    def encode(self, poses):
        """Encode pose windows as latent vectors.

        Args:
            poses (torch.Tensor): Pose windows shaped (..., frames, 88, 3).

        Returns:
            torch.Tensor: Latent vectors shaped (..., latent_dim).
        """
        flat_poses = poses.flatten(start_dim=-3)
        return self.encoder(flat_poses)

    def decode(self, latents):
        """Decode latent vectors into pose windows.

        Args:
            latents (torch.Tensor): Latent vectors shaped (..., latent_dim).

        Returns:
            torch.Tensor: Reconstructed windows shaped (..., frames, 88, 3).
        """
        flat_poses = self.decoder(latents)

        return flat_poses.unflatten(dim=-1, sizes=self.shape)

    def forward(self, poses):
        """Reconstruct pose windows through the latent representation.

        Args:
            poses (torch.Tensor): Pose windows shaped (..., frames, 88, 3).

        Returns:
            torch.Tensor: Reconstructed windows with the same shape as poses.
        """
        return self.decode(self.encode(poses))
