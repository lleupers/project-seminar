from torch import nn

LATENT_DIM = 512
FIRST_CHANNELS = 256
ENCODED_CHANNELS = 128
KERNEL_SIZE = 5
STRIDE = 2
PADDING = 1
ACTIVATION = nn.ReLU


class CNNPoseAutoencoder(nn.Module):
    """Reconstruct fixed-length pose windows with temporal convolutions.

    Args:
        max_length (int): Number of frames per window.
        latent_dim (int): Number of features in each latent vector.

    Raises:
        ValueError: If the window is too short for the convolution settings.
    """

    def __init__(self, max_length, latent_dim=LATENT_DIM):
        super().__init__()
        self.shape = (max_length, 88, 3)
        self.pose_channels = self.shape[1] * self.shape[2]

        # Restore the exact input length of each strided convolution in the decoder.
        length_offset = 2 * PADDING - KERNEL_SIZE
        first_steps, first_output_padding = divmod(max_length + length_offset, STRIDE)
        first_length = first_steps + 1
        encoded_steps, encoded_output_padding = divmod(first_length + length_offset, STRIDE)
        encoded_length = encoded_steps + 1
        if first_length < 1 or encoded_length < 1:
            raise ValueError("The kernel size, stride, and padding are incompatible with the window length.")
        encoded_size = ENCODED_CHANNELS * encoded_length

        self.encoder = nn.Sequential(
            nn.Conv1d(self.pose_channels, FIRST_CHANNELS, KERNEL_SIZE, STRIDE, PADDING),
            ACTIVATION(),
            nn.Conv1d(FIRST_CHANNELS, ENCODED_CHANNELS, KERNEL_SIZE, STRIDE, PADDING),
            ACTIVATION(),
            nn.Flatten(start_dim=1),
            nn.Linear(encoded_size, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, encoded_size),
            ACTIVATION(),
            nn.Unflatten(1, (ENCODED_CHANNELS, encoded_length)),
            nn.ConvTranspose1d(
                ENCODED_CHANNELS,
                FIRST_CHANNELS,
                KERNEL_SIZE,
                STRIDE,
                PADDING,
                output_padding=encoded_output_padding,
            ),
            ACTIVATION(),
            nn.ConvTranspose1d(
                FIRST_CHANNELS,
                self.pose_channels,
                KERNEL_SIZE,
                STRIDE,
                PADDING,
                output_padding=first_output_padding,
            ),
        )

    def encode(self, poses):
        """Encode pose windows as latent vectors.

        Args:
            poses (torch.Tensor): Pose windows shaped (..., frames, 88, 3).

        Returns:
            torch.Tensor: Latent vectors shaped (..., latent_dim).
        """
        batch_shape = poses.shape[:-3]
        # Conv1d treats landmark coordinates as channels and slides over time.
        temporal_input = poses.reshape(-1, self.shape[0], self.pose_channels).transpose(1, 2)
        latents = self.encoder(temporal_input)
        return latents.reshape(*batch_shape, latents.shape[-1])

    def decode(self, latents):
        """Decode latent vectors into pose windows.

        Args:
            latents (torch.Tensor): Latent vectors shaped (..., latent_dim).

        Returns:
            torch.Tensor: Reconstructed windows shaped (..., frames, 88, 3).
        """
        batch_shape = latents.shape[:-1]
        temporal_output = self.decoder(latents.reshape(-1, latents.shape[-1]))
        return temporal_output.transpose(1, 2).reshape(*batch_shape, *self.shape)

    def forward(self, poses):
        """Reconstruct pose windows through the latent representation.

        Args:
            poses (torch.Tensor): Pose windows shaped (..., frames, 88, 3).

        Returns:
            torch.Tensor: Reconstructed windows with the same shape as poses.
        """
        return self.decode(self.encode(poses))
