"""Restore MLP/CNN models from training checkpoints."""

from pathlib import Path

import torch

from .cnn_model import CNNPoseAutoencoder
from .mlp import PoseAutoencoder


def load_checkpoint(path):
    """Return the model in CPU evaluation mode and its saved metadata.

    Accepts a checkpoint file or a directory containing autoencoder.pt.
    CNN checkpoints must include the cnn_config saved during training.
    """
    path = Path(path)
    if path.is_dir():
        path = path / "autoencoder.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model_type = checkpoint["model_type"]
    model_class = {"mlp": PoseAutoencoder, "cnn": CNNPoseAutoencoder}[model_type]
    config = checkpoint["cnn_config"] if model_type == "cnn" else {}
    with torch.device("meta"):
        model = model_class(checkpoint["max_length"], checkpoint["latent_dim"], **config)
    model.load_state_dict(checkpoint["model_state_dict"], assign=True)
    return model.eval(), checkpoint
