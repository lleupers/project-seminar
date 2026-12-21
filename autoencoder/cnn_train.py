import argparse
from pathlib import Path

from .cnn_model import LATENT_DIM, CNNPoseAutoencoder
from .train import DATA_DIR, EPOCHS, OUTPUT_DIR, train_autoencoder


CNN_OUTPUT_DIR = OUTPUT_DIR / "cnn"


def train_cnn_autoencoder(
    data_dir=DATA_DIR,
    output_dir=CNN_OUTPUT_DIR,
    epochs=EPOCHS,
    latent_dim=LATENT_DIM,
):
    """Train the temporal CNN and save its best validation checkpoint.

    Args:
        data_dir (str or Path): Root of the pose data.
        output_dir (str or Path): Root for a dedicated timestamped run directory.
        epochs (int): Maximum number of training epochs.
        latent_dim (int): Number of features in each latent vector.

    Returns:
        Path: Path to the checkpoint.
    """
    return train_autoencoder(data_dir, output_dir, epochs, latent_dim, model_class=CNNPoseAutoencoder)


def main():
    """Parse command-line arguments and train the temporal CNN autoencoder."""
    parser = argparse.ArgumentParser(description="Train the temporal CNN autoencoder.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=CNN_OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--latent-dim", type=int, default=LATENT_DIM)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1.")
    if args.latent_dim < 1:
        parser.error("--latent-dim must be at least 1.")

    checkpoint = train_cnn_autoencoder(args.data_dir, args.output_dir, args.epochs, args.latent_dim)
    print(f"CNN checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
