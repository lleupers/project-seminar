import argparse
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from .dataset import WINDOW_SIZE, PoseDataset
from .model import LATENT_DIM, PoseAutoencoder


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data_processing" / "poses" / "rwth"
OUTPUT_DIR = BASE_DIR / "outputs" / f"windows_{WINDOW_SIZE}"

EPOCHS = 300


def run_epoch(model, loader, optimizer=None):
    """Measure reconstruction MSE over one training or validation epoch.

    Args:
        model (nn.Module): Model that reconstructs pose windows.
        loader (DataLoader): Batches of pose windows.
        optimizer (torch.optim.Optimizer, optional): Optimizer for training.
            When omitted, run validation without gradients.

    Returns:
        float: Mean squared reconstruction error weighted by batch size.

    Raises:
        RuntimeError: If the loss is nonfinite.
        ValueError: If the loader yields no windows.
    """
    training = optimizer is not None
    model.train(training)
    device = next(model.parameters()).device
    total_loss = total_windows = 0

    with torch.set_grad_enabled(training):
        for poses in loader:
            poses = poses.to(device)
            if training:
                optimizer.zero_grad()

            loss = nn.functional.mse_loss(model(poses), poses)
            if not torch.isfinite(loss):
                raise RuntimeError("Reconstruction loss is not finite. Check the input data.")

            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(poses)
            total_windows += len(poses)

    if not total_windows:
        raise ValueError(f"No complete windows of {WINDOW_SIZE} frames.")
    return total_loss / total_windows


def train_autoencoder(
    data_dir=DATA_DIR,
    output_dir=OUTPUT_DIR,
    epochs=EPOCHS,
    latent_dim=LATENT_DIM,
    *,
    model_class=PoseAutoencoder,
):
    """Train on pose windows and save the best validation checkpoint.

    Args:
        data_dir (str or Path): Root containing the training pose files or a train split.
        output_dir (str or Path): Root for a dedicated timestamped run directory.
        epochs (int): Maximum number of training epochs.
        latent_dim (int): Number of features in each latent vector.
        model_class (type[nn.Module]): Model class accepting window length and latent size.

    Returns:
        Path: Path to the checkpoint.

    Raises:
        ValueError: If fewer than two pose files are available or a split has no windows.
    """
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    if epochs < 1 or latent_dim < 1:
        raise ValueError("epochs and latent_dim must be at least 1.")
    torch.manual_seed(42)
    train_dir = data_dir / "train"
    if not train_dir.is_dir() and not (data_dir / "test").is_dir():
        train_dir = data_dir
    files = sorted(train_dir.glob("*.pt"))
    if len(files) < 2:
        raise ValueError("Training and validation require at least two sequences.")

    # Split by file so windows from the same recording stay in one split.
    val_size = max(1, len(files) // 5)
    train, val = random_split(files, [len(files) - val_size, val_size])
    train_loader = DataLoader(PoseDataset(train, shuffle=True), batch_size=32)
    val_loader = DataLoader(PoseDataset(val), batch_size=32)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Videos: {len(train)} training, {len(val)} validation | Frames per window: {WINDOW_SIZE} | Latent dimensions: {latent_dim} | {device}")
    model = model_class(WINDOW_SIZE, latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    model_type = "mlp" if model_class is PoseAutoencoder else "cnn"
    # State dicts do not store stride, padding or activation. Keep the actual
    # layer configuration so later evaluations survive changes in cnn_model.py.
    architecture_metadata = {}
    if model_type == "cnn":
        first_conv, encoded_conv = model.encoder[0], model.encoder[2]
        architecture_metadata["cnn_config"] = {
            "first_channels": first_conv.out_channels,
            "encoded_channels": encoded_conv.out_channels,
            "kernel_size": first_conv.kernel_size[0],
            "stride": first_conv.stride[0],
            "padding": first_conv.padding[0],
            "activation": type(model.encoder[1]).__name__,
        }
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = output_dir / f"{model_type}_latent_{latent_dim}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    model_save_path = run_dir / "autoencoder.pt"
    print(f"Checkpoint: {model_save_path}")
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(model, train_loader, optimizer)
        val_loss = run_epoch(model, val_loader)
        print(f"Epoch {epoch:03d}/{epochs} | Train: {train_loss:.6f} | Val: {val_loss:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            # Save the file split so evaluation can reuse the same recordings.
            torch.save({
                "model_state_dict": model.state_dict(),
                "model_type": model_type,
                **architecture_metadata,
                "max_length": WINDOW_SIZE,
                "latent_dim": latent_dim,
                "epoch": epoch,
                "val_loss": val_loss,
                "train_files": [p.relative_to(data_dir).as_posix() for p in train],
                "val_files": [p.relative_to(data_dir).as_posix() for p in val],
            }, model_save_path)
        elif epoch - best_epoch >= 10: # early stopping
            break

    return model_save_path


def main():
    """Parse command-line arguments and train the MLP autoencoder."""
    parser = argparse.ArgumentParser(description="Train the MLP autoencoder.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--latent-dim", type=int, default=LATENT_DIM)
    args = parser.parse_args()
    if args.epochs < 1 or args.latent_dim < 1:
        parser.error("--epochs and --latent-dim must be at least 1.")
    checkpoint = train_autoencoder(args.data_dir, args.output_dir, args.epochs, args.latent_dim)
    print(f"MLP checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
