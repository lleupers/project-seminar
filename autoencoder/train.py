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
        output_dir (str or Path): Directory for the checkpoint.
        epochs (int): Maximum number of training epochs.
        latent_dim (int): Number of features in each latent vector.
        model_class (type[nn.Module]): Model class accepting window length and latent size.

    Returns:
        Path: Path to the checkpoint.

    Raises:
        ValueError: If fewer than two pose files are available or a split has no windows.
    """
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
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
    model_save_path = output_dir / "autoencoder.pt"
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
                "max_length": WINDOW_SIZE,
                "latent_dim": latent_dim,
                "epoch": epoch,
                "val_loss": val_loss,
                "train_files": [p.relative_to(data_dir).as_posix() for p in train],
                "val_files": [p.relative_to(data_dir).as_posix() for p in val],
            }, model_save_path)
        elif epoch - best_epoch >= 10:
            break

    return model_save_path


if __name__ == "__main__":
    train_autoencoder()
