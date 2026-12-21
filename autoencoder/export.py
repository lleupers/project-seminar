import argparse
import csv
from itertools import batched
from pathlib import Path

import pandas as pd
import torch

from data_processing.dataset import pad_sequence
from prototype.autoencoder.export_latents import label_from_path

from .cnn_model import CNNPoseAutoencoder
from .cnn_train import CNN_OUTPUT_DIR
from .dataset import WINDOW_SIZE, PoseDataset, index_signdict_clips
from .evaluate import load_model
from .model import PoseAutoencoder
from .train import DATA_DIR, OUTPUT_DIR


@torch.no_grad()
def export_latents(data_dir=DATA_DIR, output_dir=None, *, checkpoint_path=None, model_class=None):
    """Write one latent vector per complete pose window to split-specific CSVs.

    Args:
        data_dir (Path): Root of the pose data, including the test directory.
        output_dir (Path): CSV destination; defaults to the checkpoint directory.
        checkpoint_path (Path, optional): Checkpoint file to load.
        model_class (type[torch.nn.Module], optional): Override the detected architecture.
    """
    data_dir = Path(data_dir)
    checkpoint_path, output_dir = _export_paths(checkpoint_path, output_dir)
    model, checkpoint = load_model(checkpoint_path, model_class=model_class)
    output_dir.mkdir(parents=True, exist_ok=True)
    splits = {s: [data_dir / p for p in checkpoint[f"{s}_files"]] for s in ("train", "val")}
    splits["test"] = sorted((data_dir / "test").glob("*.pt"))
    for split, files in splits.items():
        with (output_dir / f"{split}_latents.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["sample_id", "label"] + [f"z{i}" for i in range(checkpoint["latent_dim"])])
            for path in files:
                for i, window in enumerate(PoseDataset([path])):
                    sample_id = f"{path.relative_to(data_dir).as_posix()}#{i}"
                    writer.writerow([sample_id, label_from_path(path), *model.encode(window).tolist()])


@torch.inference_mode()
def export_signdict(
    data_dir=DATA_DIR.parent / "dictionary_tensors",
    output_dir=None,
    *,
    checkpoint_path=None,
    model_class=None,
):
    """Write one latent vector per SignDict window to train and test CSVs.

    Args:
        data_dir (Path): Root containing the SignDict train and test directories.
        output_dir (Path): CSV destination; defaults to the checkpoint directory.
        checkpoint_path (Path, optional): Checkpoint file to load.
        model_class (type[torch.nn.Module], optional): Override the detected architecture.

    Raises:
        ValueError: If clips are missing, appear in both splits, have invalid
            labels or shapes, or produce nonfinite latent vectors.
    """
    data_dir = Path(data_dir)
    checkpoint_path, output_dir = _export_paths(checkpoint_path, output_dir)
    splits = _signdict_splits(data_dir)

    model, _ = load_model(checkpoint_path, model_class=model_class)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    exports = {split: _encode_signdict_clips(clips, model, device) for split, clips in splits.items()}
    for split, data in exports.items():
        path = output_dir / f"signdict_{split}.csv"
        data.to_csv(path, index=False)
        print(f"{len(data)} windows, {data.clip_id.nunique()} clips, {data.label.nunique()} glosses: {path}")


def _signdict_splits(data_dir):
    """Index both SignDict splits and reject empty or overlapping clip sets."""
    data_dir = Path(data_dir)
    splits = {split: index_signdict_clips(data_dir / split) for split in ("train", "test")}
    for split, clips in splits.items():
        if not clips:
            raise ValueError(f"No SignDict files in {data_dir / split}")
    overlap = {path.stem for path, _ in splits["train"]} & {path.stem for path, _ in splits["test"]}
    if overlap:
        raise ValueError(f"SignDict clip appears in both train and test: {min(overlap)}")

    return splits


def _export_paths(checkpoint_path, output_dir):
    """Keep legacy directory loading and default exports next to a selected checkpoint."""
    checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else Path(output_dir or OUTPUT_DIR) / "autoencoder.pt"
    if checkpoint_path.is_dir():
        checkpoint_path = checkpoint_path / "autoencoder.pt"
    output_dir = Path(output_dir) if output_dir is not None else checkpoint_path.parent
    return checkpoint_path, output_dir


def _signdict_windows(clips, window_size=None):
    """Yield nonoverlapping windows and original frame bounds, padding the tail."""
    window_size = WINDOW_SIZE if window_size is None else window_size
    if window_size < 1:
        raise ValueError("window_size must be at least 1.")
    for path, label in clips:
        poses = torch.load(path, weights_only=True, map_location="cpu")
        if not label or not isinstance(poses, torch.Tensor) or poses.ndim != 3 or poses.shape[1:] != (88, 3) or len(poses) == 0:
            raise ValueError(f"Invalid SignDict label or tensor shape: {path}")
        for index, start in enumerate(range(0, len(poses), window_size)):
            end = min(start + window_size, len(poses))
            window = pad_sequence(poses[start:end], window_size)
            row = (f"signdict:{path.stem}#{index}", "signdict", path.stem, start, end - 1, label)
            yield window, row


def _encode_signdict_clips(clips, model, device):
    """Encode windows in bounded batches and build the split's export table."""
    rows, vectors = [], []
    for batch in batched(_signdict_windows(clips), 64):
        windows, metadata = zip(*batch)
        rows.extend(metadata)
        vectors.append(model.encode(torch.stack(windows).to(device, torch.float32)).cpu())

    z = torch.cat(vectors)
    if not torch.isfinite(z).all():
        raise ValueError("SignDict latent vectors contain non-finite values")
    df = pd.DataFrame(rows, columns=["sample_id", "source", "clip_id", "start_frame", "end_frame", "label"])
    return df.join(pd.DataFrame(z.numpy(), columns=[f"z{i}" for i in range(z.size(1))]))


def main():
    """Parse command-line arguments and export SignDict vectors."""
    parser = argparse.ArgumentParser(description="Export SignDict latent vectors.")
    parser.add_argument("--model", choices=("mlp", "cnn"), help="Override the architecture detected from the checkpoint")
    parser.add_argument("--checkpoint", type=Path, help="Path to the autoencoder .pt file or its run directory")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR.parent / "dictionary_tensors")
    parser.add_argument("--output-dir", type=Path, help="CSV destination (default: next to checkpoint); without --checkpoint also the checkpoint directory")
    args = parser.parse_args()

    model_class, output_dir = {
        "mlp": (PoseAutoencoder, OUTPUT_DIR),
        "cnn": (CNNPoseAutoencoder, CNN_OUTPUT_DIR),
    }[args.model or "mlp"]
    export_signdict(args.data_dir, args.output_dir if args.checkpoint else args.output_dir or output_dir,
                    checkpoint_path=args.checkpoint, model_class=model_class if args.model else None)


if __name__ == "__main__":
    main()
