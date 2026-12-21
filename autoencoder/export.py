from itertools import batched
from pathlib import Path

import pandas as pd
import torch

from data_processing.dataset import pad_sequence

from .dataset import WINDOW_SIZE, index_signdict_clips
from .load_checkpoint import load_checkpoint
from .train import DATA_DIR, OUTPUT_DIR


@torch.inference_mode()
def export_signdict(
    data_dir=DATA_DIR.parent / "dictionary_tensors",
    output_dir=None,
    *,
    checkpoint_path=None,
):
    """Write one latent vector per SignDict window to train and test CSVs.

    Args:
        data_dir (Path): Root containing the SignDict train and test directories.
        output_dir (Path): CSV destination; defaults to the checkpoint directory.
        checkpoint_path (Path, optional): Checkpoint file to load.

    Raises:
        ValueError: If clips are missing, appear in both splits, have invalid
            labels or shapes, or produce nonfinite latent vectors.
    """
    data_dir = Path(data_dir)
    checkpoint_path, output_dir = _export_paths(checkpoint_path, output_dir)
    splits = _signdict_splits(data_dir)

    model, _ = load_checkpoint(checkpoint_path)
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
    """Resolve the checkpoint file and default exports to its directory."""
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
    for batch in batched(_signdict_windows(clips, model.shape[0]), 64):
        windows, metadata = zip(*batch)
        rows.extend(metadata)
        vectors.append(model.encode(torch.stack(windows).to(device, torch.float32)).cpu())

    z = torch.cat(vectors)
    if not torch.isfinite(z).all():
        raise ValueError("SignDict latent vectors contain non-finite values")
    df = pd.DataFrame(rows, columns=["sample_id", "source", "clip_id", "start_frame", "end_frame", "label"])
    return df.join(pd.DataFrame(z.numpy(), columns=[f"z{i}" for i in range(z.size(1))]))
