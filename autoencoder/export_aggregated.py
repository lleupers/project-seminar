"""Export one SignDict vector per clip using complete model-sized windows."""

import argparse
from itertools import batched
from pathlib import Path

import pandas as pd
import torch

from .evaluate import load_model
from .export import _export_paths, _signdict_splits, _signdict_windows
from .train import BASE_DIR, DATA_DIR


DEFAULT_CHECKPOINT = BASE_DIR / "outputs" / "windows_25" / "cnn" / "cnn_latent_256_20261214_172714_102150"


@torch.inference_mode()
def _encode_clip_medians(clips, model, device):
    """Take the coordinatewise median of complete window latents per clip, without padding."""
    window_size = model.shape[0]
    rows, vectors, skipped = [], [], []
    for path, label in clips:
        poses = torch.load(path, weights_only=True, map_location="cpu")
        if not label or not isinstance(poses, torch.Tensor) or poses.ndim != 3 or poses.shape[1:] != (88, 3) or len(poses) == 0:
            raise ValueError(f"Invalid SignDict label or tensor shape: {path}")
        complete_frames = len(poses) // window_size * window_size
        if not complete_frames:
            skipped.append(path)
            continue
        latents = []
        for batch in batched(poses[:complete_frames].split(window_size), 64):
            z = model.encode(torch.stack(batch).to(device, torch.float32)).cpu()
            if not torch.isfinite(z).all():
                raise ValueError(f"Non-finite SignDict latent vectors: {path}")
            latents.append(z)
        # quantile averages the two middle values when the number of windows is even.
        vectors.append(torch.quantile(torch.cat(latents), 0.5, dim=0))
        rows.append((f"signdict:{path.stem}", "signdict", path.stem, 0, complete_frames - 1, label))

    if skipped:
        print(f"Skipped {len(skipped)} clips shorter than {window_size} frames (no complete window); first: {skipped[0]}")
    if not vectors:
        raise ValueError(f"No clips with a complete window of {window_size} frames.")
    z = torch.stack(vectors)
    data = pd.DataFrame(rows, columns=["sample_id", "source", "clip_id", "start_frame", "end_frame", "label"])
    return data.join(pd.DataFrame(z.numpy(), columns=[f"z{i}" for i in range(z.size(1))]))


@torch.inference_mode()
def _encode_mean_windows(clips, model, device, window_size):
    """Average encoded subwindows into one vector per padded large window."""
    model_window_size = model.shape[0]
    if window_size < model_window_size or window_size % model_window_size:
        raise ValueError(f"Export window size must be a positive multiple of {model_window_size} frames.")
    subwindows = window_size // model_window_size
    rows, vectors = [], []
    for batch in batched(_signdict_windows(clips, window_size), 16):
        windows, metadata = zip(*batch)
        inputs = torch.stack(windows).to(device, torch.float32)
        inputs = inputs.reshape(-1, model_window_size, 88, 3)
        latents = model.encode(inputs)
        if not torch.isfinite(latents).all():
            raise ValueError("SignDict latent vectors contain non-finite values")
        vectors.append(latents.reshape(len(batch), subwindows, -1).mean(dim=1).cpu())
        rows.extend(metadata)

    z = torch.cat(vectors)
    if not torch.isfinite(z).all():
        raise ValueError("Aggregated SignDict latent vectors contain non-finite values")
    data = pd.DataFrame(rows, columns=["sample_id", "source", "clip_id", "start_frame", "end_frame", "label"])
    return data.join(pd.DataFrame(z.numpy(), columns=[f"z{i}" for i in range(z.size(1))]))


def export_aggregated(
    data_dir=DATA_DIR.parent / "dictionary_tensors",
    output_dir=None,
    *,
    checkpoint_path=DEFAULT_CHECKPOINT,
    window_size=None,
):
    """Export clip medians, returning the CSV directory.

    By default, use all complete model-sized windows of each clip, discard the
    tail, and take their coordinatewise latent median. Clips shorter than one
    model window are skipped and reported. Explicit window_size selects the
    earlier fixed-length mean export, which pads its large windows.
    """
    checkpoint_path, checkpoint_dir = _export_paths(checkpoint_path, None)
    mode_dir = "median_per_clip" if window_size is None else f"mean_windows_{window_size}"
    output_dir = Path(output_dir) if output_dir is not None else checkpoint_dir / mode_dir
    model, checkpoint = load_model(checkpoint_path)
    splits = _signdict_splits(data_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"Checkpoint: {checkpoint_path}")
    mode = "Median per clip, complete windows only" if window_size is None else f"Mean per {window_size}-frame window, with padding"
    print(f"{mode} | {model.shape[0]} frames per model input | "
          f"Latent dimensions: {checkpoint['latent_dim']} | {device}")
    exports = {
        split: _encode_clip_medians(clips, model, device) if window_size is None
        else _encode_mean_windows(clips, model, device, window_size)
        for split, clips in splits.items()
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for split, data in exports.items():
        path = output_dir / f"signdict_{split}.csv"
        data.to_csv(path, index=False)
        print(f"{len(data)} vectors, {data.clip_id.nunique()} clips, {data.label.nunique()} glosses: {path}")
    return output_dir


def main():
    parser = argparse.ArgumentParser(description="Export one median latent vector per SignDict clip from complete model-sized windows, without padding.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="Checkpoint file or run directory (default: the selected 25-frame CNN run)")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR.parent / "dictionary_tensors", help="SignDict root containing train/ and test/")
    parser.add_argument("--output-dir", type=Path, help="CSV destination (default: median_per_clip/ inside the checkpoint directory)")
    parser.add_argument("--window-size", type=int, help="Optional legacy mode: mean per fixed large window WITH padding, instead of median per clip; must be a positive multiple of the model window size")
    args = parser.parse_args()
    if args.window_size is not None and args.window_size < 1:
        parser.error("--window-size must be at least 1.")
    export_aggregated(args.data_dir, args.output_dir, checkpoint_path=args.checkpoint, window_size=args.window_size)


if __name__ == "__main__":
    main()
