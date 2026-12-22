"""Compare trained CNN checkpoints using 3D pose and velocity errors."""

import argparse
import csv
import json
import sys
from collections.abc import Iterable, Iterator, Sequence
from math import lcm
from pathlib import Path
from typing import TypedDict

import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autoencoder.cnn_model import CNNPoseAutoencoder
from autoencoder import cnn_model
from autoencoder.train import BASE_DIR, DATA_DIR

# video2pose.py concatenates mouth [0:40], arms [40:46], left hand
# [46:67], right hand [67:88]. Adapt these indices for a different data layout.
HAND_INDICES: list[int] = list(range(46, 88))
BODY_INDICES: list[int] = [i for i in range(88) if i not in HAND_INDICES]
METRIC_NAMES = ("MPJPE_total", "MPJPE_hands", "MPJPE_body", "Velocity_error")


class CheckpointConfig(TypedDict):
    """CNN checkpoint path and the architecture parameters used for training."""

    checkpoint_path: str | Path
    max_length: int
    latent_dim: int


def _cnn_architecture(checkpoint: dict, max_length: int, latent_dim: int) -> dict[str, int | str]:
    """Resolve CNN settings from metadata or a known historical architecture.

    Weights identify channels, kernel size and flattened size, but do not encode
    stride, padding or activation. Metadata takes priority. Older files support
    the original (64/128, kernel 5, stride 3, padding 2, ReLU) architecture and
    the current cnn_model settings, only when all relevant shapes match.
    Unknown or ambiguous settings require cnn_config metadata, never guessing.
    """
    state = checkpoint.get("model_state_dict", checkpoint)
    try:
        first, encoded, linear = (state[key] for key in (
            "encoder.0.weight", "encoder.2.weight", "encoder.5.weight",
        ))
        if first.ndim != 3 or encoded.ndim != 3 or linear.ndim != 2:
            raise ValueError("Invalid CNN weight dimensions.")
        inferred = {"first_channels": first.shape[0], "encoded_channels": encoded.shape[0],
                    "kernel_size": first.shape[2]}
        if (first.shape[1] != 264 or encoded.shape[1] != first.shape[0]
                or encoded.shape[2] != first.shape[2] or linear.shape[0] != latent_dim):
            raise ValueError("Inconsistent CNN channels, kernels or latent_dim.")
    except KeyError as error:
        raise ValueError(f"Missing CNN weight: {error}") from error

    def matches(config: dict) -> bool:
        if any(config.get(key) != value for key, value in inferred.items()):
            return False
        stride, padding = config.get("stride"), config.get("padding")
        if not isinstance(stride, int) or stride < 1 or not isinstance(padding, int) or padding < 0:
            return False
        length = max_length
        for _ in range(2):
            length = (length + 2 * padding - inferred["kernel_size"]) // stride + 1
        return length > 0 and length * inferred["encoded_channels"] == linear.shape[1]

    if "cnn_config" in checkpoint:
        config = checkpoint["cnn_config"]
        if not isinstance(config, dict) or not matches(config):
            raise ValueError("cnn_config metadata does not match the saved CNN weights.")
        return dict(config)
    profiles = [
        {"first_channels": 64, "encoded_channels": 128, "kernel_size": 5,
         "stride": 3, "padding": 2, "activation": "ReLU"},
        {"first_channels": cnn_model.FIRST_CHANNELS, "encoded_channels": cnn_model.ENCODED_CHANNELS,
         "kernel_size": cnn_model.KERNEL_SIZE, "stride": cnn_model.STRIDE,
         "padding": cnn_model.PADDING, "activation": cnn_model.ACTIVATION.__name__},
    ]
    candidates = []
    for profile in profiles:
        if matches(profile) and profile not in candidates:
            candidates.append(profile)
    if len(candidates) != 1:
        raise ValueError("CNN architecture is unknown or ambiguous. Supply cnn_config metadata "
                         "with first_channels, encoded_channels, kernel_size, stride, padding and activation.")
    return candidates[0]


class _CheckpointCNN(CNNPoseAutoencoder):
    """Use the existing CNN encode/decode methods with checkpoint-specific layers."""

    def __init__(self, max_length: int, latent_dim: int, config: dict[str, int | str]) -> None:
        torch.nn.Module.__init__(self)
        nn = torch.nn
        self.shape = (max_length, 88, 3)
        self.pose_channels = 264
        first, encoded, kernel, stride, padding = (
            int(config[key]) for key in ("first_channels", "encoded_channels", "kernel_size", "stride", "padding")
        )
        # These activations have no learned parameters or non-default arguments.
        activations = {name: getattr(nn, name) for name in ("ReLU", "GELU", "SiLU", "Tanh", "Sigmoid")}
        if config.get("activation") not in activations:
            raise ValueError(f"Unsupported checkpoint activation: {config.get('activation')}")
        activation = activations[config["activation"]]
        first_steps, first_output_padding = divmod(max_length + 2 * padding - kernel, stride)
        first_length = first_steps + 1
        encoded_steps, encoded_output_padding = divmod(first_length + 2 * padding - kernel, stride)
        encoded_length = encoded_steps + 1
        encoded_size = encoded * encoded_length
        self.encoder = nn.Sequential(
            nn.Conv1d(264, first, kernel, stride, padding), activation(),
            nn.Conv1d(first, encoded, kernel, stride, padding), activation(),
            nn.Flatten(start_dim=1), nn.Linear(encoded_size, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, encoded_size), activation(),
            nn.Unflatten(1, (encoded, encoded_length)),
            nn.ConvTranspose1d(encoded, first, kernel, stride, padding, output_padding=encoded_output_padding),
            activation(),
            nn.ConvTranspose1d(first, 264, kernel, stride, padding, output_padding=first_output_padding),
        )


def _restore_cnn(checkpoint: dict, max_length: int, latent_dim: int) -> tuple[CNNPoseAutoencoder, dict]:
    """Restore all weights strictly, without modifying cnn_model globals."""
    config = _cnn_architecture(checkpoint, max_length, latent_dim)
    with torch.device("meta"):
        model = _CheckpointCNN(max_length, latent_dim, config)
    try:
        model.load_state_dict(checkpoint.get("model_state_dict", checkpoint), assign=True)
    except RuntimeError as error:
        raise ValueError(f"CNN weights are incompatible with their architecture: {error}") from error
    return model.eval(), config


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    dataloader: Iterable[torch.Tensor | Sequence],
    device: str | torch.device,
    hand_indices: Sequence[int] = HAND_INDICES,
) -> dict[str, float]:
    """Measure reconstruction distances over all validation frames and landmarks.

    Args:
        model (torch.nn.Module): Reconstructs [batch, frames, 88, 3] tensors.
        dataloader (Iterable): Tensor batches, or sequences whose first item is
            the pose tensor (e.g. TensorDataset or PoseDataset with sources).
        device (str or torch.device): Device used for inference.
        hand_indices (Sequence[int]): Hand landmarks; body is their complement.

    Returns:
        dict[str, float]: MPJPE_total, MPJPE_hands, MPJPE_body, Velocity_error.
            Means are weighted by the number of landmark distances, including
            smaller final batches. Units follow the input coordinates; velocity
            uses displacement per frame, without FPS scaling. Single-frame
            batches contribute no velocity pairs; if none exist, return NaN.
            All frames/landmarks are included, including padding and zero points.

    Raises:
        ValueError: If indices, shapes or values are invalid, or data is empty.
    """
    hands = list(hand_indices)
    if (not hands or len(set(hands)) != len(hands)
            or any(not isinstance(i, int) or not 0 <= i < 88 for i in hands)):
        raise ValueError("hand_indices must contain unique integer indices in [0, 88).")
    body = [i for i in range(88) if i not in hands]
    if not body:
        raise ValueError("At least one body landmark must remain.")
    totals = dict.fromkeys(METRIC_NAMES, 0.0)
    counts = dict.fromkeys(METRIC_NAMES, 0)
    model.to(device)
    was_training = model.training
    model.eval()
    parameter = next(model.parameters(), None)
    dtype = parameter.dtype if parameter is not None else torch.float32
    try:
        for batch in dataloader:
            poses = batch if isinstance(batch, torch.Tensor) else batch[0]
            if (not isinstance(poses, torch.Tensor) or poses.ndim != 4
                    or poses.shape[-2:] != (88, 3)
                    or poses.shape[0] == 0 or poses.shape[1] == 0):
                raise ValueError("Expected nonempty pose batches shaped [batch, frames, 88, 3].")
            poses = poses.to(device=device, dtype=dtype)
            reconstructed = model(poses)
            if reconstructed.shape != poses.shape:
                raise ValueError("Reconstructed poses must have the same shape as the inputs.")
            if not (torch.isfinite(poses).all() and torch.isfinite(reconstructed).all()):
                raise ValueError("Input or reconstructed poses contain nonfinite coordinates.")
            # Compute distances in float32 even when inference uses float16.
            original, predicted = poses.float(), reconstructed.float()
            distances = torch.norm(predicted - original, dim=-1)
            velocity = torch.norm(
                (predicted[:, 1:] - predicted[:, :-1])
                - (original[:, 1:] - original[:, :-1]), dim=-1,
            )
            for name, values in zip(METRIC_NAMES, (
                distances, distances[..., hands], distances[..., body], velocity,
            )):
                totals[name] += values.sum(dtype=torch.float64).item()
                counts[name] += values.numel()
    finally:
        model.train(was_training)
    if not counts["MPJPE_total"]:
        raise ValueError("The validation dataloader contains no pose windows.")
    return {name: totals[name] / counts[name] if counts[name] else float("nan")
            for name in METRIC_NAMES}


def compare_checkpoints(
    checkpoint_configs: Sequence[CheckpointConfig],
    dataloader: Iterable[torch.Tensor | Sequence],
    device: str | torch.device,
    *,
    output_path: str | Path | None = None,
) -> list[dict[str, str | int | float]]:
    """Load CNN checkpoints and print comparable validation metrics.

    Args:
        checkpoint_configs (Sequence[CheckpointConfig]): Each entry contains
            checkpoint_path, max_length and latent_dim. Supports raw state dicts
            and training checkpoints containing model_state_dict.
        dataloader (Iterable): Reiterable validation batches, with shuffle=False
            and deterministic preprocessing. Every model sees the same windows;
            max_length must match their frame count. To compare window lengths,
            call separately with matching loaders (different evaluation windows).
        device (str or torch.device): Device used for inference.
        output_path (str or Path, optional): Save the table as .csv or .json.

    Returns:
        list[dict[str, str | int | float]]: Configuration and metrics per model.

    Raises:
        ValueError: If configs are empty or metadata/format is incompatible.
        TypeError: If dataloader is a one-shot iterator.
    """
    if not checkpoint_configs:
        raise ValueError("Provide at least one checkpoint configuration.")
    if isinstance(dataloader, Iterator):
        raise TypeError("Use a reiterable dataloader, not a one-shot iterator.")
    path = Path(output_path) if output_path is not None else None
    if path is not None and path.suffix.lower() not in (".csv", ".json"):
        raise ValueError("output_path must end in .csv or .json.")
    results: list[dict[str, str | int | float]] = []
    for config in checkpoint_configs:
        checkpoint = torch.load(config["checkpoint_path"], map_location="cpu", weights_only=True)
        for key in ("max_length", "latent_dim"):
            if key in checkpoint and checkpoint[key] != config[key]:
                raise ValueError(f"{key} does not match checkpoint metadata: {config['checkpoint_path']}")
        if checkpoint.get("model_type", "cnn") != "cnn":
            raise ValueError("compare_checkpoints requires CNN checkpoints.")
        model, architecture = _restore_cnn(checkpoint, config["max_length"], config["latent_dim"])
        metrics = evaluate_model(model, dataloader, device)
        results.append({"checkpoint_path": str(config["checkpoint_path"]),
                        "max_length": config["max_length"], "latent_dim": config["latent_dim"],
                        **architecture,
                        **metrics})
        del model

    _write_comparison(results, path)
    return results


def _write_comparison(results: list[dict[str, str | int | float]], path: Path | None) -> None:
    """Print metrics and optionally save their full checkpoint paths."""
    columns = list(results[0])
    rows = [[str(Path(str(row[key])).parent.name + "/" + Path(str(row[key])).name) if key == "checkpoint_path" else
             f"{row[key]:.6f}" if isinstance(row[key], float) else str(row[key])
             for key in columns] for row in results]
    widths = [max(len(key), *(len(row[i]) for row in rows)) for i, key in enumerate(columns)]
    print(" | ".join(key.ljust(width) for key, width in zip(columns, widths)))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(" | ".join(value.ljust(width) for value, width in zip(row, widths)))
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            if path.suffix.lower() == ".csv":
                writer = csv.DictWriter(handle, fieldnames=columns)
                writer.writeheader()
                writer.writerows(results)
            else:
                # JSON has no NaN literal; null denotes unavailable velocity.
                json.dump([{key: None if isinstance(value, float) and value != value else value
                            for key, value in row.items()} for row in results],
                          handle, indent=2, allow_nan=False)


class ValidationWindows(IterableDataset):
    """Stream checkpoint-sized windows over a shared, prevalidated frame range.

    Files and frame limits are fixed before inference. No padding or shuffling is
    applied; workers process disjoint files, just like the training PoseDataset.
    """

    def __init__(self, clips: Sequence[tuple[Path, int]], window_size: int) -> None:
        super().__init__()
        self.clips = clips
        self.window_size = window_size

    def __iter__(self) -> Iterator[torch.Tensor]:
        worker = get_worker_info()
        clips = self.clips if worker is None else self.clips[worker.id::worker.num_workers]
        for path, frames in clips:
            poses = torch.load(path, map_location="cpu", weights_only=True)
            for start in range(0, frames, self.window_size):
                yield poses[start:start + self.window_size].float()


def evaluate_checkpoints(
    checkpoint_paths: Sequence[str | Path] | None = None,
    data_dir: str | Path = DATA_DIR,
    *,
    split: str = "validation",
    device: str | torch.device | None = None,
    batch_size: int = 32,
    num_workers: int = 0,
    output_path: str | Path | None = None,
) -> list[dict[str, str | int | float]]:
    """Evaluate trained CNN runs using their saved architecture and file split.

    Args:
        checkpoint_paths (Sequence, optional): Checkpoint files or run folders.
            By default, discover CNN checkpoints under autoencoder/outputs.
        data_dir (str or Path): Pose root used during training.
        split (str): validation (saved val_files) or test (data_dir/test/*.pt).
        device (str or torch.device, optional): Defaults to CUDA if available.
        batch_size (int): Inference batch size.
        num_workers (int): DataLoader workers, with disjoint file sharding.
        output_path (str or Path, optional): CSV/JSON result path. Defaults to
            autoencoder/outputs/evaluation/<split>.csv. A JSON manifest alongside
            the table records the exact files and frame ranges used.

    Returns:
        list[dict[str, str | int | float]]: Checkpoint settings and metrics.

    Raises:
        ValueError: If metadata, file splits or tensor data are incompatible.
        FileNotFoundError: If checkpoints or pose files are missing.

    All models must have the same validation split, disjoint from every saved
    training split. For different window sizes, each recording is truncated to
    a multiple of their least common multiple, so every model sees exactly the
    same frames. Short clips and incomplete tails are excluded and reported.
    Velocity pairs are measured within model windows, as in evaluate_model.
    No global WINDOW_SIZE changes, training or synthetic data are involved.
    """
    split = split.lower()
    if split not in ("validation", "test"):
        raise ValueError("split must be validation or test.")
    if batch_size < 1 or num_workers < 0:
        raise ValueError("batch_size must be positive and num_workers nonnegative.")
    root = Path(data_dir).resolve()
    automatic = checkpoint_paths is None
    candidates = sorted((BASE_DIR / "outputs").rglob("autoencoder.pt")) if automatic else checkpoint_paths
    configs: list[CheckpointConfig] = []
    validation_files: set[Path] | None = None
    training_files: set[Path] = set()
    seen: set[Path] = set()
    for candidate in candidates:
        path = Path(candidate).resolve()
        path = path / "autoencoder.pt" if path.is_dir() else path
        if path in seen:
            continue
        seen.add(path)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        state = checkpoint.get("model_state_dict", {})
        model_type = checkpoint.get("model_type")
        if model_type is None and "encoder.0.weight" in state:
            model_type = "cnn" if state["encoder.0.weight"].ndim == 3 else "mlp"
        if model_type != "cnn":
            if automatic:
                continue
            raise ValueError(f"Not a CNN training checkpoint: {path}")
        for key in ("max_length", "latent_dim"):
            value = checkpoint.get(key)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"Missing or invalid {key} in {path}")
        try:
            # Validate every architecture before starting inference on any run.
            restored, _ = _restore_cnn(checkpoint, checkpoint["max_length"], checkpoint["latent_dim"])
            del restored
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
        if split == "validation":
            if not checkpoint.get("val_files") or not checkpoint.get("train_files"):
                raise ValueError(f"Validation requires saved val_files and train_files: {path}")
            current_files = {(root / p).resolve() for p in checkpoint["val_files"]}
            if validation_files is not None and current_files != validation_files:
                raise ValueError("Checkpoints have different validation splits; evaluate them separately.")
            validation_files = current_files
            training_files.update((root / p).resolve() for p in checkpoint["train_files"])
        configs.append({"checkpoint_path": path, "max_length": checkpoint["max_length"],
                        "latent_dim": checkpoint["latent_dim"]})
        del checkpoint, state
    if not configs:
        raise FileNotFoundError("No CNN checkpoints found under autoencoder/outputs; pass --checkpoint.")
    if split == "validation":
        files = sorted(validation_files or ())
        if training_files.intersection(files):
            raise ValueError("Validation files overlap a saved training split.")
    else:
        files = sorted((root / "test").glob("*.pt"))
    if not files:
        raise ValueError(f"No {split} pose files found under {root}.")
    common_length = lcm(*(config["max_length"] for config in configs))
    clips: list[tuple[Path, int]] = []
    discarded_frames = 0
    for path in files:
        poses = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(poses, torch.Tensor) or poses.ndim != 3 or poses.shape[1:] != (88, 3):
            raise ValueError(f"{path}: expected a tensor shaped [frames, 88, 3].")
        frames = len(poses) // common_length * common_length
        discarded_frames += len(poses) - frames
        if frames:
            clips.append((path, frames))
    if not clips:
        raise ValueError(f"No recordings contain {common_length} shared frames for these checkpoints.")
    total_frames = sum(frames for _, frames in clips)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    output = Path(output_path) if output_path is not None else BASE_DIR / "outputs" / "evaluation" / f"{split}.csv"
    if output.suffix.lower() not in (".csv", ".json"):
        raise ValueError("output_path must end in .csv or .json.")
    print(f"{split.capitalize()}: {len(configs)} CNN checkpoints | {len(clips)}/{len(files)} recordings | "
          f"{total_frames} shared frames | {device}")
    print(f"Excluded {discarded_frames} tail/short-clip frames; common frame multiple: {common_length}.")
    results: list[dict[str, str | int | float]] = []
    for config in configs:
        window_size = config["max_length"]
        print(f"Evaluating {config['checkpoint_path']} ({total_frames // window_size} windows)", flush=True)
        loader = DataLoader(ValidationWindows(clips, window_size), batch_size=batch_size,
                            num_workers=num_workers, pin_memory=torch.device(device).type == "cuda")
        results.extend(compare_checkpoints([config], loader, device))
    # Reuse the table/export writer for one complete, machine-readable result.
    _write_comparison(results, output)
    manifest = {
        "split": split, "data_dir": str(root), "device": str(device),
        "hand_indices": HAND_INDICES, "coordinate_units": "input coordinates",
        "velocity_units": "input coordinates per frame", "padding": False,
        "common_frame_multiple": common_length, "discarded_frames": discarded_frames,
        "files": [{"path": str(path), "start_frame": 0, "end_frame": frames - 1}
                  for path, frames in clips],
        "checkpoints": [{**{key: None if isinstance(value, float) and value != value else value
                            for key, value in row.items()},
                         "num_windows": total_frames // int(row["max_length"]),
                         "num_frames": total_frames} for row in results],
    }
    manifest_path = output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Results: {output}\nManifest: {manifest_path}")
    return results


def main() -> None:
    """Evaluate saved CNN runs on their real validation or test recordings."""
    parser = argparse.ArgumentParser(description="Compare trained CNN checkpoints on saved validation poses.")
    parser.add_argument("--checkpoint", type=Path, nargs="+", help="One or more .pt files or run directories; default: all CNN runs under autoencoder/outputs")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, help="Results directory; default: autoencoder/outputs/evaluation")
    parser.add_argument("--output", type=Path, help="Explicit .csv or .json result path")
    parser.add_argument("--split", type=str.lower, choices=("validation", "test"), default="validation")
    parser.add_argument("--device", help="Inference device, e.g. cpu or cuda:0; default: auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("--batch-size must be positive and --num-workers nonnegative.")
    if args.output and args.output_dir:
        parser.error("Use either --output or --output-dir.")
    output = args.output or (args.output_dir / f"{args.split}.csv" if args.output_dir else None)
    try:
        evaluate_checkpoints(args.checkpoint, args.data_dir, split=args.split, device=args.device,
                             batch_size=args.batch_size, num_workers=args.num_workers, output_path=output)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
