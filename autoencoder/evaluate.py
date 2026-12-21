import argparse
from math import ceil
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .dataset import FPS, WINDOW_SIZE, PoseDataset
from .model import PoseAutoencoder
from .train import DATA_DIR, OUTPUT_DIR

# Indices within each region follow the landmark order from video2pose.py.
LIPS = [
    [7, 20, 6, 5, 4, 0, 22, 23, 24, 38, 25, 35, 33, 37, 30, 3, 12, 19, 15, 17, 7],
    [8, 16, 14, 18, 13, 2, 31, 36, 32, 34, 26, 39, 27, 28, 29, 1, 11, 10, 9, 21, 8],
]
HAND = [[0, 5, 9, 13, 17, 0], [0, 1, 2, 3, 4], *[list(range(i, i + 4)) for i in (5, 9, 13, 17)]]
REGIONS = {
    "Mouth": (slice(0, 40), LIPS),
    "Upper body": (slice(40, 46), [[4, 2, 0, 1, 3, 5]]),
    "Left hand": (slice(46, 67), HAND),
    "Right hand": (slice(67, 88), HAND),
}
ORIGINAL_COLOR = "#1766ad"
MODEL_COLOR = "#c54d15"


def load_model(output_dir=OUTPUT_DIR, *, model_class=None, check_window_size=True):
    """Restore a checkpoint and put the model in evaluation mode on the CPU.

    Args:
        output_dir (str or Path): Checkpoint file or directory containing autoencoder.pt.
        model_class (type[torch.nn.Module], optional): Override the detected architecture.
        check_window_size (bool): Require global WINDOW_SIZE for existing export
            callers. Evaluation disables this and uses checkpoint-sized windows.

    Returns:
        tuple[torch.nn.Module, dict]: The restored model and its checkpoint.

    Raises:
        ValueError: If window checking is enabled and lengths differ, or the
            saved CNN architecture cannot be restored.
    """
    from .cnn_model import CNNPoseAutoencoder

    path = Path(output_dir)
    if path.is_dir():
        path = path / "autoencoder.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if model_class is None:
        # Older checkpoints have no model_type; their first layer distinguishes them.
        model_type = checkpoint.get("model_type")
        if model_type is None:
            model_type = "cnn" if checkpoint["model_state_dict"]["encoder.0.weight"].ndim == 3 else "mlp"
        model_class = {"mlp": PoseAutoencoder, "cnn": CNNPoseAutoencoder}[model_type]
    if check_window_size and checkpoint["max_length"] != WINDOW_SIZE:
        raise ValueError(f"Checkpoint window size does not match {WINDOW_SIZE} frames.")
    if model_class is CNNPoseAutoencoder:
        from .mpjpe_evaluate import _restore_cnn

        model, _ = _restore_cnn(checkpoint, checkpoint["max_length"], checkpoint["latent_dim"])
        return model, checkpoint
    # Allocate parameters from the checkpoint directly.
    with torch.device("meta"):
        model = model_class(checkpoint["max_length"], checkpoint["latent_dim"])
    model.load_state_dict(checkpoint["model_state_dict"], assign=True)
    return model.eval(), checkpoint


def animate(original, decoded, path, example):
    """Save original and reconstructed XY landmarks as a looping GIF.

    Args:
        original (torch.Tensor): Original poses shaped [frames, 88, 3].
        decoded (torch.Tensor): Reconstructed poses with the same shape.
        path (str or Path): Destination for the GIF.
        example (str): Caption shown next to each frame's timestamp.
    """
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.load_default(size=17)
    xy = torch.stack((original, decoded))[..., :2]
    # Use one scale per region across both windows so their motion is comparable.
    scales = [96 / max(0.1, xy[:, :, region].abs().max().item()) for region, _ in REGIONS.values()]

    def frames():
        """Render the animation one frame at a time.

        Yields:
            PIL.Image.Image: One image comparing the original and reconstruction.
        """
        for t in range(len(original)):
            image = Image.new("RGB", (960, 550), "white")
            draw = ImageDraw.Draw(image)
            for row, (title, color) in enumerate([("Original", ORIGINAL_COLOR), ("Reconstruction", MODEL_COLOR)]):
                y = 270 * row
                draw.text((16, y + 5), f"{title}  ·  {example}  ·  {t / FPS:.2f} s", color, font)
                for col, (name, (region, paths)) in enumerate(REGIONS.items()):
                    x = 120 + 240 * col
                    draw.text((x, y + 35), name, "#283747", font, anchor="mm")
                    points = (xy[row, t, region] * scales[col]).tolist()
                    points = [(x + u, y + 155 + v) for u, v in points]
                    for line in paths:
                        draw.line([points[i] for i in line], color, 2)
                    for u, v in points:
                        draw.ellipse((u - 3, v - 3, u + 3, v + 3), color)
            yield image.convert("P", palette=Image.Palette.ADAPTIVE, colors=64)

    images = frames()
    next(images).save(path, save_all=True, append_images=images, duration=1000 // FPS, loop=0)


@torch.no_grad()
def evaluate(data_dir=DATA_DIR, output_dir=None, *, checkpoint_path=None, model_class=None, split=None):
    """Report reconstruction MSE and trustworthiness, and save example GIFs.

    Args:
        data_dir (str or Path): Root of the pose data.
        output_dir (str or Path): Destination for GIFs; defaults to the checkpoint directory.
        checkpoint_path (str or Path, optional): Checkpoint file or its run directory.
        model_class (type[torch.nn.Module]): Architecture that matches the checkpoint.
        split (str, optional): Validation or Test. Defaults to both.

    Raises:
        KeyError: If the split name is unknown.
        ValueError: If a split has no complete checkpoint-sized windows or
            produces nonfinite results.
    """
    from sklearn.manifold import trustworthiness

    data_dir = Path(data_dir)
    checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else Path(output_dir or OUTPUT_DIR) / "autoencoder.pt"
    if checkpoint_path.is_dir():
        checkpoint_path = checkpoint_path / "autoencoder.pt"
    output_dir = Path(output_dir) if output_dir is not None else checkpoint_path.parent
    model, checkpoint = load_model(checkpoint_path, model_class=model_class, check_window_size=False)
    window_size = checkpoint["max_length"]
    output_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"Epoch {checkpoint['epoch']} | Frames per window: {window_size} | "
          f"Latent dimensions: {checkpoint['latent_dim']} | {device}")
    splits = {
        "Validation": [data_dir / p for p in checkpoint["val_files"]],
        "Test": sorted((data_dir / "test").glob("*.pt")),
    }
    selected_splits = splits.items() if split is None else [(split, splits[split])]
    n_neighbors = 5
    for split_name, files in selected_splits:
        batches = DataLoader(PoseDataset(files, with_source=True, window_size=window_size), batch_size=32)
        originals, latents, errors = [], [], []
        for poses, paths, starts in batches:
            inputs = poses.to(device)
            z = model.encode(inputs)
            mse = (model.decode(z) - inputs).square().mean(dim=(1, 2, 3))
            invalid = ~(mse.isfinite() & z.isfinite().all(dim=1))
            if invalid.any():
                index = invalid.nonzero()[0].item()
                raise ValueError(f"{split_name}: Non-finite values for {paths[index]} at start frame {starts[index]}.")

            originals.append(poses)
            latents.append(z.cpu())
            errors.append(mse.cpu())

        if not errors:
            raise ValueError(f"{split_name}: No complete windows of {window_size} frames.")

        mse = torch.cat(errors)
        poses = torch.cat(originals)
        count = len(mse)
        neighborhood_score = "N/A (requires at least 11 windows)"
        if count > 2 * n_neighbors:
            score = trustworthiness(
                poses.flatten(start_dim=1).numpy(), torch.cat(latents).numpy(), n_neighbors=n_neighbors,
            )
            neighborhood_score = f"{score:.4f}"
        print(f"{split_name} ({count} windows) | Reconstruction MSE {mse.mean():.6f} | "
              f"Trustworthiness (k={n_neighbors}) {neighborhood_score}")

        stem = f"{split_name.lower()}_{checkpoint['latent_dim']}d"
        ordered = mse.argsort(stable=True)
        last = count - 1
        examples = [(ordered[last // 2].item(), "Median", stem)]
        if last:
            examples.append((ordered[ceil(0.9 * last)].item(), "P90", f"{stem}_p90"))
        for index, label, name in examples:
            original = poses[index]
            decoded = model(original.unsqueeze(0).to(device))[0].cpu()
            path = output_dir / f"{name}.gif"
            animate(original, decoded, path, f"{split_name} · {label} · MSE {mse[index]:.4f}")
            print(path)


def main():
    """Parse command-line arguments and evaluate the selected autoencoder."""
    from .cnn_model import CNNPoseAutoencoder
    from .cnn_train import CNN_OUTPUT_DIR

    parser = argparse.ArgumentParser(description="Evaluate a pose autoencoder.")
    parser.add_argument("--model", choices=("mlp", "cnn"), help="Override the architecture detected from the checkpoint")
    parser.add_argument("--checkpoint", type=Path, help="Path to the autoencoder .pt file or its run directory")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, help="Results directory (default: next to checkpoint); without --checkpoint also the checkpoint directory")
    parser.add_argument("--split", type=str.capitalize, choices=("Validation", "Test"))
    args = parser.parse_args()
    model_class, default_output_dir = {
        "mlp": (PoseAutoencoder, OUTPUT_DIR),
        "cnn": (CNNPoseAutoencoder, CNN_OUTPUT_DIR),
    }[args.model or "mlp"]
    evaluate(args.data_dir, args.output_dir if args.checkpoint else args.output_dir or default_output_dir,
             checkpoint_path=args.checkpoint, model_class=model_class if args.model else None, split=args.split)


if __name__ == "__main__":
    main()
