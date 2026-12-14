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


def load_model(output_dir=OUTPUT_DIR, *, model_class=PoseAutoencoder):
    """Restore a checkpoint and put the model in evaluation mode on the CPU.

    Args:
        output_dir (Path): Directory containing autoencoder.pt.
        model_class (type[torch.nn.Module]): Architecture that matches the checkpoint.

    Returns:
        tuple[torch.nn.Module, dict]: The restored model and its checkpoint.

    Raises:
        ValueError: If the checkpoint window length differs from WINDOW_SIZE.
    """
    checkpoint = torch.load(output_dir / "autoencoder.pt", map_location="cpu", weights_only=True)
    if checkpoint["max_length"] != WINDOW_SIZE:
        raise ValueError(f"Checkpoint window size does not match {WINDOW_SIZE} frames.")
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
def evaluate(data_dir=DATA_DIR, output_dir=OUTPUT_DIR, *, model_class=PoseAutoencoder, split=None):
    """Report reconstruction MSE and trustworthiness, and save example GIFs.

    Args:
        data_dir (str or Path): Root of the pose data.
        output_dir (str or Path): Directory containing the checkpoint and receiving GIFs.
        model_class (type[torch.nn.Module]): Architecture that matches the checkpoint.
        split (str, optional): Validation or Test. Defaults to both.

    Raises:
        KeyError: If the split name is unknown.
        ValueError: If the checkpoint window length is incompatible or a split
            has no complete windows or produces nonfinite results.
    """
    from sklearn.manifold import trustworthiness

    data_dir, output_dir = Path(data_dir), Path(output_dir)
    model, checkpoint = load_model(output_dir, model_class=model_class)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"Epoch {checkpoint['epoch']} | Latent dimensions: {checkpoint['latent_dim']} | {device}")
    splits = {
        "Validation": [data_dir / p for p in checkpoint["val_files"]],
        "Test": sorted((data_dir / "test").glob("*.pt")),
    }
    selected_splits = splits.items() if split is None else [(split, splits[split])]
    n_neighbors = 5
    for split_name, files in selected_splits:
        batches = DataLoader(PoseDataset(files, with_source=True), batch_size=32)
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
            raise ValueError(f"{split_name}: No complete windows of {WINDOW_SIZE} frames.")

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
    parser.add_argument("--model", choices=("mlp", "cnn"), default="mlp")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, help="Directory containing autoencoder.pt and receiving the evaluation results")
    parser.add_argument("--split", type=str.capitalize, choices=("Validation", "Test"))
    args = parser.parse_args()
    model_class, default_output_dir = {
        "mlp": (PoseAutoencoder, OUTPUT_DIR),
        "cnn": (CNNPoseAutoencoder, CNN_OUTPUT_DIR),
    }[args.model]
    evaluate(args.data_dir, args.output_dir or default_output_dir, model_class=model_class, split=args.split)


if __name__ == "__main__":
    main()
