import argparse
import csv
from itertools import batched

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
def export_latents(data_dir=DATA_DIR, output_dir=OUTPUT_DIR, *, model_class=PoseAutoencoder):
    """Write one latent vector per complete pose window to split-specific CSVs.

    Args:
        data_dir (Path): Root of the pose data, including the test directory.
        output_dir (Path): Directory containing the checkpoint and receiving the CSVs.
        model_class (type[torch.nn.Module]): Architecture matching the checkpoint.
    """
    model, checkpoint = load_model(output_dir, model_class=model_class)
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
    data_dir=DATA_DIR.parent / "dictionary_tensors" / "train",
    output_dir=OUTPUT_DIR,
    *,
    model_class=PoseAutoencoder,
):
    """Write one latent vector per SignDict clip to train and test CSVs.

    Args:
        data_dir (Path): Directory containing the SignDict pose tensors.
        output_dir (Path): Directory containing the checkpoint and receiving the CSVs.
        model_class (type[torch.nn.Module]): Architecture matching the checkpoint.

    Raises:
        ValueError: If clips are missing, have invalid labels or shapes, or
            produce nonfinite latent vectors.
    """
    clips = index_signdict_clips(data_dir)
    if not clips:
        raise ValueError(f"No SignDict files in {data_dir}")
    model, _ = load_model(output_dir, model_class=model_class)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    source = "signdict"
    rows, vectors = [], []
    for batch in batched(clips, 64):
        windows = []
        for path, label in batch:
            poses = torch.load(path, weights_only=True, map_location="cpu")
            if not label or poses.shape[1:] != (88, 3) or not 0 < len(poses) <= WINDOW_SIZE:
                raise ValueError(f"Invalid SignDict label or tensor shape: {path}")
            # Repeat boundary poses to fit the model's fixed input length.
            windows.append(pad_sequence(poses, WINDOW_SIZE))
            rows.append((f"{source}:{path.stem}", source, path.stem, 0, len(poses) - 1, label))
        vectors.append(model.encode(torch.stack(windows).to(device, torch.float32)).cpu())

    z = torch.cat(vectors)
    if not torch.isfinite(z).all():
        raise ValueError("SignDict latent vectors contain non-finite values")
    df = pd.DataFrame(rows, columns=["sample_id", "source", "clip_id", "start_frame", "end_frame", "label"])
    df = df.join(pd.DataFrame(z.numpy(), columns=[f"z{i}" for i in range(z.size(1))]))
    # Hold out one clip per repeated gloss so every exported label stays in training.
    repeated = df[df.label.duplicated(keep=False)]
    test = repeated.groupby("label").sample(n=1, random_state=42).index
    for split, data in [("train", df.drop(test)), ("test", df.loc[test])]:
        path = output_dir / f"signdict_{split}.csv"
        data.to_csv(path, index=False)
        print(f"{len(data)} clips, {data.label.nunique()} glosses: {path}")


def main():
    """Parse command-line arguments and export SignDict vectors."""
    parser = argparse.ArgumentParser(description="Export SignDict latent vectors.")
    parser.add_argument("--model", choices=("mlp", "cnn"), default="mlp", help="Autoencoder (default: mlp)")
    args = parser.parse_args()

    model_class, output_dir = {
        "mlp": (PoseAutoencoder, OUTPUT_DIR),
        "cnn": (CNNPoseAutoencoder, CNN_OUTPUT_DIR),
    }[args.model]
    export_signdict(output_dir=output_dir, model_class=model_class)


if __name__ == "__main__":
    main()
