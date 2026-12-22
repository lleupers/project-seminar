"""Configure the pose autoencoder here, then run python -m autoencoder.run."""

import argparse
from pathlib import Path

# Adjust these settings for each experiment.
MODEL = "cnn"                         # "mlp" or "cnn" for new training runs
ACTION = "evaluate"                   # "train", "evaluate", "export", "knn", "mpjpe"
WINDOW_SIZE = 225                     # Frames per training window
LATENT_DIM = 512
EPOCHS = 300
CHECKPOINT = None                     # Path to autoencoder.pt or its directory
SPLIT = "validation"                  # "validation" or "test"

ROOT = Path(__file__).resolve().parents[1]
POSE_DIR = ROOT / "data_processing" / "poses" / "rwth"
SIGNDICT_DIR = ROOT / "data_processing" / "poses" / "dictionary_tensors"
OUTPUT_DIR = None                     # Use the default directory for each action


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate pose autoencoders.")
    parser.add_argument("--action", choices=("train", "evaluate", "export", "knn"), # add "mpjpe" later
                        default=ACTION, help="Action to run (default: ACTION in run.py)")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT,
                        help="Checkpoint file or training directory (default: CHECKPOINT in run.py)")
    args = parser.parse_args()

    if args.action == "train":
        if args.checkpoint is not None:
            parser.error("Training starts from scratch. Set CHECKPOINT to None and omit --checkpoint.")
        from .mlp import PoseAutoencoder
        from .cnn_model import CNNPoseAutoencoder
        from .train import train_autoencoder

        model_class = {"mlp": PoseAutoencoder, "cnn": CNNPoseAutoencoder}[MODEL]
        output = OUTPUT_DIR or ROOT / "autoencoder" / "outputs" / f"windows_{WINDOW_SIZE}" / MODEL
        checkpoint = train_autoencoder(POSE_DIR, output, EPOCHS, LATENT_DIM,
                                       model_class=model_class, window_size=WINDOW_SIZE)
        print(f"Set CHECKPOINT in run.py to this path: {checkpoint}")
        return

    if args.checkpoint is None:
        parser.error("Provide --checkpoint or set CHECKPOINT in run.py.")
    if SPLIT not in ("validation", "test"):
        raise ValueError("SPLIT must be validation or test.")
    checkpoint = Path(args.checkpoint)
    checkpoint = checkpoint / "autoencoder.pt" if checkpoint.is_dir() else checkpoint

    if args.action == "evaluate":
        from .evaluate import evaluate
        evaluate(POSE_DIR, OUTPUT_DIR, checkpoint_path=checkpoint, split=SPLIT.capitalize())
    elif args.action == "export":
        from .export import export_signdict
        export_signdict(SIGNDICT_DIR, OUTPUT_DIR, checkpoint_path=checkpoint)
    elif args.action == "knn":
        from .load_checkpoint import load_checkpoint
        from k_nearest_neighbor.test_knn import evaluate_knn
        _, metadata = load_checkpoint(checkpoint)
        evaluate_knn(OUTPUT_DIR or checkpoint.parent, metadata["model_type"])
    # elif args.action == "mpjpe":
    #     from .mpjpe_evaluate import evaluate_checkpoints
    #     output = Path(OUTPUT_DIR) / f"{SPLIT}.csv" if OUTPUT_DIR else None
    #     evaluate_checkpoints([checkpoint], POSE_DIR, split=SPLIT, output_path=output)


if __name__ == "__main__":
    main()
