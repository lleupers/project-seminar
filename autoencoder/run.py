"""Zentraler Einstieg: Einstellungen anpassen, dann python -m autoencoder.run."""

import argparse
from pathlib import Path

# Diese Einstellungen für den gewünschten Versuch ändern.
MODEL = "cnn"                         # "mlp" oder "cnn" (für neues Training)
ACTION = "evaluate"                   # "train", "evaluate", "export", "knn", "mpjpe"
WINDOW_SIZE = 225                     # Frames pro Fenster für neues Training
LATENT_DIM = 512
EPOCHS = 300
CHECKPOINT = None                    # z. B. "autoencoder/outputs/.../autoencoder.pt"
SPLIT = "validation"                  # "validation" oder "test"

ROOT = Path(__file__).resolve().parents[1]
POSE_DIR = ROOT / "data_processing" / "poses" / "rwth"
SIGNDICT_DIR = ROOT / "data_processing" / "poses" / "dictionary_tensors"
OUTPUT_DIR = None                  # None: Ergebnisse neben dem Checkpoint


def main():
    parser = argparse.ArgumentParser(description="Pose-Autoencoder trainieren und auswerten.")
    parser.add_argument("--action", choices=("train", "evaluate", "export", "knn", "mpjpe"),
                        default=ACTION, help="Ablauf (Standard: ACTION aus run.py)")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT,
                        help="Checkpoint-Datei oder Trainingsordner (Standard: CHECKPOINT aus run.py)")
    args = parser.parse_args()

    if args.action == "train":
        if args.checkpoint is not None:
            parser.error("Neues Training verwendet keinen Checkpoint. CHECKPOINT auf None setzen und --checkpoint weglassen.")
        from .mlp import PoseAutoencoder
        from .cnn_model import CNNPoseAutoencoder
        from .train import train_autoencoder

        model_class = {"mlp": PoseAutoencoder, "cnn": CNNPoseAutoencoder}[MODEL]
        output = OUTPUT_DIR or ROOT / "autoencoder" / "outputs" / f"windows_{WINDOW_SIZE}" / MODEL
        checkpoint = train_autoencoder(POSE_DIR, output, EPOCHS, LATENT_DIM,
                                       model_class=model_class, window_size=WINDOW_SIZE)
        print(f"Diesen Pfad in CHECKPOINT eintragen: {checkpoint}")
        return

    if args.checkpoint is None:
        parser.error("Bitte --checkpoint angeben oder CHECKPOINT in run.py setzen.")
    if SPLIT not in ("validation", "test"):
        raise ValueError("SPLIT muss validation oder test sein.")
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
    elif args.action == "mpjpe":
        from .mpjpe_evaluate import evaluate_checkpoints
        output = Path(OUTPUT_DIR) / f"{SPLIT}.csv" if OUTPUT_DIR else None
        evaluate_checkpoints([checkpoint], POSE_DIR, split=SPLIT, output_path=output)


if __name__ == "__main__":
    main()
