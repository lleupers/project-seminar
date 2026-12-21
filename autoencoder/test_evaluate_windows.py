"""Regression checks for visual evaluation across checkpoint window sizes."""

import io
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
from PIL import Image

from .cnn_model import CNNPoseAutoencoder
from .dataset import PoseDataset
from .evaluate import evaluate, load_model


class EvaluationWindowsTest(TestCase):
    def test_checkpoint_window_sizes_preserve_metrics_and_gifs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for frames, count in ((50, 12), (225, 2)):
                with self.subTest(frames=frames):
                    run = root / str(frames)
                    run.mkdir()
                    poses = torch.randn(count * frames + 1, 88, 3)
                    torch.save(poses, root / "validation.pt")
                    model = CNNPoseAutoencoder(frames, 4).eval()
                    checkpoint = run / "autoencoder.pt"
                    torch.save({"model_state_dict": model.state_dict(), "model_type": "cnn",
                                "max_length": frames, "latent_dim": 4, "epoch": 1,
                                "val_files": ["validation.pt"]}, checkpoint)
                    with patch("autoencoder.evaluate.WINDOW_SIZE", 999), patch("autoencoder.dataset.WINDOW_SIZE", 999):
                        # Export callers keep their original mismatch check.
                        with self.assertRaises(ValueError):
                            load_model(checkpoint)
                        with redirect_stdout(io.StringIO()) as output:
                            evaluate(root, checkpoint_path=checkpoint, split="Validation")
                    self.assertIn(f"Frames per window: {frames}", output.getvalue())
                    self.assertIn(f"Validation ({count} windows)", output.getvalue())
                    if count == 12:
                        self.assertNotIn("N/A", output.getvalue())
                    for suffix in ("", "_p90"):
                        with Image.open(run / f"validation_4d{suffix}.gif") as gif:
                            self.assertEqual(gif.n_frames, frames)

    def test_explicit_dataset_windows_keep_source_offsets(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "poses.pt"
            torch.save(torch.randn(101, 88, 3), path)
            windows = list(PoseDataset([path], with_source=True, window_size=50))
            self.assertEqual([start for _, _, start in windows], [0, 50])
            self.assertTrue(all(window.shape == (50, 88, 3) for window, _, _ in windows))
            with self.assertRaises(ValueError):
                PoseDataset([path], window_size=0)
