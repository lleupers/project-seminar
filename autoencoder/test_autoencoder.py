from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pandas as pd
import torch
from PIL import Image

from data_processing.dataset import pad_sequence
from .cnn_model import CNNPoseAutoencoder
from .dataset import WINDOW_SIZE, PoseDataset
from .evaluate import evaluate, load_model
from .cnn_train import train_cnn_autoencoder
from .export import _encode_signdict_clips, export_latents, export_signdict
from .model import LATENT_DIM, PoseAutoencoder
from .train import train_autoencoder


class AutoencoderTest(TestCase):
    def test_signdict_long_clips(self):
        """Export all frames, preserve bounds, and pad short tails for both models."""
        with TemporaryDirectory() as directory, patch("autoencoder.export.WINDOW_SIZE", 25):
            path = Path(directory) / "0_2636_2962.pt"
            # Cross the 64-window batch boundary and include a partial final window.
            poses = torch.randn(65 * 25 + 13, 88, 3)
            torch.save(poses, path)
            for model_class in (PoseAutoencoder, CNNPoseAutoencoder):
                with self.subTest(model=model_class.__name__), torch.inference_mode():
                    model = model_class(25, 4).eval()
                    df = _encode_signdict_clips([(path, "0")], model, "cpu")
                    self.assertEqual(len(df), 66)
                    self.assertTrue(df.sample_id.is_unique)
                    self.assertEqual(df.sample_id.iloc[0], f"signdict:{path.stem}#0")
                    self.assertEqual(df.start_frame.tolist(), list(range(0, len(poses), 25)))
                    self.assertEqual(df.end_frame.tolist(), [min(start + 24, len(poses) - 1) for start in range(0, len(poses), 25)])
                    self.assertEqual(df.label.tolist(), ["0"] * 66)
                    self.assertEqual(df.clip_id.unique().tolist(), [path.stem])
                    expected = model.encode(torch.stack([pad_sequence(poses[start:start + 25], 25) for start in range(0, len(poses), 25)]))
                    torch.testing.assert_close(torch.from_numpy(df.filter(regex=r"^z\d+$").to_numpy(copy=True)), expected)
                    for length in (1, 25, 138):
                        torch.save(poses[:length], path)
                        short = _encode_signdict_clips([(path, "0")], model, "cpu")
                        self.assertEqual(len(short), (length + 24) // 25)
                        self.assertEqual(short.end_frame.iloc[-1], length - 1)
                    torch.save(poses, path)

    def test_windows(self):
        """Check windowing, evaluation and both exports on temporary pose data."""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            poses = torch.randn(2 * WINDOW_SIZE + 1, 88, 3, dtype=torch.float16)
            for name in ("a.pt", "b.pt"):
                torch.save(poses, root / name)
            first, second = PoseDataset([root / "a.pt"])
            torch.testing.assert_close(first, poses[:WINDOW_SIZE].float())
            torch.testing.assert_close(second, poses[WINDOW_SIZE:2 * WINDOW_SIZE].float())

            out = root / "out"
            checkpoint = train_autoencoder(root, out, epochs=1)
            self.assertIn(f"mlp_latent_{LATENT_DIM}_", checkpoint.parent.name)
            out = checkpoint.parent
            (root / "test").mkdir()
            torch.save(poses, root / "test" / "sample.pt")
            evaluate(root, checkpoint_path=str(checkpoint))
            # A run directory must save GIFs inside itself, just like a .pt path.
            with patch("autoencoder.evaluate.animate") as animate:
                evaluate(root, checkpoint_path=str(out), split="Test")
                self.assertEqual(animate.call_count, 2)
                for call in animate.call_args_list:
                    self.assertEqual(call.args[2].parent, out)
            self.assertFalse(list(out.parent.glob("*.gif")))
            for suffix in ("", "_p90"):
                with Image.open(out / f"test_{LATENT_DIM}d{suffix}.gif") as animation:
                    self.assertEqual(animation.n_frames, WINDOW_SIZE)
                    self.assertEqual(animation.info["duration"], 40)
            export_latents(root, checkpoint_path=checkpoint)
            for split in ("train", "val", "test"):
                rows = (out / f"{split}_latents.csv").read_text().splitlines()
                self.assertEqual(len(rows), 3)
                self.assertNotEqual(rows[1].split(",")[0], rows[2].split(",")[0])
                self.assertEqual(len(rows[1].split(",")), LATENT_DIM + 2)

            signs = root / "signdict"
            clip_length = min(80, WINDOW_SIZE)
            (signs / "train").mkdir(parents=True)
            (signs / "test").mkdir()
            for name in ("Regen_10_1", "regen_10_2", "Sonne_3"):
                torch.save(poses[:clip_length], signs / "train" / f"{name}.pt")
            torch.save(poses[:clip_length], signs / "test" / "regen_10_4.pt")
            export_signdict(signs, checkpoint_path=checkpoint)
            train = pd.read_csv(out / "signdict_train.csv")
            test = pd.read_csv(out / "signdict_test.csv")
            self.assertEqual(sorted(train.label), ["REGEN", "REGEN", "SONNE"])
            self.assertEqual(test.label.tolist(), ["REGEN"])
            self.assertEqual(test.clip_id.tolist(), ["regen_10_4"])
            self.assertEqual(test.end_frame.tolist(), [clip_length - 1])
            self.assertTrue(set(train.sample_id).isdisjoint(test.sample_id))

            (root / "train").mkdir()
            for name in ("a.pt", "b.pt"):
                torch.save(poses, root / "train" / name)
            cnn_checkpoint = train_cnn_autoencoder(root, root / "out", epochs=1, latent_dim=8)
            self.assertIn("cnn_latent_8_", cnn_checkpoint.parent.name)
            cnn, metadata = load_model(str(cnn_checkpoint))
            self.assertEqual(metadata["model_type"], "cnn")
            self.assertEqual(cnn.encode(first).shape, (8,))
            export_signdict(signs, checkpoint_path=cnn_checkpoint.parent)
            self.assertFalse(list(cnn_checkpoint.parent.parent.glob("signdict_*.csv")))
            self.assertEqual(pd.read_csv(cnn_checkpoint.parent / "signdict_test.csv").filter(regex=r"^z\d+$").shape, (1, 8))
            second_checkpoint = train_cnn_autoencoder(root, root / "out", epochs=1, latent_dim=8)
            self.assertNotEqual(cnn_checkpoint.parent, second_checkpoint.parent)
            self.assertTrue(cnn_checkpoint.is_file())
