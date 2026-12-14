from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import pandas as pd
import torch
from PIL import Image

from .dataset import PoseDataset
from .evaluate import evaluate
from .export import export_latents, export_signdict
from .model import LATENT_DIM
from .train import train_autoencoder


class AutoencoderTest(TestCase):
    def test_windows(self):
        """Check windowing, evaluation and both exports on temporary pose data."""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            poses = torch.randn(451, 88, 3, dtype=torch.float16)
            for name in ("a.pt", "b.pt"):
                torch.save(poses, root / name)
            first, second = PoseDataset([root / "a.pt"])
            torch.testing.assert_close(first, poses[:225].float())
            torch.testing.assert_close(second, poses[225:450].float())

            out = root / "out"
            train_autoencoder(root, out, epochs=1)
            (root / "test").mkdir()
            torch.save(poses, root / "test" / "sample.pt")
            evaluate(root, out)
            for suffix in ("", "_p90"):
                with Image.open(out / f"test_{LATENT_DIM}d{suffix}.gif") as animation:
                    self.assertEqual(animation.n_frames, 225)
                    self.assertEqual(animation.info["duration"], 40)
            export_latents(root, out)
            for split in ("train", "val", "test"):
                rows = (out / f"{split}_latents.csv").read_text().splitlines()
                self.assertEqual(len(rows), 3)
                self.assertNotEqual(rows[1].split(",")[0], rows[2].split(",")[0])
                self.assertEqual(len(rows[1].split(",")), LATENT_DIM + 2)

            signs = root / "signdict"
            signs.mkdir()
            for name in ("Regen_1", "regen_2", "Sonne_3"):
                torch.save(poses[:80], signs / f"{name}.pt")
            export_signdict(signs, out)
            train = pd.read_csv(out / "signdict_train.csv")
            test = pd.read_csv(out / "signdict_test.csv")
            self.assertEqual(sorted(train.label), ["REGEN", "SONNE"])
            self.assertEqual(test.label.tolist(), ["REGEN"])
            self.assertEqual(test.end_frame.tolist(), [79])
            self.assertTrue(set(train.sample_id).isdisjoint(test.sample_id))
