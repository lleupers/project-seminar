from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import pandas as pd
import torch

from data_processing.dataset import pad_sequence
from k_nearest_neighbor.kNN import KNN
from .cnn_model import CNNPoseAutoencoder
from .dataset import WINDOW_SIZE
from .export_aggregated import _encode_clip_medians, _encode_mean_windows, export_aggregated
from .model import PoseAutoencoder


class AggregatedExportTest(TestCase):
    @torch.inference_mode()
    def test_clip_median_ignores_tail_and_keeps_clips_separate(self):
        class WindowEncoder:
            shape = (25, 88, 3)

            def encode(self, poses):
                # Each complete window below has one constant value.
                return poses[:, :, 0, 0].mean(dim=1, keepdim=True)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            clips = []
            for name, values, tail in (("a", [0., 2., 100., 102.], 24), ("b", [4., 6., 80.], 1)):
                poses = torch.cat([torch.full((25, 88, 3), value) for value in values] + [torch.full((tail, 88, 3), 9999.)])
                path = root / f"{name}.pt"
                torch.save(poses, path)
                clips.append((path, "SAME_GLOSS"))
            short = root / "short.pt"
            torch.save(torch.ones(24, 88, 3), short)
            data = _encode_clip_medians(clips + [(short, "SHORT")], WindowEncoder(), "cpu")
            self.assertEqual(data.z0.tolist(), [51., 6.])
            self.assertEqual(data.clip_id.tolist(), ["a", "b"])
            self.assertEqual(data.end_frame.tolist(), [99, 74])
            self.assertTrue(data.sample_id.is_unique)
            with self.assertRaisesRegex(ValueError, "No clips with a complete window"):
                _encode_clip_medians([(short, "SHORT")], WindowEncoder(), "cpu")

    @torch.inference_mode()
    def test_clip_median_matches_both_autoencoders(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "regen.pt"
            for model_class in (PoseAutoencoder, CNNPoseAutoencoder):
                model = model_class(25, 4).eval()
                for length in (25, 50, 138, 225, 65 * 25 + 13):
                    with self.subTest(model=model_class.__name__, length=length):
                        poses = torch.randn(length, 88, 3)
                        torch.save(poses, path)
                        complete = poses[:length // 25 * 25]
                        expected = torch.quantile(model.encode(complete.reshape(-1, 25, 88, 3)), 0.5, dim=0)
                        data = _encode_clip_medians([(path, "REGEN")], model, "cpu")
                        self.assertEqual(len(data), 1)
                        torch.testing.assert_close(torch.from_numpy(data.filter(regex=r"^z\d+$").to_numpy(copy=True))[0], expected)

    @torch.inference_mode()
    def test_mean_of_encoded_subwindows(self):
        """Preserve all clip frames and average model outputs, including padded tails."""
        with TemporaryDirectory() as directory:
            path = Path(directory) / "regen_1.pt"
            for model_class in (PoseAutoencoder, CNNPoseAutoencoder):
                model = model_class(25, 4).eval()
                for length in (1, 25, 138, 225, 250, 16 * 225 + 1):
                    with self.subTest(model=model_class.__name__, length=length):
                        poses = torch.randn(length, 88, 3)
                        torch.save(poses, path)
                        data = _encode_mean_windows([(path, "REGEN")], model, "cpu", 225)
                        expected = []
                        for start in range(0, length, 225):
                            window = pad_sequence(poses[start:start + 225], 225)
                            # Separate forwards make grouping mistakes visible in the batched exporter.
                            expected.append(torch.stack([model.encode(part) for part in window.split(25)]).mean(dim=0))
                        torch.testing.assert_close(torch.from_numpy(data.filter(regex=r"^z\d+$").to_numpy(copy=True)), torch.stack(expected))
                        self.assertTrue(data.sample_id.is_unique)
                        self.assertEqual(data.start_frame.tolist(), list(range(0, length, 225)))
                        self.assertEqual(data.end_frame.tolist(), [min(start + 224, length - 1) for start in range(0, length, 225)])
                        self.assertEqual(data.label.tolist(), ["REGEN"] * len(data))
                with self.assertRaisesRegex(ValueError, "multiple of 25"):
                    _encode_mean_windows([(path, "REGEN")], model, "cpu", 224)

    def test_export_and_knn(self):
        """Write compatible split CSVs into a separate directory and load them in kNN."""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ("train", "test"):
                (root / split).mkdir()
            torch.save(torch.randn(250, 88, 3), root / "train" / "regen_1.pt")
            torch.save(torch.randn(138, 88, 3), root / "test" / "regen_2.pt")
            for model_type, model_class in (("mlp", PoseAutoencoder), ("cnn", CNNPoseAutoencoder)):
                with self.subTest(model=model_type):
                    run_dir = root / model_type
                    run_dir.mkdir()
                    model = model_class(WINDOW_SIZE, 4)
                    torch.save({"model_state_dict": model.state_dict(), "model_type": model_type,
                                "max_length": WINDOW_SIZE, "latent_dim": 4}, run_dir / "autoencoder.pt")
                    # Preserve existing exports of individual short windows.
                    original = run_dir / "signdict_train.csv"
                    original.write_text("existing export", encoding="utf-8")
                    size = 9 * WINDOW_SIZE
                    out = export_aggregated(root, checkpoint_path=run_dir, window_size=size)
                    self.assertEqual(out, run_dir / f"mean_windows_{size}")
                    self.assertEqual(original.read_text(encoding="utf-8"), "existing export")
                    train = pd.read_csv(out / "signdict_train.csv")
                    test = pd.read_csv(out / "signdict_test.csv")
                    self.assertTrue(set(train.sample_id).isdisjoint(test.sample_id))
                    self.assertEqual(len(train), (250 + size - 1) // size)
                    self.assertEqual(len(test), (138 + size - 1) // size)
                    knn = KNN()
                    knn.train(out / "signdict_train.csv")
                    vectors, _, _, _ = knn._read_latents(out / "signdict_test.csv")
                    predictions, _, _ = knn.predict(vectors)
                    self.assertEqual(predictions.tolist(), ["REGEN"] * len(test))
                    explicit = root / f"custom_{model_type}"
                    self.assertEqual(export_aggregated(root, explicit, checkpoint_path=run_dir / "autoencoder.pt", window_size=size), explicit)
                    median_dir = export_aggregated(root, checkpoint_path=run_dir)
                    self.assertEqual(median_dir, run_dir / "median_per_clip")
                    median_train = pd.read_csv(median_dir / "signdict_train.csv")
                    self.assertEqual(len(median_train), 1)
                    self.assertEqual(median_train.end_frame.iloc[0], 250 // WINDOW_SIZE * WINDOW_SIZE - 1)
                    knn.train(median_dir / "signdict_train.csv")
                    vectors, _, _, _ = knn._read_latents(median_dir / "signdict_test.csv")
                    self.assertEqual(knn.predict(vectors)[0].tolist(), ["REGEN"])
            # Shared split validation must reject clips duplicated across train and test.
            torch.save(torch.randn(25, 88, 3), root / "test" / "regen_1.pt")
            with self.assertRaisesRegex(ValueError, "both train and test"):
                export_aggregated(root, checkpoint_path=run_dir, window_size=size)
