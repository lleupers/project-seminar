"""Checks for MPJPE evaluation, checkpoint architectures and real-data loading."""

import csv
import io
import json
import math
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

from .cnn_model import CNNPoseAutoencoder
from . import cnn_model
from .mpjpe_evaluate import ValidationWindows, _restore_cnn, compare_checkpoints, evaluate_checkpoints, evaluate_model
from .train import train_autoencoder


class OffsetModel(torch.nn.Module):
    """Produce known spatial and temporal errors without trainable parameters."""

    def forward(self, poses):
        assert not torch.is_grad_enabled()
        assert not self.training
        output = poses.clone()
        output[:, :, :46, 0] += 3
        output[:, :, 46:, 1] += 4 * torch.arange(poses.shape[1], device=poses.device)[None, :, None]
        return output


class EvaluationMetricsTest(TestCase):
    def test_historical_and_current_architectures_reconstruct_identically(self):
        profiles = (
            {"FIRST_CHANNELS": 64, "ENCODED_CHANNELS": 128, "KERNEL_SIZE": 5,
             "STRIDE": 3, "PADDING": 2, "ACTIVATION": torch.nn.ReLU},
            {"FIRST_CHANNELS": cnn_model.FIRST_CHANNELS, "ENCODED_CHANNELS": cnn_model.ENCODED_CHANNELS,
             "KERNEL_SIZE": cnn_model.KERNEL_SIZE, "STRIDE": cnn_model.STRIDE,
             "PADDING": cnn_model.PADDING, "ACTIVATION": cnn_model.ACTIVATION},
        )
        for profile in profiles:
            for frames in (25, 125, 225):
                with self.subTest(profile=profile, frames=frames):
                    with patch.multiple(cnn_model, **profile):
                        original = CNNPoseAutoencoder(frames, 4).eval()
                    checkpoint = {"model_state_dict": original.state_dict()}
                    restored, config = _restore_cnn(checkpoint, frames, 4)
                    self.assertEqual(config["stride"], profile["STRIDE"])
                    self.assertEqual(config["padding"], profile["PADDING"])
                    poses = torch.randn(2, frames, 88, 3)
                    with torch.no_grad():
                        torch.testing.assert_close(restored(poses), original(poses), rtol=0, atol=0)

    def test_explicit_metadata_supports_custom_architectures(self):
        config = {"first_channels": 12, "encoded_channels": 8, "kernel_size": 3,
                  "stride": 2, "padding": 1, "activation": "Tanh"}
        with patch.multiple(cnn_model, FIRST_CHANNELS=12, ENCODED_CHANNELS=8,
                            KERNEL_SIZE=3, STRIDE=2, PADDING=1, ACTIVATION=torch.nn.Tanh):
            original = CNNPoseAutoencoder(25, 4).eval()
        checkpoint = {"model_state_dict": original.state_dict(), "cnn_config": config}
        restored, _ = _restore_cnn(checkpoint, 25, 4)
        poses = torch.randn(2, 25, 88, 3)
        with torch.no_grad():
            torch.testing.assert_close(restored(poses), original(poses), rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "unknown or ambiguous"):
            _restore_cnn({"model_state_dict": original.state_dict()}, 25, 4)
        with self.assertRaisesRegex(ValueError, "does not match"):
            _restore_cnn({**checkpoint, "cnn_config": {**config, "stride": 7}}, 25, 4)

    def test_training_saves_architecture_metadata(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("a", "b"):
                torch.save(torch.randn(16, 88, 3), root / f"{name}.pt")
            with patch("autoencoder.train.WINDOW_SIZE", 8), patch("autoencoder.dataset.WINDOW_SIZE", 8), redirect_stdout(io.StringIO()):
                path = train_autoencoder(root, root / "out", epochs=1, latent_dim=4,
                                         model_class=CNNPoseAutoencoder)
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            expected = {"first_channels": cnn_model.FIRST_CHANNELS, "encoded_channels": cnn_model.ENCODED_CHANNELS,
                        "kernel_size": cnn_model.KERNEL_SIZE, "stride": cnn_model.STRIDE,
                        "padding": cnn_model.PADDING, "activation": cnn_model.ACTIVATION.__name__}
            self.assertEqual(checkpoint["cnn_config"], expected)
            with patch.multiple(cnn_model, FIRST_CHANNELS=7, KERNEL_SIZE=7, STRIDE=7):
                restored, actual = _restore_cnn(checkpoint, 8, 4)
            self.assertEqual(actual, expected)
            self.assertEqual(restored(torch.zeros(1, 8, 88, 3)).shape, (1, 8, 88, 3))

    def test_pipeline_uses_saved_windows_and_identical_frames(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            torch.save(torch.randn(17, 88, 3), root / "validation.pt")
            torch.save(torch.zeros(3, 88, 3), root / "short.pt")
            paths = []
            for frames in (4, 8):
                path = root / str(frames) / "autoencoder.pt"
                path.parent.mkdir()
                model = CNNPoseAutoencoder(frames, 2)
                torch.save({"model_state_dict": model.state_dict(), "max_length": frames,
                            "latent_dim": 2, "val_files": ["validation.pt", "short.pt"],
                            "train_files": ["training.pt"]}, path)
                paths.append(path.parent)
            with redirect_stdout(io.StringIO()):
                rows = evaluate_checkpoints(paths, root, device="cpu", batch_size=3,
                                            output_path=root / "metrics.json")
            self.assertEqual([row["max_length"] for row in rows], [4, 8])
            manifest = json.loads((root / "metrics.manifest.json").read_text())
            self.assertEqual(manifest["discarded_frames"], 4)
            self.assertEqual([row["num_frames"] for row in manifest["checkpoints"]], [16, 16])
            self.assertEqual([row["num_windows"] for row in manifest["checkpoints"]], [4, 2])
            self.assertEqual(len(manifest["files"]), 1)
            # Test split uses real test files rather than checkpoint validation files.
            (root / "test").mkdir()
            torch.save(torch.zeros(8, 88, 3), root / "test" / "test.pt")
            with redirect_stdout(io.StringIO()):
                evaluate_checkpoints(paths, root, split="test", device="cpu",
                                     output_path=root / "test.csv")
            test_manifest = json.loads((root / "test.manifest.json").read_text())
            self.assertEqual(test_manifest["split"], "test")
            self.assertEqual(test_manifest["files"][0]["end_frame"], 7)
            # Workers must yield each file's windows exactly once.
            clips = [(root / "validation.pt", 16), (root / "test" / "test.pt", 8)]
            sharded = list(DataLoader(ValidationWindows(clips, 4), batch_size=None, num_workers=2))
            self.assertEqual(len(sharded), 6)

    def test_pipeline_rejects_split_mismatch_and_training_overlap(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            model = CNNPoseAutoencoder(4, 2)
            payload = {"model_state_dict": model.state_dict(), "max_length": 4,
                       "latent_dim": 2, "val_files": ["val.pt"], "train_files": ["train.pt"]}
            first, second = root / "first.pt", root / "second.pt"
            torch.save(payload, first)
            torch.save({**payload, "val_files": ["other.pt"]}, second)
            with self.assertRaisesRegex(ValueError, "different validation splits"):
                evaluate_checkpoints([first, second], root)
            torch.save({**payload, "train_files": ["val.pt"]}, second)
            with self.assertRaisesRegex(ValueError, "overlap"):
                evaluate_checkpoints([first, second], root)

    def test_known_region_and_velocity_errors(self):
        model = OffsetModel().train()
        metrics = evaluate_model(model, [torch.zeros(2, 3, 88, 3)], "cpu")
        self.assertAlmostEqual(metrics["MPJPE_body"], 3)
        self.assertAlmostEqual(metrics["MPJPE_hands"], 4)
        self.assertAlmostEqual(metrics["MPJPE_total"], (46 * 3 + 42 * 4) / 88)
        self.assertAlmostEqual(metrics["Velocity_error"], 42 * 4 / 88)
        self.assertTrue(model.training)
        swapped = evaluate_model(model, [torch.zeros(1, 3, 88, 3)], "cpu", list(range(46)))
        self.assertEqual(swapped["MPJPE_hands"], 3)
        self.assertEqual(swapped["MPJPE_body"], 4)

    def test_weighting_and_single_frame_windows(self):
        poses = torch.zeros(3, 2, 88, 3)
        poses[0, :, :, 0] = 3
        loader = DataLoader(TensorDataset(poses), batch_size=2)
        metrics = evaluate_model(torch.nn.Identity(), loader, "cpu")
        self.assertTrue(all(value == 0 for value in metrics.values()))
        metrics = evaluate_model(torch.nn.Identity(), [poses[:, :1]], "cpu")
        self.assertTrue(math.isnan(metrics["Velocity_error"]))
        # A zero model gives distances 3, 0, 0: global mean 1, not batch mean 0.75.
        class ZeroModel(torch.nn.Module):
            def forward(self, inputs):
                return torch.zeros_like(inputs)

        metrics = evaluate_model(ZeroModel(), loader, "cpu")
        self.assertEqual(metrics["MPJPE_total"], 1)
        self.assertEqual(metrics["Velocity_error"], 0)
        # Frame and velocity counts must also weight different window lengths.
        metrics = evaluate_model(OffsetModel(), [poses[:2], torch.zeros(1, 3, 88, 3)], "cpu")
        self.assertAlmostEqual(metrics["MPJPE_hands"], 20 / 7)

    def test_invalid_inputs_restore_training_mode(self):
        model = torch.nn.Identity().train()
        for batches in ([], [torch.zeros(2, 88, 3)], [torch.full((1, 2, 88, 3), float("nan"))]):
            with self.assertRaises(ValueError):
                evaluate_model(model, batches, "cpu")
            self.assertTrue(model.training)
        for indices in ([], [46, 46], [88], list(range(88))):
            with self.assertRaises(ValueError):
                evaluate_model(model, [], "cpu", indices)

    def test_checkpoints_and_exports(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            model = CNNPoseAutoencoder(4, 2)
            configs = []
            for name, payload in (
                ("raw", model.state_dict()),
                ("training", {"model_state_dict": model.state_dict(), "max_length": 4,
                              "latent_dim": 2, "model_type": "cnn"}),
            ):
                path = root / f"{name}.pt"
                torch.save(payload, path)
                configs.append({"checkpoint_path": path, "max_length": 4, "latent_dim": 2})
            loader = DataLoader(torch.zeros(3, 4, 88, 3), batch_size=2)
            with redirect_stdout(io.StringIO()) as output:
                rows = compare_checkpoints(configs, loader, "cpu", output_path=root / "results.csv")
                compare_checkpoints(configs, loader, "cpu", output_path=root / "results.json")
            self.assertIn("Velocity_error", output.getvalue())
            self.assertEqual(rows[0]["MPJPE_total"], rows[1]["MPJPE_total"])
            self.assertEqual(json.loads((root / "results.json").read_text()), rows)
            with (root / "results.csv").open(newline="") as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 2)
            with self.assertRaises(TypeError):
                compare_checkpoints(configs, iter(loader), "cpu")
            configs[1]["latent_dim"] = 3
            with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "latent_dim"):
                compare_checkpoints(configs[1:], loader, "cpu")
