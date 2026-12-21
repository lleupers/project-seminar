# Pose autoencoders

Eine deutsche Übersicht aller CLI-Flags, Standardwerte und Beispielbefehle einschließlich kNN steht in [FLAGS.md](FLAGS.md).

This folder trains pose autoencoders, compares their reconstructions, and exports latent vectors for kNN. Both models use 225-frame windows with 88 3D landmarks per frame.

- **MLP** ([model.py](model.py)) uses fully connected layers on flattened pose windows. Each run saves `autoencoder.pt` in `outputs/windows_225/mlp_latent_<dim>_<timestamp>/` inside this folder.
- **CNN** ([cnn_model.py](cnn_model.py)) uses 1D convolutions over time. Each run saves `autoencoder.pt` in `outputs/windows_225/cnn/cnn_latent_<dim>_<timestamp>/`.

Timestamps include microseconds. Each training run gets a new directory, so previous checkpoints are preserved. Training prints the full checkpoint path. Both trainers accept `--latent-dim`, `--epochs`, `--data-dir`, and `--output-dir` (the root for run directories).

## Run from the repository root

Use a Python environment with the dependencies from [requirements.txt](../requirements.txt). Training and evaluation read pose tensors from `data_processing/poses/rwth/` by default.

| Task | MLP | CNN |
| --- | --- | --- |
| Train | `python -m autoencoder.train` | `python -m autoencoder.cnn_train` |
| Evaluate | `python -m autoencoder.evaluate --checkpoint "path/to/mlp/autoencoder.pt"` | `python -m autoencoder.evaluate --checkpoint "path/to/cnn/autoencoder.pt"` |
| Export SignDict vectors | `python -m autoencoder.export --checkpoint "path/to/mlp/autoencoder.pt"` | `python -m autoencoder.export --checkpoint "path/to/cnn/autoencoder.pt"` |

For example, train an MLP with `python -m autoencoder.train --latent-dim 64 --epochs 100`, then copy its printed checkpoint path into the evaluation/export command. `--checkpoint` also accepts the run directory containing `autoencoder.pt`; GIFs and CSVs are then saved inside that directory. The architecture and latent dimension are detected from the checkpoint, including older MLP/CNN checkpoints. Use `--model mlp` or `--model cnn` only to override architecture detection.

Evaluation and export accept `--data-dir` and `--output-dir`. Results go next to the selected checkpoint by default; `--output-dir` can place them elsewhere. Without `--checkpoint`, the previous directory-based behavior remains available (`--output-dir` must contain `autoencoder.pt`, or the legacy default location is used). New runs must be selected explicitly by path; no latest run is chosen automatically.

- **Evaluation** prints reconstruction MSE and trustworthiness for validation and test data and saves median and P90 reconstruction GIFs next to the checkpoint. Use `--split validation` or `--split test` to evaluate one split.
- **Export** encodes the existing `train/` and `test/` splits under `data_processing/poses/dictionary_tensors/` with the selected checkpoint. Clips are split into nonoverlapping windows, with one CSV row per window; short final windows are padded with boundary poses. Sample IDs include the window index, and frame bounds refer to the original clip. It saves `signdict_train.csv` and `signdict_test.csv` next to the checkpoint.

For one vector per complete clip using a trained 25-frame model, run `python -m autoencoder.export_aggregated`. It encodes all complete model-sized windows separately for each `.pt` and takes their coordinatewise latent median, dropping partial windows without padding. Clips shorter than one model window are skipped and reported. Train/test CSVs go into `median_per_clip/` inside the selected checkpoint directory. This assumes one gloss per input clip; labels are derived from filenames. The default checkpoint is the CNN run `cnn_latent_256_20261214_172714_102150`; see [FLAGS.md](FLAGS.md) for options and the corresponding kNN command. The earlier padded mean export is still available with `--window-size 225`.

Test kNN with the CSVs from a specific run:

```bash
python -m k_nearest_neighbor.test_knn --data-dir "autoencoder/outputs/windows_225/mlp_latent_64_<timestamp>" --k 1
```

The selected directory must contain `signdict_train.csv` and `signdict_test.csv`. `--data-dir` is used directly for both MLP and CNN runs; `--model cnn` does not append another `cnn/` directory to it. Without `--data-dir`, the previous model-specific default directory is used. The command prints the selected CSV directory.
