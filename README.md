# Sign language translator

This project combines pose detection, an autoencoder, k-nearest neighbors (kNN)
and a language model to translate German Sign Language.

Run all commands from the repository root. The examples use Bash or Zsh.

## 1. Set up a virtual environment

Use Python 3.12 or later. Create a virtual environment to keep dependencies local to the project.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Reactivate the environment with `source .venv/bin/activate` in each new terminal.

## 2. Place the pose tensors

Save each recording as a PyTorch tensor of shape `[frames, 88, 3]`. Put the
`.pt` files directly in the corresponding directories.

| Directory | Used for |
| --- | --- |
| `data_processing/poses/rwth/train/` | Autoencoder training and automatic validation split |
| `data_processing/poses/rwth/test/` | Optional evaluation on held-out recordings |
| `data_processing/poses/dictionary_tensors/train/` | SignDict export for kNN training |
| `data_processing/poses/dictionary_tensors/test/` | SignDict export for kNN testing |

Keep the original SignDict filenames. The exporter reads the labels from them.

## 3. Train, evaluate and export

In [autoencoder/run.py](autoencoder/run.py), choose `MODEL` (`"cnn"` or `"mlp"`)
and adjust `WINDOW_SIZE`, `LATENT_DIM` and `EPOCHS` as needed. Leave `CHECKPOINT`
and `OUTPUT_DIR` set to `None` for this walkthrough.

```bash
python -m autoencoder.run --action train
```

Copy the path to `autoencoder.pt` printed by training and replace the example
path below. Use the same terminal for the remaining commands.

```bash
CHECKPOINT="path/to/autoencoder.pt"
python -m autoencoder.run --action evaluate --checkpoint "$CHECKPOINT"
python -m autoencoder.run --action export --checkpoint "$CHECKPOINT"
```

Evaluation saves `evaluation.csv` and reconstruction GIFs next to the checkpoint.
It uses the validation split by default. Set `SPLIT = "test"` in `run.py` to
evaluate on the RWTH test set. Export writes `signdict_train.csv` and
`signdict_test.csv` to the same directory.

## 4. Test kNN

After export, choose one of the two options below. Both commands report
accuracy for k = 1 and k = 3, plus top-5 accuracy.

### Option 1 (recommended) — Use `run.py`

Reuse the checkpoint from step 3. The pipeline reads the model type from the
checkpoint and finds both CSVs in the same directory.

```bash
python -m autoencoder.run --action knn --checkpoint "$CHECKPOINT"
```

### Option 2 — Run `test_knn.py` directly

Use [test_knn.py](k_nearest_neighbor/test_knn.py) to choose custom neighbor
counts with `--k` or specify a different CSV directory with `--data-dir`.
Use `--model mlp` if you trained an MLP.

```bash
python k_nearest_neighbor/test_knn.py --data-dir "$(dirname "$CHECKPOINT")" --model cnn --k 1 3
```
