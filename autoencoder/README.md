# Pose autoencoder

[run.py](run.py) is the entry point for all four actions. Use Python 3.12+
with the dependencies in `requirements.txt`. Run commands from the repository root.

## Train and evaluate

1. Set `MODEL` (`"cnn"` or `"mlp"`), `WINDOW_SIZE`, `LATENT_DIM` and `EPOCHS` in
   `run.py`. Leave `CHECKPOINT = None` to train from scratch.
2. Run `python -m autoencoder.run --action train`.
3. Set `CHECKPOINT` in `run.py` to the printed file path or its parent directory.
4. Run `python -m autoencoder.run` to evaluate the model.

The default action is `evaluate`, which requires a checkpoint.
Use `--action` and `--checkpoint` to override the settings for one run.

## Actions

| Action | Result |
| --- | --- |
| `train` | Saves the best validation checkpoint in a new run under `autoencoder/outputs/`. |
| `evaluate` | Writes MSE and trustworthiness to `evaluation.csv` and generates reconstruction GIFs. |
| `export` | Encodes SignDict windows into `signdict_train.csv` and `signdict_test.csv`. |
| `knn` | Reads both exported CSVs and prints classification accuracy. Run `export` first. |

Set `SPLIT` to `"validation"` or `"test"` for `evaluate`.
By default, `evaluate`, `export` and `knn` use the checkpoint directory.
If you set `OUTPUT_DIR`, use the same directory for `export` and `knn`.
