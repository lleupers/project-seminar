# Pose autoencoders

This folder trains pose autoencoders, compares their reconstructions, and exports latent vectors for kNN. Both models use 225-frame windows with 88 3D landmarks per frame.

- **MLP** ([model.py](model.py)) uses fully connected layers on flattened pose windows. Its checkpoint is saved in `outputs/windows_225/` inside this folder.
- **CNN** ([cnn_model.py](cnn_model.py)) uses 1D convolutions over time. Its checkpoint is saved in `outputs/windows_225/cnn/`.

## Run from the repository root

Use a Python environment with the dependencies from [requirements.txt](../requirements.txt). Training and evaluation read pose tensors from `data_processing/poses/rwth/` by default.

| Task | MLP | CNN |
| --- | --- | --- |
| Train | `python -m autoencoder.train` | `python -m autoencoder.cnn_train` |
| Evaluate | `python -m autoencoder.evaluate --model mlp` | `python -m autoencoder.evaluate --model cnn` |
| Export SignDict vectors | `python -m autoencoder.export --model mlp` | `python -m autoencoder.export --model cnn` |

- **Evaluation** prints reconstruction MSE and trustworthiness for validation and test data and saves median and P90 reconstruction GIFs next to the checkpoint. Use `--split validation` or `--split test` to evaluate one split.
- **Export** reads SignDict tensors from `data_processing/poses/dictionary_tensors/train/` and saves `signdict_train.csv` and `signdict_test.csv` next to the checkpoint.
