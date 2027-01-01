"""Misst den "First Try" fürs Paper: Autoencoder (MLP/CNN) und kNN auf den alten 88-Punkte-Daten.

    python -m run.paper_first_try --poses ORDNER --train NAME    # ein Modell trainieren
    python -m run.paper_first_try --poses ORDNER --eval NAME     # dieses Modell messen
    python -m run.paper_first_try --poses ORDNER --baseline      # kNN ohne Autoencoder

ORDNER enthält die alten RWTH-Posen (train/ und test/). NAME steht in MODELS.
Trainiert wird mit dem unveränderten autoencoder/train.py, gemessen mit derselben kNN-Klasse wie sonst.
"""

import argparse
import functools
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from sklearn.manifold import trustworthiness
from sklearn.neighbors import KNeighborsClassifier

import run.test_pipeline  # noqa: F401  (ergänzt itertools.batched für Python 3.11)
import autoencoder.load_checkpoint as loading
import autoencoder.train as training
from autoencoder.cnn_model import CNNPoseAutoencoder
from autoencoder.dataset import PoseDataset, index_signdict_clips
from autoencoder.export import _encode_signdict_clips, _signdict_windows
from autoencoder.mlp import PoseAutoencoder
from autoencoder.mpjpe_evaluate import evaluate_model

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "autoencoder" / "outputs" / "paper_first_try"
OUT = ROOT / "output" / "paper_first_try"
SIGNDICT = ROOT / "data_processing" / "poses" / "dictionary_tensors"

# Jede Aufnahme nur einmal von der Platte lesen. Die Fenster werden kopiert, der Cache bleibt unverändert.
torch.load = functools.lru_cache(maxsize=None)(torch.load)


class SmallMLP(PoseAutoencoder):
    """MLP mit 128 statt 512 Neuronen in der Zwischenschicht (Stand vom 14.12.)."""

    def __init__(self, max_length, latent_dim):
        super().__init__(max_length, latent_dim)
        size = max_length * 88 * 3
        self.encoder = nn.Sequential(nn.Linear(size, 128), nn.ReLU(), nn.Linear(128, latent_dim))
        self.decoder = nn.Sequential(nn.Linear(latent_dim, 128), nn.ReLU(), nn.Linear(128, size))


CNN3 = functools.partial(CNNPoseAutoencoder, kernel_size=3)
CNN5 = functools.partial(CNNPoseAutoencoder, kernel_size=5)
CNN_SMALL = functools.partial(CNNPoseAutoencoder, first_channels=64, kernel_size=5, stride=3, padding=2)

# Name: (Modell, Fensterlänge in Frames, Latent-Dimension)
MODELS = {f"mlp_{d}": (PoseAutoencoder, 225, d) for d in (128, 256, 512)}
MODELS |= {f"cnn_{d}": (CNN3, 225, d) for d in (128, 256, 512)}
MODELS |= {f"cnn_k5_{d}": (CNN5, 225, d) for d in (128, 256, 512)}
MODELS |= {f"mlp_klein_{d}": (SmallMLP, 225, d) for d in (128, 256)}
MODELS |= {f"cnn_klein_{d}": (CNN_SMALL, 225, d) for d in (128, 256)}
MODELS |= {f"cnn_w50_{d}": (CNN3, 50, d) for d in (128, 256, 512)}
MODELS |= {"cnn_w50_k5_512": (CNN5, 50, 512), "cnn_w25_256": (CNN5, 25, 256)}


def use_mlp_class(name):
    """train.py und load_checkpoint.py kennen nur das große MLP. Für das kleine wird die Klasse getauscht."""
    if name.startswith("mlp"):
        training.PoseAutoencoder = loading.PoseAutoencoder = MODELS[name][0]


def load_model(name):
    use_mlp_class(name)
    path = sorted((MODEL_DIR / name).glob("*/autoencoder.pt"))[-1]
    model, checkpoint = loading.load_checkpoint(path)
    return model.to("cuda"), checkpoint


def load_windows(files, window):
    return torch.stack(list(PoseDataset(files, window_size=window)))


def knn_scores(train_x, train_y, test_x, test_y):
    """Trefferzahl für k=1 und k=3 (wie kNN.py: Cosinus, Mehrheit) und Top-5 verschiedene Glossen."""
    scores = {}
    for k in (1, 3):
        knn = KNeighborsClassifier(k, metric="cosine", algorithm="brute").fit(train_x, train_y)
        scores[f"k{k}"] = int((knn.predict(test_x) == test_y).sum())
    _, order = knn.kneighbors(test_x, n_neighbors=200)
    top5 = [list(dict.fromkeys(train_y[row]))[:5] for row in order]
    assert min(map(len, top5)) == 5
    scores["top5"] = sum(label in guess for label, guess in zip(test_y, top5))
    return scores | {"clips": len(test_y)}


@torch.no_grad()
def evaluate(name, poses):
    model, checkpoint = load_model(name)
    window = checkpoint["max_length"]
    result = {"name": name, "model": checkpoint["model_type"], "window": window,
              "latent": checkpoint["latent_dim"], "epoch": checkpoint["epoch"],
              "kernel": checkpoint.get("cnn_config", {}).get("kernel_size")}
    splits = {"val": [poses / p for p in checkpoint["val_files"]], "test": sorted((poses / "test").glob("*.pt"))}
    for split, files in splits.items():
        x = load_windows(files, window)
        z = torch.cat([model.encode(b.cuda()).cpu() for b in x.split(256)])
        error = torch.cat([(model(b.cuda()).cpu() - b).square().mean((1, 2, 3)) for b in x.split(256)])
        result[split] = {"windows": len(x), "mse": error.mean().item(), **evaluate_model(model, x.split(256), "cuda"),
                         "trust": trustworthiness(x.flatten(1).numpy(), z.numpy(), n_neighbors=5)}
    if window == 225:  # Bei kürzeren Fenstern hätte ein Clip mehrere Vektoren, das ist nicht vergleichbar.
        tables = [_encode_signdict_clips(index_signdict_clips(SIGNDICT / s), model, "cuda") for s in ("train", "test")]
        (a, ya), (b, yb) = [(t.filter(regex=r"^z\d+$").to_numpy("float32"), t.label.to_numpy(str)) for t in tables]
        result["knn"] = knn_scores(a, ya, b, yb)
    return result


def baseline():
    """kNN direkt auf den Posen, mit derselben Auffüllung auf 225 Frames wie vor dem Encoder."""
    data = []
    for split in ("train", "test"):
        rows = list(_signdict_windows(index_signdict_clips(SIGNDICT / split), 225))
        data += [np.stack([w.float().flatten().numpy() for w, _ in rows]), np.array([r[-1] for _, r in rows])]
    return {"name": "ohne_autoencoder", "knn": knn_scores(*data)}


class Fixed(nn.Module):
    """Gibt ohne Autoencoder immer eine feste Pose aus, als Vergleichswert für den Rekonstruktionsfehler."""

    def __init__(self, pose=None):
        super().__init__()
        self.pose = pose  # None: Mittelwert des jeweiligen Fensters (Standbild)

    def forward(self, x):
        pose = x.mean(1, keepdim=True) if self.pose is None else self.pose.to(x)
        return pose.expand_as(x)


def references(poses):
    """Rekonstruktionsfehler der mittleren Trainingspose und eines Standbilds auf den Testfenstern."""
    train, test = [load_windows(sorted((poses / s).glob("*.pt")), 225) for s in ("train", "test")]
    result = {"name": "referenzen"}
    for name, model in (("mittlere_pose", Fixed(train.mean((0, 1)))), ("standbild", Fixed())):
        mse = (model(test) - test).square().mean().item()
        result[name] = {"mse": mse, **evaluate_model(model, test.split(256), "cuda")}
    return result


def main():
    parser = argparse.ArgumentParser(description="First Try fürs Paper messen.")
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--train", choices=MODELS)
    parser.add_argument("--eval", choices=MODELS)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    if args.train:
        use_mlp_class(args.train)
        model_class, window, latent = MODELS[args.train]
        training.train_autoencoder(args.poses, MODEL_DIR / args.train, 300, latent,
                                   model_class=model_class, window_size=window)
    if args.eval or args.baseline:
        (OUT / "messwerte").mkdir(parents=True, exist_ok=True)
        results = [evaluate(args.eval, args.poses)] if args.eval else [baseline(), references(args.poses)]
        for result in results:
            (OUT / "messwerte" / f"{result['name']}.json").write_text(json.dumps(result, indent=2))
            print(json.dumps(result))


if __name__ == "__main__":
    main()
