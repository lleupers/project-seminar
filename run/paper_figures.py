"""Standbilder der Rekonstruktionen fürs Paper: 8 Frames aus einem Fenster nebeneinander.

    python -m run.paper_figures --poses ORDNER

Wie bei den GIFs wird das Testfenster mit mittlerem Fehler (Median) und das mit hohem Fehler (P90) gezeigt.
"""

import argparse
from math import ceil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from autoencoder.dataset import FPS
from autoencoder.evaluate import MODEL_COLOR, ORIGINAL_COLOR, REGIONS
from run.paper_first_try import OUT, load_model, load_windows

FRAMES = 8
SECOND_MODEL_COLOR = "#2e7d4f"
TEXT = {
    "de": {"original": "Original", "decoded": "Rekonstruktion",
           "regions": ["Mund", "Oberkörper", "Linke Hand", "Rechte Hand"]},
    "en": {"original": "Original", "decoded": "Reconstruction",
           "regions": ["Mouth", "Upper body", "Left hand", "Right hand"]},
}


def draw(rows, path, regions):
    """Zeichnet eine Zeile pro Körperregion und Eintrag in rows: (Beschriftung, Posen, Farbe)."""
    steps = torch.linspace(0, len(rows[0][1]) - 1, FRAMES).round().long().tolist()
    height = len(REGIONS) * len(rows)
    fig, axes = plt.subplots(height, FRAMES, figsize=(FRAMES * 1.15 + 1.3, height * 1.05 + 0.3),
                             gridspec_kw={"wspace": 0.05, "hspace": 0.05})
    for r, (region, lines) in enumerate(REGIONS.values()):
        # Gleicher Maßstab für Original und Rekonstruktion, sonst wären sie nicht vergleichbar.
        limit = 1.1 * max(poses[:, region, :2].abs().max().item() for _, poses, _ in rows)
        for i, (label, poses, color) in enumerate(rows):
            for c, t in enumerate(steps):
                ax = axes[r * len(rows) + i, c]
                x, y = poses[t, region, 0], poses[t, region, 1]
                for line in lines:
                    ax.plot(x[line], y[line], color=color, linewidth=1)
                ax.scatter(x, y, s=3, color=color, linewidths=0)
                ax.set(xlim=(-limit, limit), ylim=(limit, -limit), xticks=[], yticks=[], aspect="equal")
                ax.spines[:].set_color("#dddddd")
                if r == i == 0:
                    ax.set_title(f"{t / FPS:.1f} s", fontsize=9)
            axes[r * len(rows) + i, 0].set_ylabel(f"{regions[r]}\n{label}", fontsize=8, rotation=0,
                                                  ha="right", va="center", color=color)
    for suffix in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{suffix}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def reconstruct(name, windows):
    model, _ = load_model(name)
    return torch.cat([model(batch.cuda()).cpu() for batch in windows.split(256)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--poses", type=Path, required=True)
    args = parser.parse_args()
    files = sorted((args.poses / "test").glob("*.pt"))
    windows = load_windows(files, 225)
    decoded = {name: reconstruct(name, windows) for name in ("mlp_128", "mlp_512", "cnn_128", "cnn_512")}

    chosen = {}
    for name, output in decoded.items():
        order = (output - windows).square().mean((1, 2, 3)).argsort(stable=True)
        chosen[name] = {"median": order[(len(order) - 1) // 2], "p90": order[ceil(0.9 * (len(order) - 1))]}

    for lang, text in TEXT.items():
        folder = OUT / "bilder" / lang
        folder.mkdir(parents=True, exist_ok=True)
        for name, output in decoded.items():
            for kind, index in chosen[name].items():
                error = (output[index] - windows[index]).square().mean()
                print(lang, name, kind, f"Fenster {index} MSE {error:.4f}")
                draw([(text["original"], windows[index], ORIGINAL_COLOR),
                      (text["decoded"], output[index], MODEL_COLOR)], folder / f"{name}_{kind}", text["regions"])
        # Beide Modelle auf demselben Fenster (Median des CNN).
        index = chosen["cnn_512"]["median"]
        draw([(text["original"], windows[index], ORIGINAL_COLOR), ("MLP 512", decoded["mlp_512"][index], MODEL_COLOR),
              ("CNN 512", decoded["cnn_512"][index], SECOND_MODEL_COLOR)], folder / "vergleich_mlp_cnn_512", text["regions"])


if __name__ == "__main__":
    main()
