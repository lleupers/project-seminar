"""Testet die gesamte Pipeline: Pose-Tensoren -> Autoencoder -> kNN -> (LLM).

Aufruf aus dem Repo-Hauptordner:

    python -m run.test_pipeline                          # trainiert erst einen Autoencoder
    python -m run.test_pipeline --checkpoint PFAD        # nutzt ein trainiertes Modell
    python -m run.test_pipeline --checkpoint PFAD --llm  # zusätzlich mit LLM

Test 1 (einzelne Gebärden): SignDict-Testclips -> Encoder -> kNN.
    Misst, wie oft die richtige Glosse erkannt wird. Das macht das vorhandene test_knn.py.
Test 2 (ganze Videos): RWTH-Testvideos -> Fenster -> Encoder -> kNN -> Glossenfolge.
    Vergleicht die erkannten Glossen mit den Glossen aus dem neuen RWTH-Datensatz.
Test 3 (nur mit --llm): Das lokale Qwen-Modell macht aus den Glossen von Test 2 Sätze.
    Wird nur ausgegeben, nicht bewertet: Uns fehlen die deutschen Referenzsätze.
"""

import argparse
import itertools
import warnings
from pathlib import Path

import torch

# autoencoder/export.py nutzt itertools.batched, das es erst ab Python 3.12 gibt.
if not hasattr(itertools, "batched"):
    def _batched(iterable, n):
        iterator = iter(iterable)
        while batch := tuple(itertools.islice(iterator, n)):
            yield batch
    itertools.batched = _batched

from autoencoder.export import export_signdict
from autoencoder.load_checkpoint import load_checkpoint
from autoencoder.run import EPOCHS, LATENT_DIM, POSE_DIR, ROOT, WINDOW_SIZE
from data_processing.dataset import iterate_sliding_window
from k_nearest_neighbor.kNN import KNN
from k_nearest_neighbor.postprocessing import collapse_sequence, filter_by_threshold
from k_nearest_neighbor.test_knn import evaluate_knn

# sklearn warnt bei jedem Lauf, weil es fast so viele Glossen wie Clips gibt. Das ist hier normal.
warnings.filterwarnings("ignore", message="The number of unique classes")

DOWNLOADS = Path.home() / "Downloads"
SIGNDICT_DIR = DOWNLOADS / "dictionary_tensors"  # alte Version mit 88 Punkten: train/ und test/
REFERENCE_DIR = DOWNLOADS / "poses" / "poses"    # neue RWTH-Version, hier nur für die Glossen
STRIDE = 25                                      # Test 2: jede Sekunde ein neues Fenster


def train(model_name):
    """Trainiert den Autoencoder mit den Einstellungen aus autoencoder/run.py."""
    from autoencoder.cnn_model import CNNPoseAutoencoder
    from autoencoder.mlp import PoseAutoencoder
    from autoencoder.train import train_autoencoder

    model_class = {"cnn": CNNPoseAutoencoder, "mlp": PoseAutoencoder}[model_name]
    output = ROOT / "autoencoder" / "outputs" / f"windows_{WINDOW_SIZE}" / model_name
    return train_autoencoder(POSE_DIR, output, EPOCHS, LATENT_DIM,
                             model_class=model_class, window_size=WINDOW_SIZE)


def normalize(gloss):
    """Gleicht die Schreibweise von SignDict und RWTH an, z. B. 'Süd' und 'loc-sued' -> 'SUED'."""
    # RWTH markiert Ortsgebärden mit 'loc-' und Wiederholungen mit '-plusplus'.
    gloss = gloss.upper().removeprefix("LOC-").removesuffix("-PLUSPLUS")
    for umlaut, replacement in (("Ä", "AE"), ("Ö", "OE"), ("Ü", "UE"), ("ß", "SS")):
        gloss = gloss.replace(umlaut, replacement)
    return gloss


def load_reference_glosses():
    """Sammelt pro Sendung die Menge der Glossen aus dem neuen RWTH-Datensatz.

    Dort ist jeder Satz eine eigene Datei: <Sendung>_default-<Nr>.pt mit (Posen, Glosse pro Frame).
    """
    reference = {}
    for path in REFERENCE_DIR.glob("*/*.pt"):
        _, glosses = torch.load(path, map_location="cpu", weights_only=True)
        # 'si' bedeutet Pause, '__on__' und ähnliche sind technische Markierungen.
        words = {normalize(g) for g in glosses if g != "si" and not g.startswith("__")}
        reference.setdefault(path.stem.split("_default-")[0], set()).update(words)
    return reference


@torch.inference_mode()
def recognize_video(path, model, knn, max_dist):
    """Schiebt ein Fenster über das Video und gibt die erkannte Glossenfolge zurück."""
    poses = torch.load(path, map_location="cpu", weights_only=True).float()
    windows = [w for w, _ in iterate_sliding_window(poses, model.shape[0], STRIDE, padding=0)]
    latents = model.encode(torch.stack(windows)).numpy()

    candidates = [knn.predict_candidates(z, n=1) for z in latents]
    if max_dist is not None:  # zu weit entfernte Treffer verwerfen
        candidates = [filter_by_threshold(c, max_dist) for c in candidates]
    # Gleiche aufeinanderfolgende Treffer zusammenfassen und nur die Glosse behalten.
    return [entry[0][0] for entry in collapse_sequence(candidates)]


def precision(recognized, reference):
    """Anteil der erkannten Glossen, die in der jeweiligen Sendung wirklich vorkommen."""
    hits = total = 0
    for video, glosses in recognized.items():
        hits += sum(normalize(g) in reference[video] for g in glosses)
        total += len(glosses)
    return hits, total


def test_videos(model, knn, max_dist, limit):
    """Test 2: ganze RWTH-Testvideos ohne LLM."""
    reference = load_reference_glosses()
    paths = [p for p in sorted((POSE_DIR / "test").glob("*.pt")) if p.stem in reference][:limit]
    recognized = {p.stem: recognize_video(p, model, knn, max_dist) for p in paths}

    known = {normalize(label) for label in knn.y}
    needed = set().union(*(reference[p.stem] for p in paths))
    print(f"Glossen der Videos, die der kNN überhaupt kennt: {len(needed & known)} von {len(needed)}")

    hits, total = precision(recognized, reference)
    print(f"Präzision: {hits / max(total, 1):.2%} ({hits} von {total} erkannten Glossen)")

    # Zufallsvergleich: Jede Sendung wird mit den Glossen der nächsten Sendung verglichen.
    # Ist dieser Wert ähnlich hoch, erkennt die Pipeline nur allgemeine Wetterwörter.
    names = list(recognized)
    shifted = {name: reference[names[(i + 1) % len(names)]] for i, name in enumerate(names)}
    hits, total = precision(recognized, shifted)
    print(f"Zum Vergleich mit vertauschten Sendungen: {hits / max(total, 1):.2%}")
    return recognized


def main():
    parser = argparse.ArgumentParser(description="Testet die gesamte Pipeline.")
    parser.add_argument("--checkpoint", type=Path, help="autoencoder.pt; ohne Angabe wird neu trainiert")
    parser.add_argument("--model", choices=("cnn", "mlp"), default="cnn", help="Modell für neues Training")
    parser.add_argument("--max-dist", type=float, help="Schwellwert für Test 2, z. B. 0.3 (Standard: keiner)")
    parser.add_argument("--videos", type=int, help="Nur die ersten N Videos in Test 2")
    parser.add_argument("--llm", action="store_true", help="Test 3 mit dem lokalen LLM ausführen")
    parser.add_argument("--llm-videos", type=int, default=5, help="Anzahl der Videos für Test 3")
    args = parser.parse_args()

    checkpoint = args.checkpoint or train(args.model)
    checkpoint = checkpoint / "autoencoder.pt" if checkpoint.is_dir() else checkpoint
    model, metadata = load_checkpoint(checkpoint)

    print("\n=== Test 1: einzelne Gebärden (SignDict) ===")
    export_signdict(SIGNDICT_DIR, checkpoint_path=checkpoint)  # schreibt signdict_train/test.csv
    evaluate_knn(checkpoint.parent, metadata["model_type"])

    print("\n=== Test 2: ganze Videos (RWTH), ohne LLM ===")
    knn = KNN()
    knn.train(checkpoint.parent / "signdict_train.csv", k=1)
    recognized = test_videos(model, knn, args.max_dist, args.videos)

    if args.llm:
        print("\n=== Test 3: ganze Videos mit LLM (nur Ausgabe, keine Bewertung) ===")
        from language_model.glossTranslator import GlossTranslator
        translator = GlossTranslator()
        for name, glosses in list(recognized.items())[:args.llm_videos]:
            print(f"\n{name}\n  Glossen: {' '.join(glosses)}\n  Satz:    {translator.translate(glosses)}")


if __name__ == "__main__":
    main()
