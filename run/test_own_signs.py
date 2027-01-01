"""Wertet eigene Aufnahmen aus:  python -m run.test_own_signs lorenz

Vorher aufnehmen mit:  python -m run.live --save lorenz

Eine Aufnahme zählt als erkannt, wenn die vorgegebene Glosse in der Ausgabe vorkommt. "Genau" heißt,
dass sonst nichts ausgegeben wurde. Achtung: Die Posen hängen von Kays Datenverarbeitung ab. Ändert
sich die, müssen die Aufnahmen neu gemacht werden.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import torch

from run.live import MODEL_FILE, OWN_SIGNS, Recognizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="Name aus --save")
    parser.add_argument("--checkpoint", type=Path, default=MODEL_FILE, help="anderes Modell zum Vergleich")
    args = parser.parse_args()

    files = sorted((OWN_SIGNS / args.name).glob("*.pt"))
    if not files:
        raise SystemExit("Keine Aufnahmen gefunden.")
    recognizer = Recognizer(args.checkpoint)
    results = defaultdict(list)
    for file in files:
        poses, gloss = torch.load(file, weights_only=True)
        results[gloss].append(recognizer.recognize(poses))

    found = exact = 0
    for gloss, outputs in sorted(results.items()):
        hits = sum(gloss in output for output in outputs)
        found, exact = found + hits, exact + sum(output == [gloss] for output in outputs)
        print(f"{gloss:10s} {hits}/{len(outputs)}   " + " | ".join(" ".join(o) or "(keine)" for o in outputs))
    print(f"\nErkannt: {found} von {len(files)} ({found / len(files):.0%}), genau: {exact / len(files):.0%}")


if __name__ == "__main__":
    main()
