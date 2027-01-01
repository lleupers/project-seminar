"""kNN auf den Vektoren des Classifiers statt auf denen des Autoencoders.

Aufruf aus dem Repo-Hauptordner, nach run/train_sequence.py:  python -m run.test_knn_features

Der Classifier wird vor seiner letzten Schicht abgeschnitten. Übrig bleibt ein Encoder, der pro Frame
einen Vektor liefert. Im kNN-Speicher liegen die Vektoren aller Trainings-Frames mit ihrer Glosse.
Der Speicher enthält nur die 435 Trainingssendungen, k und Glättung wählt die Validierung.
"""

import argparse

import torch
from torch import nn

from run import test_rwth
from run.test_rwth import DEVICE, compare, nearest, to_sequence
from run.train_sequence import OUTPUT, SequenceModel, make_batch

SETTINGS = [(k, s) for k in (10, 30, 100, 300) for s in (5, 9, 13, 17)]  # (k, Glättung in Frames)


@torch.inference_mode()
def encode(model, data, sentences):
    """Ein Vektor der Länge 1 und die richtige Glosse für jeden Frame."""
    vectors, labels = [], []
    for i in range(0, len(sentences), 32):
        poses, truth, lengths = make_batch(data, sentences[i:i + 32])
        keep = truth >= 0  # aufgefüllte Frames weglassen
        vectors.append(nn.functional.normalize(model.features(poses, lengths)[keep], dim=1).half())
        labels.append(truth[keep])
    return torch.cat(vectors), torch.cat(labels)


@torch.inference_mode()
def measure(model, data, memory, memory_labels, sentences, settings):
    """(WER, gefunden, Präzision) für jede Einstellung."""
    queries, truth = encode(model, data, sentences)
    similarity, index = nearest(queries, memory, max(k for k, _ in settings))
    found, results = memory_labels[index], {}
    for k, smooth in settings:
        errors = hits = needed = output = start = 0
        for _, a, b in sentences:
            end = start + b - a
            votes = torch.zeros(b - a, len(data.vocabulary), device=DEVICE)
            votes.scatter_add_(1, found[start:end, :k], similarity[start:end, :k].clamp_min(0) ** 8)
            votes = nn.functional.avg_pool1d(votes.T[None], smooth, 1, smooth // 2)[0].T
            recognized = to_sequence(votes.argmax(1).tolist())
            reference = to_sequence(truth[start:end].tolist())
            wrong, right = compare(reference, recognized)
            errors, hits = errors + wrong, hits + right
            needed, output = needed + len(reference), output + len(recognized)
            start = end
        results[k, smooth] = (errors / needed, hits / needed, hits / max(output, 1))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(OUTPUT / "frame_seed42.pt"))
    args = parser.parse_args()

    data = test_rwth.Data()
    saved = torch.load(args.checkpoint, weights_only=True)
    model = SequenceModel(len(data.vocabulary), saved.get("hidden", 384)).to(DEVICE)
    model.load_state_dict(saved["model"])
    model.eval()

    memory, labels = encode(model, data, data.split["train"])
    scores = measure(model, data, memory, labels, data.split["val"], SETTINGS)
    best = min(scores, key=lambda s: scores[s][0])
    wer, recall, precision = measure(model, data, memory, labels, data.split["test"], [best])[best]
    print(f"kNN auf Classifier-Vektoren: Validierung WER {scores[best][0]:.1%} (k={best[0]}, Glättung "
          f"{best[1]}) | Test WER {wer:.1%}, gefunden {recall:.1%}, Präzision {precision:.1%}")


if __name__ == "__main__":
    main()
