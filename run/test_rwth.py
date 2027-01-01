"""Vergleicht kNN mit und ohne Autoencoder auf den neuen RWTH-Daten (90 Punkte pro Frame).

Aufruf aus dem Repo-Hauptordner:  python -m run.test_rwth

Aufteilung nach ganzen Sendungen:
    Test         100 Sendungen aus run/test_broadcasts.txt, werden nur für die Endmessung benutzt
    Validierung  20 % der übrigen 543 Sendungen, damit werden die Einstellungen gewählt
    Training     der Rest, für Autoencoder und kNN-Speicher

Test A (einzelne Gebärden): Anfang und Ende jeder Gebärde sind vorgegeben.
Test B (ganze Sätze): Ein kurzes Fenster läuft Frame für Frame über den Satz. Der kNN sagt für
    jeden Frame eine Glosse voraus, daraus entsteht die Glossenfolge. Nichts ist vorgegeben.

Der kNN rechnet wie k_nearest_neighbor/kNN.py mit Kosinus-Abstand, aber auf der Grafikkarte,
weil im Speicher ein Eintrag pro Frame liegt.
"""

import random
from itertools import groupby, product

import torch
from torch import nn

from autoencoder.cnn_model import CNNPoseAutoencoder
from autoencoder.run import ROOT

POSE_DIR = ROOT / "data_processing" / "poses" / "20261230" / "poses"  # Datensatz von Kay, Stand 30.12.
TEST_LIST = ROOT / "run" / "test_broadcasts.txt"
INPUT_FRAMES = 16               # jeder Ausschnitt wird auf 16 Frames gestreckt oder gestaucht
LATENT_DIMS = (256, 512)        # getestete Größen des Autoencoders
WINDOW_LENGTHS = (8, 12, 16)      # Test B: Fensterlänge in Frames
NEIGHBORS = (30, 100)           # Test B: k
SMOOTHING = (9, 13, 17, 25)      # Test B: Stimmen über so viele Frames mitteln
TRAIN_STEPS = 6000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PAUSE = 0                       # Klasse 0 = keine Gebärde


class Data:
    """Alle Sätze hintereinander in einem großen Tensor, dazu Satzgrenzen und Glosse pro Frame."""

    def __init__(self):
        test = set(TEST_LIST.read_text().split())
        poses, words, self.sentences, seen = [], [], [], set()
        position = 0
        for path in sorted(POSE_DIR.glob("*/*.pt")):
            if path.name in seen:  # 32 Dateien liegen in train und test
                continue
            seen.add(path.name)
            pose, gloss = torch.load(path, map_location="cpu", weights_only=True)
            poses.append(pose.float())
            # 'si' ist Pause, '__on__' und ähnliche sind technische Markierungen.
            words += ["" if g == "si" or g.startswith("__") else g for g in gloss]
            self.sentences.append((path.stem.split("_default-")[0], position, position + len(pose)))
            position += len(pose)

        self.vocabulary = [""] + sorted(set(words) - {""})
        index = {word: i for i, word in enumerate(self.vocabulary)}
        self.labels = torch.tensor([index[w] for w in words], device=DEVICE)
        self.poses = torch.cat(poses).to(DEVICE)

        others = sorted({name for name, _, _ in self.sentences} - test)
        validation = set(random.Random(42).sample(others, len(others) // 5))
        self.split = {"train": [], "val": [], "test": []}
        for sentence in self.sentences:
            name = "test" if sentence[0] in test else "val" if sentence[0] in validation else "train"
            self.split[name].append(sentence)

        # Jede Koordinate auf Mittelwert 0 und Streuung 1 bringen, berechnet nur auf dem Training.
        train = torch.cat([self.poses[a:b] for _, a, b in self.split["train"]])
        self.mean, self.std = train.mean(0), train.std(0).clamp_min(1e-4)
        self.poses = (self.poses - self.mean) / self.std

    def cut(self, first, last):
        """Schneidet Ausschnitte [first, last] aus und bringt sie auf INPUT_FRAMES Frames."""
        steps = torch.linspace(0, 1, INPUT_FRAMES, device=DEVICE)
        position = first[:, None] + (last - first)[:, None] * steps
        low = position.floor().long()
        high = position.ceil().long()
        weight = (position - low)[..., None, None]
        return self.poses[low] * (1 - weight) + self.poses[high] * weight

    def signs(self, sentences):
        """Test A: Anfang, Ende und Glosse jeder Gebärde mit mindestens 3 Frames."""
        rows = []
        for _, a, b in sentences:
            for label, group in groupby(range(a, b), key=self.label_list().__getitem__):
                frames = list(group)
                if label != PAUSE and len(frames) >= 3:
                    rows.append((frames[0], frames[-1], label))
        return torch.tensor(rows, device=DEVICE).T

    def windows(self, sentences, length):
        """Test B: ein Fenster um jeden Frame, am Satzrand abgeschnitten. Label = mittlerer Frame."""
        first, last, center = [], [], []
        for _, a, b in sentences:
            frames = torch.arange(a, b)
            center.append(frames)
            first.append((frames - length // 2).clamp_min(a))
            last.append((frames + length // 2).clamp_max(b - 1))
        return torch.cat(first).to(DEVICE), torch.cat(last).to(DEVICE), torch.cat(center).to(DEVICE)

    def label_list(self):
        if not hasattr(self, "_label_list"):
            self._label_list = self.labels.tolist()
        return self._label_list


def random_cuts(data, sentences, count, generator):
    """Zufällige Ausschnitte von 4 bis 24 Frames für das Autoencoder-Training."""
    bounds = torch.tensor([(a, b) for _, a, b in sentences if b - a >= 4], device=DEVICE)
    frames = (bounds[:, 1] - bounds[:, 0]).float()
    chosen = bounds[torch.multinomial(frames, count, replacement=True, generator=generator)]
    length = torch.randint(4, 25, (count,), device=DEVICE, generator=generator)
    length = torch.minimum(length, chosen[:, 1] - chosen[:, 0])
    space = chosen[:, 1] - chosen[:, 0] - length + 1
    first = chosen[:, 0] + (torch.rand(count, device=DEVICE, generator=generator) * space).long()
    return data.cut(first, first + length - 1)


def train_autoencoder(data, latent_dim):
    """Trainiert den vorhandenen CNN-Autoencoder darauf, kurze Ausschnitte nachzubauen."""
    torch.manual_seed(42)
    generator = torch.Generator(DEVICE).manual_seed(42)
    model = CNNPoseAutoencoder(INPUT_FRAMES, latent_dim, num_points=data.poses.shape[1]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, TRAIN_STEPS)
    validation = random_cuts(data, data.split["val"], 4096, generator)
    for step in range(1, TRAIN_STEPS + 1):
        batch = random_cuts(data, data.split["train"], 256, generator)
        loss = nn.functional.mse_loss(model(batch), batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % (TRAIN_STEPS // 3) == 0:
            with torch.no_grad():
                error = nn.functional.mse_loss(model(validation), validation)
            print(f"  Schritt {step}: Fehler Training {loss:.3f}, Validierung {error:.3f}")
    return model.eval()


@torch.inference_mode()
def vectors(data, first, last, model):
    """Ausschnitte -> Vektoren der Länge 1. Ohne Modell bleiben es die rohen Posen."""
    parts = []
    for a, b in zip(first.split(4096), last.split(4096)):
        poses = data.cut(a, b)
        z = poses.flatten(1) if model is None else model.encode(poses)
        parts.append(nn.functional.normalize(z, dim=1).half())
    return torch.cat(parts)


@torch.inference_mode()
def nearest(queries, memory, k):
    """Kosinus-Ähnlichkeit und Index der k nächsten Einträge im Speicher."""
    results = [(q @ memory.T).topk(k, dim=1) for q in queries.split(1024)]
    return torch.cat([r.values for r in results]).float(), torch.cat([r.indices for r in results])


def test_signs(data, memory_split, query_split, model):
    """Test A: Top-1, Top-5 und Top-1 je Glosse gemittelt."""
    a, b, memory_labels = data.signs(memory_split)
    c, d, truth = data.signs(query_split)
    _, index = nearest(vectors(data, c, d, model), vectors(data, a, b, model), 200)
    found = memory_labels[index]
    top1 = found[:, 0] == truth
    top5 = sum(t in list(dict.fromkeys(row))[:5] for row, t in zip(found.tolist(), truth.tolist()))
    per_gloss = torch.stack([top1[truth == g].float().mean() for g in truth.unique()]).mean()
    return top1.float().mean().item(), top5 / len(truth), per_gloss.item()


def compare(reference, recognized):
    """Kleinste Zahl an Fehlern zwischen zwei Glossenfolgen und Zahl der richtigen Glossen dabei."""
    row = [(j, 0) for j in range(len(recognized) + 1)]  # (Fehler, -Treffer)
    for i, word in enumerate(reference, 1):
        new = [(i, 0)]
        for j, guess in enumerate(recognized, 1):
            same = word == guess
            new.append(min((row[j - 1][0] + (not same), row[j - 1][1] - same),
                           (row[j][0] + 1, row[j][1]), (new[-1][0] + 1, new[-1][1])))
        row = new
    return row[-1][0], -row[-1][1]


def to_sequence(labels):
    """[0, 5, 5, 0, 7] -> [5, 7]: Wiederholungen zusammenfassen, Pausen entfernen."""
    return [label for label, _ in groupby(labels) if label != PAUSE]


@torch.inference_mode()
def test_sentences(data, memory_split, query_split, model, length, settings):
    """Test B: gibt für jede Einstellung (k, Glättung) Fehlerrate, Trefferquote und Präzision zurück."""
    a, b, memory_frames = data.windows(memory_split, length)
    c, d, query_frames = data.windows(query_split, length)
    memory_labels = data.labels[memory_frames]
    similarity, index = nearest(vectors(data, c, d, model), vectors(data, a, b, model),
                                max(k for k, _ in settings))
    found = memory_labels[index]
    truth = data.labels[query_frames].tolist()
    results = {}
    for k, smooth in settings:
        errors = hits = needed = output = start = 0
        for _, a, b in query_split:
            end = start + b - a
            # Jeder Nachbar stimmt für seine Glosse, ähnlichere Nachbarn zählen mehr.
            votes = torch.zeros(b - a, len(data.vocabulary), device=DEVICE)
            votes.scatter_add_(1, found[start:end, :k], similarity[start:end, :k].clamp_min(0) ** 8)
            votes = nn.functional.avg_pool1d(votes.T[None], smooth, 1, smooth // 2)[0].T
            recognized = to_sequence(votes.argmax(1).tolist())
            reference = to_sequence(truth[start:end])
            wrong, right = compare(reference, recognized)
            errors, hits = errors + wrong, hits + right
            needed, output = needed + len(reference), output + len(recognized)
            start = end
        results[k, smooth] = (errors / needed, hits / needed, hits / max(output, 1))
    return results


def main():
    data = Data()
    for name, sentences in data.split.items():
        print(f"{name}: {len({s[0] for s in sentences})} Sendungen, {len(sentences)} Sätze")

    models = {"ohne Autoencoder": None}
    for latent_dim in LATENT_DIMS:
        print(f"Autoencoder mit {latent_dim} Werten:")
        models[f"Autoencoder {latent_dim}"] = train_autoencoder(data, latent_dim)

    known = data.split["train"] + data.split["val"]  # Speicher für die Endmessung: 543 Sendungen
    settings = list(product(NEIGHBORS, SMOOTHING))
    for name, model in models.items():
        print(f"\n=== {name} ===")
        val = test_signs(data, data.split["train"], data.split["val"], model)
        top1, top5, per_gloss = test_signs(data, known, data.split["test"], model)
        print(f"Test A: Top-1 {top1:.1%} | Top-5 {top5:.1%} | je Glosse gemittelt {per_gloss:.1%} "
              f"(Validierung Top-1 {val[0]:.1%})")

        # Einstellungen nur auf der Validierung wählen, dann einmal auf dem Test messen.
        choices = {}
        for length in WINDOW_LENGTHS:
            scores = test_sentences(data, data.split["train"], data.split["val"], model, length, settings)
            choices.update({(length, *setting): score for setting, score in scores.items()})
        length, k, smooth = best = min(choices, key=lambda c: choices[c][0])
        wer, recall, precision = test_sentences(data, known, data.split["test"], model, length,
                                                [(k, smooth)])[k, smooth]
        print(f"Test B: Fehlerrate (WER) {wer:.1%} | gefunden {recall:.1%} | Präzision {precision:.1%} "
              f"(Validierung WER {choices[best][0]:.1%}, Fenster {length}, k={k}, Glättung {smooth})")


if __name__ == "__main__":
    main()
