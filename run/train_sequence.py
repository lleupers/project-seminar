"""Classifier und CTC direkt auf ganzen Sätzen, ohne Autoencoder und ohne kNN.

Aufruf aus dem Repo-Hauptordner:  python -m run.train_sequence

Ein Netz liest den ganzen Satz und gibt für jeden Frame Wahrscheinlichkeiten über alle Glossen aus:
    Posen -> 1D-Faltungen (kurze Bewegungen) -> BiGRU (Zusammenhang im Satz) -> Glosse

Dasselbe Netz wird auf drei Arten trainiert:
    frame      Classifier: Für jeden Frame ist die Glosse vorgegeben (automatische Zuordnung).
    ctc        Nur die Reihenfolge der Glossen ist vorgegeben, nicht wann sie gebärdet werden.
               Klasse 0 dient als "Blank", also "hier keine neue Glosse".
    frame+ctc  Erst als Classifier trainieren, dann mit CTC weitertrainieren.

Aufteilung und Maße kommen aus run/test_rwth.py. Wie lange trainiert und wie stark geglättet wird,
entscheidet nur die Validierung. Die 100 Testsendungen werden am Ende einmal gemessen.

Hinweis: Auch die Glossenfolge für CTC und WER stammt aus den automatischen Frame-Glossen.
"""

import argparse
import copy
import random
import time

import torch
from torch import nn

from run import test_rwth
from run.test_rwth import DEVICE, PAUSE, compare, to_sequence

OUTPUT = test_rwth.ROOT / "autoencoder" / "outputs" / "sequence"
BATCH = 16
SMOOTHING = (1, 5, 9, 13, 17)


class SequenceModel(nn.Module):
    def __init__(self, num_glosses, hidden=384, dropout=0.4):
        super().__init__()
        # Eingabe pro Frame: 90 Punkte * 3 Koordinaten, dazu die Bewegung zum vorigen Frame.
        self.conv = nn.Sequential(
            nn.Conv1d(540, hidden, 5, padding=2), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, 5, padding=2), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
        )
        self.gru = nn.GRU(hidden, hidden, num_layers=2, bidirectional=True, batch_first=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(2 * hidden, num_glosses)

    def features(self, poses, lengths):
        """Vektor pro Frame vor der letzten Schicht (könnte auch ein kNN nutzen)."""
        motion = torch.diff(poses, dim=1, prepend=poses[:, :1])
        x = torch.cat([poses, motion], dim=2).transpose(1, 2)
        x = self.conv(x).transpose(1, 2)
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        return nn.utils.rnn.pad_packed_sequence(self.gru(packed)[0], batch_first=True)[0]

    def forward(self, poses, lengths):
        return self.output(self.dropout(self.features(poses, lengths)))


def vary_body(data, x):
    """Verändert die Posen eines Satzes so, als würde eine andere Person vor einer anderen Kamera stehen."""
    raw = x * data.std + data.mean  # Mund und Arme in echten Koordinaten drehen und strecken
    parts = []
    for a, b in ((0, 40), (40, 48)):
        skew = torch.zeros(3, 3, device=DEVICE)
        skew[0, 1], skew[0, 2], skew[1, 2] = torch.randn(3, device=DEVICE) * 0.12  # meist unter 15 Grad
        scale = 1 + 0.1 * torch.randn(3, device=DEVICE)  # breiter, höher, tiefer
        parts.append(raw[:, a:b] @ torch.matrix_exp(skew - skew.T) * scale)
    parts.append(raw[:, 48:])  # die Hände hat Kays Code schon fest ausgerichtet, also nicht drehen
    x = (torch.cat(parts, dim=1) - data.mean) / data.std
    # Andere Körpermaße: jeder Punkt ist im ganzen Satz gleich verschoben.
    return x + 0.2 * torch.randn(1, 90, 3, device=DEVICE)


def make_batch(data, sentences, augment=False, variation=0.0):
    """Sätze auf gleiche Länge auffüllen. Label -1 heißt: aufgefüllt, zählt nicht."""
    poses, labels = [], []
    for _, a, b in sentences:
        frames = torch.arange(a, b, device=DEVICE)
        vary = random.random() < variation  # nur ein Teil der Sätze wird verändert
        if augment:  # Tempo zufällig um bis zu 20 % (35 %) ändern und leicht verrauschen
            spread = 0.35 if vary else 0.2
            steps = int((b - a) * random.uniform(1 - spread, 1 + spread))
            frames = torch.linspace(a, b - 1, steps, device=DEVICE).round().long()
        x = data.poses[frames]
        x = (vary_body(data, x) if vary else x).flatten(1)
        poses.append(x + 0.05 * torch.randn_like(x) if augment else x)
        labels.append(data.labels[frames])
    lengths = torch.tensor([len(x) for x in poses])
    pad = nn.utils.rnn.pad_sequence
    return pad(poses, batch_first=True), pad(labels, batch_first=True, padding_value=-1), lengths


def loss_function(mode, logits, labels, lengths, weights=None):
    if mode == "frame":
        return nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=-1,
                                           label_smoothing=0.1, weight=weights)
    targets = [to_sequence(row[:n]) for row, n in zip(labels.tolist(), lengths.tolist())]
    return nn.functional.ctc_loss(
        logits.log_softmax(2).transpose(0, 1),
        torch.tensor([g for t in targets for g in t]), lengths,
        torch.tensor([len(t) for t in targets]), blank=PAUSE, zero_infinity=True)


@torch.inference_mode()
def evaluate(model, data, sentences, smoothings):
    """Für jede Glättung: (WER, gefunden, Präzision, Anteil richtiger Frames)."""
    model.eval()
    totals = {s: [0, 0, 0, 0] for s in smoothings}  # Fehler, Treffer, ausgegeben, richtige Frames
    needed = frames = 0
    for i in range(0, len(sentences), 32):
        poses, labels, lengths = make_batch(data, sentences[i:i + 32])
        probabilities = model(poses, lengths).softmax(2)
        for p, truth, n in zip(probabilities, labels, lengths.tolist()):
            truth = truth[:n]
            reference = to_sequence(truth.tolist())
            needed, frames = needed + len(reference), frames + n
            for s in smoothings:
                # Über s Frames mitteln, damit einzelne Ausreißer keine eigene Glosse werden.
                smooth = nn.functional.avg_pool1d(p[:n].T[None], s, 1, s // 2, count_include_pad=False)
                guess = smooth[0].argmax(0)
                recognized = to_sequence(guess.tolist())
                wrong, right = compare(reference, recognized)
                for k, value in enumerate((wrong, right, len(recognized), (guess == truth).sum().item())):
                    totals[s][k] += value
    return {s: (w / needed, r / needed, r / max(out, 1), f / frames) for s, (w, r, out, f) in totals.items()}


def gloss_weights(data, power):
    """Seltene Glossen zählen im Training mehr: Gewicht = Häufigkeit ** -power, im Mittel 1."""
    frames = torch.cat([data.labels[a:b] for _, a, b in data.split["train"]])
    count = torch.bincount(frames, minlength=len(data.vocabulary)).float()
    weights = count.clamp_min(20) ** -power
    return weights / (weights * count).sum() * count.sum()


def train(data, mode, epochs, learning_rate, start=None, seed=42, hidden=384, variation=0.0, rare=0.0):
    """Trainiert und behält den Stand mit der kleinsten WER auf der Validierung."""
    random.seed(seed)
    torch.manual_seed(seed)
    model = SequenceModel(len(data.vocabulary), hidden).to(DEVICE)
    weights = gloss_weights(data, rare) if rare else None
    if start is not None:
        model.load_state_dict(start.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-2)
    sentences = list(data.split["train"])
    steps = epochs * (len(sentences) // BATCH)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, learning_rate, steps, pct_start=0.15)
    smoothings = SMOOTHING if mode == "frame" else (1,)  # CTC braucht keine Glättung
    best, best_score, begin = None, (9.0, None), time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(sentences)
        total = 0.0
        for i in range(steps // epochs):
            poses, labels, lengths = make_batch(data, sentences[i * BATCH:(i + 1) * BATCH],
                                                 augment=True, variation=variation)
            loss = loss_function(mode, model(poses, lengths), labels, lengths, weights)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total += loss.item()
        if epoch % 2 == 0 or epoch == epochs:
            scores = evaluate(model, data, data.split["val"], smoothings)
            smooth = min(scores, key=lambda s: scores[s][0])
            if scores[smooth][0] < best_score[0]:
                best, best_score = copy.deepcopy(model), (scores[smooth][0], smooth)
            print(f"  {mode} Epoche {epoch:2d}: Verlust {total / (steps // epochs):.3f} | Validierung "
                  f"WER {scores[smooth][0]:.1%} (Glättung {smooth}) | {time.time() - begin:.0f} s", flush=True)
    return best, best_score[1], best_score[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", nargs="+", default=["frame", "ctc", "frame+ctc"])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-test", action="store_true", help="nur Validierung, zum Ausprobieren")
    parser.add_argument("--hidden", type=int, default=384, help="Größe des Netzes")
    parser.add_argument("--variation", type=float, default=0.0,
                        help="Anteil der Sätze, in denen Körpermaße und Haltung zufällig verändert werden")
    parser.add_argument("--rare", type=float, default=0.0, help="seltene Glossen stärker gewichten, z. B. 0.3")
    parser.add_argument("--name", default="", help="Zusatz für den Dateinamen")
    args = parser.parse_args()
    options = {"seed": args.seed, "hidden": args.hidden, "variation": args.variation, "rare": args.rare}

    data = test_rwth.Data()
    for name, sentences in data.split.items():
        print(f"{name}: {len({s[0] for s in sentences})} Sendungen, {len(sentences)} Sätze")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    classifier = None
    for mode in args.modes:
        if mode == "frame+ctc":
            if classifier is None:
                classifier = train(data, "frame", args.epochs, 1e-3, **options)[0]
            model, smooth, val = train(data, "ctc", args.epochs // 2, 3e-4, start=classifier, **options)
        else:
            model, smooth, val = train(data, mode, args.epochs, 1e-3, **options)
        if mode == "frame":
            classifier = model
        line = f"=== {mode}: Validierung WER {val:.1%}"
        if not args.no_test:
            wer, recall, precision, frames = evaluate(model, data, data.split["test"], [smooth])[smooth]
            line += (f" | Test WER {wer:.1%}, gefunden {recall:.1%}, Präzision {precision:.1%}, "
                     f"Frames richtig {frames:.1%}")
        print(line, flush=True)
        torch.save({"model": model.state_dict(), "vocabulary": data.vocabulary, "smoothing": smooth, "hidden": args.hidden,
                    "mean": data.mean, "std": data.std},  # Normalisierung, wird in run/live.py gebraucht
                   OUTPUT / f"{mode.replace('+', '_')}{args.name}_seed{args.seed}.pt")


if __name__ == "__main__":
    main()
