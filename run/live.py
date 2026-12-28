"""Live-Übersetzung: Webcam -> Posen -> Autoencoder -> kNN -> Glossen -> LLM -> deutscher Satz.

Aufruf aus dem Repo-Hauptordner:

    python -m run.live                     # Webcam und LLM
    python -m run.live --no-llm            # nur Glossen, startet schneller
    python -m run.live --video datei.mp4   # Video statt Webcam

Leertaste = Satz beginnen und beenden, Q = Ende.

Der erste Start trainiert den Autoencoder aus run/test_rwth.py und speichert ihn zusammen mit dem
kNN-Speicher in MODEL_FILE. Danach wird nur noch geladen. Zum Neutrainieren die Datei löschen.
"""

import argparse
import contextlib
import sys
import textwrap
import time

import cv2
import torch
from torch import nn

from autoencoder.cnn_model import CNNPoseAutoencoder
from autoencoder.run import ROOT
from run.test_rwth import (DEVICE, INPUT_FRAMES, POSE_DIR, Data, nearest, to_sequence,
                           train_autoencoder, vectors)

MODEL_FILE = ROOT / "autoencoder" / "outputs" / "live" / "live_model.pt"
LATENT_DIM = 512
WINDOW, NEIGHBORS, SMOOTHING = 6, 30, 13   # Fensterlänge, k und Glättung wie in Test B
FRAME_TIME = 1 / 25                       # RWTH hat 25 Bilder pro Sekunde
CROP_RATIO = 210 / 300                    # echtes Seitenverhältnis der RWTH-Videos (Hochformat)
FRAME_SIZE = (210, 260)                   # so gestaucht liegen die RWTH-Bilder vor


def build_model():
    """Trainiert wie in test_rwth.py und speichert alles, was live gebraucht wird."""
    data = Data()
    model = train_autoencoder(data, LATENT_DIM)

    # Data normalisiert die Posen, merkt sich die Werte aber nicht. Deshalb hier noch einmal berechnen.
    broadcasts = {name for name, _, _ in data.split["train"]}
    files = {p.name: p for p in POSE_DIR.glob("*/*.pt") if p.stem.split("_default-")[0] in broadcasts}
    raw = torch.cat([torch.load(p, map_location="cpu", weights_only=True)[0].float()
                     for p in files.values()])

    first, last, center = data.windows(data.split["train"] + data.split["val"], WINDOW)
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "mean": raw.mean(0), "std": raw.std(0).clamp_min(1e-4),
        "memory": vectors(data, first, last, model),   # kNN-Speicher: ein Vektor pro Frame
        "labels": data.labels[center],                 # dazu die Glosse als Nummer
        "vocabulary": data.vocabulary,                 # Nummer -> Glosse
    }, MODEL_FILE)


class Recording(Data):
    """Eine Aufnahme, die dieselben Funktionen zum Ausschneiden nutzt wie die Trainingsdaten."""

    def __init__(self, poses):
        self.poses = poses


class Recognizer:
    """Macht aus einer Liste von Posen eine Glossenfolge, genauso wie Test B in test_rwth.py."""

    def __init__(self):
        if not MODEL_FILE.exists():
            print("Erster Start: Autoencoder wird trainiert.")
            build_model()
        saved = torch.load(MODEL_FILE, map_location=DEVICE, weights_only=True)
        self.mean, self.std = saved["mean"], saved["std"]
        self.memory, self.labels, self.vocabulary = saved["memory"], saved["labels"], saved["vocabulary"]
        self.model = CNNPoseAutoencoder(INPUT_FRAMES, LATENT_DIM, num_points=len(self.mean)).to(DEVICE)
        self.model.load_state_dict(saved["model"])
        self.model.eval()

    @torch.inference_mode()
    def recognize(self, poses):
        if len(poses) < WINDOW:
            return []
        recording = Recording((torch.stack(poses).to(DEVICE) - self.mean) / self.std)
        first, last, _ = recording.windows([(None, 0, len(poses))], WINDOW)
        similarity, index = nearest(vectors(recording, first, last, self.model), self.memory, NEIGHBORS)
        # Jeder Nachbar stimmt für seine Glosse, danach über benachbarte Frames mitteln.
        votes = torch.zeros(len(poses), len(self.vocabulary), device=DEVICE)
        votes.scatter_add_(1, self.labels[index], similarity.clamp_min(0) ** 8)
        votes = nn.functional.avg_pool1d(votes.T[None], SMOOTHING, 1, SMOOTHING // 2)[0].T
        return [self.vocabulary[i] for i in to_sequence(votes.argmax(1).tolist())]


def load_video2pose():
    """Kays Video2Pose importiert und lädt sein Modell relativ zum Ordner data_processing."""
    folder = ROOT / "data_processing"
    sys.path.append(str(folder))
    from video2pose import Video2Pose
    with contextlib.chdir(folder):
        return Video2Pose(0.5)   # gleiche Schwelle wie in process_rwth.py


def prepare(frame):
    """Schneidet die Bildmitte auf das RWTH-Format zu und staucht sie auf dieselbe Größe."""
    height, width = frame.shape[:2]
    crop_width = min(width, round(height * CROP_RATIO))
    crop_height = min(height, round(crop_width / CROP_RATIO))
    x, y = (width - crop_width) // 2, (height - crop_height) // 2
    crop = frame[y:y + crop_height, x:x + crop_width]
    return crop, cv2.resize(crop, FRAME_SIZE, interpolation=cv2.INTER_AREA)


def show(crop, lines):
    """Zeigt das Bild gespiegelt mit Textzeilen. Erkannt wird immer auf dem ungespiegelten Bild."""
    image = cv2.resize(cv2.flip(crop, 1), (560, 800))
    y = 0
    for text, color in lines:
        for a, b in (("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("Ä", "Ae"), ("Ö", "Oe"), ("Ü", "Ue"), ("ß", "ss")):
            text = text.replace(a, b)   # Umlaute kann OpenCV nicht immer zeichnen
        for part in textwrap.wrap(text, 52)[-3:]:   # lange Texte umbrechen, höchstens 3 Zeilen
            cv2.rectangle(image, (0, y), (560, y + 28), (0, 0, 0), -1)
            cv2.putText(image, part, (10, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
            y += 28
    cv2.imshow("Live-Uebersetzung", image)


def main():
    parser = argparse.ArgumentParser(description="Übersetzt Gebärden live.")
    parser.add_argument("--camera", type=int, default=0, help="Nummer der Webcam")
    parser.add_argument("--video", help="Videodatei statt Webcam")
    parser.add_argument("--no-llm", action="store_true", help="nur Glossen ausgeben")
    args = parser.parse_args()

    recognizer = Recognizer()
    video2pose = load_video2pose()
    translator = None
    if not args.no_llm:
        from language_model.glossTranslator import GlossTranslator
        translator = GlossTranslator()

    def finish(poses, frames):
        glosses = recognizer.recognize(poses)
        print(f"\nBeide Hände erkannt in {len(poses)} von {frames} Bildern")
        print("Glossen:", " ".join(glosses) or "(keine)")
        sentence = ""
        if translator and glosses:
            sentence = translator.translate([g.removeprefix("loc-").upper() for g in glosses])
            print("Satz:   ", sentence)
        return glosses, sentence

    capture = cv2.VideoCapture(args.video if args.video else args.camera)
    if not capture.isOpened():
        raise SystemExit("Kamera oder Video lässt sich nicht öffnen.")

    recording = bool(args.video)   # ein Video wird von Anfang bis Ende als ein Satz behandelt
    poses, frames, glosses, sentence = [], 0, [], ""
    start, next_time, last_ms = time.perf_counter(), 0.0, -1
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        now = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000 if args.video else time.perf_counter() - start
        crop, small = prepare(frame)
        last_ms = max(last_ms + 1, int(now * 1000))   # MediaPipe verlangt steigende Zeiten
        pose, success = video2pose.image2pose(cv2.cvtColor(small, cv2.COLOR_BGR2RGB), last_ms)

        # Auf 25 Bilder pro Sekunde bringen: überzählige auslassen, bei langsamer Kamera wiederholen.
        if now - next_time > 0.25:   # nach einer Unterbrechung nicht nachholen
            next_time = now
        while next_time <= now:
            next_time += FRAME_TIME
            if recording:
                frames += 1
                if success:          # wie im Training: Bilder ohne beide Hände fallen weg
                    poses.append(pose)
                    if len(poses) % 5 == 0:
                        glosses = recognizer.recognize(poses)

        if args.video:
            continue
        show(crop, [
            ("AUFNAHME (Leertaste = fertig)" if recording else "Leertaste = Satz beginnen, Q = Ende",
             (0, 0, 255) if recording else (255, 255, 255)),
            ("Beide Haende erkannt" if success else "Haende/Gesicht fehlen, Bild zaehlt nicht",
             (0, 255, 0) if success else (0, 165, 255)),
            (" ".join(glosses), (255, 255, 255)),
            (sentence, (0, 255, 255)),
        ])
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):
            if recording:
                glosses, sentence = finish(poses, frames)
            else:
                poses, frames, glosses, sentence = [], 0, [], ""
            recording = not recording

    capture.release()
    cv2.destroyAllWindows()
    video2pose.landmarker.close()
    if args.video:
        finish(poses, frames)


if __name__ == "__main__":
    main()
