"""Live-Übersetzung: Webcam -> Posen -> Classifier -> Glossen -> LLM -> deutscher Satz.

Aufruf aus dem Repo-Hauptordner:

    python -m run.live                     # Webcam und LLM
    python -m run.live --no-llm            # nur Glossen, startet schneller
    python -m run.live --video datei.mp4   # Video statt Webcam
    python -m run.live --save lorenz       # eigene Testaufnahmen, Auswertung mit run/test_own_signs.py

Leertaste = Satz beginnen und beenden, Q = Ende.

Mit --save gibt das Fenster Glossen vor. Gespeichert werden nur die Posen (Punkte), kein Video und kein Bild,
und nur lokal in OWN_SIGNS. Den Ordner ignoriert git. Ohne --save wird nichts gespeichert.

Das Modell kommt aus run/train_sequence.py und muss vorher einmal trainiert sein.
"""

import argparse
import contextlib
import sys
import textwrap
import time

import cv2
import torch
from torch import nn

from run.test_rwth import DEVICE, ROOT, to_sequence
from run.train_sequence import OUTPUT, SequenceModel

MODEL_FILE = OUTPUT / "frame_halb_rare_seed42.pt"   # mit veränderten Posen trainiert, robuster bei neuen Personen
OWN_SIGNS = OUTPUT.parent / "own_signs"   # hier landen Aufnahmen mit --save
OWN_GLOSSES = ("regen sonne wolke schnee wind gewitter nebel sturm morgen heute nacht abend "
               "wetter warm kalt stark berg fluss nord sued").split()   # häufig in den Trainingsdaten
REPEATS = 3                               # so oft wird jede Glosse aufgenommen
MIN_FRAMES = 10                           # kürzere Aufnahmen nicht auswerten
FRAME_TIME = 1 / 25                       # RWTH hat 25 Bilder pro Sekunde
RWTH_RATIO = 210 / 300                    # echtes Seitenverhältnis der RWTH-Videos (Hochformat)
FRAME_SIZE = (630, 780)                   # gleiche Stauchung wie RWTH (210 x 260), nur dreimal so groß
WINDOW_WIDTH = 960                        # Breite des Fensters auf dem Bildschirm


class Recognizer:
    """Macht aus den Posen einer Aufnahme eine Glossenfolge, genauso wie in train_sequence.py."""

    def __init__(self, path=MODEL_FILE):
        if not path.exists():
            raise SystemExit("Kein Modell gefunden. Zuerst ausführen: python -m run.train_sequence "
                             "--modes frame --variation 0.5 --rare 0.3 --name _halb_rare")
        saved = torch.load(path, map_location=DEVICE, weights_only=True)
        self.mean, self.std = saved["mean"], saved["std"]
        self.vocabulary, self.smoothing = saved["vocabulary"], saved["smoothing"]
        self.model = SequenceModel(len(self.vocabulary), saved.get("hidden", 384)).to(DEVICE)
        self.model.load_state_dict(saved["model"])
        self.model.eval()

    @torch.inference_mode()
    def recognize(self, poses):
        """poses: Tensor [Frames, 90, 3], so wie Kays Datenverarbeitung ihn liefert."""
        if poses is None or len(poses) < MIN_FRAMES:
            return []
        x = ((poses.float().to(DEVICE) - self.mean) / self.std).flatten(1)
        p = self.model(x[None], torch.tensor([len(x)]))[0].softmax(1)
        s = self.smoothing   # über s Frames mitteln, wie bei der Messung
        p = nn.functional.avg_pool1d(p.T[None], s, 1, s // 2, count_include_pad=False)[0]
        return [self.vocabulary[i] for i in to_sequence(p.argmax(0).tolist())]


def load_video2pose():
    """Kays Video2Pose importiert und lädt seine Dateien relativ zum Ordner data_processing."""
    folder = ROOT / "data_processing"
    sys.path.append(str(folder))
    from video2pose import Video2Pose
    with contextlib.chdir(folder):
        return Video2Pose(0.5)   # gleiche Schwelle wie in process_rwth.py


def hands_found(video2pose):
    """Welche Hände im letzten Bild erkannt wurden: (links, rechts)."""
    return tuple(video2pose.sequence[key][-1] is not None for key in ("left_hand", "right_hand"))


def drop_frames(video2pose, keep):
    """Kürzt den Bildspeicher von Video2Pose auf die ersten keep Bilder."""
    for frames in video2pose.sequence.values():
        del frames[keep:]


def repeat_frame(video2pose):
    """Nimmt das letzte Bild noch einmal auf, wenn die Kamera langsamer als 25 Bilder/s ist."""
    for frames in video2pose.sequence.values():
        frames.append(frames[-1])


def current_poses(video2pose):
    """Bisherige Aufnahme als Tensor, Lücken mit Kays patch_holes gefüllt.

    Gerechnet wird auf einer Kopie, damit die Aufnahme weiterlaufen kann. get_sequence() würde den
    Speicher leeren und MediaPipe neu laden.
    """
    original = video2pose.sequence
    if not any(pose is not None for frames in original.values() for pose in frames):
        return None
    video2pose.sequence = {key: list(frames) for key, frames in original.items()}
    video2pose.patch_holes()
    parts = [torch.stack(video2pose.sequence[key]) for key in ("mouth", "arms", "left_hand", "right_hand")]
    video2pose.sequence = original
    return torch.cat(parts, dim=1)


def prepare(frame):
    """Füllt das ganze Kamerabild oben und unten schwarz auf, bis es das RWTH-Format hat.

    So bleibt die volle Breite nutzbar. Nur stauchen ginge nicht, das würde die Armpunkte verzerren.
    """
    height, width = frame.shape[:2]
    missing = max(0, round(width / RWTH_RATIO) - height)
    full = cv2.copyMakeBorder(frame, missing // 2, missing - missing // 2, 0, 0, cv2.BORDER_CONSTANT)
    return cv2.resize(full, FRAME_SIZE, interpolation=cv2.INTER_AREA)


def show(frame, lines):
    """Zeigt das Bild gespiegelt mit Textzeilen. Erkannt wird immer auf dem ungespiegelten Bild."""
    height = round(WINDOW_WIDTH * frame.shape[0] / frame.shape[1])
    image = cv2.resize(cv2.flip(frame, 1), (WINDOW_WIDTH, height))
    y = 0
    for text, color in lines:
        for a, b in (("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("Ä", "Ae"), ("Ö", "Oe"), ("Ü", "Ue"), ("ß", "ss")):
            text = text.replace(a, b)   # Umlaute kann OpenCV nicht immer zeichnen
        for part in textwrap.wrap(text, 90)[-3:]:   # lange Texte umbrechen, höchstens 3 Zeilen
            cv2.rectangle(image, (0, y), (WINDOW_WIDTH, y + 28), (0, 0, 0), -1)
            cv2.putText(image, part, (10, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
            y += 28
    cv2.imshow("Live-Uebersetzung", image)


def main():
    parser = argparse.ArgumentParser(description="Übersetzt Gebärden live.")
    parser.add_argument("--camera", type=int, default=0, help="Nummer der Webcam")
    parser.add_argument("--video", help="Videodatei statt Webcam")
    parser.add_argument("--no-llm", action="store_true", help="nur Glossen ausgeben")
    parser.add_argument("--save", metavar="NAME", help="vorgegebene Glossen aufnehmen und Posen speichern")
    args = parser.parse_args()

    todo, saved = [], []   # offene und in diesem Lauf gespeicherte Aufnahmen
    if args.save:
        folder = OWN_SIGNS / args.save
        folder.mkdir(parents=True, exist_ok=True)
        files = [folder / f"{gloss}_{i}.pt" for i in range(1, REPEATS + 1) for gloss in OWN_GLOSSES]
        todo = [file for file in files if not file.exists()]   # später weitermachen ist möglich
        args.no_llm = True
        print(f"{len(todo)} von {len(files)} Aufnahmen offen. Ordner: {folder}")

    recognizer = Recognizer()
    video2pose = load_video2pose()
    translator = None
    if not args.no_llm:
        from language_model.glossTranslator import GlossTranslator
        translator = GlossTranslator()

    def finish():
        glosses = recognizer.recognize(current_poses(video2pose))
        frames = len(video2pose.sequence["arms"])
        print(f"\nAufnahme: {frames} Bilder, mindestens eine Hand erkannt in {with_hand}")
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
    with_hand, glosses, sentence = 0, [], ""
    start, next_time, last_ms = time.perf_counter(), 0.0, -1
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        now = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000 if args.video else time.perf_counter() - start
        small = prepare(frame)
        last_ms = max(last_ms + 1, int(now * 1000))   # MediaPipe verlangt steigende Zeiten
        before = len(video2pose.sequence["arms"])
        video2pose.add_image(cv2.cvtColor(small, cv2.COLOR_BGR2RGB), last_ms)
        left, right = hands_found(video2pose)

        # Auf 25 Bilder pro Sekunde bringen: überzählige auslassen, bei langsamer Kamera wiederholen.
        if now - next_time > 0.25:   # nach einer Unterbrechung nicht nachholen
            next_time = now
        count = 0
        while next_time <= now:
            next_time += FRAME_TIME
            count += 1
        if not recording or count == 0:
            drop_frames(video2pose, before)
        else:
            for _ in range(count - 1):
                repeat_frame(video2pose)
            with_hand += count * (left or right)
            if not args.video and (before + count) // 10 > before // 10:   # etwa alle 10 Bilder
                glosses = recognizer.recognize(current_poses(video2pose))

        if args.video:
            continue
        task = []
        if args.save:
            word = todo[0].stem.rsplit("_", 1)[0].upper() if todo else "FERTIG, alles aufgenommen"
            task = [(f"Bitte gebaerden: {word}   (noch {len(todo)}, Z = letzte wiederholen)", (0, 255, 255))]
        show(frame, task + [
            ("AUFNAHME (Leertaste = fertig)" if recording else "Leertaste = Satz beginnen, Q = Ende",
             (0, 0, 255) if recording else (255, 255, 255)),
            ({2: "Beide Haende erkannt", 1: "Eine Hand erkannt", 0: "Keine Hand erkannt"}[left + right],
             (0, 255, 0) if left or right else (0, 165, 255)),
            (" ".join(glosses), (255, 255, 255)),
            (sentence, (0, 255, 255)),
        ])
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):
            if recording:
                glosses, sentence = finish()
                if todo and with_hand >= MIN_FRAMES:   # Posen und die vorgegebene Glosse speichern
                    torch.save((current_poses(video2pose), todo[0].stem.rsplit("_", 1)[0]), todo[0])
                    saved.append(todo.pop(0))
                elif todo:
                    print("Nicht gespeichert: zu kurz oder keine Hand erkannt. Bitte noch einmal.")
            else:
                drop_frames(video2pose, 0)
                with_hand, glosses, sentence = 0, [], ""
            recording = not recording
        if key == ord("z") and saved and not recording:   # letzte Aufnahme löschen und wiederholen
            saved[-1].unlink()
            todo.insert(0, saved.pop())

    capture.release()
    cv2.destroyAllWindows()
    video2pose.landmarker.close()
    if args.video:
        finish()


if __name__ == "__main__":
    main()
