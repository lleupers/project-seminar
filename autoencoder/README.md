# Pose-Autoencoder

Alle Versuche starten vom Repository-Hauptordner mit:

```bash
python -m autoencoder.run
```

Vorher `ACTION` und bei Auswertungen `CHECKPOINT` in `run.py` setzen.
Aktuell stehen dort `ACTION = "evaluate"` und `CHECKPOINT = None`; ohne
Checkpoint endet der Aufruf daher mit einer entsprechenden Fehlermeldung.

Python ab 3.12 und die Pakete aus `requirements.txt` werden benötigt.
Die Einstellungen stehen oben in `run.py`. Optional überschreiben `--action` und
`--checkpoint` die dort eingetragenen Werte:

```bash
python -m autoencoder.run --action train
python -m autoencoder.run --action evaluate --checkpoint "autoencoder/outputs/.../autoencoder.pt"
python -m autoencoder.run --action export --checkpoint "autoencoder/outputs/.../autoencoder.pt"
python -m autoencoder.run --action knn --checkpoint "autoencoder/outputs/.../autoencoder.pt"
python -m autoencoder.run --action mpjpe --checkpoint "autoencoder/outputs/.../autoencoder.pt"
```

Der Checkpoint kann auch als Trainingsordner angegeben werden. Ein Modell muss dabei
nicht angegeben werden: MLP/CNN, Fenstergröße und Latent-Dimension stammen aus dem
Checkpoint. `MODEL` wird ausschließlich für neues Training verwendet. Für neues
Training `CHECKPOINT = None` lassen; bestehende Checkpoints werden nicht weitertrainiert.

## Einstellungen

| Einstellung | Bedeutung |
| --- | --- |
| `ACTION` | `train`, `evaluate`, `export`, `knn` oder `mpjpe` |
| `MODEL` | `mlp` oder `cnn` für neues Training |
| `WINDOW_SIZE` | Frames pro Trainingsfenster, standardmäßig 225 (9 Sekunden bei 25 FPS) |
| `LATENT_DIM` | Länge des Latent-Vektors, standardmäßig 512 |
| `EPOCHS` | Maximale Trainingsdauer, standardmäßig 300 |
| `CHECKPOINT` | Pfad zur gespeicherten `autoencoder.pt` oder zu ihrem Trainingsordner |
| `SPLIT` | `validation` oder `test` für `evaluate` und `mpjpe`; Export und kNN verwenden immer die SignDict-Train-/Test-Dateien |
| `POSE_DIR` | Pose-Daten für Training und Rekonstruktionsauswertung |
| `SIGNDICT_DIR` | SignDict-Daten mit `train/` und `test/` für den Export |
| `OUTPUT_DIR` | Optionaler Ausgabeordner; Standardziele je Aktion siehe unten |

`WINDOW_SIZE`, `LATENT_DIM` und `MODEL` gelten für neues Training. Auswertung und Export
lesen Architektur und Fenstergröße aus dem Checkpoint. Eine neue Fenstergröße erfordert
ein entsprechend trainiertes Modell. Checkpoints benötigen die beim Training gespeicherten
Modellmetadaten; historische Formate werden nicht unterstützt.
MPJPE unterstützt derzeit nur CNN-Checkpoints.

## Typischer Ablauf

1. `ACTION = "train"`, `CHECKPOINT = None` und Modell, Fenstergröße, Latent-Dimension sowie Epochenzahl einstellen.
2. Starten. Den ausgegebenen Checkpoint-Pfad in `CHECKPOINT` eintragen.
3. Mit `ACTION = "evaluate"` MSE und Trustworthiness berechnen und GIFs erzeugen.
4. Mit `ACTION = "export"` die SignDict-Vektoren exportieren.
5. Mit `ACTION = "knn"` Accuracy für k=1 und k=3 sowie Top-5-Accuracy berechnen.
6. Optional mit `ACTION = "mpjpe"` die zusätzlichen CNN-Pose-Metriken auswerten.

Für kNN muss `OUTPUT_DIR` auf denselben CSV-Ordner wie beim Export zeigen;
bei `None` liegen die CSVs neben dem Checkpoint. Training legt immer einen neuen
Zeitstempelordner an. Vorhandene Trainingsläufe werden nicht überschrieben.
Erneute Auswertungen und Exporte im selben Ordner ersetzen ihre Ergebnisdateien.

Bei `OUTPUT_DIR = None` gelten folgende Ziele:

- `train`: Neuer Trainingsordner unter `autoencoder/outputs/windows_<WINDOW_SIZE>/<MODEL>/`.
- `evaluate`: `evaluation.csv` und GIFs im Checkpoint-Ordner.
- `export`: `signdict_train.csv` und `signdict_test.csv` im Checkpoint-Ordner.
- `knn`: Liest die CSVs aus dem Checkpoint-Ordner und gibt Ergebnisse im Terminal aus.
- `mpjpe`: `<SPLIT>.csv` und `<SPLIT>.manifest.json` unter `autoencoder/outputs/evaluation/`.
  Das Manifest dokumentiert die ausgewerteten Dateien und Framebereiche.

Die Rekonstruktionsauswertung speichert zusätzlich `evaluation.csv` neben den GIFs
(standardmäßig im Checkpoint-Ordner). Sie enthält Checkpoint-Pfad, Modelltyp, Split,
Epoche, Fenstergröße, Latent-Dimension, Fensteranzahl, MSE, Trustworthiness samt k
und Rechengerät. Pro Checkpoint und Split bleibt eine Zeile erhalten; erneutes
Auswerten aktualisiert diese Zeile. Validation und Test bleiben getrennt gespeichert.
Bei weniger als elf Fenstern bleibt Trustworthiness leer, da sie nicht berechnet wird.

## Was passiert im Code?

- `dataset.py`: Lädt Tensoren `[Frames, 88, 3]` und bildet vollständige, nicht
  überlappende Fenster. Unvollständige Trainingsfenster entfallen.
- `mlp.py`: MLP-Autoencoder mit vollständig verbundenen Schichten und ReLU.
  Ein Fenster wird flachgezogen, komprimiert und wieder rekonstruiert.
- `cnn_model.py`: CNN-Autoencoder mit Faltungen entlang der Zeitachse.
  Die 88 × 3 Koordinaten dienen als 264 Kanäle.
- `train.py`: Gemeinsames Training mit Adam und MSE. Aufteilung nach Dateien
  in ungefähr 80 % Training und 20 % Validierung, Seed 42. Speichert den besten
  Validierungscheckpoint; Abbruch nach zehn Epochen ohne Verbesserung.
- `load_checkpoint.py`: Lädt MLP/CNN anhand des Modelltyps und der gespeicherten Konfiguration.
- `evaluate.py`: Rekonstruktions-MSE, Trustworthiness (k=5, mindestens elf Fenster)
  und GIFs für Median und 90. Perzentil des Fensterfehlers. GIFs zeigen XY-Koordinaten.
- `mpjpe_evaluate.py`: MPJPE gesamt, Hände und übrige Punkte sowie Geschwindigkeitsfehler.
  Vergleiche unterschiedlicher Fenstergrößen verwenden gemeinsame Framebereiche.
- `export.py`: Ein Latent-Vektor pro SignDict-Fenster. Kurze Clips und Restfenster
  werden mit Randposen aufgefüllt. Labels kommen aus den Dateinamen.
- `run.py`: Einstellungen und Aufruf des gewählten Ablaufs, einschließlich kNN
  aus `k_nearest_neighbor/`.

Der Export erzeugt `signdict_train.csv` und `signdict_test.csv` mit Metadaten und
`z0` bis `z<N-1>`. Train und Test verwenden denselben Encoder. Die bisherige
Median-/Mittelwertaggregation und der separate RWTH-CSV-Export wurden entfernt.
Imports aus `data_processing` bleiben bestehen; es gibt keine Imports aus `prototype`.
