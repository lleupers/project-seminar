# Befehle und Flags für Autoencoder und kNN

Alle Befehle im **Repository-Hauptordner** und mit aktivierter Python-Umgebung ausführen. Pfade dürfen absolut oder relativ zum aktuellen Arbeitsverzeichnis sein. Pfade mit Leerzeichen in Anführungszeichen setzen.

Für alle unten aufgeführten CLI-Skripte zeigt `-h` oder `--help` die verfügbaren Optionen an, zum Beispiel:

```bash
python -m autoencoder.train --help
```

## `train.py`: MLP trainieren

```bash
python -m autoencoder.train --latent-dim 64 --epochs 100
```

| Flag | Bedeutung | Standard |
| --- | --- | --- |
| `--data-dir PFAD` | Ordner der Pose-Tensoren. Nutzt den Unterordner `train/`, falls vorhanden. Ohne `train/` und `test/` werden die `.pt`-Dateien direkt im angegebenen Ordner verwendet. | `data_processing/poses/rwth/` |
| `--output-dir PFAD` | Basisordner, in dem ein neuer Trainingsordner angelegt wird. | `autoencoder/outputs/windows_<WINDOW_SIZE>/` |
| `--epochs N` | Maximale Anzahl an Epochen, mindestens 1. | `300` |
| `--latent-dim N` | Dimension des Latent-Vektors, mindestens 1. | `256` aus `model.py` |

Jeder Lauf speichert den besten Validierungscheckpoint unter:

```text
<output-dir>/mlp_latent_<dim>_<timestamp>/autoencoder.pt
```

Der vollständige Checkpoint-Pfad wird im Terminal ausgegeben. Nach 10 Epochen ohne Verbesserung wird das Training vorzeitig beendet.

## `cnn_train.py`: CNN trainieren

```bash
python -m autoencoder.cnn_train --latent-dim 128 --epochs 100
```

| Flag | Bedeutung | Standard |
| --- | --- | --- |
| `--data-dir PFAD` | Pose-Daten; dieselbe Ordnerlogik wie beim MLP-Training. | `data_processing/poses/rwth/` |
| `--output-dir PFAD` | Basisordner für neue Trainingsordner. | `autoencoder/outputs/windows_<WINDOW_SIZE>/cnn/` |
| `--epochs N` | Maximale Anzahl an Epochen, mindestens 1. | `300` |
| `--latent-dim N` | Dimension des Latent-Vektors, mindestens 1. | `128` aus `cnn_model.py` |

Speicherort des besten Checkpoints:

```text
<output-dir>/cnn_latent_<dim>_<timestamp>/autoencoder.pt
```

## `evaluate.py`: MSE, Trustworthiness und GIFs

Die bisherige Auswertung bleibt separat erhalten. Sie erzeugt Median- und P90-Rekonstruktionen als GIFs und gibt MSE und Trustworthiness aus. `RUN_ORDNER` durch den gewünschten Trainingsordner ersetzen:

```bash
python -m autoencoder.evaluate --checkpoint "RUN_ORDNER" --split test
```

| Flag | Bedeutung | Standard |
| --- | --- | --- |
| `--checkpoint PFAD` | Checkpoint-Datei oder Trainingsordner mit `autoencoder.pt`. | Alte Ordnerlogik, siehe unten |
| `--data-dir PFAD` | Pose-Datenwurzel für gespeicherte Validation-Dateien und `test/`. | `data_processing/poses/rwth/` |
| `--output-dir PFAD` | Zielordner der GIFs. | Ordner des Checkpoints |
| `--split validation` bzw. `--split test` | Nur einen Split auswerten. | Beide Splits |
| `--model mlp` bzw. `--model cnn` | Architektur explizit vorgeben. | Automatische Erkennung |

Die Fenstergröße wird direkt aus dem Checkpoint gelesen; 50- und 225-Frame-Modelle können nacheinander ohne Änderung der globalen `WINDOW_SIZE` ausgewertet werden. CNN-Architekturen werden mit demselben Checkpoint-Lader wie bei `mpjpe_evaluate.py` wiederhergestellt. GIFs, MSE und Trustworthiness bleiben Teil dieser separaten Auswertung.

## `mpjpe_evaluate.py`: Checkpoints anhand von 3D-Pose-Metriken vergleichen

Ohne Argumente werden alle vorhandenen CNN-Checkpoints unter `autoencoder/outputs/` auf ihrem gespeicherten Validation-Split verglichen:

```bash
python -m autoencoder.mpjpe_evaluate
```

Es werden ausschließlich trainierte Checkpoints und echte Pose-Dateien geladen. Fenstergröße und Latent-Dimension stammen aus dem jeweiligen Checkpoint und sind unabhängig von der aktuellen globalen `WINDOW_SIZE`. Für einzelne oder mehrere Trainingsläufe:

```bash
python -m autoencoder.mpjpe_evaluate --checkpoint "RUN_ORDNER"
python -m autoencoder.mpjpe_evaluate --checkpoint "RUN_A" "RUN_B" --output "vergleich.json"
python -m autoencoder.mpjpe_evaluate --checkpoint "RUN_ORDNER" --split test
```

Zum Beispiel ausschließlich den 125-Frame-Lauf mit 512 Latent-Dimensionen testen:

```bash
python -m autoencoder.mpjpe_evaluate --checkpoint "autoencoder/outputs/windows_125/cnn/cnn_latent_512_20261215_115111_078058"
```

Neue CNN-Trainingscheckpoints speichern die Architektur als `cnn_config`: Kanäle, Kernelgröße, Stride, Padding und Aktivierung. Diese Einstellungen werden unabhängig vom aktuellen Modell-Code wiederhergestellt und in der Vergleichstabelle ausgegeben. Ältere Checkpoints ohne diese Metadaten unterstützen das ursprüngliche Profil (64/128 Kanäle, Kernel 5, Stride 3, Padding 2, ReLU) und die aktuelle CNN-Konfiguration, wenn die Gewichtsdimensionen eindeutig passen. Stride, Padding und Aktivierung sind nicht vollständig aus Gewichten rekonstruierbar; unbekannte oder mehrdeutige Profile werden vor der Evaluation mit einer Fehlermeldung abgewiesen. Die Modell-Datei und ihre globalen Konstanten werden beim Laden nicht verändert.

| Flag | Bedeutung | Standard |
| --- | --- | --- |
| `--checkpoint PFAD [PFAD ...]` | Eine oder mehrere `.pt`-Dateien bzw. Trainingsordner mit `autoencoder.pt`. | Alle CNN-Checkpoints unter `autoencoder/outputs/` |
| `--data-dir PFAD` | Pose-Datenwurzel. Validierungsdateien werden anhand der relativen Pfade im Checkpoint geladen; Testdateien aus `test/`. | `data_processing/poses/rwth/` |
| `--output-dir PFAD` | Zielordner für die Ergebnistabelle und das Manifest. | `autoencoder/outputs/evaluation/` |
| `--output PFAD` | Expliziter CSV- oder JSON-Pfad; alternativ zu `--output-dir`. | `<output-dir>/<split>.csv` |
| `--split validation` bzw. `--split test` | Gewählter Split. | `validation` |
| `--device GERÄT` | Inferenzgerät, z. B. `cpu` oder `cuda:0`. | CUDA, falls verfügbar; sonst CPU |
| `--batch-size N` | Batchgröße für die Inferenz. | `32` |
| `--num-workers N` | DataLoader-Worker; Dateien werden ohne Duplikate aufgeteilt. | `0` |

Die Tabelle enthält `MPJPE_total`, `MPJPE_hands`, `MPJPE_body` und `Velocity_error`. Hände sind die Punkte 46–87; die übrigen 46 Punkte enthalten Mund und Arme. Abstände haben die Einheit der Eingabekoordinaten, Geschwindigkeitsfehler die Einheit pro Frame.

Verglichene Checkpoints müssen dieselben gespeicherten Validation-Dateien verwenden; Überschneidungen mit gespeicherten Trainingsdateien führen zum Abbruch. Bei unterschiedlichen Fenstergrößen wird pro Aufnahme nur ein gemeinsamer Framebereich verwendet: ein Vielfaches des kleinsten gemeinsamen Vielfachen der Fenstergrößen. Für 25 und 225 Frames ist dies ein Vielfaches von 225. Kurze Clips und überstehende Restframes entfallen und werden gezählt. Es gibt kein Padding. Geschwindigkeiten werden innerhalb der jeweiligen Modellfenster gemessen; Übergänge über Fenstergrenzen gehen nicht in die Metrik ein.

Das zusätzliche `<name>.manifest.json` enthält Datenwurzel, exakte Dateipfade und Framebereiche, ausgeschlossene Frames, Fensterzahlen, Checkpoint-Konfigurationen und Metriken. Die Python-Funktion `evaluate_checkpoints(...)` bietet denselben Ablauf für die Pipeline; `evaluate_model(...)` und `compare_checkpoints(...)` bleiben für eigene DataLoader verfügbar.

## `export.py`: SignDict-CSVs für kNN exportieren

```bash
python -m autoencoder.export --checkpoint "RUN_ORDNER"
```

| Flag | Bedeutung | Standard |
| --- | --- | --- |
| `--checkpoint PFAD` | Gewünschte `.pt`-Datei oder deren Trainingsordner mit `autoencoder.pt`. | Ohne Angabe gilt die unten beschriebene alte Ordnerlogik. |
| `--data-dir PFAD` | SignDict-Datenwurzel mit den Unterordnern `train/` und `test/`. | `data_processing/poses/dictionary_tensors/` |
| `--output-dir PFAD` | Zielordner für die CSVs. | Bei `--checkpoint`: der Ordner, in dem die `.pt` liegt. |
| `--model mlp` bzw. `--model cnn` | Modellarchitektur explizit vorgeben. Muss zum Checkpoint passen. | Automatische Erkennung aus dem Checkpoint |

Erzeugt `signdict_train.csv` und `signdict_test.csv` im Zielordner. Jeder Clip wird in nicht überlappende Fenster mit `WINDOW_SIZE` Frames aufgeteilt; pro Fenster entsteht eine CSV-Zeile. Kurze Clips und das letzte Restfenster werden mit Randposen aufgefüllt. Beispiel: 138 Frames bei `WINDOW_SIZE = 25` ergeben 6 Zeilen. `sample_id` enthält den Fensterindex (`signdict:<clip_id>#<index>`); `start_frame` und `end_frame` sind die ursprünglichen Framegrenzen inklusive Endframe, ohne Padding. Alle Fenster übernehmen das Label des Clips.

Die Python-Funktion `export_latents(...)` in dieser Datei exportiert stattdessen RWTH-Fenster nach `train_latents.csv`, `val_latents.csv` und `test_latents.csv`. Sie hat keinen eigenen CLI-Schalter; `python -m autoencoder.export` ruft den SignDict-Export auf.

### Alte Ordnerlogik bei Evaluate und Export

Bei `evaluate.py` und `export.py` wird ohne `--checkpoint` die Datei `autoencoder.pt` direkt in `--output-dir` gesucht und das Ergebnis dort gespeichert. Ohne beide Optionen wird unter `autoencoder/outputs/windows_<WINDOW_SIZE>/` gesucht, mit `--model cnn` im Unterordner `cnn/`.

Es wird kein Zeitstempelordner automatisch ausgewählt. Für die neuen Trainingsläufe deshalb `--checkpoint` mit dem konkreten Lauf angeben.

## `export_aggregated.py`: Ein Median-Vektor pro vollständigem Clip

```bash
python -m autoencoder.export_aggregated
```

Verwendet standardmäßig deinen CNN-Lauf `autoencoder/outputs/windows_25/cnn/cnn_latent_256_20261214_172714_102150/`. Es wird kein neues Modell trainiert. Alle `.pt`-Dateien direkt unter `train/` und `test/` werden eingelesen. **Jede Datei wird unabhängig verarbeitet** und gilt als ein Clip einer Glosse; das Label stammt wie beim normalen Export aus dem Dateinamen. Es werden keine Fenster über Dateigrenzen hinweg gebildet und auch Dateien mit derselben Glosse nicht zusammengefasst.

Jeder Clip wird in vollständige 25-Frame-Fenster aufgeteilt und einzeln encodiert. Aus deren Latent-Vektoren wird je Dimension der Median gebildet. Bei gerader Fensterzahl wird der Mittelwert der beiden mittleren Werte verwendet. Das Ergebnis ist **eine CSV-Zeile pro Clip**, bei deinem Checkpoint weiterhin mit 256 Latent-Werten. Die Clipdauer spielt für die Vektordimension keine Rolle. Das setzt voraus, dass jedes Eingabevideo bereits ein einzelner Gloss-Clip ist; fortlaufende Videos mit mehreren Glossen werden nicht automatisch segmentiert.

| Flag | Bedeutung | Standard |
| --- | --- | --- |
| `--checkpoint PFAD` | `.pt`-Datei oder Trainingsordner; Modelltyp wird automatisch erkannt. | Der oben genannte CNN-Lauf |
| `--data-dir PFAD` | SignDict-Datenwurzel mit `train/` und `test/`. | `data_processing/poses/dictionary_tensors/` |
| `--output-dir PFAD` | Zielordner für beide CSVs. | `median_per_clip/` innerhalb des Checkpoint-Ordners |
| `--window-size N` | Optionaler früherer Modus: Mittelwert pro großem Fenster **mit Padding** statt Median pro Clip. Muss ein positives Vielfaches der Modell-Fenstergröße sein. | Nicht gesetzt: Median pro Clip, ohne Padding |

Im Standardmodus gibt es **kein Padding**. Das letzte unvollständige Fenster wird verworfen. Beispiele bei 25 Frames pro Modellfenster: 50 Frames ergeben den Median aus 2 Fenstern, 138 Frames aus 5 Fenstern (13 Restframes entfallen), 225 Frames aus 9 Fenstern. Clips unter 25 Frames werden übersprungen; ihre Anzahl wird pro Split gemeldet. Falls ein Split kein vollständiges Fenster enthält, wird mit einer Fehlermeldung abgebrochen. `start_frame` und `end_frame` geben die tatsächlich verwendeten Frames an. Die zeitliche Reihenfolge der kleinen Fenster geht beim Median verloren.

Erzeugt `signdict_train.csv` und `signdict_test.csv` im eigenen Ausgabeordner. Train und Test verwenden denselben Checkpoint und dieselbe Median-Bildung. Für einen 25-Frame-Checkpoint muss `WINDOW_SIZE` für das Laden weiterhin auf 25 stehen. Die CSVs des normalen Exports und des früheren 225-Frame-Mittelwert-Exports bleiben bei den Standardeinstellungen erhalten. Der frühere Modus lässt sich mit `--window-size 225` wiederholen und speichert in `mean_windows_225/`.

Anschließend kann das unveränderte kNN-Skript verwendet werden:

```bash
python -m k_nearest_neighbor.test_knn --data-dir "autoencoder/outputs/windows_25/cnn/cnn_latent_256_20261214_172714_102150/median_per_clip" --model cnn --k 1
```

Die kNN-Accuracy im Median-Modus bezieht sich auf die berücksichtigten Clips: ein Vektor pro `.pt`-Datei. Tests: `python -m unittest autoencoder.test_export_aggregated`.

## `k_nearest_neighbor/test_knn.py`: kNN testen

```bash
python -m k_nearest_neighbor.test_knn --data-dir "RUN_ORDNER" --model cnn --k 3
```

| Flag | Bedeutung | Standard |
| --- | --- | --- |
| `--data-dir PFAD` | Ordner, der direkt `signdict_train.csv` und `signdict_test.csv` enthält. | Ohne Angabe: alter modellabhängiger Ordner, siehe unten. |
| `--model mlp` bzw. `--model cnn` | Modellbezeichnung in der Ausgabe; bestimmt ohne `--data-dir` den Standardordner. | `mlp` |
| `--k N` | Anzahl der Nachbarn für die Klassifikation. Mindestens 1, höchstens die Anzahl der Trainingssamples. | `1` |

Mit `--data-dir` wird genau dieser Ordner verwendet, auch bei `--model cnn`: Es wird kein zusätzlicher `cnn/`-Unterordner angehängt. Eine Checkpoint-Datei wird hier nicht geladen. Für CNN-Exporte `--model cnn` angeben, damit die Modellbezeichnung in der Ausgabe stimmt.

Ohne `--data-dir` sucht das Skript derzeit fest unter `autoencoder/outputs/windows_225/`, für CNN unter `autoencoder/outputs/windows_225/cnn/`. Dieser Standard passt sich nicht an Änderungen von `WINDOW_SIZE` an. Für Zeitstempelordner und andere Fenstergrößen immer `--data-dir` verwenden.

Ausgegeben werden der CSV-Ordner, die Accuracy mit dem gewählten `k` und die Top-5-Accuracy. `--k` verändert nicht die Anzahl der Kandidaten der separaten Top-5-Auswertung.

## Dateien ohne eigene CLI-Flags

| Datei | Aufgabe und Konfiguration |
| --- | --- |
| `dataset.py` | Lädt Pose-Fenster. `FPS` und `WINDOW_SIZE` werden direkt im Code gesetzt; aktuell `FPS = 25`, `WINDOW_SIZE = 1 * FPS`, also 25 Frames. Es gibt kein `--window-size`-Flag. |
| `model.py` | MLP-Architektur und Standardwert `LATENT_DIM = 256`. Für einzelne Trainingsläufe kann `--latent-dim` den Standard überschreiben. |
| `cnn_model.py` | CNN-Architektur und Standardwert `LATENT_DIM = 128`; Kanäle, Kernel, Stride und Padding werden direkt im Code konfiguriert. `--latent-dim` überschreibt die Latent-Dimension pro Lauf. |
| `test_autoencoder.py` | Automatisierte Tests, kein Trainings- oder Export-CLI. Aufruf über `python -m unittest autoencoder.test_autoencoder`; umfasst Training, Evaluation, Export sowie lange SignDict-Clips mit mehreren Fenstern. |

MLP und CNN übernehmen `WINDOW_SIZE` beim Trainingsstart. Auch der Standard-Ausgabeordner des Trainings richtet sich danach, z. B. `windows_25/`. Der Export verlangt weiterhin eine passende globale Fenstergröße. `evaluate.py` und `mpjpe_evaluate.py` lesen die Fenstergröße direkt aus dem Checkpoint.

## Ablauf mit demselben Trainingslauf

```bash
python -m autoencoder.cnn_train --latent-dim 64 --epochs 100
python -m autoencoder.evaluate --checkpoint "RUN_ORDNER" --split test
python -m autoencoder.export --checkpoint "RUN_ORDNER"
python -m k_nearest_neighbor.test_knn --data-dir "RUN_ORDNER" --model cnn --k 1
```

Nach dem Training `RUN_ORDNER` durch den ausgegebenen Ordnerpfad ersetzen. Wird beim Export ein eigenes `--output-dir` verwendet, muss kNN diesen CSV-Ordner als `--data-dir` erhalten.
