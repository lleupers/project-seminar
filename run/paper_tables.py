"""Baut aus den Messwerten fertige Tabellen fürs Paper: Word (auch für Google Docs) und LaTeX.

    python -m run.paper_tables

Liest nur output/paper_first_try/messwerte/*.json aus run/paper_first_try.py, es wird nichts neu gemessen.
"""

import json
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parents[1] / "output" / "paper_first_try"
DATA = {p.stem: json.loads(p.read_text()) for p in (OUT / "messwerte").glob("*.json")}
MAIN = [f"{model}_{dim}" for model in ("mlp", "cnn") for dim in (128, 256, 512)]
METRICS = ("mse", "trust", "MPJPE_total", "MPJPE_hands", "MPJPE_body", "Velocity_error")
GLOSSES, CLIPS = 4079, 879


def build(de):
    """Gibt die Tabellen als Liste (Kürzel, Titel, Kopfzeile, Zeilen, Anmerkung) zurück. **x** heißt fett."""
    def t(german, english):
        return german if de else english

    def num(value, digits=3):
        return f"{value:.{digits}f}".replace(".", ",") if de else f"{value:.{digits}f}"

    def percent(hits):
        return f"{num(100 * hits / CLIPS, 2)} % ({hits})" if de else f"{num(100 * hits / CLIPS, 2)}% ({hits})"

    def errors(name):
        return [num(DATA[name]["test"][m]) for m in METRICS]

    error_head = ["MSE", "Trust.", "MPJPE", t("MPJPE Hände", "MPJPE hands"), t("MPJPE Körper", "MPJPE body"),
                  t("Velocity-Fehler", "Velocity error")]
    tables = []

    rows = []
    for key, label in (("mittlere_pose", t("Mittlere Pose", "Mean pose")), ("standbild", t("Standbild", "Still image"))):
        ref = DATA["referenzen"][key]
        rows.append([label, "–"] + ["–" if m == "trust" else num(ref[m]) for m in METRICS])
    rows += [[name[:3].upper(), str(DATA[name]["latent"])] + errors(name) for name in MAIN]
    for column, metric in enumerate(METRICS, 2):  # besten Autoencoder je Spalte fett
        best = (max if metric == "trust" else min)(MAIN, key=lambda name: DATA[name]["test"][metric])
        row = rows[2 + MAIN.index(best)]
        row[column] = f"**{row[column]}**"
    tables.append(("autoencoder", t("Rekonstruktion der Autoencoder auf den Testdaten (225 Frames pro Fenster)",
                                    "Autoencoder reconstruction on the test data (225 frames per window)"),
                   [t("Modell", "Model"), t("Latent-Dim.", "Latent dim.")] + error_head, rows,
                   t("602 Testfenster. Bester Autoencoder je Spalte fett. Trust.: Trustworthiness mit k = 5, höher ist besser, "
                     "sonst ist niedriger besser. Mittlere Pose: Mittel aller Trainingsposen. Standbild: Mittel des "
                     "jeweiligen Testfensters.",
                     "602 test windows. Best autoencoder per column in bold. Trust.: trustworthiness with k = 5, higher is better; "
                     "lower is better for all other metrics. Mean pose: average of all training poses. Still image: "
                     "average of the respective test window.")))

    chance = [f"{num(100 * n / GLOSSES, 2)}{t(' %', '%')}" for n in (1, 5)]
    rows = [[t("Zufall", "Chance"), "–", chance[0], "–", chance[1]]]
    for name in ["ohne_autoencoder"] + MAIN:
        knn = DATA[name]["knn"]
        label = [t("Rohe Posen", "Raw poses"), "–"] if name == "ohne_autoencoder" else \
            [f"{name[:3].upper()} + kNN", str(DATA[name]["latent"])]
        rows.append(label + [percent(knn[k]) for k in ("k1", "k3", "top5")])
    tables.append(("knn", t("Erkennung einzelner Gebärden mit kNN auf SignDict", "Isolated sign recognition with kNN on SignDict"),
                   [t("Eingabe", "Input"), t("Latent-Dim.", "Latent dim."), "Top-1 (k = 1)", "Top-1 (k = 3)", "Top-5"], rows,
                   t("879 Testclips, 4567 Trainingsclips, 4079 Glossen, Cosinus-Abstand. In Klammern die Zahl der Treffer.",
                     "879 test clips, 4567 training clips, 4079 glosses, cosine distance. Number of hits in parentheses.")))

    rows = [[str(DATA[name]["window"]), str(DATA[name]["latent"])] + errors(name)
            for name in ["cnn_128", "cnn_256", "cnn_512", "cnn_w50_128", "cnn_w50_256", "cnn_w50_512"]]
    tables.append(("fenster", t("Einfluss der Fensterlänge auf die Rekonstruktion des CNN (Testdaten)",
                                "Effect of window length on CNN reconstruction (test data)"),
                   [t("Frames", "Frames"), t("Latent-Dim.", "Latent dim.")] + error_head, rows,
                   t("602 Testfenster mit 225 Frames, 2887 mit 50 Frames. Bei 50 Frames beschreibt dieselbe "
                     "Latent-Dimension weniger Frames.",
                     "602 test windows of 225 frames, 2887 of 50 frames. At 50 frames, the same latent dimension "
                     "describes fewer frames.")))

    rows = [[t("Eingabe", "Input"), t("Frames × 88 Punkte × 3 Koordinaten", "Frames × 88 points × 3 coordinates")],
            ["MLP", t("2 Schichten je Encoder und Decoder, 512 Neuronen, ReLU",
                      "2 layers each in encoder and decoder, 512 units, ReLU")],
            ["CNN", t("2 Conv1d-Schichten (256, 128 Kanäle), Kernel 3, Stride 2, Padding 1, ReLU",
                      "2 Conv1d layers (256, 128 channels), kernel 3, stride 2, padding 1, ReLU")],
            [t("Fenster", "Windows"), t("225 oder 50 Frames (9 s oder 2 s bei 25 fps), ohne Überlappung",
                                         "225 or 50 frames (9 s or 2 s at 25 fps), no overlap")],
            [t("Aufnahmen", "Recordings"), t("435 Training, 108 Validierung, 100 Test", "435 training, 108 validation, 100 test")],
            [t("Optimierung", "Optimization"), t("Adam, Lernrate 0,0001, Batchgröße 32, MSE",
                                                 "Adam, learning rate 0.0001, batch size 32, MSE")],
            [t("Epochen", "Epochs"), t("höchstens 300, Abbruch nach 10 ohne Verbesserung",
                                       "at most 300, early stopping after 10 without improvement")]]
    tables.append(("setup", t("Aufbau und Training der Autoencoder", "Autoencoder architecture and training"),
                   [t("Einstellung", "Setting"), t("Wert", "Value")], rows, ""))
    return tables


# ---------- LaTeX ----------

def latex(tables):
    def cell(text):
        bold = text.startswith("**")
        text = text.strip("*").replace("%", r"\%").replace("–", "--").replace("×", r"$\times$")
        return rf"\textbf{{{text}}}" if bold else text

    parts = [r"% \usepackage{booktabs} und \usepackage{graphicx} in die Präambel"]
    for key, title, head, rows, note in tables:
        columns = "ll" if key == "setup" else "l" + "r" * (len(head) - 1)
        lines = [r"\begin{table}[htbp]", r"\centering", rf"\caption{{{cell(title)}}}", rf"\label{{tab:{key}}}",
                 r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
                 rf"\begin{{tabular}}{{{columns}}}", r"\toprule",
                 " & ".join(map(cell, head)) + r" \\", r"\midrule",
                 *(" & ".join(map(cell, row)) + r" \\" for row in rows), r"\bottomrule", r"\end{tabular}}"]
        if note:
            lines += ["", r"\smallskip", rf"\parbox{{\linewidth}}{{\footnotesize {cell(note)}}}"]
        parts.append("\n".join(lines + [r"\end{table}"]))
    return "\n\n".join(parts) + "\n"


# ---------- Word: eine .docx ist ein ZIP mit XML-Dateien ----------

NS = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
WIDTH = 9638  # nutzbare Breite einer A4-Seite mit 2 cm Rand, in Zwanzigstel Punkt


def paragraph(text, size=18, align="left", bold=False, keep=False, before=0, after=0):
    bold = bold or text.startswith("**")
    return (f'<w:p><w:pPr>{"<w:keepNext/>" if keep else ""}<w:spacing w:before="{before}" w:after="{after}"/>'
            f'<w:jc w:val="{align}"/></w:pPr><w:r><w:rPr>{"<w:b/>" if bold else ""}<w:sz w:val="{size}"/></w:rPr>'
            f'<w:t xml:space="preserve">{escape(text.strip("*"))}</w:t></w:r></w:p>')


def word_table(key, head, rows):
    first = 2400 if key == "setup" else 1700
    widths = [first] + [(WIDTH - first) // (len(head) - 1)] * (len(head) - 1)
    line = '<w:{} w:val="single" w:sz="{}" w:space="0" w:color="000000"/>'
    xml = [f'<w:tbl><w:tblPr><w:tblW w:w="{sum(widths)}" w:type="dxa"/><w:tblBorders>{line.format("top", 8)}'
           f'{line.format("bottom", 8)}</w:tblBorders><w:tblLayout w:type="fixed"/></w:tblPr><w:tblGrid>',
           *(f'<w:gridCol w:w="{w}"/>' for w in widths), "</w:tblGrid>"]
    for r, row in enumerate([head, *rows]):
        xml.append(f'<w:tr><w:trPr><w:cantSplit/>{"<w:tblHeader/>" if r == 0 else ""}</w:trPr>')
        for c, (text, width) in enumerate(zip(row, widths)):
            border = f'<w:tcBorders>{line.format("bottom", 4)}</w:tcBorders>' if r == 0 else ""
            align = "left" if c == 0 or key == "setup" else "right"
            xml.append(f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/>{border}<w:vAlign w:val="bottom"/></w:tcPr>'
                       + paragraph(text, align=align, bold=r == 0, keep=True, before=40, after=40) + "</w:tc>")
        xml.append("</w:tr>")
    return "".join(xml) + "</w:tbl>"


def word(tables, path, label):
    body = []
    for i, (key, title, head, rows, note) in enumerate(tables, 1):
        body += [paragraph(f"{label} {i}: {title}", 20, bold=True, keep=True, after=80), word_table(key, head, rows),
                 paragraph(note, 16, before=60, after=480)]
    document = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document {NS}><w:body>{"".join(body)}'
                '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1134" w:right="1134" w:bottom="1134" '
                'w:left="1134" w:header="708" w:footer="708" w:gutter="0"/></w:sectPr></w:body></w:document>')
    styles = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:styles {NS}><w:docDefaults><w:rPrDefault>'
              '<w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial" w:cs="Arial"/></w:rPr></w:rPrDefault></w:docDefaults></w:styles>')
    office = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    package = "http://schemas.openxmlformats.org/package/2006"
    mime = "application/vnd.openxmlformats-officedocument.wordprocessingml"
    files = {
        "[Content_Types].xml": f'<?xml version="1.0" encoding="UTF-8"?><Types xmlns="{package}/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            f'<Override PartName="/word/document.xml" ContentType="{mime}.document.main+xml"/>'
            f'<Override PartName="/word/styles.xml" ContentType="{mime}.styles+xml"/></Types>',
        "_rels/.rels": f'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="{package}/relationships">'
            f'<Relationship Id="rId1" Type="{office}/officeDocument" Target="word/document.xml"/></Relationships>',
        "word/_rels/document.xml.rels": f'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="{package}/relationships">'
            f'<Relationship Id="rId1" Type="{office}/styles" Target="styles.xml"/></Relationships>',
        "word/document.xml": document, "word/styles.xml": styles}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)


def main():
    folder = OUT / "tabellen"
    folder.mkdir(exist_ok=True)
    for lang, name, label in (("de", "Tabellen", "Tabelle"), ("en", "Tables", "Table")):
        tables = build(lang == "de")
        word(tables, folder / f"{name}_{lang}.docx", label)
        (folder / f"{name}_{lang}.tex").write_text(latex(tables), encoding="utf-8")
    print(folder)


if __name__ == "__main__":
    main()
