import argparse
from pathlib import Path

if __package__:
    from .kNN import KNN
else:
    from kNN import KNN


DATA_DIR = Path(__file__).resolve().parents[1] / "autoencoder" / "outputs" / "windows_225"


def main():
    parser = argparse.ArgumentParser(description="kNN mit den exportierten SignDict-Vektoren testen")
    parser.add_argument("--model", choices=("mlp", "cnn"), default="mlp", help="Autoencoder (Standard: mlp)")
    parser.add_argument("--data-dir", type=Path, help="Ordner mit signdict_train.csv und signdict_test.csv; hat Vorrang vor dem Standardordner von --model")
    parser.add_argument("--k", type=int, default=1, help="Anzahl der Nachbarn (Standard: 1)")
    args = parser.parse_args()
    data_dir = args.data_dir if args.data_dir is not None else DATA_DIR / "cnn" if args.model == "cnn" else DATA_DIR
    print(f"CSV-Ordner: {data_dir.resolve()}")

    knn = KNN()
    knn.train(data_dir / "signdict_train.csv", k=args.k)
    vectors, labels, ids, _ = knn._read_latents(data_dir / "signdict_test.csv")
    if set(ids).intersection(knn.ids):
        raise ValueError("Training und Test enthalten gemeinsame Sample-IDs.")

    predicted, _, _ = knn.predict(vectors)
    correct = predicted == labels
    print(f"Model {args.model} | k={args.k} | Accuracy {correct.mean():.2%} ({correct.sum()}/{len(labels)} richtig)")

    top5_correct = 0
    for vector, label, sample_id in zip(vectors, labels, ids):
        candidates = knn.predict_candidates(vector, n=5)
        hit = any(candidate == label for candidate, _ in candidates)
        top5_correct += hit
        candidate_text = ", ".join(f"{candidate} ({distance:.6f})" for candidate, distance in candidates)
        # print(f"{sample_id} | Soll {label} | Top 5 {candidate_text} | Treffer {'ja' if hit else 'nein'}")

    print(f"Model {args.model} | Top-5 Accuracy {top5_correct / len(labels):.2%} ({top5_correct}/{len(labels)} richtig)")


if __name__ == "__main__":
    main()
