import argparse
from pathlib import Path

if __package__:
    from .kNN import KNN
else:
    from kNN import KNN


DATA_DIR = Path(__file__).resolve().parents[1] / "autoencoder" / "outputs" / "windows_225"


def main():
    parser = argparse.ArgumentParser(description="kNN mit den exportierten SignDict-Vektoren testen")
    parser.add_argument("--k", type=int, default=1, help="Anzahl der Nachbarn (Standard: 1)")
    args = parser.parse_args()

    knn = KNN()
    knn.train(DATA_DIR / "signdict_train.csv", k=args.k)
    vectors, labels, ids, _ = knn._read_latents(DATA_DIR / "signdict_test.csv")
    if set(ids).intersection(knn.ids):
        raise ValueError("Training und Test enthalten gemeinsame Sample-IDs.")

    predicted, _, _ = knn.predict(vectors)
    correct = predicted == labels
    print(f"k={args.k} | Accuracy {correct.mean():.2%} ({correct.sum()}/{len(labels)} richtig)")


if __name__ == "__main__":
    main()
