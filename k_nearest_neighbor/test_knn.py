"""Evaluate kNN accuracy on exported SignDict latent vectors."""

import argparse
from pathlib import Path

if __package__:
    from .kNN import KNN
else:
    from kNN import KNN


def _print_accuracy(name, correct, total):
    """Use the same output format for regular and Top-5 accuracy."""
    print(f"{name}: {correct / total:.2%} ({correct}/{total} correct)")


def evaluate_knn(data_dir, model="mlp", ks=(1, 3)):
    """Report accuracy for each k and Top-5 accuracy once using exported CSVs."""
    data_dir = Path(data_dir)
    ks = tuple(ks)
    if not ks:
        raise ValueError("Provide at least one k value.")

    print(f"CSV directory: {data_dir.resolve()}")
    print(f"Autoencoder: {model}")

    knn = KNN()
    test_vectors, test_labels, test_ids, _ = knn._read_latents(data_dir / "signdict_test.csv")
    sample_count = len(test_labels)
    for k in ks:
        knn.train(data_dir / "signdict_train.csv", k=k)
        if set(test_ids).intersection(knn.ids):
            raise ValueError("Training and test sets contain overlapping sample IDs.")
        predicted, _, _ = knn.predict(test_vectors)
        correct = int((predicted == test_labels).sum())
        _print_accuracy(f"Accuracy (k={k})", correct, sample_count)

    top5_correct = 0
    for vector, label in zip(test_vectors, test_labels):
        candidates = knn.predict_candidates(vector, n=5)
        top5_correct += any(candidate == label for candidate, _ in candidates)

    _print_accuracy("Top-5 accuracy", top5_correct, sample_count)


def main():
    parser = argparse.ArgumentParser(description="Evaluate kNN on exported SignDict latent vectors.")
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Directory containing signdict_train.csv and signdict_test.csv.")
    parser.add_argument("--model", choices=("mlp", "cnn"), default="mlp",
                        help="Autoencoder name shown in the results (default: mlp).")
    parser.add_argument("--k", type=int, nargs="+", default=(1, 3),
                        help="Neighbor counts to evaluate (default: 1 3).")
    args = parser.parse_args()
    evaluate_knn(args.data_dir, args.model, args.k)


if __name__ == "__main__":
    main()
