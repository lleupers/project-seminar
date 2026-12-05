import numpy as np

from k_nearest_neighbor.kNN import KNN

def predict_all(knn: KNN, latents, n=3):
    """Runs kNN inference on every latent vector.

    Args:
        knn: trained kNN object
        latents: Array of shape (n_samples, latent_dim).
        k: Number of neighbours / candidate classes to return.

    Returns:
        List of length n_samples; each entry is a list of up to k labels,
        or the "empty" marker if rejected.
    """

    latens = np.asarray(latents)

    if latents.ndim != 2:
        raise ValueError(f"Expected two dimensions, got shape {latents.shape}.")

    all_labels = []
    all_dists = []

    for z in latents:
        candidates = knn.predict_candidates(z, n=n)

        missing = n - len(candidates)
        candidates = candidates + [(None, np.inf)] * missing

        row_labels, row_dists = zip(*candidates)
        all_labels.append(row_labels)
        all_dists.append(row_dists)

    return np.array(all_labels, dtype=object), np.array(all_dists, dtype=float)



def compute_metrics(cand_labels, labels):
    """Computes accuracy metrics without any threshold.

    Args:
        cand_labels (np.ndarray): (N, n) output of predict_all.
        labels (np.ndarray): (N,) ground-truth labels.

    Raises:
        ValueError: If the number of predictions and labels differ.

    Returns:
        dict: top1_acc, topn_acc, per_class_acc (label -> acc), n_samples.
    """

    labels = np.asarray(labels).astype(str)
    if len(cand_labels) != len(labels):
        raise ValueError(f"{len(cand_labels)} predictions but {len(labels)} labels")

    top1_correct = cand_labels[:, 0] == labels

    topn_correct = (cand_labels == labels[:, None]).any(axis=1)

    per_class_acc = {}
    for cls in np.unique(labels):
        mask = labels == cls
        per_class_acc[cls] = float(top1_correct[mask].mean())

    return {
        "n_samples": int(len(labels)),
        "top1_acc": float(top1_correct.mean()),
        "topn_acc": float(topn_correct.mean()),
        "per_class_acc": per_class_acc,
    }