from sklearn.neighbors import KNeighborsClassifier
from pathlib import Path
import json
import pandas as pd
import numpy as np

META_PREFIX = "# knn_meta: "
ID_COL = "sample_id"
LABEL_COL = "label"
Z_PREFIX = "z"

class KNN:
    """k-Nearest-Neighbor classifier on autoencoder latent vectors.

    Stores the reference vectors together with their labels and sample_ids,
    and can be saved to / loaded from a CSV file with a '# knn_meta' header.

    Public API: train, load, save, predict, predict_candidates.
    """

    def __init__(self):
        self.X: np.ndarray | None = None              # reference vectors (n, dim)
        self.y: np.ndarray | None = None              # labels (n,)
        self.ids: np.ndarray | None = None            # sample_ids (n,)
        self.meta: dict = {}                          # k, metric, weights, dim
        self._clf: KNeighborsClassifier | None = None # fitted sklearn classifier

    
    def train(self, latent_path: Path | str, k=1, metric = "cosine", weights = "uniform") -> None:
        """Builds the model from a latent CSV produced by the autoencoder.

        Args:
            latent_path (str | Path): CSV with columns sample_id, label, z0..zN.
            k (int): Number of neighbors. Defaults to 1.
            metric (str): Distance metric passed to sklearn. Defaults to "cosine".
            weights (str): "uniform" or "distance". Defaults to "uniform".

        Raises:
            ValueError: If k < 1, k exceeds the number of samples, or the CSV is invalid.
            FileNotFoundError: If latent_path does not exist.
        """
        latent_path = Path(latent_path)

        if k < 1:
            raise ValueError("k has to be greater than 0.")

        X, y, ids, _ = self._read_latents(latent_path)
        
        if k > len(X):
            raise ValueError("k has to be equal or lower than the size of input")

        self.X, self.y, self.ids = X, y, ids
        self.meta = {"k": k, "metric": metric, "weights": weights, "dim": int(X.shape[1])}
        self._clf = self._build_classifier()

    def load(self, model_path: Path | str):
        """Loads a model previously written by save() and rebuilds the classifier.

        Args:
            model_path (str | Path): Model CSV including the '# knn_meta' header.

        Raises:
            FileNotFoundError: If model_path does not exist.
            ValueError: If the header is missing or incomplete, or its dim does not
                match the latent columns.
        """
        model_path = Path(model_path)

        X, y, ids, meta = self._read_latents(model_path)

        if meta is None:
            raise ValueError(f"{model_path} is not a kNN model file (missing '{META_PREFIX.strip()}' header)")

        missing = {"k", "metric", "weights", "dim"} - meta.keys()
        if missing:
            raise ValueError(f"Meta header in {model_path} is missing keys: {missing}")

        if X.shape[1] != meta["dim"]:
            raise ValueError(f"{model_path}: {X.shape[1]} latent columns, header says {meta['dim']}")

        self.X, self.y, self.ids = X, y, ids
        self.meta = meta

        self._clf = self._build_classifier()

    def save(self, model_path: Path | str):
        model_path = Path(model_path)

        if self._clf is None or self.X is None or self.ids is None:
            raise RuntimeError("Model not trained or loaded")
        
        model_path.parent.mkdir(parents=True, exist_ok=True)

        df = pd.DataFrame(self.X, columns=[f"{Z_PREFIX}{i}" for i in range(self.X.shape[1])])
        df.insert(0, LABEL_COL, self.y)
        df.insert(0, ID_COL, self.ids)
        with open(model_path, "w", encoding="utf-8", newline="") as f:
            f.write(META_PREFIX + json.dumps(self.meta) + "\n")
            df.to_csv(f, index=False)
    
    def predict(self, latents: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predicts labels for one or more latent vectors and returns their k nearest neighbors.

        Args:
            latents (np.ndarray): Single vector (dim,) or batch (n, dim)

        Raises:
            RuntimeError: If the model was neither trained nor loaded.
            ValueError: If the latent dimension does not match the model.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]:
                labels (n,): predicted label per input (majority vote of the k neighbors),
                distances (n, k): distances to the k nearest neighbors, ascending,
                neighbor_ids (n, k): sample_ids of those neighbors
        """
        if self._clf is None or self.X is None or self.ids is None:
            raise RuntimeError("Model not trained or loaded")

        x = np.asarray(latents, dtype="float32")
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.shape[1] != self.X.shape[1]:
            raise ValueError(f"Expected dim {self.X.shape[1]}, got {x.shape[1]}")

        labels = self._clf.predict(x)
        distances, idx = self._clf.kneighbors(x)
        return labels, distances, self.ids[idx]

    def predict_candidates(self, z, n=3):
        """Return the n nearest distinct classes for a single latent vector.
 
        Computes the distance from z to every stored reference vector, keeps only
        the smallest distance per label and returns the n closest labels. No
        thresholding is applied here; see postprocessing.filter_by_threshold.
 
        Args:
            z (np.ndarray): Latent vector of shape (dim,), produced by the encoder.
            n (int, optional): Number of distinct classes to return. If n exceeds
                the number of stored classes, all classes are returned. Defaults to 3.
 
        Raises:
            ValueError: If n < 1.
            ValueError: If z does not match the dimension of the stored vectors.
            RuntimeError: If the model has not been trained or loaded yet.
 
        Returns:
            list[tuple[str, float]]: (label, distance) pairs sorted by ascending
                distance. Index 0 is the most likely class.
        """
        if self._clf is None or self.X is None or self.y is None:
            raise RuntimeError("Model not trained or loaded")
        if n < 1:
            raise ValueError(f"n has to be greater than 0, got {n}")
 
        x = np.asarray(z, dtype="float32").reshape(1, -1)
        if x.shape[1] != self.X.shape[1]:
            raise ValueError(f"Expected dim {self.X.shape[1]}, got {x.shape[1]}")
 
        # Ask sklearn for ALL neighbors (overrides k), sorted by ascending distance
        distances, idx = self._clf.kneighbors(x, n_neighbors=len(self.X))
 
        # Walk through the sorted list and keep only the first hit per label,
        # which is automatically the smallest distance of that label
        candidates = []
        seen = set()
        for dist, i in zip(distances[0], idx[0]):
            label = str(self.y[i])
            if label in seen:
                continue
            seen.add(label)
            candidates.append((label, float(dist)))
            if len(candidates) == n:
                break
 
        return candidates

    #--------- Internal Helper Functions

    def _read_latents(self, csv_path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict | None]:
        """Reads and validates a latent CSV, with or without a '# knn_meta' header.

        Args:
            csv_path (str | Path): Autoencoder output or saved model file.

        Raises:
            FileNotFoundError: If csv_path does not exist.
            ValueError: If the file is empty, columns are missing, latents contain
                NaN, or sample_ids are duplicated.

        Returns:
            tuple: X (n, dim) float32, y (n,) str, ids (n,) str,
                meta (dict, or None if the file has no header).
        """
        csv_path = Path(csv_path)
        if not csv_path.is_file():
            raise FileNotFoundError(f"File not found: {csv_path}")
        
        with open(csv_path, encoding="utf-8") as f:
            first = f.readline().strip()
        meta = json.loads(first[len(META_PREFIX):]) if first.startswith(META_PREFIX) else None
        df = pd.read_csv(csv_path, skiprows=1 if meta is not None else 0)

        if df.empty:
            raise ValueError(f"{csv_path} is empty")

        missing = {ID_COL, LABEL_COL} - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns in {csv_path}: {missing}")

        p = Z_PREFIX
        z_cols = [c for c in df.columns if c.startswith(p) and c[len(p):].isdigit()]
        z_cols.sort(key=lambda c: int(c[len(p):]))
        if not z_cols:
            raise ValueError(f"No latent columns with prefix '{p}' in {csv_path}")

        if df[z_cols].isna().any().any():
            raise ValueError(f"NaN values in latent columns of {csv_path}")
        if df[ID_COL].duplicated().any():
            raise ValueError(f"Duplicate sample IDs in {csv_path}")

        X = df[z_cols].to_numpy(dtype="float32")
        y = df[LABEL_COL].astype(str).to_numpy()
        ids = df[ID_COL].astype(str).to_numpy()
        return X, y, ids, meta
    
    def _build_classifier(self) -> KNeighborsClassifier:
        """Creates and fits the sklearn classifier from self.X, self.y and self.meta.

        Shared by train() and load(), so the sklearn configuration lives in one place.

        Raises:
            RuntimeError: If no reference data is set.
        """
        if self.X is None or self.y is None:
            raise RuntimeError("No reference data – call train() or load() first")
        clf = KNeighborsClassifier(
            n_neighbors=self.meta["k"],
            metric=self.meta["metric"],
            weights=self.meta["weights"],
            algorithm="brute",
        )
        clf.fit(self.X, self.y)
        return clf
    