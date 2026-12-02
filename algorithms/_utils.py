"""
Utility condivise per gli algoritmi di clustering (inizializzazione centroidi
e assegnazione vettorizzata a chunk).
"""

import numpy as np


def init_centroids(
    X: np.ndarray,
    n_clusters: int,
    method: str = "random",
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Inizializza `n_clusters` centroidi dai dati `X`.

    Metodi supportati:
    - `'random'`: campionamento uniforme senza reinserimento di k punti.
    - `'k-means++'`: selezione probabilistica proporzionale alla distanza quadratica minima
      (su un sottocampione se N è molto grande, per mantenere veloce l'inizializzazione).
    """
    if rng is None:
        rng = np.random.default_rng(42)

    n_samples = len(X)
    if n_clusters <= 0 or n_clusters > n_samples:
        raise ValueError(f"n_clusters={n_clusters} non valido per {n_samples} campioni.")

    if method == "random":
        idx = rng.choice(n_samples, size=n_clusters, replace=False)
        return X[idx].astype(np.float64, copy=True)

    if method == "k-means++":
        # Per dataset molto grandi (es. milioni di righe), k-means++ su un pool da 50K punti
        # garantisce un'ottima copertura iniziale in una frazione del tempo.
        if n_samples > 50_000:
            pool_idx = rng.choice(n_samples, size=50_000, replace=False)
            pool = X[pool_idx].astype(np.float64, copy=False)
        else:
            pool = X.astype(np.float64, copy=False)

        n_pool = len(pool)
        centroids = np.empty((n_clusters, X.shape[1]), dtype=np.float64)
        first_idx = int(rng.integers(0, n_pool))
        centroids[0] = pool[first_idx]

        # Distanza quadratica minima di ciascun punto del pool dal centroide più vicino
        min_sq_dist = np.sum((pool - centroids[0]) ** 2, axis=1)

        for c in range(1, n_clusters):
            total = float(min_sq_dist.sum())
            if total <= 0.0:
                next_idx = int(rng.integers(0, n_pool))
            else:
                probs = min_sq_dist / total
                next_idx = int(rng.choice(n_pool, p=probs))
            centroids[c] = pool[next_idx]
            sq_dist_new = np.sum((pool - centroids[c]) ** 2, axis=1)
            min_sq_dist = np.minimum(min_sq_dist, sq_dist_new)

        return centroids

    raise ValueError(f"Metodo di inizializzazione sconosciuto: '{method}'. Usa 'random' o 'k-means++'.")


def assign_batch(
    X_batch: np.ndarray,
    centroids: np.ndarray,
    centroids_sq: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Assegna ogni punto di `X_batch` al centroide più vicino usando la distanza euclidea
    quadratica espansa: ||x - c||^2 = ||x||^2 + ||c||^2 - 2 * x @ c.T.

    Restituisce:
        labels: array int32 di forma (len(X_batch),)
        min_sq_dists: array float64 delle distanze quadratiche minime
    """
    xb = X_batch.astype(np.float64, copy=False)
    if centroids_sq is None:
        centroids_sq = np.sum(centroids ** 2, axis=1)
    x_sq = np.sum(xb ** 2, axis=1, keepdims=True)
    # Clipping a 0.0 per evitare valori negativi microscopici dovuti all'aritmetica floating-point
    sq_dists = np.maximum(0.0, x_sq + centroids_sq[None, :] - 2.0 * (xb @ centroids.T))
    labels = np.argmin(sq_dists, axis=1).astype(np.int32)
    min_sq_dists = sq_dists[np.arange(len(xb)), labels]
    return labels, min_sq_dists


def predict_chunked(
    X: np.ndarray,
    centroids: np.ndarray,
    chunk_size: int = 32768,
) -> tuple[np.ndarray, float]:
    """Assegna l'intero dataset `X` a chunk e restituisce `(labels, inertia)`."""
    n_samples = len(X)
    labels = np.empty(n_samples, dtype=np.int32)
    centroids_sq = np.sum(centroids ** 2, axis=1)
    total_inertia = 0.0

    for start in range(0, n_samples, chunk_size):
        end = min(start + chunk_size, n_samples)
        batch_labels, batch_sq = assign_batch(X[start:end], centroids, centroids_sq)
        labels[start:end] = batch_labels
        total_inertia += float(batch_sq.sum())

    return labels, total_inertia
