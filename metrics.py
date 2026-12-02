"""
Metriche di valutazione interna ed esterna (con ground truth) per il confronto
tra K-Means ed e-means.
"""

from typing import Dict, Optional
import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
    v_measure_score,
)


def compute_purity(y_true: np.ndarray, labels: np.ndarray) -> float:
    """
    Calcola la Purity del clustering rispetto alle etichette ground-truth:
    per ciascun cluster predetto prende la classe reale maggioritaria e divide per N.
    """
    if len(y_true) == 0:
        return 0.0
    # Matrice di contingenza compatta tramite bincount
    unique_true, y_idx = np.unique(y_true, return_inverse=True)
    unique_pred, p_idx = np.unique(labels, return_inverse=True)
    n_true = len(unique_true)
    n_pred = len(unique_pred)
    contingency = np.bincount(p_idx * n_true + y_idx, minlength=n_pred * n_true).reshape(
        n_pred, n_true
    )
    return float(contingency.max(axis=1).sum() / len(y_true))


def compute_inertia_and_mse(
    X: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray,
    chunk_size: int = 65536,
) -> tuple[float, float]:
    """Calcola Inertia (somma dei quadrati delle distanze) e MSE (media per punto) a chunk."""
    total_sq_dist = 0.0
    n_samples = len(X)
    for start in range(0, n_samples, chunk_size):
        end = min(start + chunk_size, n_samples)
        diff = X[start:end] - centroids[labels[start:end]]
        total_sq_dist += float(np.einsum("ij,ij->", diff, diff))
    return total_sq_dist, total_sq_dist / max(n_samples, 1)


def evaluate_clustering(
    X: np.ndarray,
    labels: np.ndarray,
    y_true: Optional[np.ndarray] = None,
    centroids: Optional[np.ndarray] = None,
    silhouette_sample_size: int = 5000,
    random_state: int = 42,
) -> Dict[str, Optional[float]]:
    """
    Calcola metriche interne ed esterne per un risultato di clustering.

    Metriche interne:
    - `inertia`: somma delle distanze quadratiche dai centroidi
    - `mse`: errore quadratico medio per campione (`inertia / N`)
    - `silhouette`: indice Silhouette (calcolato su un sottocampione per efficienza)
    - `davies_bouldin`: indice di Davies-Bouldin (più basso = cluster più separati)

    Metriche esterne (se `y_true` è fornito):
    - `ari`: Adjusted Rand Index
    - `nmi`: Normalized Mutual Information
    - `v_measure`: V-Measure
    - `purity`: Purezza dei cluster
    """
    n_samples = len(X)
    unique_labels = np.unique(labels)

    inertia: Optional[float] = None
    mse: Optional[float] = None
    if centroids is not None:
        inertia, mse = compute_inertia_and_mse(X, labels, centroids)

    # Silhouette e Davies-Bouldin richiedono almeno 2 cluster non vuoti
    silhouette: Optional[float] = None
    davies_bouldin: Optional[float] = None
    if len(unique_labels) >= 2 and n_samples > len(unique_labels):
        sample_n = min(silhouette_sample_size, n_samples)
        silhouette = float(
            silhouette_score(X, labels, sample_size=sample_n, random_state=random_state)
        )
        # Davies-Bouldin è molto veloce, ma su milioni di righe campioniamo se necessario
        if n_samples > 200_000:
            rng = np.random.default_rng(random_state)
            idx = rng.choice(n_samples, size=200_000, replace=False)
            davies_bouldin = float(davies_bouldin_score(X[idx], labels[idx]))
        else:
            davies_bouldin = float(davies_bouldin_score(X, labels))

    results: Dict[str, Optional[float]] = {
        "inertia": inertia,
        "mse": mse,
        "silhouette": silhouette,
        "davies_bouldin": davies_bouldin,
        "ari": None,
        "nmi": None,
        "v_measure": None,
        "purity": None,
    }

    if y_true is not None:
        # Per metriche esterne su >1M punti campioniamo in modo deterministico se serve?
        # Su 100K-1M scikit-learn gestisce ARI/NMI rapidamente; teniamo tutto preciso.
        results["ari"] = float(adjusted_rand_score(y_true, labels))
        results["nmi"] = float(normalized_mutual_info_score(y_true, labels))
        results["v_measure"] = float(v_measure_score(y_true, labels))
        results["purity"] = compute_purity(y_true, labels)

    return results
