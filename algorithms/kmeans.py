"""
Implementazione minimale e ben commentata dell'algoritmo classico K-Means (Lloyd).
Ogni epoca esegue un passaggio completo sull'intero dataset prima di aggiornare i centroidi.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional
import numpy as np

from ._utils import assign_batch, init_centroids, predict_chunked


class KMeans:
    """
    Algoritmo K-Means classico (algoritmo di Lloyd full-batch).

    Parametri:
        n_clusters: Numero di cluster k da individuare.
        max_epochs: Numero massimo di passaggi completi (epoche) sul dataset.
        tol: Soglia di arresto sullo spostamento RMS dei centroidi tra due epoche.
        init: Strategia di inizializzazione ('random' o 'k-means++').
        chunk_size: Dimensione dei blocchi usati per limitare l'uso di RAM nel calcolo distanze.
        random_state: Seed per riproducibilità.
    """

    def __init__(
        self,
        n_clusters: int,
        max_epochs: int = 25,
        tol: float = 1e-4,
        init: str = "random",
        chunk_size: int = 16384,
        random_state: int = 42,
    ) -> None:
        self.n_clusters = n_clusters
        self.max_epochs = max_epochs
        self.tol = tol
        self.init = init
        self.chunk_size = chunk_size
        self.random_state = random_state

        self.centroids_: Optional[np.ndarray] = None
        self.labels_: Optional[np.ndarray] = None
        self.inertia_: float = 0.0
        self.history_: List[Dict[str, float]] = []
        self.centroids_history_: List[np.ndarray] = []

    def fit(
        self,
        X: np.ndarray,
        callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> "KMeans":
        """
        Addestra il modello K-Means su `X` tramite iterazioni di Lloyd.
        Se `callback` è fornito, viene invocato al termine di ogni epoca con le metriche live
        (il tempo speso nel callback è escluso dal tempo di calcolo puro `elapsed_time`).
        """
        rng = np.random.default_rng(self.random_state)
        n_samples, n_features = X.shape

        self.history_ = []
        self.centroids_history_ = []
        compute_time = 0.0

        # 1. Inizializzazione dei centroidi (tempo di calcolo puro)
        t_start = time.perf_counter()
        centroids = init_centroids(X, self.n_clusters, method=self.init, rng=rng)
        compute_time += time.perf_counter() - t_start

        # Snapshot iniziale (epoca 0) per visualizzare il punto di partenza nella mappa 2D
        # Valutato fuori dal cronometro di calcolo puro
        _, init_inertia = predict_chunked(
            X if n_samples <= 50_000 else X[rng.choice(n_samples, size=20_000, replace=False)],
            centroids,
            chunk_size=self.chunk_size,
        )
        init_eval_n = n_samples if n_samples <= 50_000 else 20_000
        init_mse = float(init_inertia / max(init_eval_n, 1))
        init_rec: Dict[str, float] = {
            "epoch": 0.0,
            "updates": 0.0,
            "elapsed_time": float(compute_time),
            "inertia": float(init_mse * n_samples),
            "mse": init_mse,
            "centroid_shift": 0.0,
            "dead_clusters": 0.0,
        }
        self.history_.append(init_rec)
        self.centroids_history_.append(centroids.copy())
        if callback is not None:
            callback({**init_rec, "centroids": centroids.copy()})

        labels = np.empty(n_samples, dtype=np.int32)

        # 2. Ciclo principale di Lloyd: 1 iterazione = 1 epoca completa su tutti gli N punti
        for epoch in range(1, self.max_epochs + 1):
            t_step = time.perf_counter()
            centroids_sq = np.sum(centroids ** 2, axis=1)
            sums = np.zeros((self.n_clusters, n_features), dtype=np.float64)
            counts = np.zeros(self.n_clusters, dtype=np.int64)
            epoch_inertia = 0.0

            # Fase E (Expectation): assegna ogni punto al centroide più vicino a chunk
            for start in range(0, n_samples, self.chunk_size):
                end = min(start + self.chunk_size, n_samples)
                xb = X[start:end]
                batch_labels, batch_sq = assign_batch(xb, centroids, centroids_sq)
                labels[start:end] = batch_labels
                epoch_inertia += float(batch_sq.sum())

                # Accumuliamo somma vettori e conteggi per ciascun cluster
                np.add.at(sums, batch_labels, xb)
                counts += np.bincount(batch_labels, minlength=self.n_clusters)

            # Fase M (Maximization): aggiorna i centroidi come media esatta dei punti assegnati
            new_centroids = centroids.copy()
            non_empty = counts > 0
            new_centroids[non_empty] = sums[non_empty] / counts[non_empty, None]

            # Gestione dei cluster vuoti ("dead clusters"): li ri-inizializziamo da punti casuali
            dead_mask = ~non_empty
            dead_count = int(dead_mask.sum())
            if dead_count > 0:
                reseed_idx = rng.choice(n_samples, size=dead_count, replace=False)
                new_centroids[dead_mask] = X[reseed_idx]

            # Spostamento RMS dei centroidi rispetto all'epoca precedente
            centroid_shift = float(
                np.sqrt(np.mean(np.sum((new_centroids - centroids) ** 2, axis=1)))
            )
            centroids = new_centroids
            compute_time += time.perf_counter() - t_step

            record: Dict[str, float] = {
                "epoch": float(epoch),
                "updates": float(epoch),
                "elapsed_time": float(compute_time),
                "inertia": float(epoch_inertia),
                "mse": float(epoch_inertia / max(n_samples, 1)),
                "centroid_shift": centroid_shift,
                "dead_clusters": float(dead_count),
            }
            self.history_.append(record)
            self.centroids_history_.append(centroids.copy())

            if callback is not None:
                callback({**record, "centroids": centroids.copy()})

            # Arresto anticipato se i centroidi non si spostano più significativamente
            if centroid_shift < self.tol:
                break

        # Assegnazione finale coerente con gli ultimi centroidi aggiornati
        self.centroids_ = centroids
        self.labels_, self.inertia_ = predict_chunked(X, centroids, chunk_size=self.chunk_size)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Assegna ciascun campione in `X` al centroide appreso più vicino."""
        if self.centroids_ is None:
            raise RuntimeError("Il modello KMeans non è ancora stato addestrato. Chiama `fit(X)` prima.")
        labels, _ = predict_chunked(X, self.centroids_, chunk_size=self.chunk_size)
        return labels
