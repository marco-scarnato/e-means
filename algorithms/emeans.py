"""
Implementazione minimale e ben commentata dell'algoritmo e-means
(Bessa et al., Meta FAIR - arXiv:2611.09501: "e-means: outperforming k-means (in one-tenth the epochs)").

Caratteristiche principali catturate dal paper:
1. Aggiornamento mini-batch tramite Exponential Moving Average (EMA) su somme S e conteggi N:
      S_i <- (1 - alpha_t) * S_i + alpha_t * s_i
      N_i <- (1 - alpha_t) * N_i + alpha_t * n_i
      m_i <- S_i / N_i
2. Legge di scala automatica per batch_size e alpha_max + Cosine Annealing per alpha_t.
3. Dead-cluster revival: rilevamento e ripristino dei cluster inattivi splittando i cluster più popolosi.
4. Fase di finalizzazione: un passaggio finale esatto per rimuovere la varianza stocastica residua.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional
import numpy as np

from ._utils import assign_batch, init_centroids, predict_chunked


class EMeans:
    """
    Algoritmo e-means (mini-batch EMA clustering con cosine schedule e dead-cluster revival).

    Parametri:
        n_clusters: Numero di cluster k.
        n_epochs: Numero di epoche (default 3, sufficiente per eguagliare/superare 25 epoche di Lloyd).
        batch_size: Dimensione mini-batch. Se None, viene calcolata automaticamente dai dati.
        alpha_max: Tasso di decadimento EMA iniziale. Se None, viene scalato automaticamente.
        alpha_min: Tasso di decadimento EMA finale raggiunto dal cosine schedule.
        init: Strategia di inizializzazione ('random' o 'k-means++').
        revive_dead_clusters: Se True, riattiva i cluster morti splittando i più popolati.
        finalization: Se True, esegue una media aritmetica esatta finale su tutto il dataset.
        log_every_n_steps: Frequenza di emissione dei log live. Se None, emette ~30 punti totali.
        random_state: Seed per riproducibilità.
    """

    def __init__(
        self,
        n_clusters: int,
        n_epochs: int = 3,
        batch_size: Optional[int] = None,
        alpha_max: Optional[float] = None,
        alpha_min: float = 1e-3,
        init: str = "random",
        revive_dead_clusters: bool = True,
        finalization: bool = True,
        log_every_n_steps: Optional[int] = None,
        random_state: int = 42,
    ) -> None:
        self.n_clusters = n_clusters
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.alpha_max = alpha_max
        self.alpha_min = alpha_min
        self.init = init
        self.revive_dead_clusters = revive_dead_clusters
        self.finalization = finalization
        self.log_every_n_steps = log_every_n_steps
        self.random_state = random_state

        self.centroids_: Optional[np.ndarray] = None
        self.labels_: Optional[np.ndarray] = None
        self.inertia_: float = 0.0
        self.history_: List[Dict[str, float | str]] = []
        self.centroids_history_: List[np.ndarray] = []
        self.revived_total_: int = 0
        self.effective_batch_size_: int = 0
        self.effective_alpha_max_: float = 0.0

    @staticmethod
    def _auto_hyperparams(n_samples: int, n_clusters: int) -> tuple[int, float]:
        """
        Calcola batch_size e alpha_max seguendo le leggi di scala empiriche in funzione
        di N (numero di campioni) e k (numero di cluster).
        """
        batch_size = min(n_samples, max(512, min(16384, max(2048, 64 * n_clusters))))
        alpha_max = float(min(0.40, max(0.08, 1.5 * math.sqrt(batch_size / max(n_samples, 1)))))
        return batch_size, alpha_max

    def _cosine_alpha(self, step: int, total_steps: int, alpha_max: float) -> float:
        """Cosine annealing schedule per il tasso di decadimento EMA `alpha_t`."""
        if total_steps <= 1:
            return self.alpha_min
        progress = min(1.0, max(0.0, step / total_steps))
        return float(
            self.alpha_min + 0.5 * (alpha_max - self.alpha_min) * (1.0 + math.cos(math.pi * progress))
        )

    def _evaluate_snapshot(
        self,
        X_eval: np.ndarray,
        centroids: np.ndarray,
        n_samples_total: int,
    ) -> tuple[float, float]:
        """Calcola (inertia_stimata, mse) su `X_eval` per aggiornare la dashboard in tempo reale."""
        _, eval_inertia = predict_chunked(X_eval, centroids, chunk_size=32768)
        mse = eval_inertia / max(len(X_eval), 1)
        estimated_inertia = mse * n_samples_total
        return float(estimated_inertia), float(mse)

    def fit(
        self,
        X: np.ndarray,
        callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> "EMeans":
        """
        Addestra il modello e-means su `X` con mini-batch EMA, cosine decay,
        dead-cluster revival e fase di finalizzazione opzionale.
        Il campo `elapsed_time` misura il tempo di calcolo puro (escludendo valutazione live e UI callback).
        """
        rng = np.random.default_rng(self.random_state)
        n_samples, n_features = X.shape

        # 1. Configurazione iperparametri (automatica o esplicita)
        auto_bs, auto_alpha = self._auto_hyperparams(n_samples, self.n_clusters)
        batch_size = min(n_samples, self.batch_size if self.batch_size is not None else auto_bs)
        alpha_max = float(self.alpha_max if self.alpha_max is not None else auto_alpha)
        self.effective_batch_size_ = batch_size
        self.effective_alpha_max_ = alpha_max

        # Sottoinsieme fisso per la stima veloce della loss durante il live streaming
        if n_samples <= 50_000:
            X_eval = X
        else:
            eval_idx = rng.choice(n_samples, size=20_000, replace=False)
            X_eval = X[eval_idx]

        # Scala naturale delle perturbazioni per il revival dei cluster morti
        feature_std = np.maximum(np.std(X_eval, axis=0), 1e-6)

        self.history_ = []
        self.centroids_history_ = []
        self.revived_total_ = 0
        compute_time = 0.0

        # 2. Inizializzazione centroidi e stati EMA (somme S e conteggi N_ema)
        t_init = time.perf_counter()
        centroids = init_centroids(X, self.n_clusters, method=self.init, rng=rng)
        init_count = max(batch_size / self.n_clusters, 1.0)
        N_ema = np.full(self.n_clusters, init_count, dtype=np.float64)
        S = centroids * N_ema[:, None]
        compute_time += time.perf_counter() - t_init

        steps_per_epoch = max(1, math.ceil(n_samples / batch_size))
        total_steps = max(1, self.n_epochs * steps_per_epoch)
        log_every = (
            self.log_every_n_steps
            if self.log_every_n_steps is not None
            else max(1, total_steps // 30)
        )
        revive_every = max(1, steps_per_epoch // 4)

        # Stato iniziale (epoca 0) per mostrare la curva completa e la mappa iniziale
        init_inertia, init_mse = self._evaluate_snapshot(X_eval, centroids, n_samples)
        init_rec: Dict[str, float | str] = {
            "epoch": 0.0,
            "step": 0.0,
            "updates": 0.0,
            "elapsed_time": float(compute_time),
            "inertia": init_inertia,
            "mse": init_mse,
            "alpha": alpha_max,
            "dead_clusters": 0.0,
            "revived_total": 0.0,
            "phase": "init",
        }
        self.history_.append(init_rec)
        self.centroids_history_.append(centroids.copy())
        if callback is not None:
            callback({**init_rec, "centroids": centroids.copy()})

        global_step = 0

        # 3. Ciclo di addestramento mini-batch EMA
        for epoch in range(self.n_epochs):
            t_perm = time.perf_counter()
            perm = rng.permutation(n_samples)
            compute_time += time.perf_counter() - t_perm

            for batch_start in range(0, n_samples, batch_size):
                t_step = time.perf_counter()
                global_step += 1
                batch_idx = perm[batch_start : min(batch_start + batch_size, n_samples)]
                xb = X[batch_idx]

                # Assegnazione dei punti del mini-batch ai centroidi correnti
                batch_labels, _ = assign_batch(xb, centroids)

                # Calcolo somme e conteggi locali del mini-batch
                batch_sums = np.zeros((self.n_clusters, n_features), dtype=np.float64)
                np.add.at(batch_sums, batch_labels, xb)
                batch_counts = np.bincount(batch_labels, minlength=self.n_clusters).astype(
                    np.float64
                )

                # Aggiornamento EMA con decay rate `alpha_t` governato dal cosine schedule
                alpha_t = self._cosine_alpha(global_step, total_steps, alpha_max)
                S = (1.0 - alpha_t) * S + alpha_t * batch_sums
                N_ema = (1.0 - alpha_t) * N_ema + alpha_t * batch_counts

                active = N_ema > 1e-12
                centroids[active] = S[active] / N_ema[active, None]

                # Rilevamento e riattivazione di cluster morti/sottoutilizzati
                dead_threshold = max(1e-3 * float(np.mean(N_ema)), 1e-6)
                dead_indices = np.where(N_ema < dead_threshold)[0]
                dead_now = int(len(dead_indices))

                if (
                    self.revive_dead_clusters
                    and dead_now > 0
                    and global_step >= 3
                    and global_step <= int(0.9 * total_steps)
                    and (global_step % revive_every == 0)
                ):
                    for dead_id in dead_indices:
                        donor_id = int(np.argmax(N_ema))
                        if N_ema[donor_id] <= dead_threshold * 2.0:
                            break
                        # Splittiamo il cluster più popolato con una piccola perturbazione
                        noise = rng.normal(0.0, 1e-3, size=n_features) * feature_std
                        centroids[dead_id] = centroids[donor_id] + noise
                        centroids[donor_id] = centroids[donor_id] - noise
                        half_count = 0.5 * N_ema[donor_id]
                        N_ema[donor_id] = half_count
                        N_ema[dead_id] = half_count
                        S[donor_id] = centroids[donor_id] * half_count
                        S[dead_id] = centroids[dead_id] * half_count
                        self.revived_total_ += 1

                compute_time += time.perf_counter() - t_step

                # Logging periodico verso il frontend live (tempo escluso da `compute_time`)
                is_last_step = global_step == total_steps
                if (global_step % log_every == 0) or is_last_step:
                    snap_inertia, snap_mse = self._evaluate_snapshot(X_eval, centroids, n_samples)
                    rec: Dict[str, float | str] = {
                        "epoch": float(global_step / steps_per_epoch),
                        "step": float(global_step),
                        "updates": float(global_step),
                        "elapsed_time": float(compute_time),
                        "inertia": snap_inertia,
                        "mse": snap_mse,
                        "alpha": alpha_t,
                        "dead_clusters": float(dead_now),
                        "revived_total": float(self.revived_total_),
                        "phase": "ema",
                    }
                    self.history_.append(rec)
                    self.centroids_history_.append(centroids.copy())
                    if callback is not None:
                        callback({**rec, "centroids": centroids.copy()})

        # 4. Fase di finalizzazione: un passaggio esatto (media aritmetica) sull'intero dataset
        if self.finalization:
            t_fin = time.perf_counter()
            exact_sums = np.zeros((self.n_clusters, n_features), dtype=np.float64)
            exact_counts = np.zeros(self.n_clusters, dtype=np.int64)
            centroids_sq = np.sum(centroids ** 2, axis=1)

            for start in range(0, n_samples, 32768):
                end = min(start + 32768, n_samples)
                xb = X[start:end]
                blabels, _ = assign_batch(xb, centroids, centroids_sq)
                np.add.at(exact_sums, blabels, xb)
                exact_counts += np.bincount(blabels, minlength=self.n_clusters)

            non_empty = exact_counts > 0
            centroids[non_empty] = exact_sums[non_empty] / exact_counts[non_empty, None]

            # Ricalcoliamo l'inertia esatta dopo lo snap dei centroidi alle medie vere
            self.labels_, self.inertia_ = predict_chunked(X, centroids, chunk_size=32768)
            compute_time += time.perf_counter() - t_fin

            final_rec: Dict[str, float | str] = {
                "epoch": float(self.n_epochs),
                "step": float(global_step),
                "updates": float(global_step + 1),
                "elapsed_time": float(compute_time),
                "inertia": float(self.inertia_),
                "mse": float(self.inertia_ / max(n_samples, 1)),
                "alpha": 0.0,
                "dead_clusters": float((exact_counts == 0).sum()),
                "revived_total": float(self.revived_total_),
                "phase": "finalization",
            }
            self.history_.append(final_rec)
            self.centroids_history_.append(centroids.copy())
            if callback is not None:
                callback({**final_rec, "centroids": centroids.copy()})
        else:
            t_pred = time.perf_counter()
            self.labels_, self.inertia_ = predict_chunked(X, centroids, chunk_size=32768)
            compute_time += time.perf_counter() - t_pred

        self.centroids_ = centroids
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Assegna ciascun campione in `X` al centroide appreso più vicino."""
        if self.centroids_ is None:
            raise RuntimeError("Il modello EMeans non è ancora stato addestrato. Chiama `fit(X)` prima.")
        labels, _ = predict_chunked(X, self.centroids_, chunk_size=32768)
        return labels
