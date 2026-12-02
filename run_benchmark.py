r"""
Script di benchmark sistematico per confrontare K-Means (Lloyd) ed e-means (arXiv:2611.09501)
su tutti e 4 i dataset Kaggle (`dataset_1`..`dataset_4`) e su diverse configurazioni e scale.

Produce `benchmark_results.json` nella root del progetto.

Esecuzione:
    .\.venv\Scripts\python.exe run_benchmark.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

from algorithms import EMeans, KMeans
from data_loader import DatasetBundle, load_dataset
from metrics import compute_inertia_and_mse, evaluate_clustering


DATASETS = ["dataset_1", "dataset_2", "dataset_3", "dataset_4"]
SEEDS = [42, 123, 999]
OUTPUT_PATH = Path(__file__).resolve().parent / "benchmark_results.json"


def run_single(
    algo_name: str,
    model: KMeans | EMeans,
    X: np.ndarray,
    y_true: np.ndarray,
    seed: int,
    eval_subsample: Optional[int] = None,
) -> Dict[str, Any]:
    """Esegue `model.fit(X)` e restituisce dizionario completo di metriche e diagnostica."""
    model.fit(X)
    last_rec = model.history_[-1]
    elapsed_time = float(last_rec["elapsed_time"])
    epochs_run = float(last_rec["epoch"])
    updates = int(last_rec["updates"])

    # Inertia e MSE sempre esatti sull'intero X
    full_inertia, full_mse = compute_inertia_and_mse(X, model.labels_, model.centroids_)

    if eval_subsample is not None and len(X) > eval_subsample:
        splitter = StratifiedShuffleSplit(
            n_splits=1, train_size=eval_subsample, random_state=seed
        )
        idx, _ = next(splitter.split(X, y_true))
        m = evaluate_clustering(
            X[idx],
            model.labels_[idx],
            y_true=y_true[idx],
            centroids=None,
            silhouette_sample_size=5000,
            random_state=seed,
        )
        ext_sample_n = eval_subsample
    else:
        m = evaluate_clustering(
            X,
            model.labels_,
            y_true=y_true,
            centroids=None,
            silhouette_sample_size=5000,
            random_state=seed,
        )
        ext_sample_n = len(X)

    # Verifica assenza di NaN/Inf
    assert np.isfinite(model.centroids_).all(), f"Centroidi non finiti in {algo_name}"
    assert np.isfinite(full_mse), f"MSE non finito in {algo_name}"

    res: Dict[str, Any] = {
        "algo": algo_name,
        "seed": seed,
        "n_samples": int(len(X)),
        "external_metrics_sample_size": int(ext_sample_n),
        "elapsed_time": elapsed_time,
        "epochs_run": epochs_run,
        "updates": updates,
        "inertia": float(full_inertia),
        "mse": float(full_mse),
        "silhouette": m["silhouette"],
        "davies_bouldin": m["davies_bouldin"],
        "ari": m["ari"],
        "nmi": m["nmi"],
        "v_measure": m["v_measure"],
        "purity": m["purity"],
    }

    if isinstance(model, EMeans):
        res["revived_total"] = int(model.revived_total_)
        res["effective_batch_size"] = int(model.effective_batch_size_)
        res["effective_alpha_max"] = float(model.effective_alpha_max_)
    else:
        res["revived_total"] = 0
        res["effective_batch_size"] = int(len(X))
        res["effective_alpha_max"] = None

    return res


def aggregate_runs(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggrega media e deviazione standard su una lista di run multi-seed."""
    keys = [
        "elapsed_time",
        "epochs_run",
        "updates",
        "inertia",
        "mse",
        "silhouette",
        "davies_bouldin",
        "ari",
        "nmi",
        "v_measure",
        "purity",
        "revived_total",
    ]
    agg: Dict[str, Any] = {
        "n_seeds": len(runs),
        "effective_batch_size": runs[0]["effective_batch_size"],
        "effective_alpha_max": runs[0]["effective_alpha_max"],
    }
    for k in keys:
        vals = [float(r[k]) for r in runs if r[k] is not None]
        if vals:
            agg[f"{k}_mean"] = float(np.mean(vals))
            agg[f"{k}_std"] = float(np.std(vals))
        else:
            agg[f"{k}_mean"] = None
            agg[f"{k}_std"] = None
    return agg


def profile_datasets() -> Dict[str, Any]:
    """Profila i 4 dataset alla scala 100K (standardize=True)."""
    profiles: Dict[str, Any] = {}
    for ds in DATASETS:
        b: DatasetBundle = load_dataset(ds, "100K", standardize=True, random_state=42)
        _, cnts = np.unique(b.y_true, return_counts=True)
        c = b.true_centroids
        assert c is not None
        dmat = np.sqrt(np.maximum(0.0, np.sum((c[:, None, :] - c[None, :, :]) ** 2, axis=-1)))
        np.fill_diagonal(dmat, np.inf)

        # Deviazione standard media intra-cluster e MSE teorico ottimale (usando centroidi veri)
        intra_vars = []
        for cid in range(b.n_clusters_true):
            pts = b.X[b.y_true == cid]
            if len(pts) > 0:
                intra_vars.append(float(np.mean(np.std(pts, axis=0))))
        _, gt_mse = compute_inertia_and_mse(b.X, b.y_true, c)

        profiles[ds] = {
            "n_samples": int(len(b.X)),
            "k": int(b.n_clusters_true),
            "min_cluster_size": int(cnts.min()),
            "max_cluster_size": int(cnts.max()),
            "imbalance_ratio": float(cnts.max() / cnts.min()),
            "min_centroid_dist": float(dmat.min()),
            "mean_nn_centroid_dist": float(dmat.min(axis=1).mean()),
            "mean_intra_cluster_std": float(np.mean(intra_vars)),
            "gt_mse": float(gt_mse),
        }
        print(
            f"[Profile] {ds}: k={profiles[ds]['k']}, ratio={profiles[ds]['imbalance_ratio']:.2f}, "
            f"min_dist={profiles[ds]['min_centroid_dist']:.3f}, gt_mse={gt_mse:.5f}"
        )
    return profiles


def run_experiment_a() -> Dict[str, Any]:
    """Esperimento A: tutti i 4 dataset (100K, standardize=True, 3 seed) x 2 init x 4 config."""
    print("\n=== Esperimento A: 4 Dataset (100K, 3 seed) ===")
    results: Dict[str, Any] = {}
    for ds in DATASETS:
        b = load_dataset(ds, "100K", standardize=True, random_state=42)
        k = b.n_clusters_true
        results[ds] = {}
        for init_m in ["random", "k-means++"]:
            configs = {
                "kmeans_25ep": lambda s: (
                    "KMeans(25 ep)",
                    KMeans(n_clusters=k, max_epochs=25, tol=1e-4, init=init_m, random_state=s),
                ),
                "kmeans_3ep": lambda s: (
                    "KMeans(3 ep)",
                    KMeans(n_clusters=k, max_epochs=3, tol=1e-4, init=init_m, random_state=s),
                ),
                "emeans_3ep": lambda s: (
                    "EMeans(3 ep)",
                    EMeans(n_clusters=k, n_epochs=3, init=init_m, random_state=s),
                ),
                "emeans_10ep": lambda s: (
                    "EMeans(10 ep)",
                    EMeans(n_clusters=k, n_epochs=10, init=init_m, random_state=s),
                ),
            }
            results[ds][init_m] = {}
            for cfg_key, builder in configs.items():
                seed_runs = []
                for s in SEEDS:
                    name, model = builder(s)
                    seed_runs.append(run_single(name, model, b.X, b.y_true, seed=s))
                agg = aggregate_runs(seed_runs)
                results[ds][init_m][cfg_key] = {"summary": agg, "runs": seed_runs}
                print(
                    f"  {ds} | {init_m:9s} | {cfg_key:11s} -> "
                    f"t={agg['elapsed_time_mean']:.3f}s, MSE={agg['mse_mean']:.5f}±{agg['mse_std']:.5f}, "
                    f"ARI={agg['ari_mean']:.4f}±{agg['ari_std']:.4f}"
                )
    return results


def run_experiment_b() -> Dict[str, Any]:
    """Esperimento B: Scalabilità Big Data (1M su tutti i 4 dataset, 4M su dataset_3 & dataset_4)."""
    print("\n=== Esperimento B: Scalabilità 1M e 4M ===")
    results: Dict[str, Any] = {"1M": {}, "4M": {}}

    for ds in DATASETS:
        b = load_dataset(ds, "1M", standardize=True, random_state=42)
        k = b.n_clusters_true
        results["1M"][ds] = {}
        for init_m in ["random", "k-means++"]:
            km_res = run_single(
                "KMeans(25 ep)",
                KMeans(n_clusters=k, max_epochs=25, tol=1e-4, init=init_m, random_state=42),
                b.X,
                b.y_true,
                seed=42,
            )
            em_res = run_single(
                "EMeans(3 ep)",
                EMeans(n_clusters=k, n_epochs=3, init=init_m, random_state=42),
                b.X,
                b.y_true,
                seed=42,
            )
            results["1M"][ds][init_m] = {"kmeans_25ep": km_res, "emeans_3ep": em_res}
            speedup = km_res["elapsed_time"] / max(em_res["elapsed_time"], 1e-9)
            print(
                f"  1M {ds} | {init_m:9s} -> KMeans: {km_res['elapsed_time']:.2f}s (MSE={km_res['mse']:.5f}, ARI={km_res['ari']:.4f}) | "
                f"EMeans: {em_res['elapsed_time']:.2f}s (MSE={em_res['mse']:.5f}, ARI={em_res['ari']:.4f}) | Speedup={speedup:.2f}x"
            )

    for ds in ["dataset_3", "dataset_4"]:
        b = load_dataset(ds, "4M", standardize=True, random_state=42)
        k = b.n_clusters_true
        results["4M"][ds] = {}
        for init_m in ["random", "k-means++"]:
            km_res = run_single(
                "KMeans(25 ep)",
                KMeans(n_clusters=k, max_epochs=25, tol=1e-4, init=init_m, random_state=42),
                b.X,
                b.y_true,
                seed=42,
                eval_subsample=200_000,
            )
            em_res = run_single(
                "EMeans(3 ep)",
                EMeans(n_clusters=k, n_epochs=3, init=init_m, random_state=42),
                b.X,
                b.y_true,
                seed=42,
                eval_subsample=200_000,
            )
            results["4M"][ds][init_m] = {"kmeans_25ep": km_res, "emeans_3ep": em_res}
            speedup = km_res["elapsed_time"] / max(em_res["elapsed_time"], 1e-9)
            print(
                f"  4M {ds} | {init_m:9s} -> KMeans: {km_res['elapsed_time']:.2f}s (MSE={km_res['mse']:.5f}, ARI={km_res['ari']:.4f}) | "
                f"EMeans: {em_res['elapsed_time']:.2f}s (MSE={em_res['mse']:.5f}, ARI={em_res['ari']:.4f}) | Speedup={speedup:.2f}x"
            )

    return results


def run_experiment_c() -> Dict[str, Any]:
    """Esperimento C: Ablation study & sensibilità iperparametri di e-means (dataset_3 & dataset_4, 100K, 3 seed)."""
    print("\n=== Esperimento C: Ablation e Iperparametri e-means ===")
    results: Dict[str, Any] = {}
    for ds in ["dataset_3", "dataset_4"]:
        b = load_dataset(ds, "100K", standardize=True, random_state=42)
        k = b.n_clusters_true
        variants = {
            "full_auto": dict(revive_dead_clusters=True, finalization=True, batch_size=None, alpha_max=None),
            "no_finalization": dict(revive_dead_clusters=True, finalization=False, batch_size=None, alpha_max=None),
            "no_revival": dict(revive_dead_clusters=False, finalization=True, batch_size=None, alpha_max=None),
            "bs_512": dict(revive_dead_clusters=True, finalization=True, batch_size=512, alpha_max=None),
            "bs_8192": dict(revive_dead_clusters=True, finalization=True, batch_size=8192, alpha_max=None),
            "alpha_005": dict(revive_dead_clusters=True, finalization=True, batch_size=None, alpha_max=0.05),
            "alpha_035": dict(revive_dead_clusters=True, finalization=True, batch_size=None, alpha_max=0.35),
        }
        results[ds] = {}
        for v_name, kwargs in variants.items():
            seed_runs = []
            for s in SEEDS:
                model = EMeans(n_clusters=k, n_epochs=3, init="random", random_state=s, **kwargs)
                seed_runs.append(run_single(f"EMeans({v_name})", model, b.X, b.y_true, seed=s))
            agg = aggregate_runs(seed_runs)
            results[ds][v_name] = {"summary": agg, "runs": seed_runs}
            print(
                f"  {ds} | {v_name:15s} -> t={agg['elapsed_time_mean']:.3f}s, "
                f"MSE={agg['mse_mean']:.5f}, ARI={agg['ari_mean']:.4f}, revived={agg['revived_total_mean']:.1f}"
            )
    return results


def run_experiment_d() -> Dict[str, Any]:
    """Esperimento D: Impatto della standardizzazione (dataset_1 & dataset_4, 100K, random, seed 42)."""
    print("\n=== Esperimento D: Impatto StandardScaler ===")
    results: Dict[str, Any] = {}
    for ds in ["dataset_1", "dataset_4"]:
        results[ds] = {}
        for std_flag in [True, False]:
            key = "standardized" if std_flag else "raw"
            b = load_dataset(ds, "100K", standardize=std_flag, random_state=42)
            k = b.n_clusters_true
            km_res = run_single(
                "KMeans(25 ep)",
                KMeans(n_clusters=k, max_epochs=25, tol=1e-4, init="random", random_state=42),
                b.X,
                b.y_true,
                seed=42,
            )
            em_res = run_single(
                "EMeans(3 ep)",
                EMeans(n_clusters=k, n_epochs=3, init="random", random_state=42),
                b.X,
                b.y_true,
                seed=42,
            )
            results[ds][key] = {"kmeans_25ep": km_res, "emeans_3ep": em_res}
            print(
                f"  {ds} | {key:12s} -> KMeans ARI={km_res['ari']:.4f}, Sil={km_res['silhouette']:.4f}, t={km_res['elapsed_time']:.3f}s | "
                f"EMeans ARI={em_res['ari']:.4f}, Sil={em_res['silhouette']:.4f}, t={em_res['elapsed_time']:.3f}s"
            )
    return results


def main() -> None:
    payload: Dict[str, Any] = {
        "seeds": SEEDS,
        "profiles": profile_datasets(),
        "experiment_a_100k": run_experiment_a(),
        "experiment_b_scalability": run_experiment_b(),
        "experiment_c_ablation": run_experiment_c(),
        "experiment_d_standardization": run_experiment_d(),
    }
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nBenchmark completato e salvato in: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
