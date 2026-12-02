"""
Modulo per il caricamento del dataset locale scaricato da Kaggle:
`eihabsaatialsoruji/bigdata-with-ground-truth-4-k-means-clustering`.

Struttura attesa in `./data/PKM_datasets/`:
- `dataset_1` .. `dataset_4`
- Scale disponibili: `100K`, `1M`, `4M`, `32M`
- File: `data.csv` (colonne `X`, `Y`, `C`) e `centroids.csv` (centroidi ground-truth).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler


DATA_ROOT = Path(__file__).resolve().parent / "data" / "PKM_datasets"


@dataclass
class DatasetBundle:
    """Contenitore tipizzato per i dati caricati e i metadati ground-truth."""

    X: np.ndarray
    y_true: np.ndarray
    true_centroids: Optional[np.ndarray]
    feature_names: List[str]
    dataset_name: str
    scale: str
    n_samples_total: int
    n_clusters_true: int
    source_file: Path


def list_available_datasets(data_root: Path = DATA_ROOT) -> List[str]:
    """Restituisce i nomi dei dataset disponibili (es. ['dataset_1', ...])."""
    if not data_root.exists():
        return []
    return sorted(p.name for p in data_root.iterdir() if p.is_dir() and p.name.startswith("dataset_"))


def list_available_scales(dataset_name: str, data_root: Path = DATA_ROOT) -> List[str]:
    """Restituisce le scale disponibili ordinate per dimensione (100K, 1M, 4M, 32M)."""
    ds_dir = data_root / dataset_name
    if not ds_dir.exists():
        return []
    order = {"100K": 0, "1M": 1, "4M": 2, "32M": 3}
    scales = [p.name for p in ds_dir.iterdir() if p.is_dir() and (p / "data.csv").exists()]
    return sorted(scales, key=lambda s: order.get(s, 99))


def load_dataset(
    dataset_name: str = "dataset_1",
    scale: str = "100K",
    max_samples: Optional[int] = None,
    standardize: bool = True,
    random_state: int = 42,
    data_root: Path = DATA_ROOT,
) -> DatasetBundle:
    """
    Carica in locale `data.csv` e `centroids.csv` per la coppia (dataset, scale).

    Parametri:
        dataset_name: Nome della cartella (`dataset_1`..`dataset_4`).
        scale: Scala del dataset (`100K`, `1M`, `4M`, `32M`).
        max_samples: Numero massimo di campioni (campionamento stratificato). Se None, carica tutto.
        standardize: Se True, applica StandardScaler alle feature (e ai centroidi reali).
        random_state: Seed per la riproducibilità del campionamento.
    """
    data_file = data_root / dataset_name / scale / "data.csv"
    centroids_file = data_root / dataset_name / scale / "centroids.csv"

    if not data_file.exists():
        raise FileNotFoundError(
            f"Dataset locale non trovato in '{data_file}'. Esegui prima `python download_data.py`."
        )

    # Tipi compatti per ridurre l'impronta di memoria sui file da milioni di righe
    df = pd.read_csv(
        data_file,
        dtype={"X": np.float32, "Y": np.float32, "C": np.int32},
    )

    feature_names = ["X", "Y"]
    X = df[feature_names].to_numpy(dtype=np.float32, copy=True)
    y_true = df["C"].to_numpy(dtype=np.int32, copy=True)
    n_samples_total = len(X)

    # Carichiamo i centroidi di ground truth (se presenti)
    true_centroids: Optional[np.ndarray] = None
    if centroids_file.exists():
        cf = pd.read_csv(centroids_file)
        true_centroids = cf[feature_names].to_numpy(dtype=np.float32, copy=True)

    # Campionamento stratificato opzionale per mantenere le proporzioni dei cluster reali
    if max_samples is not None and 0 < max_samples < n_samples_total:
        splitter = StratifiedShuffleSplit(
            n_splits=1, train_size=max_samples, random_state=random_state
        )
        idx, _ = next(splitter.split(X, y_true))
        X = X[idx]
        y_true = y_true[idx]

    # Standardizzazione opzionale (media 0, deviazione standard 1)
    if standardize:
        scaler = StandardScaler()
        X = scaler.fit_transform(X).astype(np.float32)
        if true_centroids is not None:
            true_centroids = scaler.transform(true_centroids).astype(np.float32)

    n_clusters_true = int(np.unique(y_true).size)

    return DatasetBundle(
        X=X,
        y_true=y_true,
        true_centroids=true_centroids,
        feature_names=feature_names,
        dataset_name=dataset_name,
        scale=scale,
        n_samples_total=n_samples_total,
        n_clusters_true=n_clusters_true,
        source_file=data_file,
    )
