"""
Dashboard Live Streamlit per il confronto tra K-Means (Lloyd) ed e-means (arXiv:2611.09501)
sul dataset Kaggle `eihabsaatialsoruji/bigdata-with-ground-truth-4-k-means-clustering`.

Caratteristiche principali:
- Mappa 2D live side-by-side che mostra punti, cluster assegnati, centroidi e loro traiettorie
  mentre i due algoritmi evolvono.
- Confronto live su Loss (MSE) e Tempo di calcolo puro (escluso l'overhead dell'animazione UI).
- Controllo unificato delle epoche (1..50 per entrambi) con preset rapidi.

Avvio:
    streamlit run app.py
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.decomposition import PCA
import streamlit as st

from algorithms import EMeans, KMeans
from algorithms._utils import assign_batch
from data_loader import (
    DatasetBundle,
    list_available_datasets,
    list_available_scales,
    load_dataset,
)
from metrics import evaluate_clustering


st.set_page_config(
    page_title="K-Means vs e-means — Dashboard Live",
    page_icon="📊",
    layout="wide",
)

EPOCH_PRESETS = {
    "Confronto Paper (25 vs 3 epoche)": (25, 3),
    "Stesse Epoche (10 vs 10)": (10, 10),
    "Personalizzato": None,
}


@st.cache_data(show_spinner="Caricamento dataset locale in corso...")
def cached_load_dataset(
    dataset_name: str,
    scale: str,
    max_samples: Optional[int],
    standardize: bool,
    random_state: int,
) -> DatasetBundle:
    """Carica il dataset in cache per evitare letture disco ripetute tra i rerun UI."""
    return load_dataset(
        dataset_name=dataset_name,
        scale=scale,
        max_samples=max_samples,
        standardize=standardize,
        random_state=random_state,
    )


def prepare_vis_subset(
    X: np.ndarray,
    y_true: np.ndarray,
    feature_names: List[str],
    seed: int,
    max_vis_points: int = 3000,
) -> Dict[str, Any]:
    """
    Prepara un sottoinsieme fisso per la mappa 2D live (con range assi bloccati),
    così l'animazione risulta fluida e senza salti di scala.
    """
    rng = np.random.default_rng(seed)
    vis_n = min(max_vis_points, len(X))
    vis_idx = rng.choice(len(X), size=vis_n, replace=False)
    X_vis_raw = X[vis_idx]
    y_vis = y_true[vis_idx]

    pca: Optional[PCA] = None
    if X.shape[1] > 2:
        pca = PCA(n_components=2, random_state=seed)
        coords = pca.fit_transform(X_vis_raw)
        axis_labels = ("PC1", "PC2")
    else:
        coords = X_vis_raw
        axis_labels = (feature_names[0], feature_names[1])

    x_min, x_max = float(coords[:, 0].min()), float(coords[:, 0].max())
    y_min, y_max = float(coords[:, 1].min()), float(coords[:, 1].max())
    x_pad = max((x_max - x_min) * 0.06, 1e-3)
    y_pad = max((y_max - y_min) * 0.06, 1e-3)

    return {
        "X_vis_raw": X_vis_raw,
        "coords": coords,
        "y_vis": y_vis,
        "pca": pca,
        "axis_labels": axis_labels,
        "x_range": [x_min - x_pad, x_max + x_pad],
        "y_range": [y_min - y_pad, y_max + y_pad],
    }


def make_2d_evolution_figure(
    vis_ctx: Dict[str, Any],
    labels_vis: np.ndarray,
    centroids_hist: Optional[List[np.ndarray]],
    title: str,
    subtitle: str = "",
) -> go.Figure:
    """
    Costruisce la mappa 2D dei punti colorati per cluster con i centroidi correnti
    e le rispettive traiettorie di spostamento.
    """
    coords = vis_ctx["coords"]
    pca: Optional[PCA] = vis_ctx["pca"]
    axis_labels = vis_ctx["axis_labels"]

    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=coords[:, 0],
            y=coords[:, 1],
            mode="markers",
            marker=dict(size=4.5, color=labels_vis, colorscale="Turbo", opacity=0.65),
            name="Punti",
            showlegend=False,
        )
    )

    if centroids_hist:
        proj_hist = [pca.transform(c) if pca is not None else c for c in centroids_hist]
        current_c = proj_hist[-1]

        # Traiettoria di ciascun centroide (se abbiamo più di 1 snapshot)
        if len(proj_hist) > 1:
            hist_arr = np.stack(proj_hist, axis=0)  # (T, k, 2)
            trail_x: List[Optional[float]] = []
            trail_y: List[Optional[float]] = []
            for j in range(hist_arr.shape[1]):
                trail_x.extend(hist_arr[:, j, 0].tolist())
                trail_x.append(None)
                trail_y.extend(hist_arr[:, j, 1].tolist())
                trail_y.append(None)
            fig.add_trace(
                go.Scatter(
                    x=trail_x,
                    y=trail_y,
                    mode="lines",
                    line=dict(color="rgba(30, 30, 30, 0.55)", width=1.6),
                    name="Traiettoria",
                    hoverinfo="skip",
                )
            )

        fig.add_trace(
            go.Scatter(
                x=current_c[:, 0],
                y=current_c[:, 1],
                mode="markers",
                marker=dict(
                    size=12,
                    color="white",
                    symbol="x",
                    line=dict(color="black", width=2.2),
                ),
                name="Centroidi",
            )
        )

    full_title = f"{title}<br><sup>{subtitle}</sup>" if subtitle else title
    fig.update_layout(
        title=full_title,
        xaxis_title=axis_labels[0],
        yaxis_title=axis_labels[1],
        xaxis=dict(range=vis_ctx["x_range"]),
        yaxis=dict(range=vis_ctx["y_range"]),
        height=390,
        margin=dict(l=20, r=20, t=55, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    return fig


def build_convergence_figures(
    km_history: List[Dict[str, Any]],
    em_history: List[Dict[str, Any]],
) -> tuple[go.Figure, go.Figure]:
    """Costruisce i due grafici Plotly live: Loss (MSE) vs Epoche e Loss (MSE) vs Tempo puro."""
    fig_epoch = go.Figure()
    fig_time = go.Figure()

    if km_history:
        km_epochs = [r["epoch"] for r in km_history]
        km_times = [r["elapsed_time"] for r in km_history]
        km_mse = [r["mse"] for r in km_history]
        fig_epoch.add_trace(
            go.Scatter(
                x=km_epochs,
                y=km_mse,
                mode="lines+markers",
                name="K-Means (Lloyd)",
                line=dict(color="#1f77b4", width=2.5),
                marker=dict(size=6),
            )
        )
        fig_time.add_trace(
            go.Scatter(
                x=km_times,
                y=km_mse,
                mode="lines+markers",
                name="K-Means (Lloyd)",
                line=dict(color="#1f77b4", width=2.5),
                marker=dict(size=6),
            )
        )

    if em_history:
        em_epochs = [r["epoch"] for r in em_history]
        em_times = [r["elapsed_time"] for r in em_history]
        em_mse = [r["mse"] for r in em_history]
        fig_epoch.add_trace(
            go.Scatter(
                x=em_epochs,
                y=em_mse,
                mode="lines+markers",
                name="e-means (EMA)",
                line=dict(color="#ff7f0e", width=2.5),
                marker=dict(size=6),
            )
        )
        fig_time.add_trace(
            go.Scatter(
                x=em_times,
                y=em_mse,
                mode="lines+markers",
                name="e-means (EMA)",
                line=dict(color="#ff7f0e", width=2.5),
                marker=dict(size=6),
            )
        )

    fig_epoch.update_layout(
        title="Loss (MSE) vs Epoche",
        xaxis_title="Epoca",
        yaxis_title="MSE (più basso = migliore)",
        margin=dict(l=20, r=20, t=45, b=30),
        height=330,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig_time.update_layout(
        title="Loss (MSE) vs Tempo di calcolo puro (s)",
        xaxis_title="Tempo di calcolo puro (secondi)",
        yaxis_title="MSE (più basso = migliore)",
        margin=dict(l=20, r=20, t=45, b=30),
        height=330,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig_epoch, fig_time


def render_kpis(
    container: Any,
    km_res: Optional[Dict[str, Any]],
    em_res: Optional[Dict[str, Any]],
) -> None:
    """Renderizza la riga compatta dei KPI live o finali dentro un placeholder `st.empty()`."""
    with container.container():
        c1, c2, c3, c4, c5, c6 = st.columns(6)

        km_time = km_res["elapsed_time"] if km_res else None
        em_time = em_res["elapsed_time"] if em_res else None
        speedup = (km_time / em_time) if (km_time and em_time and em_time > 0) else None

        c1.metric(
            "Tempo K-Means (puro)",
            f"{km_time:.3f} s" if km_time is not None else "—",
            f"{km_res['epochs_run']} ep · {km_res['updates']} agg." if km_res else None,
        )
        c2.metric(
            "Tempo e-means (puro)",
            f"{em_time:.3f} s" if em_time is not None else "—",
            (
                f"Speedup {speedup:.2f}x"
                if speedup is not None
                else (
                    f"{em_res['epochs_run']:.1f} ep · {em_res['updates']} agg."
                    if em_res
                    else None
                )
            ),
        )
        c3.metric(
            "Loss (MSE) K-Means",
            f"{km_res['mse']:.5f}" if km_res else "—",
        )
        c4.metric(
            "Loss (MSE) e-means",
            f"{em_res['mse']:.5f}" if em_res else "—",
            delta=(
                f"{((em_res['mse'] - km_res['mse']) / max(km_res['mse'], 1e-12)) * 100:+.2f}% vs K-Means"
                if (km_res and em_res)
                else None
            ),
            delta_color="inverse",
        )
        c5.metric(
            "Aggiornamenti centroidi",
            (
                f"{km_res['updates']} vs {em_res['updates']}"
                if (km_res and em_res)
                else (
                    f"{km_res['updates']}"
                    if km_res
                    else (f"{em_res['updates']}" if em_res else "—")
                )
            ),
            "K-Means vs e-means" if (km_res and em_res) else None,
        )
        c6.metric(
            "ARI (Ground Truth)",
            (
                f"{km_res['metrics']['ari']:.3f} / {em_res['metrics']['ari']:.3f}"
                if (km_res and em_res and km_res.get("metrics") and em_res.get("metrics"))
                else (
                    f"{km_res['metrics']['ari']:.3f}"
                    if (km_res and km_res.get("metrics"))
                    else (
                        f"{em_res['metrics']['ari']:.3f}"
                        if (em_res and em_res.get("metrics"))
                        else "live..."
                    )
                )
            ),
        )


def _apply_epoch_preset() -> None:
    """Aggiorna gli slider delle epoche quando l'utente sceglie un preset."""
    preset = st.session_state.get("epoch_preset")
    vals = EPOCH_PRESETS.get(preset)
    if vals is not None:
        st.session_state["km_epochs_slider"] = vals[0]
        st.session_state["em_epochs_slider"] = vals[1]


def main() -> None:
    st.title("⚡ K-Means vs e-means — Confronto Live 2D")
    st.caption(
        "Osserva in tempo reale come evolvono i centroidi sulla mappa 2D e confronta **Loss (MSE)**, "
        "**Tempi di calcolo puri** e qualità rispetto al ground truth "
        "([arXiv:2611.09501](https://arxiv.org/abs/2611.09501))."
    )

    datasets = list_available_datasets()
    if not datasets:
        st.error(
            "Nessun dataset trovato nella cartella `data/PKM_datasets/`. "
            "Esegui `python download_data.py` prima di avviare la dashboard."
        )
        return

    # Inizializza valori default degli slider epoche
    if "km_epochs_slider" not in st.session_state:
        st.session_state["km_epochs_slider"] = 25
    if "em_epochs_slider" not in st.session_state:
        st.session_state["em_epochs_slider"] = 3

    # --- SIDEBAR: Configurazione Pulita & Unificata ---
    with st.sidebar:
        st.header("1. Dataset")
        dataset_name = st.selectbox("Dataset", datasets, index=0)
        scales = list_available_scales(dataset_name)
        scale = st.selectbox("Scala", scales, index=0)

        sample_options = {
            "Tutto il dataset": None,
            "10.000 punti": 10_000,
            "25.000 punti": 25_000,
            "50.000 punti": 50_000,
            "100.000 punti": 100_000,
            "250.000 punti": 250_000,
        }
        sample_label = st.selectbox(
            "Sottocampionamento stratificato",
            list(sample_options.keys()),
            index=0 if scale == "100K" else 3,
        )
        max_samples = sample_options[sample_label]
        standardize = st.checkbox("Standardizza feature (StandardScaler)", value=True)
        seed = int(st.number_input("Random Seed", min_value=0, max_value=99999, value=42))

        bundle = cached_load_dataset(dataset_name, scale, max_samples, standardize, seed)
        st.info(
            f"Caricati **{len(bundle.X):,}** / {bundle.n_samples_total:,} punti · "
            f"**{bundle.n_clusters_true}** cluster reali"
        )

        st.header("2. Confronto Epoche (1–50)")
        st.selectbox(
            "Preset epoche",
            list(EPOCH_PRESETS.keys()),
            index=0,
            key="epoch_preset",
            on_change=_apply_epoch_preset,
        )
        km_max_epochs = int(
            st.slider("Max epoche K-Means", 1, 50, key="km_epochs_slider")
        )
        em_epochs = int(
            st.slider("Epoche e-means", 1, 50, key="em_epochs_slider")
        )
        st.caption(
            "💡 **Perché e-means usa meno epoche?** "
            "1 epoca K-Means = 1 solo aggiornamento dei centroidi su tutti gli N punti. "
            "1 epoca e-means = N / batch_size aggiornamenti EMA rapidi sui mini-batch."
        )

        st.header("3. Animazione Live")
        anim_delay_ms = int(
            st.slider(
                "Pausa animazione (ms per frame)",
                min_value=0,
                max_value=300,
                value=50,
                step=25,
                help="Rallenta la sola animazione visiva per osservare i centroidi muoversi; "
                "il tempo di calcolo misurato resta 100% puro.",
            )
        )

        with st.expander("Parametri avanzati (k, init, batch, EMA)"):
            run_mode = st.radio(
                "Algoritmi da eseguire",
                ["Entrambi (Confronto)", "Solo K-Means", "Solo e-means"],
                index=0,
            )
            n_clusters = int(
                st.number_input(
                    "Numero di cluster (k)",
                    min_value=2,
                    max_value=100,
                    value=bundle.n_clusters_true,
                )
            )
            init_method = st.selectbox("Inizializzazione", ["random", "k-means++"], index=0)
            km_tol = float(
                st.select_slider("Tolleranza arresto K-Means (tol)", [1e-2, 1e-3, 1e-4, 1e-5], value=1e-4)
            )
            auto_bs = st.checkbox("Batch size automatico (scaling law)", value=True)
            em_batch_size: Optional[int] = None
            if not auto_bs:
                em_batch_size = int(st.slider("Batch size", 256, 16384, 2048, step=256))

            auto_alpha = st.checkbox("Alpha_max automatico (scaling law)", value=True)
            em_alpha_max: Optional[float] = None
            if not auto_alpha:
                em_alpha_max = float(st.slider("Alpha max (EMA)", 0.02, 0.50, 0.20, step=0.02))

            em_revive = st.checkbox("Dead-cluster revival", value=True)
            em_finalization = st.checkbox("Finalizzazione esatta finale", value=True)

        start_btn = st.button("🚀 Avvia Confronto Live", type="primary", use_container_width=True)

    # --- AREA LIVE: KPI + MAPPE 2D + CONVERGENZA ---
    status_slot = st.empty()
    kpi_slot = st.empty()

    st.subheader("🗺️ Mappa 2D Live — Evoluzione Cluster & Centroidi")
    map_col1, map_col2 = st.columns(2)
    with map_col1:
        km_prog_slot = st.empty()
        km_map_slot = st.empty()
    with map_col2:
        em_prog_slot = st.empty()
        em_map_slot = st.empty()

    st.subheader("📈 Confronto Live: Loss e Tempi")
    chart_col1, chart_col2 = st.columns(2)
    epoch_chart_slot = chart_col1.empty()
    time_chart_slot = chart_col2.empty()

    run_km = run_mode in ("Entrambi (Confronto)", "Solo K-Means")
    run_em = run_mode in ("Entrambi (Confronto)", "Solo e-means")

    if start_btn:
        X = bundle.X
        y_true = bundle.y_true
        vis_ctx = prepare_vis_subset(X, y_true, bundle.feature_names, seed=seed, max_vis_points=3000)

        km_history: List[Dict[str, Any]] = []
        em_history: List[Dict[str, Any]] = []
        km_centroids_hist: List[np.ndarray] = []
        em_centroids_hist: List[np.ndarray] = []
        km_live_res: Optional[Dict[str, Any]] = None
        em_live_res: Optional[Dict[str, Any]] = None

        def refresh_live_charts() -> None:
            fig_ep, fig_tm = build_convergence_figures(km_history, em_history)
            epoch_chart_slot.plotly_chart(fig_ep, use_container_width=True)
            time_chart_slot.plotly_chart(fig_tm, use_container_width=True)

        # --- Esecuzione live K-Means ---
        if run_km:
            status_slot.info("⏳ Esecuzione live **K-Means (Lloyd)** in corso...")
            km_bar = km_prog_slot.progress(0.0, text="K-Means: inizializzazione...")
            km_model = KMeans(
                n_clusters=n_clusters,
                max_epochs=km_max_epochs,
                tol=km_tol,
                init=init_method,
                random_state=seed,
            )

            def on_km_epoch(rec: Dict[str, Any]) -> None:
                nonlocal km_live_res
                centroids = rec["centroids"]
                km_centroids_hist.append(centroids)
                scalar_rec = {k: v for k, v in rec.items() if k != "centroids"}
                km_history.append(scalar_rec)

                frac = min(1.0, scalar_rec["epoch"] / max(km_max_epochs, 1))
                ep_int = int(scalar_rec["epoch"])
                km_bar.progress(
                    frac,
                    text=(
                        f"K-Means · Epoca {ep_int}/{km_max_epochs} · "
                        f"MSE={scalar_rec['mse']:.5f} · t={scalar_rec['elapsed_time']:.3f}s"
                    ),
                )
                km_live_res = {
                    "elapsed_time": float(scalar_rec["elapsed_time"]),
                    "epochs_run": ep_int,
                    "updates": int(scalar_rec["updates"]),
                    "mse": float(scalar_rec["mse"]),
                    "metrics": None,
                }
                render_kpis(kpi_slot, km_live_res, em_live_res)

                labels_vis, _ = assign_batch(vis_ctx["X_vis_raw"], centroids)
                fig_km = make_2d_evolution_figure(
                    vis_ctx,
                    labels_vis,
                    km_centroids_hist,
                    "K-Means (Lloyd)",
                    f"Epoca {ep_int}/{km_max_epochs} · MSE={scalar_rec['mse']:.5f}",
                )
                km_map_slot.plotly_chart(fig_km, use_container_width=True)
                refresh_live_charts()
                if anim_delay_ms > 0:
                    time.sleep(anim_delay_ms / 1000.0)

            km_model.fit(X, callback=on_km_epoch)
            km_metrics = evaluate_clustering(
                X,
                km_model.labels_,
                y_true=y_true,
                centroids=km_model.centroids_,
                random_state=seed,
            )
            km_live_res = {
                "elapsed_time": float(km_history[-1]["elapsed_time"]),
                "epochs_run": int(km_history[-1]["epoch"]),
                "updates": int(km_history[-1]["updates"]),
                "mse": float(km_metrics["mse"]),
                "metrics": km_metrics,
                "labels": km_model.labels_,
                "centroids": km_model.centroids_,
                "centroids_history": km_model.centroids_history_,
                "history": km_history,
            }
            km_bar.progress(1.0, text=f"K-Means completato in {km_live_res['elapsed_time']:.3f}s (tempo puro)")
            render_kpis(kpi_slot, km_live_res, em_live_res)

        # --- Esecuzione live e-means ---
        if run_em:
            status_slot.info("⚡ Esecuzione live **e-means (EMA)** in corso...")
            em_bar = em_prog_slot.progress(0.0, text="e-means: inizializzazione...")
            em_model = EMeans(
                n_clusters=n_clusters,
                n_epochs=em_epochs,
                batch_size=em_batch_size,
                alpha_max=em_alpha_max,
                init=init_method,
                revive_dead_clusters=em_revive,
                finalization=em_finalization,
                random_state=seed,
            )

            def on_em_step(rec: Dict[str, Any]) -> None:
                nonlocal em_live_res
                centroids = rec["centroids"]
                em_centroids_hist.append(centroids)
                scalar_rec = {k: v for k, v in rec.items() if k != "centroids"}
                em_history.append(scalar_rec)

                frac = min(1.0, float(scalar_rec["epoch"]) / max(em_epochs, 1))
                em_bar.progress(
                    frac,
                    text=(
                        f"e-means ({scalar_rec['phase']}) · Epoca {scalar_rec['epoch']:.2f}/{em_epochs} · "
                        f"MSE={scalar_rec['mse']:.5f} · t={scalar_rec['elapsed_time']:.3f}s"
                    ),
                )
                em_live_res = {
                    "elapsed_time": float(scalar_rec["elapsed_time"]),
                    "epochs_run": float(scalar_rec["epoch"]),
                    "updates": int(scalar_rec["updates"]),
                    "mse": float(scalar_rec["mse"]),
                    "revived_total": int(scalar_rec["revived_total"]),
                    "metrics": None,
                }
                render_kpis(kpi_slot, km_live_res, em_live_res)

                labels_vis, _ = assign_batch(vis_ctx["X_vis_raw"], centroids)
                fig_em = make_2d_evolution_figure(
                    vis_ctx,
                    labels_vis,
                    em_centroids_hist,
                    "e-means (EMA)",
                    f"Epoca {scalar_rec['epoch']:.2f}/{em_epochs} · Step {int(scalar_rec['updates'])} · MSE={scalar_rec['mse']:.5f}",
                )
                em_map_slot.plotly_chart(fig_em, use_container_width=True)
                refresh_live_charts()
                if anim_delay_ms > 0:
                    time.sleep(anim_delay_ms / 1000.0)

            em_model.fit(X, callback=on_em_step)
            em_metrics = evaluate_clustering(
                X,
                em_model.labels_,
                y_true=y_true,
                centroids=em_model.centroids_,
                random_state=seed,
            )
            em_live_res = {
                "elapsed_time": float(em_history[-1]["elapsed_time"]),
                "epochs_run": float(em_epochs),
                "updates": int(em_history[-1]["updates"]),
                "mse": float(em_metrics["mse"]),
                "revived_total": em_model.revived_total_,
                "effective_batch_size": em_model.effective_batch_size_,
                "effective_alpha_max": em_model.effective_alpha_max_,
                "metrics": em_metrics,
                "labels": em_model.labels_,
                "centroids": em_model.centroids_,
                "centroids_history": em_model.centroids_history_,
                "history": em_history,
            }
            em_bar.progress(1.0, text=f"e-means completato in {em_live_res['elapsed_time']:.3f}s (tempo puro)")
            render_kpis(kpi_slot, km_live_res, em_live_res)

        status_slot.success("✅ Esecuzione completata! Puoi fare il replay passo-passo o esplorare il confronto dettagliato qui sotto.")
        st.session_state["last_run"] = {
            "dataset_key": f"{bundle.dataset_name}/{bundle.scale} (N={len(X):,}, k={n_clusters})",
            "X": X,
            "y_true": y_true,
            "true_centroids": bundle.true_centroids,
            "vis_ctx": vis_ctx,
            "km": km_live_res,
            "em": em_live_res,
            "seed": seed,
        }

    # --- RENDERING RISULTATI PERSISTENTI ---
    last_run = st.session_state.get("last_run")
    if last_run is None:
        # Anteprima immediata dei punti 2D prima di avviare il confronto
        vis_preview = prepare_vis_subset(
            bundle.X, bundle.y_true, bundle.feature_names, seed=seed, max_vis_points=3000
        )
        status_slot.info(
            "Configura i parametri nella sidebar e premi **🚀 Avvia Confronto Live** per osservare "
            "l'evoluzione dei cluster in tempo reale."
        )
        preview_fig = make_2d_evolution_figure(
            vis_preview,
            vis_preview["y_vis"],
            [bundle.true_centroids] if bundle.true_centroids is not None else None,
            "Anteprima Dataset (Ground Truth)",
            f"{bundle.dataset_name}/{bundle.scale} · k={bundle.n_clusters_true}",
        )
        km_map_slot.plotly_chart(preview_fig, use_container_width=True)
        em_map_slot.info("Premi **🚀 Avvia Confronto Live** per avviare la simulazione live.")
        return

    vis_ctx = last_run["vis_ctx"]
    km_res = last_run["km"]
    em_res = last_run["em"]

    # Quando si interagisce con tab/slider dopo la fine del run, ripristiniamo KPI, mappe finali e grafici
    if not start_btn:
        render_kpis(kpi_slot, km_res, em_res)
        if km_res:
            km_labels_vis, _ = assign_batch(vis_ctx["X_vis_raw"], km_res["centroids"])
            km_map_slot.plotly_chart(
                make_2d_evolution_figure(
                    vis_ctx,
                    km_labels_vis,
                    km_res["centroids_history"],
                    "K-Means (Lloyd) — Risultato Finale",
                    f"{km_res['epochs_run']} epoche · MSE={km_res['mse']:.5f} · t={km_res['elapsed_time']:.3f}s",
                ),
                use_container_width=True,
            )
        if em_res:
            em_labels_vis, _ = assign_batch(vis_ctx["X_vis_raw"], em_res["centroids"])
            em_map_slot.plotly_chart(
                make_2d_evolution_figure(
                    vis_ctx,
                    em_labels_vis,
                    em_res["centroids_history"],
                    "e-means (EMA) — Risultato Finale",
                    f"{em_res['epochs_run']:.0f} epoche ({em_res['updates']} agg.) · MSE={em_res['mse']:.5f} · t={em_res['elapsed_time']:.3f}s",
                ),
                use_container_width=True,
            )
        fig_ep, fig_tm = build_convergence_figures(
            km_res["history"] if km_res else [],
            em_res["history"] if em_res else [],
        )
        epoch_chart_slot.plotly_chart(fig_ep, use_container_width=True)
        time_chart_slot.plotly_chart(fig_tm, use_container_width=True)

    st.divider()
    st.subheader(f"Analisi Dettagliata — {last_run['dataset_key']}")

    tab1, tab2, tab3 = st.tabs(
        [
            "📋 Confronto Tempi, Loss & Metriche",
            "🎞️ Replay Evoluzione 2D & Ground Truth",
            "🔬 Diagnostica e-means & Distribuzione Cluster",
        ]
    )

    with tab1:
        # Grafici a barre affiancati per confronto diretto Tempo puro e Loss MSE
        bar_col1, bar_col2 = st.columns(2)
        algos = []
        times = []
        mses = []
        colors = []
        if km_res:
            algos.append("K-Means (Lloyd)")
            times.append(km_res["elapsed_time"])
            mses.append(km_res["mse"])
            colors.append("#1f77b4")
        if em_res:
            algos.append("e-means (EMA)")
            times.append(em_res["elapsed_time"])
            mses.append(em_res["mse"])
            colors.append("#ff7f0e")

        with bar_col1:
            fig_tbar = go.Figure(
                go.Bar(x=algos, y=times, marker_color=colors, text=[f"{t:.3f}s" for t in times], textposition="auto")
            )
            fig_tbar.update_layout(title="Tempo di calcolo puro (s) — più basso = migliore", height=300)
            st.plotly_chart(fig_tbar, use_container_width=True)

        with bar_col2:
            fig_lbar = go.Figure(
                go.Bar(x=algos, y=mses, marker_color=colors, text=[f"{m:.5f}" for m in mses], textposition="auto")
            )
            fig_lbar.update_layout(title="Loss finale (MSE) — più basso = migliore", height=300)
            st.plotly_chart(fig_lbar, use_container_width=True)

        rows = []
        metric_specs = [
            ("Tempo di calcolo puro (s)", lambda r: r["elapsed_time"], "{:.4f}"),
            ("Epoche eseguite", lambda r: r["epochs_run"], "{:.2f}"),
            ("Aggiornamenti centroidi", lambda r: r["updates"], "{:,}"),
            ("Inertia (SSE)", lambda r: r["metrics"]["inertia"], "{:,.2f}"),
            ("MSE (Mean Squared Error)", lambda r: r["metrics"]["mse"], "{:.6f}"),
            ("Silhouette Score (↑)", lambda r: r["metrics"]["silhouette"], "{:.4f}"),
            ("Davies-Bouldin Index (↓)", lambda r: r["metrics"]["davies_bouldin"], "{:.4f}"),
            ("Adjusted Rand Index - ARI (↑)", lambda r: r["metrics"]["ari"], "{:.4f}"),
            ("Normalized Mutual Info - NMI (↑)", lambda r: r["metrics"]["nmi"], "{:.4f}"),
            ("V-Measure (↑)", lambda r: r["metrics"]["v_measure"], "{:.4f}"),
            ("Cluster Purity (↑)", lambda r: r["metrics"]["purity"], "{:.4f}"),
        ]
        for label, getter, fmt in metric_specs:
            row: Dict[str, Any] = {"Metrica": label}
            row["K-Means (Lloyd)"] = fmt.format(getter(km_res)) if km_res else "—"
            row["e-means (EMA)"] = fmt.format(getter(em_res)) if em_res else "—"
            rows.append(row)

        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with tab2:
        st.caption(
            "Usa gli slider per ispezionare passo dopo passo come i centroidi si sono spostati "
            "dalla configurazione iniziale fino al risultato finale, confrontandoli col Ground Truth."
        )
        r_col1, r_col2, r_col3 = st.columns(3)

        with r_col1:
            gt_cent_list = [last_run["true_centroids"]] if last_run["true_centroids"] is not None else None
            st.plotly_chart(
                make_2d_evolution_figure(vis_ctx, vis_ctx["y_vis"], gt_cent_list, "Ground Truth"),
                use_container_width=True,
            )

        with r_col2:
            if km_res and km_res["centroids_history"]:
                max_idx = len(km_res["centroids_history"]) - 1
                km_step = st.slider("Frame K-Means (epoca)", 0, max_idx, max_idx, key="replay_km")
                km_c_slice = km_res["centroids_history"][: km_step + 1]
                km_lbl_step, _ = assign_batch(vis_ctx["X_vis_raw"], km_c_slice[-1])
                km_rec = km_res["history"][km_step]
                st.plotly_chart(
                    make_2d_evolution_figure(
                        vis_ctx,
                        km_lbl_step,
                        km_c_slice,
                        "K-Means (Replay)",
                        f"Epoca {int(km_rec['epoch'])} · MSE={km_rec['mse']:.5f}",
                    ),
                    use_container_width=True,
                )
            else:
                st.info("K-Means non eseguito.")

        with r_col3:
            if em_res and em_res["centroids_history"]:
                max_idx = len(em_res["centroids_history"]) - 1
                em_step = st.slider("Frame e-means (snapshot)", 0, max_idx, max_idx, key="replay_em")
                em_c_slice = em_res["centroids_history"][: em_step + 1]
                em_lbl_step, _ = assign_batch(vis_ctx["X_vis_raw"], em_c_slice[-1])
                em_rec = em_res["history"][em_step]
                st.plotly_chart(
                    make_2d_evolution_figure(
                        vis_ctx,
                        em_lbl_step,
                        em_c_slice,
                        "e-means (Replay)",
                        f"Epoca {em_rec['epoch']:.2f} ({em_rec['phase']}) · MSE={em_rec['mse']:.5f}",
                    ),
                    use_container_width=True,
                )
            else:
                st.info("e-means non eseguito.")

    with tab3:
        fig_dist = go.Figure()
        gt_vals, gt_counts = np.unique(last_run["y_true"], return_counts=True)
        fig_dist.add_trace(
            go.Bar(x=[f"C{c}" for c in gt_vals], y=gt_counts, name="Ground Truth", marker_color="#2ca02c")
        )
        if km_res:
            km_vals, km_counts = np.unique(km_res["labels"], return_counts=True)
            fig_dist.add_trace(
                go.Bar(x=[f"C{c}" for c in km_vals], y=km_counts, name="K-Means", marker_color="#1f77b4")
            )
        if em_res:
            em_vals, em_counts = np.unique(em_res["labels"], return_counts=True)
            fig_dist.add_trace(
                go.Bar(x=[f"C{c}" for c in em_vals], y=em_counts, name="e-means", marker_color="#ff7f0e")
            )
        fig_dist.update_layout(
            barmode="group",
            title="Distribuzione Dimensione Cluster",
            xaxis_title="ID Cluster",
            yaxis_title="Numero di punti",
            height=340,
        )
        st.plotly_chart(fig_dist, use_container_width=True)

        if em_res:
            st.markdown(
                f"**Iperparametri effettivi e-means:** `batch_size = {em_res['effective_batch_size']}`, "
                f"`alpha_max = {em_res['effective_alpha_max']:.4f}`, "
                f"`cluster riattivati totali = {em_res['revived_total']}`"
            )
            em_df = pd.DataFrame(em_res["history"])
            ema_only = em_df[em_df["phase"] == "ema"]
            if not ema_only.empty:
                fig_alpha = go.Figure()
                fig_alpha.add_trace(
                    go.Scatter(
                        x=ema_only["step"],
                        y=ema_only["alpha"],
                        mode="lines+markers",
                        name="Cosine decay α_t",
                        line=dict(color="#9467bd", width=2.5),
                    )
                )
                fig_alpha.update_layout(
                    title="Cosine Schedule del Tasso di Decadimento EMA (α_t)",
                    xaxis_title="Mini-batch Step",
                    yaxis_title="α_t",
                    height=300,
                )
                st.plotly_chart(fig_alpha, use_container_width=True)


if __name__ == "__main__":
    main()
