# Caso Studio: K-Means vs e-means (`arXiv:2611.09501`)

Confronto sperimentale tra **K-Means classico (algoritmo di Lloyd)** ed **e-means** ([*e-means: outperforming k-means (in one-tenth the epochs)*](https://arxiv.org/abs/2611.09501)) sul dataset Kaggle [`eihabsaatialsoruji/bigdata-with-ground-truth-4-k-means-clustering`](https://www.kaggle.com/datasets/eihabsaatialsoruji/bigdata-with-ground-truth-4-k-means-clustering), completo di **dashboard live in Streamlit** e benchmark sistematici fino a 4 milioni di punti.

---

## Struttura del progetto

- [`download_data.py`](./download_data.py) — Scarica il dataset Kaggle tramite `kagglehub` e lo copia in `./data/` (escluso da Git).
- [`data_loader.py`](./data_loader.py) — Carica il dataset locale (`dataset_1`..`dataset_4`, scale `100K`, `1M`, `4M`, `32M`), gestisce sottocampionamento stratificato e `StandardScaler`.
- [`algorithms/`](./algorithms/) — Implementazioni separate e commentate in NumPy puro:
  - [`algorithms/kmeans.py`](./algorithms/kmeans.py) (`KMeans`: Lloyd full-batch a chunk con callback live per epoca).
  - [`algorithms/emeans.py`](./algorithms/emeans.py) (`EMeans`: mini-batch EMA, leggi di scala automatiche, cosine annealing schedule, dead-cluster revival, finalizzazione esatta).
  - [`algorithms/_utils.py`](./algorithms/_utils.py) (inizializzazione `random`/`k-means++` e assegnazione vettorizzata a chunk).
- [`metrics.py`](./metrics.py) — Metriche interne (`Inertia`, `MSE`, `Silhouette`, `Davies-Bouldin`) ed esterne rispetto al ground truth (`ARI`, `NMI`, `V-Measure`, `Purity`).
- [`app.py`](./app.py) — Dashboard live Streamlit con mappe 2D affiancate in tempo reale, curve MSE/tempo e replay passo-passo.
- [`run_benchmark.py`](./run_benchmark.py) — Suite di benchmark su tutti e 4 i dataset, scale `100K`/`1M`/`4M` e ablation study.
- [`benchmark_results.json`](./benchmark_results.json) — Risultati completi dei benchmark già eseguiti.
- [`analisi_algoritmi.md`](./analisi_algoritmi.md) — Report tecnico dettagliato con teoria, tabelle comparative e linee guida pratiche.

---

## Come avviare il progetto

### 1. Clona il repository e crea il virtual environment

**Windows (PowerShell):**
```powershell
git clone https://github.com/marco-scarnato/e-means.git
cd e-means
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
git clone https://github.com/marco-scarnato/e-means.git
cd e-means
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Installa le dipendenze

Con `pip`:
```bash
pip install -r requirements.txt
```

Oppure con `uv` (Windows / Linux / macOS):
```bash
uv pip install -r requirements.txt
```

*(Su Windows dietro proxy aziendale puoi aggiungere `--system-certs` a `uv pip install`; `pip-system-certs` è già incluso in `requirements.txt`.)*

### 3. Scarica il dataset Kaggle in locale

```bash
python download_data.py
```

Lo script scarica i file tramite `kagglehub` e li salva in `./data/PKM_datasets/` (`dataset_1`..`dataset_4`, scale `100K`, `1M`, `4M`, `32M`).

### 4. Avvia la Dashboard Live Streamlit

```bash
streamlit run app.py
```

*(Opzionale, senza prompt statistico iniziale: `streamlit run app.py --browser.gatherUsageStats false`.)*

Dalla sidebar della dashboard puoi scegliere dataset, scala, preset delle epoche (1–50 per entrambi gli algoritmi), pausa di animazione 2D e parametri avanzati di `e-means`, osservando dal vivo l'evoluzione di centroidi, cluster, Loss (MSE) e tempi di calcolo puri.

### 5. Riesegui i benchmark completi e consulta il report

```bash
python run_benchmark.py
```

I risultati vengono salvati in [`benchmark_results.json`](./benchmark_results.json). L'analisi completa è disponibile in [`analisi_algoritmi.md`](./analisi_algoritmi.md).

---

## Riferimenti

- Bessa et al. (Meta FAIR), *e-means: outperforming k-means (in one-tenth the epochs)* — https://arxiv.org/abs/2611.09501
- Dataset Kaggle: [`eihabsaatialsoruji/bigdata-with-ground-truth-4-k-means-clustering`](https://www.kaggle.com/datasets/eihabsaatialsoruji/bigdata-with-ground-truth-4-k-means-clustering)

---

## Licenza

Il codice di questo progetto è distribuito sotto licenza **MIT** — vedi [`LICENSE`](./LICENSE). Il dataset Kaggle e il paper arXiv di riferimento mantengono le rispettive licenze originali.

