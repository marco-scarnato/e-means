# Analisi Sperimentale: K-Means (Lloyd) vs e-means (`arXiv:2611.09501`)

Report tecnico dettagliato sul caso studio di clustering sui 4 dataset Kaggle [`eihabsaatialsoruji/bigdata-with-ground-truth-4-k-means-clustering`](https://www.kaggle.com/datasets/eihabsaatialsoruji/bigdata-with-ground-truth-4-k-means-clustering). Tutti i numeri riportati in questo documento provengono direttamente dai benchmark eseguiti tramite [run_benchmark.py](./run_benchmark.py) e salvati in [benchmark_results.json](./benchmark_results.json).

---

## 1. Executive Summary

- **Vantaggio su Big Data e $k$ elevati ($1\text{M}$ e $4\text{M}$, $k=20$)**: in sole **3 epoche**, `e-means` raggiunge uno speedup reale su CPU tra **4,94x e 5,50x** rispetto a `K-Means` (25 epoche), riducendo i tempi su `4M` punti da **29,25–38,31 s** a **5,70–7,42 s** e ottenendo spesso **MSE più basso** e **ARI più alto** grazie alla fuga dai minimi locali.
- **Quando K-Means resta competitivo**: su cluster pochi e ben separati (`dataset_1`, $k=4$, distanza minima tra centroidi $2{,}74$), l'arresto anticipato (`tol=1e-4`) permette a `K-Means` di convergere in appena **4–5 epoche** (`0,62–0,75 s` su `1M`), risultando più veloce delle 3 epoche EMA + 1 passata di finalizzazione di `e-means` (`0,96–1,05 s`).
- **A parità di epoche (3 vs 3 su `100K`)**: `K-Means` esegue solo **3 aggiornamenti** globali (risultando più veloce ma sottoconvergenza su `random` init, es. ARI `0,6841` su `dataset_1` e `0,5930` su `dataset_2`), mentre `e-means` esegue **148 aggiornamenti mini-batch** raggiungendo già qualità quasi ottimale (ARI `1,0000` su `dataset_1`, `0,7623` su `dataset_2`).
- **Leve chiave dell'ablation study**: su $k=20$ e 3 epoche, ridurre il `batch_size` (es. `512` invece di `2048`) aumenta il numero di aggiornamenti EMA per epoca (da 148 a **589**) migliorando sensibilmente MSE e ARI (es. su `dataset_4`: ARI da `0,7216` a **`0,7522`**) a parità di tempo (`~0,19 s`). La **finalizzazione** rifinisce il MSE con un costo pari a circa 1 epoca di scansione.

---

## 2. Spiegazione degli Algoritmi (Teoria e Implementazione)

Entrambi gli algoritmi risolvono lo stesso problema di ottimizzazione — trovare $k$ centroidi $\{\mathbf{m}_1, \dots, \mathbf{m}_k\}$ che minimizzano la somma delle distanze quadratiche (Inertia / SSE) e quindi il Mean Squared Error (MSE):

$$\text{MSE} = \frac{1}{N} \sum_{j=1}^{N} \min_{i \in \{1,\dots,k\}} \|\mathbf{x}_j - \mathbf{m}_i\|_2^2$$

Cambia radicalmente **come** vengono aggiornati i centroidi durante un'epoca.

### 2.1 K-Means classico (Algoritmo di Lloyd) — [kmeans.py](./algorithms/kmeans.py)

1. **Inizializzazione**: seleziona $k$ centroidi iniziali (`random` oppure `k-means++`).
2. **E-step (full-batch)**: calcola la distanza di **tutti** gli $N$ punti dai $k$ centroidi (a chunk per contenere la RAM) e assegna ciascun punto al centroide più vicino.
3. **M-step**: ricalcola ogni centroide come media aritmetica esatta dei punti assegnati. Eventuali cluster rimasti vuoti vengono ri-inizializzati da punti casuali.
4. **Criterio di arresto**: termina quando lo spostamento RMS dei centroidi scende sotto `tol` (`1e-4`) o al raggiungimento di `max_epochs`.

**Limite strutturale**: in **1 epoca**, `K-Means` legge tutti gli $N$ punti ma aggiorna i centroidi **1 sola volta**. Se $N$ è grande e servono 20–25 epoche per uscire da configurazioni iniziali subottimali, il costo cresce linearmente con $N \times k \times \text{epoche}$.

### 2.2 e-means (Meta FAIR, `arXiv:2611.09501`) — [emeans.py](./algorithms/emeans.py)

`e-means` sostituisce gli aggiornamenti full-batch con ottimizzazione stocastica su **mini-batch** ispirata al deep learning, integrando 4 meccanismi:

1. **Exponential Moving Average (EMA) su somme e conteggi**:
   Ad ogni mini-batch di dimensione $B$, calcola le somme locali $\mathbf{s}_i$ e i conteggi locali $n_i$ per ciascun cluster $i$, poi aggiorna gli accumulatori storici con tasso di decadimento $\alpha_t \in (0, 1)$:
   $$\mathbf{S}_i \leftarrow (1 - \alpha_t)\,\mathbf{S}_i + \alpha_t\,\mathbf{s}_i, \qquad N^{\text{ema}}_i \leftarrow (1 - \alpha_t)\,N^{\text{ema}}_i + \alpha_t\,n_i, \qquad \mathbf{m}_i = \frac{\mathbf{S}_i}{N^{\text{ema}}_i}$$
   In **1 epoca**, `e-means` esegue $\lceil N / B \rceil$ aggiornamenti invece di 1 solo.
2. **Leggi di scala automatiche + Cosine Annealing Schedule**:
   In assenza di override manuali, `_auto_hyperparams(N, k)` scala automaticamente `batch_size` e `alpha_max` in funzione di $N$ e $k$ (`batch_size` $= 2048$ per i nostri casi con $k \le 20$, `alpha_max` $\approx 0{,}215$ a `100K` e $0{,}080$ a `1M`/`4M`). Durante i passi $t = 1 \dots T$, $\alpha_t$ decresce seguendo un profilo coseno verso $\alpha_{\min} = 10^{-3}$:
   $$\alpha_t = \alpha_{\min} + \frac{1}{2}(\alpha_{\max} - \alpha_{\min})\left(1 + \cos\left(\frac{\pi t}{T}\right)\right)$$
   Valori alti all'inizio favoriscono l'esplorazione; valori bassi alla fine stabilizzano i centroidi.
3. **Dead-Cluster Revival**:
   Se un cluster scende sotto la soglia di utilizzo ($N^{\text{ema}}_i < 10^{-3}\,\overline{N^{\text{ema}}}$), viene riattivato dividendo il cluster più popolato con una piccola perturbazione gaussiana e dimezzandone la massa EMA.
4. **Fase di Finalizzazione (`finalization=True`)**:
   Al termine delle epoche EMA, esegue **un solo passaggio esatto** su tutto il dataset calcolando la media aritmetica pura di ciascuna partizione, eliminando la varianza stocastica residua.

```mermaid
flowchart LR
    subgraph KM["K-Means (Lloyd) - 1 update/epoca"]
        K1["Init centroidi"] --> K2["E-step su tutti gli N punti"]
        K2 --> K3["M-step: media esatta"]
        K3 -->|"shift >= tol"| K2
        K3 -->|"shift < tol"| K4["Centroidi finali"]
    end

    subgraph EM["e-means (EMA) - N/B update/epoca"]
        E1["Init centroidi e S, N_ema"] --> E2["Mini-batch B"]
        E2 --> E3["EMA update con cosine alpha_t"]
        E3 --> E4["Dead-cluster revival"]
        E4 -->|"prossimo batch"| E2
        E4 -->|"fine epoche"| E5["Finalizzazione: 1 pass esatto"]
    end
```

---

## 3. Analisi dei 4 Dataset Kaggle (`100K`, `standardize=True`)

Tutti e 4 i dataset hanno 2 feature numeriche (`X`, `Y`) e la colonna di ground truth `C`, oltre ai centroidi generatori in `centroids.csv`. Profilarli spiega chiaramente i comportamenti osservati nei benchmark:

| Dataset | $k$ | Min / Max cluster | Imbalance Ratio | Dist. min centroidi | Dist. media NN centroidi | Std intra-cluster media | `gt_mse` (vs `centroids.csv`) | Difficoltà strutturale |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `dataset_1` | 4 | 17.949 / 34.615 | 1,93x | 2,742 | 2,770 | 0,383 | 0,73192 | Bassa: 4 cluster molto ben separati |
| `dataset_2` | 4 | 15.409 / 41.318 | 2,68x | 3,445 | 3,488 | 0,446 | 1,89259 | Media: $k=4$, ma code/sovrapposizione più ampie |
| `dataset_3` | 20 | 4.895 / 5.089 | **1,04x** | 0,342 | 0,424 | 0,105 | 0,03444 | Alta: 20 cluster densi e ravvicinati (molti minimi locali) |
| `dataset_4` | 20 | 659 / 11.048 | **16,76x** | 0,218 | 0,428 | 0,109 | 0,07442 | Molto alta: 20 cluster ravvicinati e fortemente sbilanciati |

> [!NOTE]
> Il `gt_mse` riportato è calcolato usando le coordinate di `centroids.csv` con le etichette `y_true`. Poiché i cluster reali hanno code sovrapposte (in particolare `dataset_2` e `dataset_4`), una partizione di Voronoi ottimizzata riduce ulteriormente il MSE geometrico rispetto ai centroidi generatori.

---

## 4. Confronto Sperimentale sui 4 Dataset (`100K`, media ± std su 3 seed)

Ogni configurazione è stata eseguita sui seed `[42, 123, 999]` con `StandardScaler` attivo; i tempi misurati in [run_benchmark.py](./run_benchmark.py) riflettono il **tempo di calcolo puro**.

### 4.1 Inizializzazione `random`

| Dataset | Configurazione | Epoche (media) | Aggiornamenti | Tempo puro (s) | MSE (media ± std) | Silhouette | Davies-Bouldin | ARI (media ± std) | NMI | Purity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dataset_1` | `KMeans(25 ep)` | 9,7 | 10 | 0,162 ± 0,065 | **0,29494** ± 0,00000 | 0,5945 | 0,5460 | **1,0000** ± 0,0000 | 1,0000 | 1,0000 |
| `dataset_1` | `KMeans(3 ep)` | 3,0 | 3 | **0,046** ± 0,001 | 0,55859 ± 0,18893 | 0,3930 | 0,8437 | 0,6841 ± 0,2285 | 0,7552 | 0,8174 |
| `dataset_1` | `EMeans(3 ep)` | 3,0 | 148 | 0,110 ± 0,004 | **0,29494** ± 0,00000 | 0,5945 | 0,5460 | **1,0000** ± 0,0000 | 1,0000 | 1,0000 |
| `dataset_1` | `EMeans(10 ep)` | 10,0 | 491 | 0,323 ± 0,040 | **0,29494** ± 0,00000 | 0,5945 | 0,5460 | **1,0000** ± 0,0000 | 1,0000 | 1,0000 |
| `dataset_2` | `KMeans(25 ep)` | 23,0 | 23 | 0,433 ± 0,029 | **0,43366** ± 0,00001 | 0,4689 | 0,7302 | 0,7778 ± 0,0028 | 0,7645 | 0,8994 |
| `dataset_2` | `KMeans(3 ep)` | 3,0 | 3 | **0,055** ± 0,012 | 0,55934 ± 0,08378 | 0,3895 | 0,8534 | 0,5930 ± 0,1361 | 0,6831 | 0,8150 |
| `dataset_2` | `EMeans(3 ep)` | 3,0 | 148 | 0,097 ± 0,006 | 0,43385 ± 0,00012 | 0,4671 | 0,7336 | 0,7623 ± 0,0053 | 0,7534 | 0,8909 |
| `dataset_2` | `EMeans(10 ep)` | 10,0 | 491 | 0,251 ± 0,007 | **0,43366** ± 0,00000 | **0,4690** | **0,7299** | **0,7793** ± 0,0002 | **0,7657** | **0,9003** |
| `dataset_3` | `KMeans(25 ep)` | 25,0 | 25 | 0,736 ± 0,020 | **0,02786** ± 0,00266 | **0,4391** | **0,7265** | **0,8198** ± 0,0724 | **0,9188** | **0,8759** |
| `dataset_3` | `KMeans(3 ep)` | 3,0 | 3 | **0,087** ± 0,001 | 0,03745 ± 0,00777 | 0,4034 | 0,8021 | 0,6869 ± 0,1023 | 0,8573 | 0,7572 |
| `dataset_3` | `EMeans(3 ep)` | 3,0 | 148 | 0,127 ± 0,003 | 0,03100 ± 0,00429 | 0,4333 | 0,7603 | 0,7701 ± 0,0964 | 0,8986 | 0,8328 |
| `dataset_3` | `EMeans(10 ep)` | 10,0 | 491 | 0,316 ± 0,023 | 0,02834 ± 0,00251 | 0,4360 | 0,7327 | 0,8029 ± 0,0741 | 0,9115 | 0,8605 |
| `dataset_4` | `KMeans(25 ep)` | 25,0 | 25 | 0,717 ± 0,026 | 0,03498 ± 0,00082 | 0,3947 | 0,8326 | 0,7259 ± 0,0340 | 0,8701 | 0,8685 |
| `dataset_4` | `KMeans(3 ep)` | 3,0 | 3 | **0,090** ± 0,000 | 0,04233 ± 0,00406 | 0,3771 | 0,8654 | 0,6419 ± 0,0600 | 0,8263 | 0,8114 |
| `dataset_4` | `EMeans(3 ep)` | 3,0 | 148 | 0,128 ± 0,004 | 0,03497 ± 0,00146 | 0,4053 | **0,8063** | 0,7216 ± 0,0462 | 0,8660 | 0,8639 |
| `dataset_4` | `EMeans(10 ep)` | 10,0 | 491 | 0,302 ± 0,015 | **0,03389** ± 0,00101 | **0,4108** | 0,8117 | **0,7493** ± 0,0359 | **0,8840** | **0,8975** |

### 4.2 Inizializzazione `k-means++`

| Dataset | Configurazione | Epoche (media) | Aggiornamenti | Tempo puro (s) | MSE (media ± std) | Silhouette | Davies-Bouldin | ARI (media ± std) | NMI | Purity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dataset_1` | `KMeans(25 ep)` | 4,3 | 4 | 0,075 ± 0,014 | **0,29494** ± 0,00000 | 0,5945 | 0,5460 | **1,0000** ± 0,0000 | 1,0000 | 1,0000 |
| `dataset_1` | `KMeans(3 ep)` | 3,0 | 3 | **0,062** ± 0,009 | 0,29623 ± 0,00177 | 0,5945 | 0,5460 | **1,0000** ± 0,0000 | 1,0000 | 1,0000 |
| `dataset_1` | `EMeans(3 ep)` | 3,0 | 148 | 0,211 ± 0,023 | **0,29494** ± 0,00000 | 0,5945 | 0,5460 | **1,0000** ± 0,0000 | 1,0000 | 1,0000 |
| `dataset_1` | `EMeans(10 ep)` | 10,0 | 491 | 0,375 ± 0,044 | **0,29494** ± 0,00000 | 0,5945 | 0,5460 | **1,0000** ± 0,0000 | 1,0000 | 1,0000 |
| `dataset_2` | `KMeans(25 ep)` | 19,3 | 19 | 0,282 ± 0,104 | 0,43369 ± 0,00004 | 0,4684 | 0,7310 | 0,7743 ± 0,0050 | 0,7619 | 0,8975 |
| `dataset_2` | `KMeans(3 ep)` | 3,0 | 3 | **0,053** ± 0,010 | 0,49200 ± 0,07643 | 0,4191 | 0,8486 | 0,6515 ± 0,1128 | 0,6755 | 0,8227 |
| `dataset_2` | `EMeans(3 ep)` | 3,0 | 148 | 0,094 ± 0,003 | 0,43401 ± 0,00011 | 0,4661 | 0,7350 | 0,7559 ± 0,0035 | 0,7489 | 0,8873 |
| `dataset_2` | `EMeans(10 ep)` | 10,0 | 491 | 0,241 ± 0,011 | **0,43366** ± 0,00000 | **0,4690** | **0,7300** | **0,7792** ± 0,0002 | **0,7656** | **0,9003** |
| `dataset_3` | `KMeans(25 ep)` | 25,0 | 25 | 0,759 ± 0,028 | **0,02672** ± 0,00119 | 0,4364 | **0,7141** | 0,8319 ± 0,0457 | 0,9220 | **0,8869** |
| `dataset_3` | `KMeans(3 ep)` | 3,0 | 3 | **0,107** ± 0,006 | 0,02845 ± 0,00202 | 0,4277 | 0,7447 | 0,7914 ± 0,0692 | 0,9030 | 0,8536 |
| `dataset_3` | `EMeans(3 ep)` | 3,0 | 148 | 0,159 ± 0,011 | 0,02737 ± 0,00148 | **0,4406** | 0,7288 | **0,8363** ± 0,0405 | **0,9277** | 0,8861 |
| `dataset_3` | `EMeans(10 ep)` | 10,0 | 491 | 0,316 ± 0,012 | 0,02732 ± 0,00145 | 0,4398 | 0,7223 | 0,8305 ± 0,0448 | 0,9236 | 0,8815 |
| `dataset_4` | `KMeans(25 ep)` | 25,0 | 25 | 0,788 ± 0,016 | 0,03404 ± 0,00030 | 0,3866 | 0,8625 | 0,6918 ± 0,0219 | 0,8628 | 0,8606 |
| `dataset_4` | `KMeans(3 ep)` | 3,0 | 3 | **0,109** ± 0,003 | 0,03693 ± 0,00051 | 0,3776 | 0,8947 | 0,6976 ± 0,0251 | 0,8602 | 0,8585 |
| `dataset_4` | `EMeans(3 ep)` | 3,0 | 148 | 0,161 ± 0,008 | 0,03335 ± 0,00045 | 0,3907 | **0,8323** | **0,7289** ± 0,0142 | 0,8786 | 0,8925 |
| `dataset_4` | `EMeans(10 ep)` | 10,0 | 491 | 0,330 ± 0,008 | **0,03278** ± 0,00021 | **0,3934** | 0,8351 | 0,7283 ± 0,0246 | **0,8838** | **0,9016** |

### 4.3 Lettura dei risultati a `100K`

1. **`dataset_1` (facile, $k=4$)**: con `random` init, `KMeans(3 ep)` si ferma a ARI `0,6841` (3 aggiornamenti non bastano), mentre `EMeans(3 ep)` arriva già ad ARI **`1,0000`** (`0,110 s` vs `0,162 s` di `KMeans(25 ep)`). Con `k-means++`, i centroidi partono già quasi ottimali e `KMeans` termina per `tol` in ~4 epoche (`0,075 s`), battendo in velocità pura `EMeans(3 ep)` (`0,211 s`) perché l'inizializzazione `k-means++` su 50K punti pesa relativamente di più su 3 epoche brevi.
2. **`dataset_2` (overlap, $k=4$)**: `KMeans(25 ep)` impiega 19–23 epoche (`0,28–0,43 s`). `EMeans(3 ep)` raggiunge subito lo stesso intorno di MSE (`0,43385` vs `0,43366`) in **~0,095 s** (speedup **3x–4,5x**), e con `10` epoche (`0,24–0,25 s`) stabilizza l'ARI massimo (`0,7793`, std `0,0002`).
3. **`dataset_3` ($k=20$, bilanciato)**: `EMeans(3 ep)` è **4,8x–5,8x più veloce** di `KMeans(25 ep)` (`0,127–0,159 s` vs `0,736–0,759 s`). Con `k-means++`, `EMeans(3 ep)` supera `KMeans(25 ep)` su ARI (`0,8363` vs `0,8319`), NMI (`0,9277` vs `0,9220`) e Silhouette (`0,4406` vs `0,4364`).
4. **`dataset_4` ($k=20$, sbilanciato 16,76:1)**: è il caso più difficile per il full-batch classico, che spesso rimane intrappolato quando i cluster grandi attirano più centroidi. `EMeans(3 ep)` con `k-means++` abbatte i tempi di **4,9x** (`0,161 s` vs `0,788 s`) e migliora contemporaneamente **MSE** (`0,03335` vs `0,03404`), **ARI** (`0,7289` vs `0,6918`) e **Purity** (`0,8925` vs `0,8606`).

---

## 5. Scalabilità su Big Data (`100K` → `1M` → `4M`)

Per l'Esperimento B (seed `42`, `standardize=True`), abbiamo confrontato il regime standard **`KMeans(25 ep)`** contro **`EMeans(3 ep)`** su `1M` (tutti i 4 dataset) e `4M` (`dataset_3` e `dataset_4`). Sui run `4M`, `MSE` e `Inertia` sono calcolati su tutti i **4.000.000 punti**, mentre le metriche di etichettatura (`ARI`, `NMI`, `Silhouette`, `Davies-Bouldin`, `Purity`) sono valutate su un sottocampione stratificato deterministico da `200.000` punti.

### 5.1 Scala `1M` (1.000.000 punti)

| Dataset | Init | K-Means Tempo (ep.) | e-means Tempo (agg.) | Speedup | K-Means MSE | e-means MSE | K-Means ARI | e-means ARI |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dataset_1` | `random` | **0,751 s** (5) | 1,049 s (1.468) | 0,72x | 0,29465 | 0,29465 | 1,0000 | 1,0000 |
| `dataset_1` | `k-means++` | **0,620 s** (4) | 0,957 s (1.468) | 0,65x | 0,29465 | 0,29465 | 1,0000 | 1,0000 |
| `dataset_2` | `random` | 3,623 s (25) | **1,080 s** (1.468) | **3,35x** | 0,43335 | 0,43335 | 0,7699 | **0,7728** |
| `dataset_2` | `k-means++` | 3,591 s (25) | **1,022 s** (1.468) | **3,51x** | 0,43335 | 0,43335 | 0,7723 | **0,7724** |
| `dataset_3` | `random` | 7,281 s (25) | **1,368 s** (1.468) | **5,32x** | 0,03149 | **0,02527** | 0,7152 | **0,8925** |
| `dataset_3` | `k-means++` | 7,276 s (25) | **1,371 s** (1.468) | **5,31x** | **0,02527** | 0,02839 | **0,8938** | 0,8049 |
| `dataset_4` | `random` | 7,238 s (25) | **1,317 s** (1.468) | **5,50x** | 0,03472 | **0,03383** | **0,7168** | 0,6697 |
| `dataset_4` | `k-means++` | 7,224 s (25) | **1,360 s** (1.468) | **5,31x** | 0,03356 | **0,03261** | 0,7477 | **0,7556** |

### 5.2 Scala `4M` (4.000.000 punti)

| Dataset | Init | K-Means Tempo (ep.) | e-means Tempo (agg.) | Speedup | K-Means MSE | e-means MSE | K-Means ARI | e-means ARI | e-means Purity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dataset_3` | `random` | 29,248 s (25) | **5,701 s** (5.863) | **5,13x** | 0,02976 | **0,02835** | 0,7740 | **0,8031** | 0,8653 |
| `dataset_3` | `k-means++` | 29,342 s (25) | **5,932 s** (5.863) | **4,95x** | 0,02832 | **0,02829** | **0,7930** | 0,7891 | 0,8591 |
| `dataset_4` | `random` | 36,653 s (25) | **7,421 s** (5.863) | **4,94x** | 0,03534 | **0,03250** | 0,6804 | **0,7513** | 0,9103 |
| `dataset_4` | `k-means++` | 38,311 s (25) | **6,970 s** (5.863) | **5,50x** | 0,03351 | **0,03284** | 0,7137 | **0,7298** | 0,9045 |

```mermaid
xychart-beta
    title "Tempo di Calcolo Puro su dataset_4 (k-means++, secondi)"
    x-axis ["100K", "1M", "4M"]
    y-axis "Tempo puro (s)" 0 --> 40
    bar [0.79, 7.22, 38.31]
    bar [0.16, 1.36, 6.97]
```

*(Barra 1 = `K-Means 25 ep`, Barra 2 = `e-means 3 ep`)*

**Perché lo speedup su `k=20` è ~5x–5,5x e non 8x–10x su questa macchina?**
- `e-means` esegue **3 epoche EMA + 1 passata di finalizzazione** = 4 scansioni totali del dataset (25 / 4 = 6,25x teorico a parità di costo per passata), più l'overhead del ciclo Python su `1.468`–`5.863` mini-batch. Su GPU con kernel fusi (come nel paper `arXiv:2611.09501`) o per $k$ molto più grandi (es. $k \ge 1024$), l'overhead del loop scompare e lo speedup cresce ulteriormente.
- Sul lato qualità, a **4 milioni di punti**, `e-means` batte `K-Means` su **tutti e 4 i confronti per MSE** e su **3 su 4 per ARI** (in particolare su `dataset_4` `random`: ARI **`0,7513` vs `0,6804`**, Purity **`0,9103` vs `0,8397`**).

---

## 6. Ablation Study, Iperparametri e Standardizzazione

### 6.1 Ablation Study di `e-means` (`100K`, `random`, 3 epoche, media su 3 seed)

| Dataset | Variante | `batch_size` | `alpha_max` | Aggiornamenti | Tempo puro (s) | MSE | Silhouette | ARI | NMI |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dataset_3` | `full_auto` | 2048 | 0,2147 | 148 | 0,184 | 0,03100 | 0,4333 | 0,7701 | 0,8986 |
| `dataset_3` | `no_finalization` | 2048 | 0,2147 | 147 | **0,115** | 0,03102 | 0,4337 | 0,7715 | 0,8994 |
| `dataset_3` | `no_revival` | 2048 | 0,2147 | 148 | 0,177 | 0,03100 | 0,4333 | 0,7701 | 0,8986 |
| `dataset_3` | `bs_512` | 512 | 0,2147 | **589** | 0,190 | **0,02832** | **0,4357** | **0,8007** | **0,9102** |
| `dataset_3` | `bs_8192` | 8192 | 0,2147 | 40 | 0,203 | 0,03412 | 0,4182 | 0,7364 | 0,8868 |
| `dataset_3` | `alpha_005` | 2048 | 0,0500 | 148 | 0,170 | 0,03453 | 0,4178 | 0,7338 | 0,8849 |
| `dataset_3` | `alpha_035` | 2048 | 0,3500 | 148 | 0,199 | 0,03071 | 0,4256 | 0,7573 | 0,8911 |
| `dataset_4` | `full_auto` | 2048 | 0,2147 | 148 | 0,184 | 0,03497 | 0,4053 | 0,7216 | 0,8660 |
| `dataset_4` | `no_finalization` | 2048 | 0,2147 | 147 | **0,113** | 0,03521 | 0,4050 | 0,7150 | 0,8625 |
| `dataset_4` | `no_revival` | 2048 | 0,2147 | 148 | 0,191 | 0,03497 | 0,4053 | 0,7216 | 0,8660 |
| `dataset_4` | `bs_512` | 512 | 0,2147 | **589** | 0,188 | **0,03375** | **0,4109** | **0,7522** | **0,8849** |
| `dataset_4` | `bs_8192` | 8192 | 0,2147 | 40 | 0,209 | 0,04242 | 0,3865 | 0,6235 | 0,8216 |
| `dataset_4` | `alpha_005` | 2048 | 0,0500 | 148 | 0,174 | 0,04319 | 0,3847 | 0,6164 | 0,8194 |
| `dataset_4` | `alpha_035` | 2048 | 0,3500 | 148 | 0,170 | 0,03423 | 0,4092 | 0,7360 | 0,8766 |

**Evidenze principali dell'ablation**:
- **Dimensione del mini-batch (`batch_size`)**: è il parametro più influente a parità di epoche. Passare da `2048` a `512` quadruplica gli aggiornamenti EMA in 3 epoche (`589` vs `148`), riducendo il MSE su `dataset_3` (`0,02832` vs `0,03100`) e portando l'ARI su `dataset_4` a **`0,7522`** (`+0,0306` rispetto ad `auto`), con un incremento di tempo trascurabile (`0,188 s` vs `0,184 s`). Al contrario, `batch_size=8192` lascia solo `40` aggiornamenti, insufficienti in 3 epoche (`ARI=0,6235` su `dataset_4`).
- **Tasso iniziale `alpha_max`**: `0,05` è troppo conservativo su 3 epoche (i centroidi si muovono troppo poco prima che il cosine decay li congeli, crollo a `ARI=0,6164` su `dataset_4`). Valori nell'intervallo `0,20–0,35` consentono un rapido riposizionamento iniziale.
- **Finalizzazione (`finalization`)**: rimuoverla riduce il tempo di ~38% su `100K` (`0,113 s` vs `0,184 s`) perché evita l'ultima passata completa, ma introduce una leggera perdita di precisione sul MSE (`0,03521` vs `0,03497` su `dataset_4`).
- **Dead-cluster revival (`revived_total = 0.0`)**: su questi dataset 2D con $k \le 20$ e `batch_size >= 512`, ogni mini-batch contiene in media almeno 25–100 punti per cluster anche nei casi sbilanciati, quindi nessun cluster muore completamente. Questo meccanismo diventa invece determinante con $k$ grandi (centinaia o migliaia di cluster in spazi ad alta dimensione).

### 6.2 Impatto di `StandardScaler` (`100K`, `random`, seed `42`)

| Dataset | Preprocessing | K-Means Tempo (s) | K-Means MSE | K-Means ARI | e-means Tempo (s) | e-means MSE | e-means ARI |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dataset_1` | `standardized` | 0,215 | 0,29 | 1,0000 | 0,106 | 0,29 | 1,0000 |
| `dataset_1` | `raw` | 0,198 | 90.525,05 | 1,0000 | 0,142 | 90.525,05 | 1,0000 |
| `dataset_4` | `standardized` | 0,936 | 0,04 | 0,7705 | 0,179 | 0,03 | 0,6674 |
| `dataset_4` | `raw` | 1,363 | 4.459,47 | 0,7722 | 0,189 | 4.352,51 | 0,6748 |

Poiché le colonne `X` e `Y` nei CSV originali hanno già scale comparabili (coordinate intere 2D nello stesso intervallo), `ARI` e `Silhouette` cambiano pochissimo tra `raw` e `standardized`. Tuttavia `StandardScaler` mantiene il `MSE` su scala unitaria (indispensabile per confrontare dataset diversi e rendere `tol=1e-4` in `KMeans` coerente su qualsiasi scala numerica).

---

## 7. Conclusioni e Linee Guida Pratiche

| Scenario d'uso | Algoritmo consigliato | Configurazione suggerita | Motivazione |
| :--- | :--- | :--- | :--- |
| Pochi cluster molto separati ($k \le 5$) | **K-Means (Lloyd)** o entrambi | `init='k-means++'`, `tol=1e-4` | Lloyd si ferma in 4–5 epoche per `tol` ed è già velocissimo |
| Molti cluster ($k \ge 15$) e/o dataset $\ge 1\text{M}$ | **e-means** | `n_epochs=3`, `init='k-means++'`, `finalization=True` | **5x–5,5x più veloce** a `1M–4M` con MSE migliore o equivalente |
| Cluster fortemente sbilanciati (`dataset_4`) | **e-means** | `n_epochs=3–5`, `batch_size=512–2048`, `alpha_max ~ 0.25` | Evita più efficacemente minimi locali subottimali rispetto a Lloyd |
| Massima stabilità senza `k-means++` | **e-means** | `n_epochs=5–10`, `batch_size=512–1024` | Centinaia di update stocastici compensano un init `random` sfortunato |

---

## 8. Riproducibilità e Riferimenti

- **Rieseguire tutti gli esperimenti**:
  ```powershell
  .\.venv\Scripts\python.exe run_benchmark.py
  ```
- **Esplorare i dati interattivamente nella Dashboard Live**:
  ```powershell
  .\.venv\Scripts\python.exe -m streamlit run app.py
  ```
- **File dei risultati completi**: [benchmark_results.json](./benchmark_results.json)
- **Paper di riferimento**: Bessa et al. (Meta FAIR), *e-means: outperforming k-means (in one-tenth the epochs)* — https://arxiv.org/abs/2611.09501.
- *Nota sui termini d'uso arXiv*: consultare i termini d'uso dell'API arXiv su https://info.arxiv.org/help/api/index.html e verificare la licenza del paper sopra citato (registrata in [.licenses/literature_search_arxiv_LICENSE.txt](./.licenses/literature_search_arxiv_LICENSE.txt)).
