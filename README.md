# Parallel K-Means Clustering: cuML (GPU) vs scikit-learn (CPU)

### Case study: buildings affected by the Al Haouz earthquake (Morocco, September 2023)

## Overview

This project investigates a practical question in applied machine learning: **at what dataset size does GPU-accelerated K-Means clustering (cuML/RAPIDS) become worth using over the standard CPU implementation (scikit-learn)?**

Both libraries implement the same algorithm — K-Means — behind nearly identical APIs, but on fundamentally different hardware:

| | scikit-learn | cuML |
|---|---|---|
| Hardware | CPU (multi-core) | GPU (NVIDIA, via CUDA) |
| Parallelism | Tens of threads | Thousands of GPU cores (SIMT) |
| Default initialization | `k-means++` (sequential) | `k-means\|\|` (parallelizable) |
| Hardware requirement | None | NVIDIA GPU |

The project uses real-world geospatial data — building locations around the epicenter of the September 8, 2023 M6.8 earthquake in the High Atlas Mountains — as the working dataset, and benchmarks both training **speed** (across a range of dataset sizes) and clustering **quality** (inertia, agreement between the two solutions).

---

## Project structure

```
├── README.md                                  <- this file
├── kmeans-parallele-cuml-vs-sklearn.md         <- background research: concepts, definitions, glossary
├── kmeans_cuml_vs_sklearn_morocco.ipynb        <- full worked notebook (solved, with graphs)
├── kmeans_TP_etudiants.ipynb                   <- student lab version (guided exercises, no pre-solved code)
├── benchmark_kmeans_sklearn_vs_cuml.py         <- standalone CLI benchmark script (sklearn vs cuML)
├── import_morocco_buildings.py                 <- parses/cleans downloaded building-footprint data
└── colab_autodownload_morocco_earthquake.py    <- one-shot Colab script: auto-download + filter + save
```

### Which file to use for what

- **Just want to see the analysis and results?** → `kmeans_cuml_vs_sklearn_morocco.ipynb`
- **Teaching or learning this topic hands-on?** → `kmeans_TP_etudiants.ipynb` (fill in the `TODO` cells yourself)
- **Want a quick, reusable speed benchmark outside a notebook?** → `benchmark_kmeans_sklearn_vs_cuml.py`
- **Want the underlying theory (Lloyd's algorithm, k-means++/k-means‖, glossary)?** → `kmeans-parallele-cuml-vs-sklearn.md`

---

## Background: what is K-Means, and why compare implementations?

K-Means partitions `n` data points into `k` clusters by minimizing **inertia** (the sum of squared distances between each point and its cluster's centroid). It works by repeating two steps (Lloyd's algorithm) until convergence:

1. Assign every point to its nearest centroid
2. Recompute each centroid as the mean of its assigned points

This assignment step is **embarrassingly parallel** — every point's distance calculation is independent of every other point's — which is exactly why K-Means is a good candidate for GPU acceleration.

The two libraries differ in one further important way: scikit-learn initializes centroids with **k-means++**, a smart but inherently *sequential* method (each new centroid depends on the previous ones). cuML instead uses **k-means‖ ("k-means-parallel")**, a variant designed by Bahmani et al. (2012) specifically to allow parallel initialization at the cost of slightly less refined starting centroids.

Full definitions of every term used in this project (centroid, inertia, elbow method, SIMT, CUDA, RAPIDS, Adjusted Rand Index, etc.) are in `kmeans-parallele-cuml-vs-sklearn.md`.

---

## Dataset

**Source:** Google Open Buildings v3 (building footprints derived from satellite imagery), filtered to a ~150 km radius around the epicenter of the September 8, 2023 Al Haouz earthquake (USGS coordinates: 31.1095° N, -8.4404° W).

**Features used for clustering:** `latitude`, `longitude` — two continuous numeric features, which is exactly what K-Means needs (a meaningful notion of distance between points).

**Fallback mechanism:** if the real data cannot be downloaded (no internet access, service unavailable, `leafmap` not installed), the notebooks automatically generate a **synthetic but spatially realistic** dataset instead — points clustered into "villages" scattered around the same epicenter — so the rest of the analysis always runs regardless of environment.

**Benchmark-only data expansion:** since the real/synthetic dataset only has on the order of 20,000 points — too small to reveal any GPU advantage — the speed-sweep sections expand it up to 1,000,000 points by duplicating points with a small geographic jitter (~100 m). This expansion is used **only** for timing measurements, never for the cluster-quality analysis (inertia, visualizations), which always uses the native dataset.

---

## Methodology

For each backend (scikit-learn, then cuML), the notebook runs the same three-step protocol:

1. **Model selection** — the elbow method: fit K-Means for `k = 2..10` on the native dataset and plot inertia vs. `k` to choose a reasonable number of clusters.
2. **Quality evaluation** — train the final model (chosen `k`) on the native dataset, record its inertia and training time, and visualize the resulting clusters on a map.
3. **Speed evolution** — train the model repeatedly across a sweep of dataset sizes (1K → 1M points, via the benchmark expansion above), recording training time at each size.

A final comparison stage then:
- Compares inertia and computes the **Adjusted Rand Index (ARI)** between the two label sets (do the two backends agree on the clusters?)
- Overlays both training-time-vs-size curves on one log-log plot
- Computes a **speedup curve** (`scikit-learn time ÷ cuML time`) and automatically detects the **crossover point** — the dataset size at which cuML starts outperforming scikit-learn, if one is observed in the tested range

---

## Results

> **Note:** exact numbers depend on the hardware the notebook is run on (CPU model, GPU model, RAPIDS version). The patterns below describe what this kind of comparison typically shows; re-run the notebook on your own machine/Colab GPU runtime to get your specific figures, and fill in the placeholders below.

### Cluster quality (native dataset)

| Metric | scikit-learn | cuML |
|---|---|---|
| Inertia | *(fill in from your run)* | *(fill in from your run)* — **typically slightly higher** |
| Adjusted Rand Index (agreement) | — | *(fill in — typically close to 1.0)* |

**Why cuML's inertia tends to be slightly higher (not a bug):**
- `k-means++` (scikit-learn) builds centroids sequentially and carefully; `k-means‖` (cuML) samples them in parallel batches — "good enough," not optimal.
- The notebook uses `n_init=10` for scikit-learn (10 random restarts, best one kept) vs. a single run for cuML by default, giving scikit-learn more chances to land on a good local minimum.
- GPU computation commonly uses single-precision (FP32) floating point, vs. double precision (FP64) typically used on CPU, which can introduce small numerical differences.
- K-Means is a heuristic algorithm — it converges to a *local* minimum, not a guaranteed global one, so two different initializations can legitimately land on two close-but-different solutions.

A high ARI (close to 1.0) despite this inertia gap confirms the two backends found essentially the same clusters — the quality difference is marginal, not a sign that one backend is "wrong."

### Training speed vs. dataset size

The expected pattern, consistent with published RAPIDS/NVIDIA benchmarks for K-Means and similar clustering algorithms:

- **Small datasets** (roughly under tens of thousands of points): scikit-learn is often as fast or faster — cuML pays a fixed overhead cost transferring data from CPU RAM to GPU VRAM that dominates at this scale.
- **Large datasets** (hundreds of thousands to millions of points): cuML pulls ahead, sometimes dramatically — published benchmarks report speedups from single digits up to 50x+ for clustering workloads at scale, depending on GPU model and dataset characteristics.
- **Crossover point:** *(fill in the dataset size observed in your run, from the notebook's Part 6.3 output)* — this is the main practical takeaway of the project: below this size, use scikit-learn; above it, cuML is worth the GPU dependency.

### How to fill in your own results

After running `kmeans_cuml_vs_sklearn_morocco.ipynb` end-to-end (ideally on a GPU-enabled Colab runtime), copy the printed values from:
- Section 4.2 / 5.2 output → native inertia and training time rows above
- Section 6.1 output → ARI value
- Section 6.3 output → crossover point (or "no crossover observed in tested range")

---

## How to run

### Option 1 — Google Colab (recommended)

1. Upload `kmeans_cuml_vs_sklearn_morocco.ipynb` (or the student version) to Colab.
2. **Before running anything:** `Runtime > Change runtime type > Hardware accelerator > GPU` — this is required to get the cuML half of the comparison; scikit-learn runs regardless.
3. Run all cells top to bottom. No manual dataset download is needed — the notebook downloads and prepares the data automatically, with an automatic fallback if the download is unavailable.

### Option 2 — Local Jupyter (CPU only, unless you have an NVIDIA GPU + RAPIDS installed locally)

```bash
pip install jupyter scikit-learn pandas numpy matplotlib leafmap geopandas shapely
jupyter notebook kmeans_cuml_vs_sklearn_morocco.ipynb
```

Without a compatible NVIDIA GPU, the cuML sections will be skipped automatically and cleanly (no error) — you'll still get the full scikit-learn analysis and a clear message explaining why the GPU comparison is unavailable.

### Option 3 — Standalone benchmark script

```bash
pip install scikit-learn pandas numpy matplotlib --break-system-packages
python benchmark_kmeans_sklearn_vs_cuml.py
```

Produces `kmeans_benchmark_results.csv` and a comparison plot, without needing a notebook environment.

---

## Key takeaways

1. **Same algorithm, different hardware** — this comparison is not about which method is "smarter," but about where CPU multi-core parallelism stops being competitive with GPU massive parallelism for the same computation.
2. **There's a real crossover point, not a universal winner** — the "right" tool depends on dataset size, not on either library being categorically better.
3. **Quality stays essentially equivalent** — small inertia differences between backends reflect initialization/precision choices, not incorrect results; the Adjusted Rand Index is the metric that actually confirms this.
4. **Migration cost is low** — cuML's API deliberately mirrors scikit-learn's, so switching backends (once the crossover point justifies it) requires minimal code changes.

---

## Limitations

- Building-location data is a proxy for population/damage density — it does not itself encode earthquake damage severity.
- The benchmark-only data expansion (duplication + jitter) is a controlled way to reach large `N` for timing purposes, but does not represent genuinely independent real-world data at that scale.
- Results depend heavily on the specific CPU/GPU hardware used; the crossover point is not a fixed universal number.
- `n_init` is not matched exactly between the two backends in the default configuration used here (10 for scikit-learn, 1 for cuML), which is standard practice but should be kept in mind when comparing inertia directly.

## Possible extensions

- Compare against `MiniBatchKMeans` (scikit-learn) as a middle-ground CPU option.
- Validate discovered clusters against real administrative province boundaries.
- Extend the benchmark sweep beyond 1,000,000 points to probe further into the GPU-favorable regime.
- Repeat each timing measurement multiple times and report mean ± standard deviation for more statistically robust speed comparisons.

## References

- Bahmani, B. et al. (2012). *Scalable K-Means++*. Proceedings of the VLDB Endowment.
- NVIDIA Developer Blog — *NVIDIA cuML Brings Zero Code Change Acceleration to scikit-learn* (2025).
- RAPIDS AI / cuML documentation: https://docs.rapids.ai/api/cuml/stable/
- scikit-learn documentation: https://scikit-learn.org/stable/modules/clustering.html#k-means
- Google Research — Open Buildings dataset: https://sites.research.google/open-buildings/
- USGS earthquake event page: M 6.8 — Al Haouz, Morocco (September 8, 2023)
