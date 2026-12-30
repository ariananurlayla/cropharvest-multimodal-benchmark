# Crop Classification from Multimodal Remote Sensing

Public, classification-only release accompanying the undergraduate thesis
**“Rekayasa Fitur untuk Model Klasifikasi Komoditas Tanaman dari Citra
Satelit Multimodal”** (Universitas Indonesia).

The repository contains the code, configuration, metrics, and final figures
needed to reproduce the CropHarvest benchmark reported in the thesis. It is a
fresh release: no private development notes, no manuscript sources, no raw
data, no model checkpoints, and no non-classification experiments are
included.

## What is included

- CropHarvest data preparation and spatial-group splitting;
- six feature-engineering configurations: `baseline`, `mdi9`, `variance9`,
  `indices`, `sar`, and `collapse`;
- Random Forest, Extra Trees, XGBoost, LightGBM, Temporal CNN 1D, and
  Spectral–Temporal CNN 2D;
- the reported global metrics and channel-importance artefacts;
- a reproducible audit of the label filtering (113,893 raw labels to 37,004 rows);
- the binary Padi–Tebu Southeast Asia study (124 points), its spatial sample map,
  and the nearest-neighbour distance analysis;
- the balanced-training sensitivity experiment (4 × 508 = 2,032 training rows)
  alongside the original results;
- per-model global confusion matrices on the baseline 216-feature stack;
- the MDI/SHAP validation artefact behind the ρ = 0.979 rank correlation;
- the final thesis figures and the scripts that regenerate them.

## Repository layout

```text
.
├── config.py
├── cropharvest_data.py
├── dataset.py
├── feature_engineering.py
├── models.py
├── training.py
├── baselines.py
├── benchmark_full.py
├── requirements.txt
├── scripts/
│   ├── global_mdi_ranking.py
│   ├── split_map_full.py
│   ├── sentinel_figures.py
│   ├── thesis_figures.py
│   ├── thesis_diagrams.py
│   ├── pattern_exploration.py
│   ├── confusion_matrices.py
│   ├── dataset_audit.py
│   ├── sea_binary_study.py
│   ├── sea_sample_map.py
│   ├── sea_binary_error_map.py
│   ├── balanced_experiment.py
│   ├── balanced_per_class.py
│   └── balanced_comparison_figure.py
├── reports/
│   ├── benchmark_full_results.json
│   ├── sar_revision_results.json
│   ├── feature_selection_global.json
│   ├── dataset_audit.json
│   ├── sea_binary_results.json
│   ├── sea_binary_selection.json
│   ├── sea_split_assignment.csv
│   ├── sea_leakage_analysis.json
│   ├── balanced_experiment_results.json
│   ├── balanced_per_class.json
│   └── shap_mdi_validation.json
├── figures/
│   └── ... final thesis figures
└── assets/
    └── ne_110m_coastline.geojson
```

## Data

The raw CropHarvest data are **not redistributed** in this repository. They are
available from Zenodo record
[10251170](https://zenodo.org/records/10251170) under **CC-BY-SA-4.0**
(Tseng et al., NeurIPS Datasets and Benchmarks 2021).

Place the downloaded files under `data/cropharvest/` as managed by the data
script, then build the cached feature table:

```bash
python cropharvest_data.py --other-samples 50000 --force
```

This downloads the feature archive and labels, extracts the per-point HDF5
arrays, maps the labels to the four thesis classes, and writes
`data/cropharvest/cropharvest_features_o50000_s42.csv`. The first build takes
roughly 10–20 minutes and about 250 MB of disk space.

## Environment (CPU)

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

The pipeline uses PyTorch on CPU, NumPy, pandas, scikit-learn, LightGBM,
XGBoost, matplotlib, h5py, and SciPy.

## Reproduction

### Stage 1 — data and benchmark

```bash
# 1) Build the cached CropHarvest table (see Data above)
python cropharvest_data.py --other-samples 50000 --force

# 2) Run the complete benchmark (all feature configurations and models)
python benchmark_full.py --epochs 60
```

A quick end-to-end smoke test is available:

```bash
python benchmark_full.py --quick 2000 --epochs 1
```

The benchmark writes its metrics to `outputs/benchmark_full_<timestamp>/`
and refreshes `reports/benchmark_full_results.json`. CPU runtime for the full
benchmark depends on the machine; the reported experiments used a CPU-only
environment.

### Stage 2 — figures and analysis

```bash
python scripts/thesis_figures.py
python scripts/sentinel_figures.py
python scripts/thesis_diagrams.py
python scripts/pattern_exploration.py
python scripts/split_map_full.py

# Confusion matrices for all six models (requires a completed benchmark run)
python scripts/confusion_matrices.py --run-dir outputs/benchmark_full_<timestamp>

# Dataset audit and SEA binary study
python scripts/dataset_audit.py --labels data/cropharvest/labels.geojson \
    --csv data/cropharvest/cropharvest_features_o50000_s42.csv
python scripts/sea_binary_study.py
python scripts/sea_sample_map.py
python scripts/sea_binary_error_map.py

# Balanced-training sensitivity experiment
python scripts/balanced_experiment.py
python scripts/balanced_per_class.py
python scripts/balanced_comparison_figure.py
```

The confusion-matrix script retrains the four tree baselines on the baseline
216-feature stack and loads `ckpt_baseline.pt` and `ckpt_cnn2d.pt` from the
specified run. It writes the six per-model matrices, a 2×3 overview panel, and
`figures/confusion_matrices_summary.json`. Use `--csv` if the cached
CropHarvest CSV is not at the default path.

To regenerate the global MDI ranking from a completed benchmark run:

```bash
python scripts/global_mdi_ranking.py outputs/benchmark_full_<timestamp>
```

Figures are written to `figures/`. The included `reports/` files allow most
metric-derived figures to be regenerated without retraining. The confusion
matrices additionally require the tree retrain and CNN checkpoints from a
completed benchmark run.

## Results in brief

- Best full-dataset model: **Spectral–Temporal CNN 2D** — 92.78% accuracy and
  73.36% active-class macro-F1.
- Best 1D-CNN configuration on macro-F1 is **`indices`** (72.55%); it reaches
  this with 264 features, while accuracy dips to 89.32%. After removing the
  duplicate `VH−VV` channel (Pearson r = −1 with `VV−VH`), `sar` has 236
  features and reaches 90.01% accuracy / 68.17% macro-F1. The CNN 2D margin
  over the best 1D CNN is +1.15 pp accuracy (vs `mdi9`) and +0.81 pp macro-F1
  (vs `indices`); with a single seed this is descriptive, not a significance
  claim.
- MDI pruning (`mdi9`) is neutral on the global benchmark but is not consistently
  helpful on the small binary Southeast-Asia subset (LightGBM and CNN 1D drop).
- `variance9` is retained as a negative control only: after per-column
  z-scoring, every channel's normalized variance is ~1 (0.9990–1.0000), so the
  selection is effectively a numerical tie-break.
- On the binary SEA study (Padi vs Tebu, 124 points), all errors are Padi–Tebu
  confusions in two Thai cells; one test cell borders the validation cell
  (minimum point distance 4.9 km), so the spatial split reduces but does not
  eliminate spatial autocorrelation.
- Balanced training (undersampling to 2,032 rows) raises Sugarcane recall but
  lowers accuracy by 7.9–17.9 pp and macro-F1 for five of six models.

Detailed metrics are in `reports/benchmark_full_results.json`. Confusion-matrix
counts are in `figures/confusion_matrices_summary.json`, and the 18 MDI scores
and mean absolute SHAP scores used for the ρ = 0.979 rank correlation are in
`reports/shap_mdi_validation.json`.

## Citation

If this repository is useful in your work, please cite the thesis and the
CropHarvest dataset:

```bibtex
@misc{syabandini2026crop,
  author = {Syabandini, Ariana Nurlayla},
  title  = {Rekayasa Fitur untuk Model Klasifikasi Komoditas Tanaman dari Citra Satelit Multimodal},
  year   = {2026},
  note   = {Undergraduate thesis, Universitas Indonesia}
}

@inproceedings{tseng2021cropharvest,
  author    = {Tseng, Gabriel and Zvonkov, Ivan and Nakalembe, Catherine L. and Kerner, Hannah},
  title     = {CropHarvest: A Global Dataset for Crop-Type Classification},
  booktitle = {NeurIPS Datasets and Benchmarks},
  year      = {2021}
}
```

## License

Code in this repository is released under the **MIT License** (see `LICENSE`).
CropHarvest data remain subject to their original **CC-BY-SA-4.0** license and
are not included here.

## Contact

Please use the GitHub Issues page for questions about reproducing the
benchmark.
