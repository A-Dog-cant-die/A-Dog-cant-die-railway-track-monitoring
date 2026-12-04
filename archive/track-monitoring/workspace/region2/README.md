# Railway Maintenance Detection — DR-Train Reproduction

Reproduction of **Alisjahbana (2024)** "Using In-Service Train Vibration for Detecting Railway Maintenance Needs" (arXiv:2405.09560).

## Project Structure

```
region2/
├── data_raw/                  # Raw .mat files (symlink or mount — do NOT modify)
├── data_processed/            # Preprocessed CSVs, pivot matrices, reports
├── notebooks/                 # Exploratory Jupyter notebooks
├── src/
│   ├── utils.py               # Haversine, GPS→mileage, file I/O helpers
│   ├── data_prep.py           # Spatial alignment, speed correction, resampling
│   ├── features.py            # Signal energy, PCA, discriminative index selection
│   ├── models.py              # k-NN, Logistic Regression, SVM, ML-kNN wrappers
│   ├── train.py               # Training loop, CV, data splitting
│   ├── eval.py                # Accuracy, Exact Match Ratio, Hamming Loss
│   └── legacy/                # Original exploratory layer scripts (L0-L5)
├── configs/
│   └── config.yaml            # Full reproduction parameters from paper
├── experiments/
│   ├── logs/                  # Training logs
│   └── models/                # Saved model artifacts
├── Dockerfile
├── requirements.txt
└── README.md
```

## Paper Summary

| Aspect | Detail |
|--------|--------|
| Dataset | DR-Train (Liu et al. 2019), LRV 4306/4313, Pittsburgh |
| Signal | Acceleration at **1.6 kHz** (⚠ local .mat = 6.4 kHz), GPS at 1 Hz |
| Preprocessing | GPS alignment (ICP), spatial interpolation, 25m signal averaging |
| Features | Signal energy (f_n = mean(acc²)), top-50 discriminative indices, PCA→2 |
| Models | k-NN (k=5-8), Logistic Regression (C=0.62), SVM-RBF (C=10, γ=0.01) |
| Labels | Tamping & surfacing; 2 months pre-maintenance = positive |
| Best Result | **76% accuracy** (triaxial k-NN), 72% exact match (multi-label) |
| Key Finding | **Transverse** (y-axis) outperforms vertical for maintenance detection |

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set data paths in configs/config.yaml (or use defaults)

# 3. Run spatial alignment preprocessing
python src/data_prep.py

# 4. Extract features
python -c "from features import extract_features_paper; ..."

# 5. Train baseline k-NN
python -c "from train import train_binary_classifier; from models import build_knn; ..."
```

## Key Caveats

1. **Sampling rate**: Paper says 1.6 kHz, our .mat files are 6.4 kHz — verify before reproducing
2. **One location only**: Paper studies Denise/Glenbury crossover exclusively
3. **Small dataset**: ~87 total passes across all classes
4. **No deep learning**: Classical ML only (k-NN, LR, SVM)
5. **GPS uncertainty**: Maintenance coordinates manually matched, not authoritative

## References

- Alisjahbana (2024): [arXiv:2405.09560](https://arxiv.org/abs/2405.09560)
- Liu et al. (2019): DR-Train dataset, [DOI:10.1038/s41597-019-0148-9](https://doi.org/10.1038/s41597-019-0148-9)
- Lederman et al. (2017): Track monitoring from dynamic response, MSSP 87:1-16

### Multi-Scale Benchmark (2026-07-30 07:33)

| Metric | Value |
|--------|-------|
| Passes processed | 0 |
| Skipped | 0 |
| Failed | 10 |
| Scales | [250, 125, 50] |
| Total windows | 1138 |
| Avg time/pass | 1.47s |

**Windows per scale:** {250: 336, 125: 386, 50: 416}
**Low-GPS windows:** {50: 241, 250: 7, 125: 20}

Outputs:
- Master manifest: `data_processed/manifest_windows_benchmark_multiscale.csv`
- Per-pass HDF5: `data_processed/windows_benchmark_multiscale/`
- Plots: `experiments/plots_benchmark_multiscale/`
- Summary: `experiments/reports/data_prep_benchmark_multiscale_summary.json`

### Multi-Scale Benchmark (2026-07-30 07:38)

| Metric | Value |
|--------|-------|
| Passes processed | 10 |
| Skipped | 0 |
| Failed | 0 |
| Scales | [250, 125, 50] |
| Total windows | 1138 |
| Avg time/pass | 1.53s |

**Windows per scale:** {250: 336, 125: 386, 50: 416}
**Low-GPS windows:** {50: 241, 250: 7, 125: 20}

Outputs:
- Master manifest: `data_processed/manifest_windows_benchmark_multiscale.csv`
- Per-pass HDF5: `data_processed/windows_benchmark_multiscale/`
- Plots: `experiments/plots_benchmark_multiscale/`
- Summary: `experiments/reports/data_prep_benchmark_multiscale_summary.json`

### Multi-Scale Benchmark (2026-07-30 07:56)

| Metric | Value |
|--------|-------|
| Passes processed | 10 |
| Skipped | 0 |
| Failed | 0 |
| Scales | [250, 125, 50] |
| Total windows | 1252 |
| Avg time/pass | 1.58s |

**Windows per scale:** {250: 374, 125: 424, 50: 454}
**Low-GPS windows:** {50: 268}

Outputs:
- Master manifest: `data_processed/manifest_windows_benchmark_multiscale.csv`
- Per-pass HDF5: `data_processed/windows_benchmark_multiscale/`
- Plots: `experiments/plots_benchmark_multiscale/`
- Summary: `experiments/reports/data_prep_benchmark_multiscale_summary.json`

### Multi-Scale Benchmark (2026-07-30 08:23)

| Metric | Value |
|--------|-------|
| Passes processed | 0 |
| Skipped | 0 |
| Failed | 0 |
| Scales | [250, 125, 50] |
| Total windows | 0 |
| Avg time/pass | 0.0s |

**Windows per scale:** {}
**Low-GPS windows:** {}

Outputs:
- Master manifest: `data_processed/manifest_windows_benchmark_multiscale.csv`
- Per-pass HDF5: `data_processed/windows_benchmark_multiscale/`
- Plots: `experiments/plots_benchmark_multiscale/`
- Summary: `experiments/reports/data_prep_benchmark_multiscale_summary.json`

### Multi-Scale Benchmark (2026-07-30 08:29)

| Metric | Value |
|--------|-------|
| Passes processed | 20 |
| Skipped | 0 |
| Failed | 0 |
| Scales | [250, 125, 50] |
| Total windows | 2444 |
| Avg time/pass | 1.38s |

**Windows per scale:** {250: 728, 125: 828, 50: 888}
**Low-GPS windows:** {250: 19, 125: 33, 50: 512}

Outputs:
- Master manifest: `data_processed/manifest_windows_benchmark_multiscale.csv`
- Per-pass HDF5: `data_processed/windows_benchmark_multiscale/`
- Plots: `experiments/plots_benchmark_multiscale/`
- Summary: `experiments/reports/data_prep_benchmark_multiscale_summary.json`

### Multi-Scale Benchmark (2026-07-30 09:46)

| Metric | Value |
|--------|-------|
| Passes processed | 23 |
| Skipped | 0 |
| Failed | 0 |
| Scales | [250, 125, 50] |
| Total windows | 2825 |
| Avg time/pass | 1.39s |

**Windows per scale:** {250: 842, 125: 957, 50: 1026}
**Low-GPS windows:** {50: 520, 250: 16, 125: 22}

Outputs:
- Master manifest: `data_processed/manifest_windows_benchmark_multiscale.csv`
- Per-pass HDF5: `data_processed/windows_benchmark_multiscale/`
- Plots: `experiments/plots_benchmark_multiscale/`
- Summary: `experiments/reports/data_prep_benchmark_multiscale_summary.json`

### Multi-Scale Benchmark (2026-07-30 09:52)

| Metric | Value |
|--------|-------|
| Passes processed | 13 |
| Skipped | 0 |
| Failed | 0 |
| Scales | [250, 125, 50] |
| Total windows | 1456 |
| Avg time/pass | 1.22s |

**Windows per scale:** {250: 429, 125: 494, 50: 533}
**Low-GPS windows:** {250: 7, 125: 19, 50: 276}

Outputs:
- Master manifest: `data_processed/manifest_windows_benchmark_multiscale.csv`
- Per-pass HDF5: `data_processed/windows_benchmark_multiscale/`
- Plots: `experiments/plots_benchmark_multiscale/`
- Summary: `experiments/reports/data_prep_benchmark_multiscale_summary.json`
