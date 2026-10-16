# Region 5 Cochlear Front-End — Experiment Results Index

> Last updated: 2026-08-06 | Data: 541 passes, 112,888 windows, strict60 labels

---

## Workspace Structure

```
region5/
├── src/                          # Active experiment scripts
│   ├── cochlear_features.py       # Core GammaTone filterbank + 6 extractors
│   ├── extract_cochlear_v3.py     # Main feature extraction pipeline (v3)
│   ├── iceemdan_features.py       # ICEEMDAN vibration decomposition
│   ├── ablation_and_robustness.py # Main ablation: Exp A-F (6 experiments)
│   ├── ablation_channels_freq.py  # Channel count + frequency range sweep (queued)
│   ├── analysis_importance.py     # SHAP + permutation importance (queued)
│   ├── eval_full_negatives.py     # Full 82k negative set LOPO baseline
│   ├── baseline_deep_learning.py  # 1D-CNN/Transformer/MLP (for AutoDL GPU)
│   ├── baseline_timefreq.py       # STFT/Wavelet/MFCC baselines
│   ├── baseline_timefreq_fast.py  # Fast time-freq baseline
│   ├── cross_modal_fusion.py      # Cross-modal attention fusion (for AutoDL)
│   ├── extract_ghiasi_features.py # Ghiasi 2024 three-domain features
│   ├── meddis_synapse_model.py    # Advanced Meddis IHC synapse model
│   └── archive/                   # Old versions + completed one-offs
├── experiments/
│   ├── RESULTS_INDEX.md           # ← THIS FILE
│   ├── KEY_FINDINGS.md            # Paper-core findings summary
│   ├── PUBLICATION_STRATEGY_REPORT.md
│   ├── METHODOLOGY_INTEGRATION_REPORT.md
│   ├── INTEGRATION_REPORT_ZHAO_YANG.md
│   ├── EXPERIMENT_LOG.md
│   ├── figures/                   # Publication figures
│   ├── results/                   # Active results (JSON)
│   ├── logs/                      # Active experiment logs
│   └── archive/                   # Old results + logs
├── data_processed/
│   ├── features_region5_cochlear_v3.parquet  # 846d cochlear + 30d energy + 24d stat = 904d
│   ├── features_iceemdan.parquet             # 443d ICEEMDAN decomposition
│   ├── features_tf_fast.parquet              # Time-frequency baseline features
│   ├── labels_strict60_region5.csv           # Strict60 maintenance labels
│   └── windows_region5.parquet               # Window metadata
└── autodl/
    ├── autodl_master.py           # GPU experiment script (DL + fusion)
    ├── setup_and_check.sh         # AutoDL environment setup
    ├── verify_env.py              # Environment verification
    ├── merge_chunks.sh            # Remote chunk reassembly
    └── chunks/                    # 11 × 80MB parquet chunks
```

---

## Experiment Catalog

### Phase 1: Baselines (completed)

| # | Experiment | Script | Key Result | File |
|---|-----------|--------|------------|------|
| 1a | Full negatives LOPO | `eval_full_negatives.py` | Baseline PR=0.2697 (true prevalence) | [JSON](results/phase1a_full_negatives.json) |
| 1d | Time-freq baselines | `baseline_timefreq_fast.py` | STFT/Wavelet/MFCC vs cochlear | [JSON](results/phase1d_tf_fast.json) |

### Phase 2: Ablation & Robustness (completed)

| # | Experiment | Key Finding | Log |
|---|-----------|-------------|-----|
| **A** | Feature component ablation | ch_envelope is the ONLY critical extractor. Removing it: -0.0122 PR. Removing ch_energy: **+0.0086** (improvement!) | [log](logs/01_ablation_main.log) |
| **B** | Filterbank config comparison | coch_wide (24ch, 20-800Hz) best: 0.8961 | [log](logs/01_ablation_main.log) |
| **C** | Per-axis contribution | z-axis dominates: z_ch_envelope-144d (0.8926) > tri-axial 846d (0.8870) | [log](logs/01_ablation_main.log) |
| **D** | Other fault types | Tamping 0.8893 vs Surfacing 0.3726 → **2.39× specificity** | [log](logs/02_ablation_continue.log) |
| **E** | Dimension sweep | 25d achieves 98% of full 846d performance | [log](logs/02_ablation_continue.log) |
| **F** | ICEEMDAN fusion | ICEEMDAN solo 0.5844, fusion DEGRADES cochlear (0.8841→0.8263) | [log](logs/03_ablation_fusion.log) |

### ICEEMDAN Extraction (completed)

| Metric | Value |
|--------|-------|
| Script | `iceemdan_features.py` |
| Output | `features_iceemdan.parquet` (440MB) |
| Records | 112,888 windows |
| Passes | 541/541 |
| Features | 443 dimensions |
| Runtime | ~300 minutes |
| Method | Bandpass filterbank decomposition (6 IMFs × 3 axes) |
| Log | [iceemdan_extraction.log](logs/04_iceemdan_extraction.log) |

---

## Key Results Summary

### 1. ch_envelope is the sole critical extractor

| Experiment | Result |
|------------|--------|
| Remove ch_envelope from 846d | PR drops **0.0122** ← largest drop |
| Remove ch_energy from 846d | PR **improves** +0.0086 |
| ch_envelope solo (432d) | **0.8927** > AllCochlear-846d (0.8870) |
| Consistent across coch_low/mid/wide | ch_envelope always #1 |

### 2. Z-axis (vertical) dominance

| Configuration | PR-AUC | Dim |
|--------------|:---:|:---:|
| z_ch_envelope solo | **0.8926** | 144 |
| tri-axial AllCochlear | 0.8870 | 846 |
| x-only AllCochlear | 0.8735 | 282 |
| y-only AllCochlear | 0.8502 | 282 |

### 3. Tamping specificity

| Fault Type | Cochlear-846d | Energy-30d | Ratio |
|-----------|:---:|:---:|:---:|
| Tamping | 0.8893 | 0.6873 | 1.29× |
| Surfacing | 0.3726 | 0.3140 | 1.19× |

### 4. ICEEMDAN is not competitive

| Configuration | PR-AUC |
|--------------|:---:|
| Cochlear-solo (846d) | **0.8841** |
| ICEEMDAN-solo (441d) | 0.5844 |
| Cochlear+ICEEMDAN (1287d) | 0.8263 (worse than cochlear alone) |
| ch_envelope+ICEEMDAN (873d) | 0.7729 (much worse) |

### 5. Compact model recommendation

**z_ch_envelope-144d on coch_wide (24ch, 20-800Hz)**
- 6× compression (846d → 144d)
- Performance: 0.8926 > full 846d
- Single axis, single extractor
- Physically interpretable

---

## Pending Experiments

| Priority | Experiment | Script | Where |
|----------|-----------|--------|-------|
| 🔴 HIGH | DL baselines (CNN/Transformer/MLP) | `autodl_master.py` | AutoDL GPU |
| 🔴 HIGH | Cross-modal fusion | `autodl_master.py` | AutoDL GPU |
| 🟡 MED | Channel count sweep (4-24ch) | `ablation_channels_freq.py` | Local |
| 🟡 MED | Frequency range comparison | `ablation_channels_freq.py` | Local |
| 🟡 MED | SHAP importance analysis | `analysis_importance.py` | Local |
| 🟢 LOW | Cochleogram visualization | (not written) | Local |
| 🟢 LOW | Unsupervised baselines (OCSVM, IF, AE) | (not written) | Local |

---

## Data Files Reference

| File | Size | Contents | Status |
|------|------|----------|--------|
| `features_region5_cochlear_v3.parquet` | 856MB | 846d cochlear + 30d energy + 24d stat + labels | **Primary** |
| `features_iceemdan.parquet` | 440MB | 443d ICEEMDAN per-IMF features | **Primary** |
| `features_tf_fast.parquet` | 379MB | STFT/Wavelet/MFCC baseline features | Secondary |
| `labels_strict60_region5.csv` | 2.6MB | Strict60 maintenance labels | Reference |
| `windows_region5.parquet` | 178KB | Window position/pass metadata | Reference |
