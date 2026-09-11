# Point Replacement Study — Session Summary 2026-07-31

## Overall Goal
Systematic LOPO-safe study of `point_replacement` fault detection:
1. Establish BL600d-RF baseline (done)
2. Develop BYOL embedding + energy fusion to improve worst-fold detection (packaged for GPU)
3. Worst-fold root cause analysis + active mining recommendations
4. Publication-ready results with paired bootstrap comparison

## Completed (Steps 0, 1, 3)

### Step 0 — Baseline (local, done)
- **Script**: `src/point_step0_baseline.py`
- **Engine**: `src/method_evaluator.py` (LOPOEvaluator + run_full_benchmark)
- **Results**: `c:/Users/lenovo/Desktop/railway_papar/ara/experiments/outputs/region2/point_replacement/`

| Method | Fold 20150507_1 | Fold 20150522_1 | Fold 20150611_1 | Mean PR-AUC |
|--------|-----------------|-----------------|-----------------|-------------|
| BL240d-RF | 1.0000 | 1.0000 | 0.8875 | 0.9625 |
| **BL600d-RF** | 1.0000 | 1.0000 | **0.9500** | **0.9833** |
| COMBAT600d-RF | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

- 17 positive windows across 4 passes, but only 3 evaluable folds (20150313_1 inconclusive)
- Pass prediction: 600d post-ComBat drops 27% (0.873→0.603) — good batch correction
- ComBat rescues worst fold but p=0.60 with n=3 pairs — not statistically reliable
- **Output files**: `LOPO_point_baseline_600d.json`, `feature_importances_point.csv`, `run_manifest.json`, `reports/benchmark_manifest.json`

### Step 1 — BYOL Quick Diagnostic (local CPU, done)
- **Script**: `src/point_step1_byol_quick.py`
- **Results**: `point_replacement/byol_quick_diag/`
- 10 epochs on 5,704 pretrain windows (CPU, ~0.5 min)
- **Caveat**: BYOL loss bug (missing `F.cosine_similarity` normalization) — quick diagnostic only, not for paper
- The **correct** BYOL implementation is in `src/expB5_byol_fusion_lopo.py`
- **Output files**: `encoder_quick_diag.pth`, `linear_probe_quick_report.json`, `UMAP_by_pass.png`, `embeddings_pretrain.npz`

### Step 3 — Worst-Fold Diagnostics (local, done)
- **Script**: `src/point_step2_byol_lopo.py --step3-only`
- **Results**: `point_replacement/byol_lopo/`
- Confirmed root cause: **20150611_1 RMS massively elevated**
  - z-RMS: **3.9-4.3×** higher than other positive passes
  - y-RMS: **15.7×** higher — lateral vibration is the strongest fault signal
  - x-RMS: 2.0-2.4× higher
- **Key insight**: High RMS IS fault signal, not batch noise. BYOL must preserve energy features.
- **Output files**: `worst_fold_diagnostics.pdf`, `worst_fold_diagnostics.json`

## Pending — Step 2: LOPO-Safe BYOL Fusion (GPU required)

### Package
- **File**: `d:\RAILWAY\point_study_gpu.zip` (2.9 MB)
- **Contents**:
  - `expB5_byol_fusion_lopo.py` — Correct BYOL with target_proj EMA + `F.cosine_similarity` loss
  - `point_step2_byol_lopo.py` — Driver with baseline comparison + diagnostics
  - `method_evaluator.py` — For reference
  - `data/` — Benchmark features (1,365 windows) + labels (strict90)
  - `pretrain/` — 5,704 windows from 195 passes

### How to Run on GPU (autodl)
```bash
unzip -o point_study_gpu.zip -d /root/point_study/
cd /root/point_study/
pip install pandas numpy scikit-learn matplotlib pyarrow -q
python expB5_byol_fusion_lopo.py --fault point_replacement --quick --epochs 30 --batch_size 128
```
Expected: 20-40 min on GPU. Produces `outputs/results/byol_fusion/` with per-fold encoders, embeddings, predictions, and aggregate JSON.

### Alternatively, run the full driver
```bash
python point_step2_byol_lopo.py --quick --gpu --epochs 30 --batch_size 128
```
This also runs embedding-only ablation + paired bootstrap comparison.

### After GPU run, download back
The GPU run saves per-fold encoders (`enc_fold_*.pth`), embeddings (`embeddings_fold_*.npz`), predictions, and `result_point_replacement_BYOL+Fusion.json`. Download the entire `outputs/` directory back to:
```
c:/Users/lenovo/Desktop/railway_papar/ara/experiments/outputs/region2/point_replacement/byol_lopo/
```
Then run the baseline comparison locally:
```bash
python src/point_step2_byol_lopo.py --step3-only  # re-run with GPU results
```

## Key File Paths

### Data
| File | Path |
|------|------|
| Pretrain pool (5,704 windows) | `data_processed/pretrain_features/feature_vectors_pretrain.npz` |
| Sequence features (600d) | `data_processed/features_new_benchmark_40/windows/250/feature_vectors_seq.npz` |
| Summary features (240d) | `data_processed/features_new_benchmark_40/windows/250/feature_vectors_summary.npz` |
| Labels (strict90) | `data_processed/labels_strict90.csv` (copied from `experiments/data/`) |
| Manifest | `data_processed/manifest_windows_new40.csv` |

### Scripts
| Script | Purpose |
|--------|---------|
| `src/method_evaluator.py` | Unified LOPO evaluation engine |
| `src/expB5_byol_fusion_lopo.py` | BYOL + Fusion + LOPO (production, auto-detects paths) |
| `src/point_step0_baseline.py` | Step 0 driver |
| `src/point_step1_byol_quick.py` | Step 1 quick diagnostic |
| `src/point_step2_byol_lopo.py` | Steps 2+3 driver |
| `src/package_point_study.py` | GPU package builder |

### Outputs
| Path | Content |
|------|---------|
| `point_replacement/LOPO_point_baseline_600d.json` | Step 0 baseline results |
| `point_replacement/feature_importances_point.csv` | Top-409 feature importances |
| `point_replacement/run_manifest.json` | Step 0 manifest |
| `point_replacement/reports/benchmark_manifest.json` | Full 3-method benchmark |
| `point_replacement/byol_quick_diag/` | Step 1 outputs |
| `point_replacement/byol_lopo/worst_fold_diagnostics.pdf` | Step 3 diagnostic plots |
| `point_replacement/byol_lopo/worst_fold_diagnostics.json` | Step 3 RMS comparison data |

## Key Design Decisions
1. **RMS/energy features MUST be preserved** — high RMS is fault signal for point_replacement, not noise
2. **600d > 240d** for point_replacement (sequence features capture spatial context)
3. **ComBat helps** worst fold but with n=3 evaluable folds, bootstrap is underpowered
4. **20150313_1 inconclusive** — all-positive test set in current sampling; needs separate handling
5. **y-axis lateral vibration** is 15.7× elevated on worst fold — strongest single-axis discriminator
6. **Path auto-detection** in expB5: checks `data/` next to script, then `../data/`, then falls back to `d:/RAILWAY/workspace/region2/data_processed/`

## Next Session Action Plan
1. **Upload `point_study_gpu.zip` to autodl GPU server**
2. Run Step 2 BYOL+Fusion LOPO (30 epochs, ~30 min)
3. Download `outputs/` back to local
4. Run paired bootstrap: BYOL+Fusion vs BL600d-RF
5. **Decision gate** (realistic PR-AUC ≤ 1.0):
   - **Primary (adopt)**: worst-fold (20150611_1) PR-AUC = 1.000, OR mean Δ ≥ +0.01 with paired bootstrap p < 0.05
   - **Conservative (publishable)**: mean Δ ≥ +0.02 with p < 0.05, OR worst-fold from 0.950 → ≥ 0.980 with p < 0.05
   - **Statistical note**: With only 3 evaluable folds, bootstrap over **windows** (within folds), not folds. Report effect size (Δ mean PR-AUC) + 95% CI, not just p-value. Use n_boot=1,000 (quick: n_boot=200).
6. If no improvement → fallback: BL600d-RF + active mining on pretrain pool to expand positives
7. Write final `run_manifest.json` and prepare for paper

## Notes
- `method_evaluator.py` has no CLI — use as library via `EvalConfig` + `LOPOEvaluator` + `run_full_benchmark()`
- `labels_strict90.csv` was copied from `experiments/data/` to `data_processed/` for `load_data()` compatibility
- The `fault_mapping` in EvalConfig must be empty `{}` for strict90 (labels use "point_replacement" directly, not "stock_point_replacement")
- `KMP_DUPLICATE_LIB_OK=TRUE` needed on Windows to avoid OpenMP conflict (torch + sklearn)
