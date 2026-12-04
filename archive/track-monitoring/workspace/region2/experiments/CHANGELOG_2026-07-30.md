# Changelog — 2026-07-30/31

## 2026-07-31 Session 2: Point Replacement Study

### Scripts Created
- `src/point_step0_baseline.py` — Step 0 driver: runs BL240d/BL600d/COMBAT600d via method_evaluator
- `src/point_step1_byol_quick.py` — Step 1: non-LOPO BYOL diagnostic on full pretrain pool
- `src/point_step2_byol_lopo.py` — Steps 2+3: LOPO-safe BYOL fusion + worst-fold diagnostics
- `src/package_point_study.py` — GPU package builder for point study

### Scripts Modified
- `src/expB5_byol_fusion_lopo.py`:
  - Path auto-detection: checks `data/` next to script → `../data/` → dev fallback
  - Added per-fold encoder save (`enc_fold_{p}.pth`)
  - Added per-fold embeddings save (`embeddings_fold_{p}.npz`)

### Results
- **Step 0**: BL600d-RF mean=0.9833, worst=0.9500 (20150611_1); ComBat=1.0000 but p=0.60
- **Step 1**: Quick BYOL diagnostic on CPU (10 epochs) — code verified, but loss bug noted
- **Step 3**: y-axis RMS 15.7× elevated on worst fold — lateral vibration is strongest fault signal
- **GPU package**: `point_study_gpu.zip` (2.9 MB) ready for autodl deployment

### Key Insights
- `fault_mapping={}` for strict90 (labels use "point_replacement" directly)
- `labels_strict90.csv` copied to `data_processed/` for method_evaluator compatibility
- `KMP_DUPLICATE_LIB_OK=TRUE` workaround for Windows OpenMP conflict

---

## Session Goal
Replicate and extend the ComBat 600d LOPO experiment under a unified, publication-ready evaluation protocol.
Address the core question: **Is ComBat batch correction on 600d sequence features statistically superior to baselines?**
Then identify and attempt to fix the worst-performing LOPO folds.

---

## Scripts Created

### 1. `src/method_evaluator.py` (~550 lines)
**Unified LOPO evaluation pipeline — the foundation for all future experiments.**

- **`EvalConfig`**: Single-source-of-truth dataclass for all hyperparameters (paths, RF params, ComBat params, bootstrap, quick/full mode)
- **`MethodSpec`**: Defines one experimental arm (feature_type, use_combat, model_class, param_grid, custom preprocessor)
- **`LOPOEvaluator`**: Main class — load_data() → evaluate(method, fault) → standardized JSON output
- **`run_full_benchmark()`**: Run all methods × all faults, produce paired bootstrap comparisons, pass prediction check, and benchmark manifest
- **`combat_fit_transform()`**: Standalone ComBat implementation (Johnson, Li & Rabinovic 2007) — identical to combat_600d_lopo.py
- **`paired_bootstrap()`**: Resample per-fold diffs with replacement → mean_diff, 95% CI, two-sided p-value

Verification: Smoke test reproduces combat_600d_lopo.py frog_replacement results exactly (PR-AUC=0.9627).

### 2. `src/augmentation_probe.py` (~400 lines)
**Tests 5 physically-meaningful vibration augmentations.**

Augmentation strategies:
- `block_shift`: ±1 block cyclic shift (simulates GPS offset ~25m)
- `gaussian_noise`: σ=0.02×feature_std additive noise (sensor noise)
- `amp_scale`: ×0.9-1.1 amplitude scaling (speed/load variation)
- `channel_drop`: Zero one axis-channel (sensor dropout)
- `time_warp`: Linear interpolation stretch/compress along block axis (speed variation)

Result: **All augmentations NEUTRAL or SLIGHTLY NEGATIVE** (Δ=−0.014 for frog, Δ=+0.010 ns for point). When only 2-5 positive passes exist, augmented copies cannot create genuinely new fault signatures.

### 3. `src/worst_fold_diagnostics.py` (~550 lines)
**Deep error analysis for hardest LOPO folds.**

Produces multi-page PDF with:
- Page 1: Top-10 RF feature importances + train vs test distribution histograms (KS test)
- Page 2: Pass-level metadata comparison (speed, RMS, coverage) + prediction scatter by center_pos + feature Z-score shift analysis
- Page 3: Per-block spatial heatmaps (train pos, test pos, difference, block-wise correlation)

Key findings saved to `diagnostics/worst_fold_summary.json`.

### 4. `src/fix_rms_speed.py` (~450 lines)
**Implements Fix 1 (RMS normalization) + Fix 2 (Speed covariate).**

Fix 1 — Per-pass RMS normalization:
- Identifies 420/600 energy-type features (rms, peak, psd_*, dwt_*, envelope_*) vs 180 shape features
- Computes pass_median_RMS → scale_p = global_median / pass_median
- LOPO-safe: train-only global median, test pass scaled with own pass_median

Fix 2 — Speed covariate:
- Computes per-window median speed from L0_alignment_long.csv
- Appends speed + speed_bin (3 bins) as features

Result: **Both fixes FAIL.**
- RMS normalization DEGRADES point_replacement (Δ=−0.119) — because high RMS IS the fault signal, not background noise
- Speed covariate NEUTRAL for expansion_joint — RF already captures speed info implicitly

---

## Key Findings

### Finding 1: Optimal feature type is fault-dependent
| Fault | Best Method | Mean PR-AUC | Notes |
|---|---|---|---|
| point_replacement | **RF-600d** (no ComBat) | 0.983 | 600d > 240d; ComBat degrades worst fold |
| expansion_joint | **RF-240d** (no ComBat) | 0.947 | 240d **significantly** > 600d (p=0.028) |

### Finding 2: ComBat is not universally beneficial
- frog_replacement (strict60): ComBat helps hardest fold (+0.095)
- point_replacement (strict90): ComBat hurts hardest fold (0.950→0.854)
- expansion_joint (strict90): ComBat partially recovers 600d loss but can't beat 240d

### Finding 3: Sliding window stride already at minimum
Current data uses stride=1 block (25m) — cannot increase window density without expanding block coverage beyond the 450-1600m fault zone.

### Finding 4: Worst-fold root causes identified
| Worst Fold | Fault | PR-AUC | Root Cause |
|---|---|---|---|
| 20150611_1 | point_replacement | 0.854-0.950 | **RMS 2.9× higher** than other passes (0.054 vs 0.020) — fault severity, not batch effect |
| 20151001_1 | expansion_joint | 0.747-0.788 | **Speed −26%** (8.8 vs 11.8 m/s) + **seasonal RMS shift** (July 0.004 vs Oct 0.055) |

### Finding 5: RMS normalization removes fault signal
The elevated RMS on worst folds IS the fault signature — normalizing it destroys diagnostic information. Confirmed by fix_rms_speed.py experiment.

### Finding 6: Data augmentation neutral when positive passes < 5
With only 2-5 positive passes, augmentations cannot create genuinely new fault signatures.

---

## Experiments Run

### Exp A: strict90 point_replacement + expansion_joint (3 methods × 2 faults)
- **point_replacement**: 4 positive passes (3 evaluable), 17 pos windows
  - BL240d: 0.9514 | BL600d: **0.9833** | ComBat600d: 0.9514
- **expansion_joint**: 5 positive passes (all evaluable), 110 pos windows
  - BL240d: **0.9470** | BL600d: 0.8997† | ComBat600d: 0.9193
  - † BL600d vs BL240d: Δ=−0.047, **p=0.028** (statistically significant degradation!)

### Exp B: Augmentation probe (quick mode)
- frog_replacement: Δ=−0.014 (neutral)
- point_replacement: Δ=+0.010 (neutral, p=0.51)

### Exp C: RMS normalization + Speed covariate (quick mode)
- point_replacement: Δ=−0.119 (DEGRADES — RMS is fault signal)
- expansion_joint: Δ≈0.000 (neutral)

---

## Output Files

```
outputs/batch_effect/
├── results/
│   ├── method_eval/          # Exp A results (6 JSONs)
│   ├── augmentation/         # Exp B results
│   └── fix_rms_speed/        # Exp C results
├── diagnostics/
│   ├── worst_fold_diagnostics.pdf   # 6-page diagnostic report
│   └── worst_fold_summary.json      # Machine-readable diagnoses
├── reports/
│   ├── benchmark_manifest.json      # Exp A final manifest
│   └── fix_rms_speed_manifest.json  # Exp C final manifest
└── logs/
    ├── method_eval.log
    ├── augmentation_probe.log
    └── fix_rms_speed.log
```

---

## Next Steps (Recommended)

| Priority | Action | Rationale |
|---|---|---|
| **P1** | BYOL contrastive pretraining on all 40 passes → embedding fusion | Learn pass-invariant representation; code base exists in expB3 |
| **P1** | Multi-scale feature fusion (50m + 125m + 250m windows) | Capture fault patterns at different spatial granularities |
| **P2** | Extend block coverage from 450-1600m to full 0-2900m track | 3× more windows per pass |
| **P2** | ComBat with continuous covariates (speed) | Address speed-dependent batch effects |
| **P3** | Physics-based fault simulation | Generate synthetic positives with known fault severity |
| ❌ | RMS normalization | Removes fault signal |
| ❌ | Per-window supervised data augmentation | Neutral at current sample size |

---

### 5. `src/expB5_byol_fusion_lopo.py` (~500 lines)
**BYOL contrastive pretraining + energy feature fusion + LOPO.**

- Encoder: 1D-CNN (60→64→128→256) → GlobalAvgPool → Dense(512)→Dense(128) → L2-norm
- BYOL: online encoder + target encoder (EMA), projector 128→256→128, predictor 128→128
- Augmentations: noise σ=0.01, amplitude U(0.95,1.05), block_shift ±1, channel_drop p=0.15
- Fusion: 128d embedding + 30 energy features (z-axis RMS, env_rms, psd_200-1k × 10 blocks)
- LOPO-safe: per-fold pretraining on train_passes ONLY
- GPU auto-detect with CPU fallback
- Downstream: RF with GroupKFold inner CV

### 6. `src/package_byol.py`
Packages expB5 + data into `d:\RAILWAY\byol_gpu_package.zip` (0.4 MB) for GPU cloud deployment.

---

## State at Session End

- `method_evaluator.py` is production-ready for all future experiments
- All results are reproducible (fixed seed=42, manifests with full param records)
- Worst-fold failure modes are diagnosed and documented
- Two intuitive fixes (RMS norm, speed covariate) tested and found ineffective — valuable negative results for the paper
- BYOL fusion script ready: `expB5_byol_fusion_lopo.py` + GPU deployment package at `d:\RAILWAY\byol_gpu_package.zip`
