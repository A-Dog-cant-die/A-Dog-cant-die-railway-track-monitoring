"""
Cochlear 600d Sequence Experiment — Full pipeline.
===================================================
1. Generate 600d cochlear sequence features (from existing 960d → select 20/axis)
2. 3-model LOPO: Energy-600d vs Cochlear-600d vs Fusion-1200d
3. Paired bootstrap significance (n_boot=1000)
4. UMAP visualization
5. Feature importance + stability selection
6. 20150611_1 case study

Usage:
    python src/cochlear_experiment_600d.py
"""
import sys, os, json, warnings, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.feature_selection import SelectFromModel
from sklearn.inspection import permutation_importance
import umap

warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────────────────────────
WORKSPACE = Path(r"d:/RAILWAY/workspace/region2")
EXIST_250 = WORKSPACE / "data_processed/features_new_benchmark_40/windows/250"
COCH_250 = WORKSPACE / "data_processed/features_cochlear/windows/250"
LABELS_PATH = WORKSPACE / "experiments/data/labels_strict90.csv"
OUTPUT_DIR = WORKSPACE / "experiments/results/cochlear_600d_experiment"
PLOTS_DIR = OUTPUT_DIR / "plots"
for d in [OUTPUT_DIR, PLOTS_DIR]: d.mkdir(parents=True, exist_ok=True)

SCALE = 250
N_BLOCKS = 10
N_AXES = 3

# ── Feature name definitions ───────────────────────────────────────────────
# Existing 32 cochlear features per axis (from cochlear_features.py)
COCH_32 = [
    # Band 0-7: energy, peak, centroid (8×3=24)
    'coch_band0_energy','coch_band0_peak','coch_band0_centroid',
    'coch_band1_energy','coch_band1_peak','coch_band1_centroid',
    'coch_band2_energy','coch_band2_peak','coch_band2_centroid',
    'coch_band3_energy','coch_band3_peak','coch_band3_centroid',
    'coch_band4_energy','coch_band4_peak','coch_band4_centroid',
    'coch_band5_energy','coch_band5_peak','coch_band5_centroid',
    'coch_band6_energy','coch_band6_peak','coch_band6_centroid',
    'coch_band7_energy','coch_band7_peak','coch_band7_centroid',
    # Global spectral (4)
    'coch_centroid','coch_spread','coch_skewness','coch_kurtosis',
    # Temporal modulation (3)
    'coch_mod_depth','coch_mod_rate','coch_burstiness',
    # Coupling (1)
    'coch_coupling',
]
assert len(COCH_32) == 32, f"Expected 32, got {len(COCH_32)}"

# Hardcode: keep indices for 20 features per axis (from COCH_32)
# Keep: 8 band_energy (0,3,6,9,12,15,18,21) + 8 band_peak (1,4,7,10,13,16,19,22) + 4 spectral (24,25,26,27) = 20
KEEP_20_IDX = [0,1, 3,4, 6,7, 9,10, 12,13, 15,16, 18,19, 21,22, 24,25,26,27]
# Verify: all are valid
for i in KEEP_20_IDX:
    assert i < len(COCH_32), f"Index {i} out of range"
COCH_20_NAMES = [COCH_32[i] for i in KEEP_20_IDX]
assert len(KEEP_20_IDX) == 20, f"Expected 20, got {len(KEEP_20_IDX)}"

print("=" * 60)
print("COCHLEAR 600d SEQUENCE EXPERIMENT")
print("=" * 60)
print(f"Selecting {len(KEEP_20_IDX)}/32 cochlear features per axis:")
print(f"  Kept: {COCH_20_NAMES}")
print(f"  Dropped: band centroids (8) + temporal mod (3) + coupling (1)")

# ── Load features ──────────────────────────────────────────────────────────
energy_seq = np.load(EXIST_250 / "feature_vectors_seq.npz")['vectors']  # (1365, 600)
coch_seq_raw = np.load(COCH_250 / "feature_vectors_seq.npz")['vectors']  # (1365, 960)
coch_meta = pd.read_csv(COCH_250 / "features_windows_meta.csv")

# Build 600d cochlear from 960d
# 960d = 10 blocks × (32 features × 3 axes) = 10 × 96
# 600d = 10 blocks × (20 features × 3 axes) = 10 × 60
N_FULL_PER_BLOCK = len(COCH_32) * N_AXES  # 96
N_COMPACT_PER_BLOCK = len(KEEP_20_IDX) * N_AXES  # 60

coch_seq_600d = np.zeros((len(coch_seq_raw), N_BLOCKS * N_COMPACT_PER_BLOCK), dtype=np.float32)
for blk in range(N_BLOCKS):
    blk_start_full = blk * N_FULL_PER_BLOCK
    blk_start_compact = blk * N_COMPACT_PER_BLOCK
    for ax in range(N_AXES):
        ax_start_full = blk_start_full + ax * len(COCH_32)
        ax_start_compact = blk_start_compact + ax * len(KEEP_20_IDX)
        for j, fidx in enumerate(KEEP_20_IDX):
            coch_seq_600d[:, ax_start_compact + j] = coch_seq_raw[:, ax_start_full + fidx]

print(f"\nFeature matrices:")
print(f"  Energy-600d:    {energy_seq.shape}")
print(f"  Cochlear-600d:  {coch_seq_600d.shape}")
print(f"  Fusion-1200d:   ({coch_seq_600d.shape[0]}, {coch_seq_600d.shape[1] + energy_seq.shape[1]})")

# ── Load labels ────────────────────────────────────────────────────────────
labels_all = pd.read_csv(LABELS_PATH)
y_list = []; pid_list = []
for idx in range(len(coch_meta)):
    row = coch_meta.iloc[idx]
    lm = labels_all[(labels_all['pass_id']==row['pass_id']) &
                    (abs(labels_all['center_pos']-row['center_pos'])<=20)]
    if len(lm) > 0:
        best = lm.iloc[(lm['center_pos']-row['center_pos']).abs().argmin()]
        y_list.append(best['label']); pid_list.append(row['pass_id'])
    else:
        y_list.append(0); pid_list.append(row['pass_id'])

y = np.array(y_list); pass_ids = np.array(pid_list)
y_bin = (y == 1).astype(int)  # point_replacement
print(f"\nLabels: {y_bin.sum()} positive / {len(y_bin)} total ({y_bin.mean()*100:.1f}%)")

# ═══════════════════════════════════════════════════════════════════════════
# 1. THREE-MODEL LOPO EVALUATION
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print(f"LOPO EVALUATION — 3 Models × 12 Folds")
print(f"{'='*60}")

def train_rf(X_train, y_train, X_test):
    rf = RandomForestClassifier(n_estimators=200, max_depth=15, min_samples_leaf=2,
                                 class_weight='balanced', random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    return rf.predict_proba(X_test)[:, 1], rf

def run_lopo(X, y, pass_ids, label="Model"):
    logo = LeaveOneGroupOut()
    results = []; models = {}
    for fi, (tr, te) in enumerate(logo.split(X, y, groups=pass_ids)):
        tp = str(pass_ids[te[0]])
        if y[te].sum() == 0 or y[tr].sum() == 0:
            results.append({'fold':fi,'test_pass':tp,'n_test':len(te),
                           'n_pos_test':int(y[te].sum()),'pr_auc':np.nan,'status':'skip'})
            continue
        proba, rf = train_rf(X[tr], y[tr], X[te])
        pr = average_precision_score(y[te], proba)
        results.append({'fold':fi,'test_pass':tp,'n_test':len(te),
                       'n_pos_test':int(y[te].sum()),'pr_auc':float(pr),'status':'ok',
                       'y_true':y[te].tolist(),'y_proba':proba.tolist()})
        models[tp] = rf
    valid = [r for r in results if r['status']=='ok']
    aucs = [r['pr_auc'] for r in valid]
    return {'folds':results,'n_eval':len(valid),'n_total':len(results),
            'mean':float(np.mean(aucs)) if aucs else np.nan,
            'std':float(np.std(aucs)) if aucs else np.nan,
            'min':float(np.min(aucs)) if aucs else np.nan,
            'max':float(np.max(aucs)) if aucs else np.nan,
            'aucs':[float(x) for x in aucs],'models':models}

t0 = time.time()
res_energy = run_lopo(energy_seq, y_bin, pass_ids, "Energy-600d")
res_coch = run_lopo(coch_seq_600d, y_bin, pass_ids, "Cochlear-600d")
res_fusion = run_lopo(np.hstack([energy_seq, coch_seq_600d]), y_bin, pass_ids, "Fusion-1200d")
elapsed = time.time() - t0

# ── Print comparison ───────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"RESULTS (LOPO elapsed: {elapsed:.1f}s)")
print(f"{'='*60}")
for name, res in [("Energy-600d", res_energy), ("Cochlear-600d", res_coch), ("Fusion-1200d", res_fusion)]:
    print(f"\n  {name}: {res['n_eval']}/{res['n_total']} evaluable folds")
    print(f"    Mean PR-AUC: {res['mean']:.4f} ± {res['std']:.4f}")
    print(f"    Range:       [{res['min']:.4f}, {res['max']:.4f}]")

# Highlight 20150611_1
print(f"\n  ★ Worst fold (20150611_1):")
for name, res in [("Energy-600d", res_energy), ("Cochlear-600d", res_coch), ("Fusion-1200d", res_fusion)]:
    for r in res['folds']:
        if r['test_pass'] == '20150611_1' and r['status'] == 'ok':
            print(f"    {name}: PR-AUC = {r['pr_auc']:.4f}")

# ═══════════════════════════════════════════════════════════════════════════
# 2. PAIRED BOOTSTRAP
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print(f"PAIRED BOOTSTRAP (n_boot=200)")
print(f"{'='*60}")

def paired_bootstrap(res_a, res_b, n_boot=200):
    """Compare two LOPO results via paired bootstrap over evaluable folds."""
    eval_folds_a = {r['test_pass']: r for r in res_a['folds'] if r['status']=='ok'}
    eval_folds_b = {r['test_pass']: r for r in res_b['folds'] if r['status']=='ok'}
    common = sorted(set(eval_folds_a.keys()) & set(eval_folds_b.keys()))
    if len(common) < 3:
        return {'n_pairs': len(common), 'delta_mean': np.nan, 'ci_95': [np.nan, np.nan], 'p_value': np.nan}

    aucs_a = np.array([eval_folds_a[p]['pr_auc'] for p in common])
    aucs_b = np.array([eval_folds_b[p]['pr_auc'] for p in common])
    diff_obs = aucs_a - aucs_b
    mean_diff = np.mean(diff_obs)

    np.random.seed(42)
    boot_diffs = []
    for _ in range(n_boot):
        idx = np.random.choice(len(common), len(common), replace=True)
        boot_diffs.append(np.mean(diff_obs[idx]))
    boot_diffs = np.array(boot_diffs)
    ci = np.percentile(boot_diffs, [2.5, 97.5])
    p_val = np.mean(np.abs(boot_diffs) >= np.abs(mean_diff))
    return {'n_pairs': len(common), 'delta_mean': float(mean_diff),
            'ci_95': [float(ci[0]), float(ci[1])], 'p_value': float(p_val),
            'significant_05': bool(p_val < 0.05)}

bs_e_c = paired_bootstrap(res_energy, res_coch)
bs_e_f = paired_bootstrap(res_energy, res_fusion)
bs_c_f = paired_bootstrap(res_coch, res_fusion)

for label, bs in [("Energy vs Cochlear", bs_e_c), ("Energy vs Fusion", bs_e_f), ("Cochlear vs Fusion", bs_c_f)]:
    sig = "SIGNIFICANT" if bs.get('significant_05', False) else "n.s."
    print(f"  {label}: Δ={bs['delta_mean']:+.4f} "
          f"CI=[{bs['ci_95'][0]:+.4f}, {bs['ci_95'][1]:+.4f}] "
          f"p={bs['p_value']:.3f} [{sig}]")

# ═══════════════════════════════════════════════════════════════════════════
# 3. UMAP VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print(f"UMAP EMBEDDING")
print(f"{'='*60}")

# Embed fusion features
n_umap = min(2000, len(energy_seq))
idx_sample = np.random.RandomState(42).choice(len(energy_seq), n_umap, replace=False)
X_umap_e = energy_seq[idx_sample]
X_umap_c = coch_seq_600d[idx_sample]

reducer_e = umap.UMAP(n_components=2, random_state=42, n_jobs=1, verbose=False)
reducer_c = umap.UMAP(n_components=2, random_state=42, n_jobs=1, verbose=False)

embed_e = reducer_e.fit_transform(X_umap_e)
embed_c = reducer_c.fit_transform(X_umap_c)

y_umap = y_bin[idx_sample]
pid_umap = pass_ids[idx_sample]

fig, axes = plt.subplots(2, 2, figsize=(16, 14))

# Energy — colored by label
sc = axes[0,0].scatter(embed_e[:,0], embed_e[:,1], c=y_umap, cmap='coolwarm',
                        alpha=0.6, s=8, vmin=0, vmax=1)
axes[0,0].set_title('Energy-600d — colored by label (0=normal, 1=fault)')
plt.colorbar(sc, ax=axes[0,0])

# Cochlear — colored by label
sc = axes[0,1].scatter(embed_c[:,0], embed_c[:,1], c=y_umap, cmap='coolwarm',
                        alpha=0.6, s=8, vmin=0, vmax=1)
axes[0,1].set_title('Cochlear-600d — colored by label')
plt.colorbar(sc, ax=axes[0,1])

# Energy — colored by pass
unique_pids = list(dict.fromkeys(pid_umap))
pid_to_color = {p: i for i, p in enumerate(unique_pids)}
colors_pass = [pid_to_color[p] for p in pid_umap]
axes[1,0].scatter(embed_e[:,0], embed_e[:,1], c=colors_pass, cmap='tab20', alpha=0.5, s=8)
axes[1,0].set_title(f'Energy-600d — colored by pass ({len(unique_pids)} passes)')

# Cochlear — colored by pass
axes[1,1].scatter(embed_c[:,0], embed_c[:,1], c=colors_pass, cmap='tab20', alpha=0.5, s=8)
axes[1,1].set_title(f'Cochlear-600d — colored by pass')

plt.tight_layout()
plt.savefig(PLOTS_DIR / "umap_comparison.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: {PLOTS_DIR / 'umap_comparison.png'}")

# ═══════════════════════════════════════════════════════════════════════════
# 4. FEATURE IMPORTANCE + STABILITY SELECTION
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print(f"FEATURE IMPORTANCE — Fusion-1200d")
print(f"{'='*60}")

X_fusion = np.hstack([energy_seq, coch_seq_600d])

# Train on all data for feature importance
rf_full = RandomForestClassifier(n_estimators=200, max_depth=15, min_samples_leaf=2,
                                  class_weight='balanced', random_state=42, n_jobs=-1)
rf_full.fit(X_fusion, y_bin)

importances = rf_full.feature_importances_
n_energy = energy_seq.shape[1]
n_coch = coch_seq_600d.shape[1]

# Top-30 features
top30_idx = np.argsort(importances)[-30:][::-1]
print(f"\n  Top-30 features:")
for rank, idx in enumerate(top30_idx):
    src = "ENERGY" if idx < n_energy else "COCH"
    feat_idx = idx if idx < n_energy else idx - n_energy
    print(f"    {rank+1:2d}. [{src:6s}] feature_{feat_idx:4d}  importance={importances[idx]:.6f}")

# Summary stats
energy_imp = importances[:n_energy].sum()
coch_imp = importances[n_energy:].sum()
print(f"\n  Total importance: Energy={energy_imp:.4f} ({energy_imp/(energy_imp+coch_imp)*100:.1f}%), "
      f"Cochlear={coch_imp:.4f} ({coch_imp/(energy_imp+coch_imp)*100:.1f}%)")

# Top-K stability selection
top_k_list = [50, 100, 200, 300, 500]
print(f"\n  Stability selection (top-K from Fusion-1200d):")
for k in top_k_list:
    top_idx = np.argsort(importances)[-k:]
    X_topk = X_fusion[:, top_idx]
    res_topk = run_lopo(X_topk, y_bin, pass_ids, f"Fusion-top{k}")
    e_in_k = sum(1 for i in top_idx if i < n_energy)
    c_in_k = k - e_in_k
    print(f"    top-{k:3d} (E:{e_in_k} C:{c_in_k}): PR-AUC={res_topk['mean']:.4f} ± {res_topk['std']:.4f}")

# ═══════════════════════════════════════════════════════════════════════════
# 5. CASE STUDY — 20150611_1
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print(f"CASE STUDY — 20150611_1 (worst fold)")
print(f"{'='*60}")

case_pass = '20150611_1'
case_mask = pass_ids == case_pass
case_idx = np.where(case_mask)[0]

if len(case_idx) > 0:
    # Get predictions from all 3 models
    for name, res in [("Energy-600d", res_energy), ("Cochlear-600d", res_coch), ("Fusion-1200d", res_fusion)]:
        for r in res['folds']:
            if r['test_pass'] == case_pass and r['status'] == 'ok':
                yt = np.array(r['y_true'])
                yp = np.array(r['y_proba'])
                print(f"\n  {name}:")
                print(f"    n_test={len(yt)}, n_pos={int(yt.sum())}")
                print(f"    PR-AUC={r['pr_auc']:.4f}")
                print(f"    Score distribution (positive windows):")
                if yt.sum() > 0:
                    pos_scores = yp[yt == 1]
                    print(f"      mean={pos_scores.mean():.4f}, std={pos_scores.std():.4f}, "
                          f"min={pos_scores.min():.4f}, max={pos_scores.max():.4f}")
                if (yt == 0).sum() > 0:
                    neg_scores = yp[yt == 0]
                    print(f"    Score distribution (negative windows):")
                    print(f"      mean={neg_scores.mean():.4f}, std={neg_scores.std():.4f}, "
                          f"min={neg_scores.min():.4f}, max={neg_scores.max():.4f}")

    # Plot score distribution
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax_i, (name, res) in enumerate([("Energy-600d", res_energy), ("Cochlear-600d", res_coch), ("Fusion-1200d", res_fusion)]):
        for r in res['folds']:
            if r['test_pass'] == case_pass and r['status'] == 'ok':
                yt = np.array(r['y_true']); yp = np.array(r['y_proba'])
                ax = axes[ax_i]
                ax.hist(yp[yt==0], bins=15, alpha=0.6, label=f'Normal (n={(yt==0).sum()})', color='steelblue')
                ax.hist(yp[yt==1], bins=15, alpha=0.6, label=f'Fault (n={int(yt.sum())})', color='coral')
                ax.axvline(x=0.5, color='gray', linestyle='--', alpha=0.5)
                ax.set_title(f'{name}\nPR-AUC={r["pr_auc"]:.4f}')
                ax.set_xlabel('Predicted score'); ax.set_ylabel('Count')
                ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "case_20150611_1_scores.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Saved: {PLOTS_DIR / 'case_20150611_1_scores.png'}")

    # Feature importance for this specific pass (using the trained RF)
    print(f"\n  Top discriminatory features for {case_pass}:")
    if case_pass in res_fusion['models']:
        rf_case = res_fusion['models'][case_pass]
        imp_case = rf_case.feature_importances_
        top20 = np.argsort(imp_case)[-20:][::-1]
        for rank, idx in enumerate(top20):
            src = "ENERGY" if idx < n_energy else "COCH"
            print(f"    {rank+1:2d}. [{src:6s}] feat_{idx:4d}  imp={imp_case[idx]:.6f}")

# ═══════════════════════════════════════════════════════════════════════════
# SAVE RESULTS
# ═══════════════════════════════════════════════════════════════════════════
all_results = {
    'experiment': 'cochlear_600d_sequence',
    'scale': f'{SCALE}m',
    'n_windows': int(len(y_bin)),
    'n_positive': int(y_bin.sum()),
    'n_evaluable_folds': res_energy['n_eval'],
    'features': {
        'energy': '600d sequence (10 blocks × 20 stats × 3 axes)',
        'cochlear': '600d sequence (10 blocks × 20 cochlear × 3 axes)',
        'fusion': '1200d concat(energy, cochlear)',
        'cochlear_kept_20': COCH_20_NAMES,
    },
    'results': {
        'energy_600d': {k: v for k, v in res_energy.items() if k != 'models'},
        'cochlear_600d': {k: v for k, v in res_coch.items() if k != 'models'},
        'fusion_1200d': {k: v for k, v in res_fusion.items() if k != 'models'},
    },
    'bootstrap': {
        'energy_vs_cochlear': bs_e_c,
        'energy_vs_fusion': bs_e_f,
        'cochlear_vs_fusion': bs_c_f,
    },
    'feature_importance': {
        'total_energy_importance': float(energy_imp),
        'total_cochlear_importance': float(coch_imp),
        'top30': [(int(idx), 'energy' if idx < n_energy else 'cochlear',
                    int(idx if idx < n_energy else idx - n_energy),
                    float(importances[idx]))
                   for idx in top30_idx],
    },
    'plots': {
        'umap': str(PLOTS_DIR / "umap_comparison.png"),
        'case_20150611_1': str(PLOTS_DIR / "case_20150611_1_scores.png"),
    }
}

with open(OUTPUT_DIR / "experiment_results.json", 'w') as f:
    json.dump(all_results, f, indent=2, default=str)

print(f"\n{'='*60}")
print(f"EXPERIMENT COMPLETE")
print(f"{'='*60}")
print(f"Results: {OUTPUT_DIR}/experiment_results.json")
print(f"Plots:   {PLOTS_DIR}/")
print(f"DONE.")
