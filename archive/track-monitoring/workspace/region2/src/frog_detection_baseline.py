"""
Frog Replacement Detection — From-Scratch Baseline
====================================================
Clean restart: no BYOL, no fusion, no complex pretraining.
Just BL600d features + RF with LOPO, strict60 labels.

Key question: Can we detect frog_replacement with simple methods?
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import json, warnings
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
import shap

warnings.filterwarnings("ignore")
plt.rcParams.update({'font.size': 9, 'figure.dpi': 150})

WORKSPACE = Path("d:/RAILWAY/workspace/region2")
DATA = WORKSPACE / "data_processed/features_new_benchmark_40/windows/250"
OUT = WORKSPACE / "experiments/results/frog_detection"
OUT.mkdir(parents=True, exist_ok=True)

N_BLOCKS = 10; AXIS_NAMES = ['x', 'y', 'z']
FEAT_NAMES = ['mean', 'std', 'rms', 'peak', 'p2p', 'energy', 'skew', 'kurt', 'zcr', 'crest',
              'psd_0_50', 'psd_50_200', 'psd_200_1k', 'psd_total',
              'dwt_l1', 'dwt_l2', 'dwt_l3', 'dwt_approx', 'env_rms', 'env_peak']

def feat_name(block, axis, fname):
    return f"b{block}_{axis}_{fname}"

all_feat_names = []
for b in range(N_BLOCKS):
    for a in AXIS_NAMES:
        for f in FEAT_NAMES:
            all_feat_names.append(feat_name(b, a, f))

# ── Load data ──────────────────────────────────────────────────
print("=" * 60)
print("FROG REPLACEMENT DETECTION — FROM SCRATCH")
print("=" * 60)

X_all = np.load(DATA / "feature_vectors_seq.npz")['vectors'].astype(np.float32)
meta = pd.read_parquet(DATA / "features_windows_250.parquet")
meta['_key'] = meta['pass_id'] + '_' + meta['center_pos'].round(1).astype(str)

# Use strict60 labels for more windows
labels60 = pd.read_csv(WORKSPACE / "data_processed/labels_strict60.csv")
labels60 = labels60[labels60['window_size'] == 250].copy()
labels60['_key'] = labels60['pass_id'] + '_' + labels60['center_pos'].round(1).astype(str)

# Frog replacement only
frog_labels = labels60[labels60['maintenance_type'] == 'frog_replacement'].copy()
frog_keys = set(frog_labels['_key']) & set(meta['_key'])

# Build full label set: 1=frog, 0=normal (from frog passes only)
frog_passes = sorted(frog_labels['pass_id'].unique())
normal_keys = set()
for p in frog_passes:
    p_keys = set(meta[meta['pass_id'] == p]['_key'])
    normal_keys |= (p_keys - frog_keys)
normal_keys = list(normal_keys)

meta_idx = {k: i for i, k in enumerate(meta['_key'].values)}

pos_idx = np.array([meta_idx[k] for k in frog_keys if k in meta_idx], dtype=int)
neg_idx = np.array([meta_idx[k] for k in normal_keys if k in meta_idx], dtype=int)

print(f"Feature matrix: {X_all.shape}")
print(f"Frog passes: {frog_passes}")
print(f"Positive windows: {len(pos_idx)} (E001 + E013)")
print(f"Negative windows (frog passes only): {len(neg_idx)}")

# Event details
for evt in sorted(frog_labels['matched_event_id'].unique()):
    evt_data = frog_labels[frog_labels['matched_event_id'] == evt]
    evt_keys_set = set(evt_data['_key']) & frog_keys
    evt_idx = np.array([meta_idx[k] for k in evt_keys_set], dtype=int)
    print(f"  {evt}: {len(evt_idx)} windows, "
          f"passes={sorted(evt_data['pass_id'].unique())}, "
          f"positions={sorted(evt_data['center_pos'].round(0).unique())}")

# ── Feature analysis: per-event discriminability ───────────────
print(f"\n{'='*60}")
print("PER-EVENT FEATURE ANALYSIS")
print(f"{'='*60}")

fig, axes = plt.subplots(2, 3, figsize=(18, 10))

for e_idx, evt in enumerate(sorted(frog_labels['matched_event_id'].unique())):
    evt_data = frog_labels[frog_labels['matched_event_id'] == evt]
    evt_keys_set = set(evt_data['_key']) & frog_keys
    evt_idx_e = np.array([meta_idx[k] for k in evt_keys_set], dtype=int)

    # Effect sizes
    pos_mean = X_all[evt_idx_e].mean(axis=0)
    neg_mean = X_all[neg_idx].mean(axis=0)
    pos_std = X_all[evt_idx_e].std(axis=0)
    neg_std = X_all[neg_idx].std(axis=0)
    pool_std = np.sqrt((pos_std**2 + neg_std**2) / 2) + 1e-8
    effect = np.abs(pos_mean - neg_mean) / pool_std

    top20 = np.argsort(effect)[-20:][::-1]

    print(f"\n{evt}: {len(evt_idx_e)} windows, {len(neg_idx)} normals")
    print(f"  Effect>1.0: {(effect>1).sum()}/600, max={effect.max():.1f}")
    print(f"  Top5: {', '.join(f'{all_feat_names[i]}({effect[i]:.1f})' for i in top20[:5])}")

    # Panel: top features
    ax = axes[0, e_idx]
    names = [all_feat_names[i] for i in top20]
    vals = effect[top20]
    colors = ['#d62728' if 'z_' in n else ('#ff7f0e' if 'y_' in n else '#1f77b4') for n in names]
    ax.barh(range(20), vals[::-1], color=colors[::-1], height=0.7)
    ax.set_yticks(range(20))
    ax.set_yticklabels([names[i] for i in range(19, -1, -1)], fontsize=5)
    ax.set_xlabel('Effect size'); ax.axvline(1.0, color='gray', ls='--', alpha=0.5)
    ax.set_title(f'{evt}: Top-20 features ({(effect>1).sum()}/600 >1.0)')

    # Panel: z-RMS profile
    ax = axes[1, e_idx]
    for axis, color in [('z', '#d62728'), ('y', '#ff7f0e'), ('x', '#1f77b4')]:
        rms_idx = [i for i, n in enumerate(all_feat_names) if f'{axis}_rms' in n]
        ax.plot(range(len(rms_idx)), X_all[evt_idx_e][:, rms_idx].mean(axis=0),
                color=color, marker='o', ms=3, label=f'{axis}-fault', lw=1.5)
        ax.plot(range(len(rms_idx)), X_all[neg_idx][:, rms_idx].mean(axis=0),
                color=color, marker='s', ms=3, ls='--', label=f'{axis}-normal', lw=1, alpha=0.6)
    ax.set_xlabel('Block'); ax.set_ylabel('RMS')
    ax.set_title(f'{evt}: RMS by block'); ax.legend(fontsize=5, ncol=2)

# Panel: cross-event feature consistency
ax = axes[0, 2]
e001_idx = np.array([meta_idx[k] for k in set(frog_labels[frog_labels['matched_event_id']=='E001']['_key']) & frog_keys], dtype=int)
e013_idx = np.array([meta_idx[k] for k in set(frog_labels[frog_labels['matched_event_id']=='E013']['_key']) & frog_keys], dtype=int)
e001_effect = np.abs(X_all[e001_idx].mean(axis=0) - X_all[neg_idx].mean(axis=0)) / \
              (np.sqrt((X_all[e001_idx].std(axis=0)**2 + X_all[neg_idx].std(axis=0)**2)/2) + 1e-8)
e013_effect = np.abs(X_all[e013_idx].mean(axis=0) - X_all[neg_idx].mean(axis=0)) / \
              (np.sqrt((X_all[e013_idx].std(axis=0)**2 + X_all[neg_idx].std(axis=0)**2)/2) + 1e-8)
ax.scatter(e001_effect, e013_effect, s=8, alpha=0.5)
ax.plot([0, max(e001_effect.max(), e013_effect.max())], [0, max(e001_effect.max(), e013_effect.max())], 'k--', alpha=0.3)
ax.set_xlabel('E001 effect size'); ax.set_ylabel('E013 effect size')
ax.set_title(f'Cross-event feature consistency\nPearson r={np.corrcoef(e001_effect, e013_effect)[0,1]:.3f}')
for i in np.argsort(e001_effect + e013_effect)[-5:]:
    ax.annotate(all_feat_names[i][:20], (e001_effect[i], e013_effect[i]), fontsize=4, alpha=0.7)

plt.tight_layout()
figpath = OUT / "feature_analysis.png"
plt.savefig(figpath, dpi=150, bbox_inches='tight')
plt.close()
print(f"\nSaved: {figpath}")

# ── LOPO Evaluation ────────────────────────────────────────────
print(f"\n{'='*60}")
print("LOPO EVALUATION")
print(f"{'='*60}")

# Build X, y for frog detection
X_pos = X_all[pos_idx]
X_neg = X_all[neg_idx]
X_frog = np.vstack([X_pos, X_neg])
y_frog = np.array([1]*len(pos_idx) + [0]*len(neg_idx))

# Pass labels for LOPO
pos_passes = np.array([meta.iloc[i]['pass_id'] for i in pos_idx])
neg_passes = np.array([meta.iloc[i]['pass_id'] for i in neg_idx])
all_pass_labels = np.concatenate([pos_passes, neg_passes])

print(f"X_frog: {X_frog.shape}, y_frog: {y_frog.shape}")
print(f"Pos ratio: {y_frog.mean():.3f}")

# Two methods
methods = {
    'RF': RandomForestClassifier(n_estimators=500, max_depth=10, min_samples_leaf=5,
                                  class_weight='balanced', random_state=42, n_jobs=-1),
    'LR': LogisticRegression(max_iter=2000, class_weight='balanced', C=0.1, random_state=42),
}

all_fold_results = {}

for method_name, clf in methods.items():
    print(f"\n--- {method_name} ---")
    fold_results = []
    y_trues, y_scores, y_folds = [], [], []

    for test_pass in frog_passes:
        test_mask = all_pass_labels == test_pass
        train_mask = ~test_mask

        if test_mask.sum() < 1 or train_mask.sum() < 2:
            continue

        # Only train on normals from train_passes + frog windows from train_passes
        X_train, y_train = X_frog[train_mask], y_frog[train_mask]
        X_test, y_test = X_frog[test_mask], y_frog[test_mask]

        if y_train.sum() < 1 or y_test.sum() < 1:
            continue

        # Scale
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        # Fit
        clf.fit(X_train_s, y_train)

        # Predict
        if hasattr(clf, 'predict_proba'):
            y_pred = clf.predict_proba(X_test_s)[:, 1]
        else:
            y_pred = clf.decision_function(X_test_s)

        pr_auc = average_precision_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred)

        n_pos_test = y_test.sum()
        n_pos_train = y_train.sum()

        fold_results.append({
            'test_pass': test_pass,
            'n_train': len(y_train), 'n_pos_train': int(n_pos_train),
            'n_test': len(y_test), 'n_pos_test': int(n_pos_test),
            'pr_auc': float(pr_auc), 'roc_auc': float(roc_auc),
        })

        y_trues.extend(y_test); y_scores.extend(y_pred); y_folds.extend([test_pass]*len(y_test))
        print(f"  {test_pass}: train={len(y_train)}(pos={n_pos_train}) test={len(y_test)}(pos={n_pos_test}) "
              f"PR-AUC={pr_auc:.4f} ROC-AUC={roc_auc:.4f}")

    # Overall
    overall_pr = average_precision_score(y_trues, y_scores)
    overall_roc = roc_auc_score(y_trues, y_scores)
    means = [f['pr_auc'] for f in fold_results]
    print(f"  OVERALL: PR-AUC={overall_pr:.4f}, ROC-AUC={overall_roc:.4f}")
    print(f"  Fold mean PR-AUC: {np.mean(means):.4f} ± {np.std(means):.4f}")

    all_fold_results[method_name] = {
        'folds': fold_results,
        'overall_pr_auc': float(overall_pr),
        'overall_roc_auc': float(overall_roc),
        'mean_pr_auc': float(np.mean(means)),
        'std_pr_auc': float(np.std(means)),
    }

    # Feature importance for RF
    if method_name == 'RF':
        importances = clf.feature_importances_
        top30 = np.argsort(importances)[-30:][::-1]
        print(f"\n  Top-10 RF features:")
        for i in top30[:10]:
            print(f"    {all_feat_names[i]:<30} importance={importances[i]:.4f}")

# ── Save results ───────────────────────────────────────────────
with open(OUT / "results.json", 'w') as f:
    json.dump(all_fold_results, f, indent=2)

# ── Summary plot ───────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Per-fold bar chart
ax = axes[0]
x_pos = np.arange(len(frog_passes))
width = 0.3
for i, (method_name, results) in enumerate(all_fold_results.items()):
    fold_prs = []
    for fp in frog_passes:
        match = [r for r in results['folds'] if r['test_pass'] == fp]
        fold_prs.append(match[0]['pr_auc'] if match else 0)
    ax.bar(x_pos + i*width, fold_prs, width, label=f"{method_name} (μ={results['mean_pr_auc']:.3f})", alpha=0.8)
ax.set_xticks(x_pos + width/2)
ax.set_xticklabels([fp[:10] for fp in frog_passes], rotation=30)
ax.set_ylabel('PR-AUC'); ax.set_title('Frog Detection — LOPO by Pass')
ax.legend(fontsize=8); ax.axhline(y=0.1, color='gray', ls='--', alpha=0.3)

# Score distribution
ax = axes[1]
for i, (method_name, results) in enumerate(all_fold_results.items()):
    # Retrain on all data for visualization
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X_frog)
    clf = methods[method_name]
    clf.fit(X_s, y_frog)
    if hasattr(clf, 'predict_proba'):
        all_scores = clf.predict_proba(X_s)[:, 1]
    else:
        all_scores = clf.decision_function(X_s)

    pos_scores = all_scores[y_frog == 1]
    neg_scores = all_scores[y_frog == 0]
    ax.hist(neg_scores, bins=20, alpha=0.4, density=True, label=f'Normal', color='blue')
    ax.hist(pos_scores, bins=max(5, len(pos_scores)//3), alpha=0.6, density=True,
            label=f'{method_name} Frog (n={len(pos_scores)})', color='red')
    ax.set_xlabel('Score'); ax.set_ylabel('Density')
    ax.set_title(f'{method_name}: Score distribution'); ax.legend(fontsize=7)

plt.tight_layout()
figpath = OUT / "lopo_results.png"
plt.savefig(figpath, dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved: {figpath}")

print(f"\nDone. Results in {OUT}")
