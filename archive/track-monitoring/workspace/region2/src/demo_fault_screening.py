"""
Demo: Simple RF Screening of ALL Fault Types
=============================================
"推倒重来" — forget BYOL/gate/fusion. Just BL600d + RF + LOPO.
Screen every fault type that has ≥2 events.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import json, warnings, textwrap
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (average_precision_score, roc_auc_score,
                              precision_recall_curve, roc_curve)

warnings.filterwarnings("ignore")
plt.rcParams.update({'font.size': 9, 'figure.dpi': 150, 'axes.titlesize': 10})

WORKSPACE = Path("d:/RAILWAY/workspace/region2")
DATA = WORKSPACE / "data_processed/features_new_benchmark_40/windows/250"
OUT = WORKSPACE / "experiments/results/demo"
OUT.mkdir(parents=True, exist_ok=True)

# Feature names
N_BLOCKS, AXES, FEATS = 10, ['x', 'y', 'z'], [
    'mean', 'std', 'rms', 'peak', 'p2p', 'energy', 'skew', 'kurt', 'zcr', 'crest',
    'psd_0_50', 'psd_50_200', 'psd_200_1k', 'psd_total',
    'dwt_l1', 'dwt_l2', 'dwt_l3', 'dwt_approx', 'env_rms', 'env_peak']
ALL_FEAT = [f"b{b}_{a}_{f}" for b in range(N_BLOCKS) for a in AXES for f in FEATS]

print("=" * 70)
print("DEMO: RF Screening of ALL Fault Types (strict60, 250m)")
print("=" * 70)

# ── Load ───────────────────────────────────────────────────────
X = np.load(DATA / "feature_vectors_seq.npz")['vectors'].astype(np.float32)
meta = pd.read_parquet(DATA / "features_windows_250.parquet")
meta['_key'] = meta['pass_id'] + '_' + meta['center_pos'].round(1).astype(str)
key2idx = {k: i for i, k in enumerate(meta['_key'].values)}

labels = pd.read_csv(WORKSPACE / "data_processed/labels_strict60.csv")
labels = labels[labels['window_size'] == 250].copy()
labels['_key'] = labels['pass_id'] + '_' + labels['center_pos'].round(1).astype(str)

fault_labels = labels[labels['maintenance_type'].notna()]
print(f"Data: {X.shape[0]} windows, {meta['pass_id'].nunique()} passes")
print(f"Fault types: {fault_labels['maintenance_type'].nunique()}")
print(f"Fault events: {fault_labels['matched_event_id'].nunique()}")

# ── Screen each fault type ─────────────────────────────────────
results = {}

for ft in sorted(fault_labels['maintenance_type'].unique()):
    ft_data = fault_labels[fault_labels['maintenance_type'] == ft]
    events = sorted(ft_data['matched_event_id'].unique())
    n_events = len(events)

    if n_events < 2:
        print(f"\n{ft}: {n_events} event — SKIP (cannot LOPO)")
        continue

    # Build dataset: positive = this fault type, negative = normals from same passes
    ft_keys = set(ft_data['_key']) & set(key2idx.keys())
    ft_passes = sorted(ft_data['pass_id'].unique())

    neg_keys = set()
    for p in ft_passes:
        p_keys = set(meta[meta['pass_id'] == p]['_key'])
        neg_keys |= (p_keys - set(fault_labels['_key']))
    neg_keys = list(neg_keys & set(key2idx.keys()))

    pos_idx = np.array([key2idx[k] for k in ft_keys], dtype=int)
    neg_idx = np.array([key2idx[k] for k in neg_keys], dtype=int)

    all_idx = np.concatenate([pos_idx, neg_idx])
    y = np.array([1]*len(pos_idx) + [0]*len(neg_idx))
    pass_ids = np.array([meta.iloc[i]['pass_id'] for i in all_idx])

    n_pos = len(pos_idx)
    n_neg = len(neg_idx)

    if n_pos < 3:
        print(f"\n{ft}: {n_events} events, {n_pos} windows — SKIP (too few)")
        continue

    print(f"\n{ft}: {n_events} events ({','.join(events)}), {n_pos}+{n_neg} windows, {len(ft_passes)} passes")

    # LOPO
    fold_prs, fold_rocs = [], []
    y_all_true, y_all_pred, y_all_pass = [], [], []

    for tp in ft_passes:
        test_m = pass_ids == tp
        train_m = ~test_m
        if test_m.sum() < 1 or train_m.sum() < 2: continue
        if y[train_m].sum() < 1 or y[test_m].sum() < 1: continue

        X_tr, y_tr = X[all_idx[train_m]], y[train_m]
        X_te, y_te = X[all_idx[test_m]], y[test_m]

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        rf = RandomForestClassifier(n_estimators=500, max_depth=8, min_samples_leaf=3,
                                     class_weight='balanced', random_state=42, n_jobs=-1)
        rf.fit(X_tr_s, y_tr)
        pred = rf.predict_proba(X_te_s)[:, 1]

        pr = average_precision_score(y_te, pred)
        roc = roc_auc_score(y_te, pred)
        fold_prs.append(pr)
        fold_rocs.append(roc)
        y_all_true.extend(y_te); y_all_pred.extend(pred)
        y_all_pass.extend([tp]*len(y_te))
        print(f"  {tp[:12]:>12}: train={len(y_tr)}(+{y_tr.sum():.0f}) test={len(y_te)}(+{y_te.sum():.0f}) PR={pr:.3f} ROC={roc:.3f}")

    # Per-event breakdown
    per_event = {}
    for evt in events:
        evt_keys = set(ft_data[ft_data['matched_event_id'] == evt]['_key']) & ft_keys
        evt_idx_in_all = [i for i, idx in enumerate(all_idx) if meta.iloc[idx]['_key'] in evt_keys]
        if len(evt_idx_in_all) < 2: continue
        # Train on all other data, predict this event
        X_tr = X[all_idx[[i for i in range(len(all_idx)) if i not in evt_idx_in_all]]]
        y_tr = y[[i for i in range(len(all_idx)) if i not in evt_idx_in_all]]
        X_te = X[all_idx[evt_idx_in_all]]
        y_te = y[evt_idx_in_all]

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
        rf = RandomForestClassifier(n_estimators=500, max_depth=8, min_samples_leaf=3,
                                     class_weight='balanced', random_state=42, n_jobs=-1)
        rf.fit(X_tr_s, y_tr)
        pred = rf.predict_proba(X_te_s)[:, 1]
        pr = average_precision_score(y_te, pred)
        per_event[evt] = {'n': len(y_te), 'pr_auc': float(pr)}

    overall_pr = average_precision_score(y_all_true, y_all_pred)
    results[ft] = {
        'n_events': n_events, 'events': events,
        'n_pos': n_pos, 'n_neg': n_neg, 'n_passes': len(ft_passes),
        'fold_pr_aucs': [float(x) for x in fold_prs],
        'mean_pr_auc': float(np.mean(fold_prs)),
        'overall_pr_auc': float(overall_pr),
        'per_event': per_event,
    }

# ── Summary ─────────────────────────────────────────────────────
print(f"\n{'='*70}")
print("SUMMARY: RF LOPO Screening")
print(f"{'='*70}")
print(f"{'Fault Type':<40} {'Events':>6} {'Pos':>5} {'Folds':>5} {'Mean PR':>8} {'Overall PR':>10} {'Verdict'}")
print("-" * 85)

ranking = []
for ft, r in sorted(results.items(), key=lambda x: -x[1]['mean_pr_auc']):
    verdict = '***' if r['mean_pr_auc'] > 0.85 else ('**' if r['mean_pr_auc'] > 0.7 else ('*' if r['mean_pr_auc'] > 0.5 else '-'))
    print(f"{ft:<40} {r['n_events']:>6} {r['n_pos']:>5} {r['n_passes']:>5} {r['mean_pr_auc']:>8.3f} {r['overall_pr_auc']:>10.3f} {verdict}")
    ranking.append({'fault_type': ft, **r})

with open(OUT / "screening_results.json", 'w') as f:
    json.dump(ranking, f, indent=2)

# ── Visualization ───────────────────────────────────────────────
viable = [r for r in ranking if r['mean_pr_auc'] > 0.5]
if not viable:
    print("\nNo fault type with mean PR-AUC > 0.5 found.")
    exit()

print(f"\nViable fault types (PR-AUC > 0.5): {len(viable)}")

n_v = len(viable)
fig = plt.figure(figsize=(5 * min(n_v, 4), 4 * ((n_v - 1) // 4 + 1)))

for idx, r in enumerate(viable):
    ax = fig.add_subplot(((n_v - 1) // 4 + 1), min(n_v, 4), idx + 1)

    ft = r['fault_type']
    ft_data = fault_labels[fault_labels['maintenance_type'] == ft]
    ft_keys = set(ft_data['_key']) & set(key2idx.keys())
    ft_passes = sorted(ft_data['pass_id'].unique())

    # Build X,y
    neg_keys_list = set()
    for p in ft_passes:
        neg_keys_list |= (set(meta[meta['pass_id'] == p]['_key']) - set(fault_labels['_key']))
    neg_keys_list = list(neg_keys_list & set(key2idx.keys()))
    pos_idx_v = np.array([key2idx[k] for k in ft_keys], dtype=int)
    neg_idx_v = np.array([key2idx[k] for k in neg_keys_list], dtype=int)

    X_f = np.vstack([X[pos_idx_v], X[neg_idx_v]])
    y_f = np.array([1]*len(pos_idx_v) + [0]*len(neg_idx_v))

    # Train
    scaler = StandardScaler()
    X_fs = scaler.fit_transform(X_f)
    rf = RandomForestClassifier(n_estimators=500, max_depth=8, min_samples_leaf=3,
                                 class_weight='balanced', random_state=42, n_jobs=-1)
    rf.fit(X_fs, y_f)
    scores = rf.predict_proba(X_fs)[:, 1]

    # ROC
    fpr, tpr, _ = roc_curve(y_f, scores)
    ax.plot(fpr, tpr, 'b-', lw=1.5, label=f'ROC-AUC={roc_auc_score(y_f, scores):.3f}')
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.3)

    # Mark per-event
    for evt in r['events']:
        evt_keys_v = set(ft_data[ft_data['matched_event_id'] == evt]['_key']) & ft_keys
        evt_idx_v = np.array([key2idx[k] for k in evt_keys_v], dtype=int)
        evt_scores = scores[[i for i, idx in enumerate(np.concatenate([pos_idx_v, neg_idx_v]))
                             if idx in evt_idx_v]]
        ax.axvline(x=0.1, color='gray', alpha=0.2, ls=':')

    ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
    title = f"{ft[:35]}\n{r['n_events']} events, {r['n_pos']} pos, PR-AUC={r['mean_pr_auc']:.3f}"
    ax.set_title(title, fontsize=8)
    ax.legend(fontsize=7)

plt.suptitle('DEMO: RF Screening — ROC Curves for Viable Fault Types', fontsize=12, y=1.01)
plt.tight_layout()
figpath = OUT / "demo_roc_summary.png"
plt.savefig(figpath, dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved: {figpath}")

# ── Best fault deep-dive ────────────────────────────────────────
best = viable[0]
ft = best['fault_type']
print(f"\n{'='*70}")
print(f"BEST: {ft} — Deep Dive")
print(f"{'='*70}")

ft_data = fault_labels[fault_labels['maintenance_type'] == ft]
ft_keys = set(ft_data['_key']) & set(key2idx.keys())
ft_passes = sorted(ft_data['pass_id'].unique())

neg_keys_list = set()
for p in ft_passes:
    neg_keys_list |= (set(meta[meta['pass_id'] == p]['_key']) - set(fault_labels['_key']))
neg_keys_list = list(neg_keys_list & set(key2idx.keys()))
pos_idx_d = np.array([key2idx[k] for k in ft_keys], dtype=int)
neg_idx_d = np.array([key2idx[k] for k in neg_keys_list], dtype=int)

X_best = np.vstack([X[pos_idx_d], X[neg_idx_d]])
y_best = np.array([1]*len(pos_idx_d) + [0]*len(neg_idx_d))

scaler = StandardScaler()
X_best_s = scaler.fit_transform(X_best)
rf_best = RandomForestClassifier(n_estimators=500, max_depth=8, min_samples_leaf=3,
                                  class_weight='balanced', random_state=42, n_jobs=-1)
rf_best.fit(X_best_s, y_best)

# Per-event deep dive
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

events = sorted(ft_data['matched_event_id'].unique())
for e_idx, evt in enumerate(events[:3]):  # max 3 events
    evt_keys_v = set(ft_data[ft_data['matched_event_id'] == evt]['_key']) & ft_keys
    evt_pos_idx = np.array([key2idx[k] for k in evt_keys_v], dtype=int)

    # Effect sizes vs available normals
    all_normals_idx = np.array([key2idx[k] for k in list(set(meta['_key']) - set(fault_labels['_key']))[:500]], dtype=int)
    p_mean = X[evt_pos_idx].mean(axis=0)
    n_mean = X[all_normals_idx].mean(axis=0)
    p_std = X[evt_pos_idx].std(axis=0)
    n_std = X[all_normals_idx].std(axis=0)
    effect = np.abs(p_mean - n_mean) / (np.sqrt((p_std**2 + n_std**2)/2) + 1e-8)
    top15 = np.argsort(effect)[-15:][::-1]

    # Panel 1: Top features
    ax = axes[0, e_idx]
    names = [ALL_FEAT[i] for i in top15]
    vals = effect[top15]
    colors = ['#d62728' if 'z_' in n else ('#ff7f0e' if 'y_' in n else '#1f77b4') for n in names]
    ax.barh(range(15), vals[::-1], color=colors[::-1], height=0.7)
    ax.set_yticks(range(15))
    ax.set_yticklabels([names[i] for i in range(14, -1, -1)], fontsize=5)
    ax.set_xlabel('Effect size')
    ax.set_title(f'{evt} (n={len(evt_pos_idx)}): Top-15 features')
    ax.axvline(1.0, color='gray', ls='--', alpha=0.5)

    # Panel 2: z-RMS profile
    ax = axes[1, e_idx]
    for axis, color in [('z', '#d62728'), ('y', '#ff7f0e'), ('x', '#1f77b4')]:
        rms_idx = [i for i, n in enumerate(ALL_FEAT) if f'{axis}_rms' in n]
        ax.plot(range(len(rms_idx)), X[evt_pos_idx][:, rms_idx].mean(axis=0),
                color=color, marker='o', ms=3, label=f'{axis}-fault')
        ax.plot(range(len(rms_idx)), X[all_normals_idx][:, rms_idx].mean(axis=0),
                color=color, marker='s', ms=3, ls='--', label=f'{axis}-normal', alpha=0.5)
    ax.set_xlabel('Block')
    ax.set_title(f'{evt}: RMS by block')
    ax.legend(fontsize=5, ncol=2)

plt.suptitle(f'DEMO Deep Dive: {ft}', fontsize=13, y=1.02)
plt.tight_layout()
figpath = OUT / f"deepdive_{ft}.png"
plt.savefig(figpath, dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved: {figpath}")

# ── Final summary ───────────────────────────────────────────────
print(f"\n{'='*70}")
print("DEMO COMPLETE")
print(f"{'='*70}")
print(f"Tested: {len(results)} fault types")
print(f"Viable (PR-AUC > 0.5): {len(viable)}")
print(f"Best: {best['fault_type']} — PR-AUC = {best['mean_pr_auc']:.3f}")
print(f"\nTakeaway: Simple RF on BL600d features is sufficient to detect")
print(f"fault types with strong signal. No deep learning needed.")
print(f"\nResults: {OUT}")
