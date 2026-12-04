"""
Expansion Joint Replacement — Deep Per-Event Analysis
======================================================
Same method as point_replacement: per-event feature profiling,
cross-event consistency check. Uses strict60 labels (cleanest per-pass split).
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import json, warnings
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score

warnings.filterwarnings("ignore")
plt.rcParams.update({'font.size': 9, 'figure.dpi': 150})

WORKSPACE = Path("d:/RAILWAY/workspace/region2")
DATA = WORKSPACE / "data_processed/features_new_benchmark_40/windows/250"
OUT = WORKSPACE / "experiments/results/expansion_joint_analysis"
OUT.mkdir(parents=True, exist_ok=True)

N_BLOCKS = 10; AXES = ['x', 'y', 'z']
FEATS = ['mean', 'std', 'rms', 'peak', 'p2p', 'energy', 'skew', 'kurt', 'zcr', 'crest',
         'psd_0_50', 'psd_50_200', 'psd_200_1k', 'psd_total',
         'dwt_l1', 'dwt_l2', 'dwt_l3', 'dwt_approx', 'env_rms', 'env_peak']
ALL_FEAT = [f"b{b}_{a}_{f}" for b in range(N_BLOCKS) for a in AXES for f in FEATS]

print("=" * 70)
print("EXPANSION JOINT REPLACEMENT — PER-EVENT DEEP ANALYSIS")
print("=" * 70)

# Load
X = np.load(DATA / "feature_vectors_seq.npz")['vectors'].astype(np.float32)
meta = pd.read_parquet(DATA / "features_windows_250.parquet")
meta['_key'] = meta['pass_id'] + '_' + meta['center_pos'].round(1).astype(str)
key2idx = {k: i for i, k in enumerate(meta['_key'].values)}

labels = pd.read_csv(WORKSPACE / "data_processed/labels_strict60.csv")
labels = labels[labels['window_size'] == 250].copy()
labels['_key'] = labels['pass_id'] + '_' + labels['center_pos'].round(1).astype(str)

ej_labels = labels[labels['maintenance_type'] == 'expansion_joint_replacement']
ej_keys = set(ej_labels['_key']) & set(key2idx.keys())
ej_passes = sorted(ej_labels['pass_id'].unique())

# Normals from ej passes
all_fault_keys = set(labels[labels['maintenance_type'].notna()]['_key'])
neg_keys = set()
for p in ej_passes:
    neg_keys |= (set(meta[meta['pass_id'] == p]['_key']) - all_fault_keys)
neg_keys = list(neg_keys & set(key2idx.keys()))

pos_idx = np.array([key2idx[k] for k in ej_keys], dtype=int)
neg_idx = np.array([key2idx[k] for k in neg_keys], dtype=int)

print(f"Pos: {len(pos_idx)} windows, Neg: {len(neg_idx)} windows, Passes: {ej_passes}")

events = sorted(ej_labels['matched_event_id'].unique())
print(f"Events: {events}")

# ── Per-event feature analysis ─────────────────────────────────
fig = plt.figure(figsize=(20, 15))

for e_idx, evt in enumerate(events):
    evt_data = ej_labels[ej_labels['matched_event_id'] == evt]
    evt_keys_set = set(evt_data['_key']) & ej_keys
    evt_idx = np.array([key2idx[k] for k in evt_keys_set], dtype=int)
    evt_pass = sorted(evt_data['pass_id'].unique())
    positions = sorted(evt_data['center_pos'].round(0).unique())

    # Use global normals for effect size (more stable)
    global_neg_idx = np.array([key2idx[k] for k in list(set(meta['_key']) - all_fault_keys)[:500]], dtype=int)

    p_mean = X[evt_idx].mean(axis=0)
    n_mean = X[global_neg_idx].mean(axis=0)
    p_std = X[evt_idx].std(axis=0)
    n_std = X[global_neg_idx].std(axis=0)
    effect = np.abs(p_mean - n_mean) / (np.sqrt((p_std**2 + n_std**2) / 2) + 1e-8)
    top15 = np.argsort(effect)[-15:][::-1]

    print(f"\n{evt}: {len(evt_idx)} windows, pass={evt_pass}")
    print(f"  Position range: [{positions[0]:.0f}, {positions[-1]:.0f}], span={positions[-1]-positions[0]:.0f}m")
    print(f"  Effect>1.0: {(effect>1).sum()}/600, max={effect.max():.2f}")
    print(f"  Top5: {', '.join(f'{ALL_FEAT[i]}({effect[i]:.2f})' for i in top15[:5])}")

    # Row 1: Top features + RMS profile
    ax = fig.add_subplot(4, 3, e_idx + 1)
    names = [ALL_FEAT[i] for i in top15]
    vals = effect[top15]
    colors = ['#d62728' if 'z_' in n else ('#ff7f0e' if 'y_' in n else '#1f77b4') for n in names]
    ax.barh(range(15), vals[::-1], color=colors[::-1], height=0.7)
    ax.set_yticks(range(15))
    ax.set_yticklabels([names[i] for i in range(14, -1, -1)], fontsize=4.5)
    ax.set_xlabel('Effect size'); ax.axvline(1.0, color='gray', ls='--', alpha=0.5)
    ax.set_title(f'{evt} ({len(evt_idx)}w, {evt_pass}): Top-15 features\n{(effect>1).sum()}/600 >1.0, max={effect.max():.2f}',
                 fontsize=8)

    # Row 2: RMS by block
    ax = fig.add_subplot(4, 3, e_idx + 4)
    for axis, color in [('z', '#d62728'), ('y', '#ff7f0e'), ('x', '#1f77b4')]:
        rms_idx = [i for i, n in enumerate(ALL_FEAT) if f'{axis}_rms' in n]
        ax.plot(range(10), X[evt_idx][:, rms_idx].mean(axis=0), color=color, marker='o', ms=3, lw=1.5)
        ax.plot(range(10), X[global_neg_idx][:, rms_idx].mean(axis=0), color=color, marker='s', ms=2, ls='--', alpha=0.4)
    ax.set_xlabel('Block')
    ax.set_title(f'{evt}: RMS by block', fontsize=8)

    # Row 3: Spatial pattern (z-RMS along track, colored by block)
    ax = fig.add_subplot(4, 3, e_idx + 7)
    z_rms = [i for i, n in enumerate(ALL_FEAT) if 'z_rms' in n]
    # Normal baseline
    neg_positions = [float(k.split('_')[-1]) for k in neg_keys[:len(neg_idx)]]
    ax.scatter(neg_positions[:len(neg_idx)], X[neg_idx][:, z_rms].mean(axis=1),
               c='blue', s=5, alpha=0.3, label='Normal')
    evt_positions = [float(k.split('_')[-1]) for k in evt_keys_set]
    ax.scatter(evt_positions, X[evt_idx][:, z_rms].mean(axis=1),
               c='red', s=60, marker='x', linewidths=2, zorder=5, label=f'{evt}')
    ax.set_xlabel('Position (m)'); ax.set_ylabel('Mean z-RMS')
    ax.set_title(f'{evt}: z-RMS spatial pattern', fontsize=8)
    ax.legend(fontsize=6)

# Row 4: Cross-event comparison
# Feature effect correlation
ax = fig.add_subplot(4, 3, 10)
all_effects = {}
for evt in events:
    evt_data = ej_labels[ej_labels['matched_event_id'] == evt]
    evt_keys_set = set(evt_data['_key']) & ej_keys
    evt_idx_v = np.array([key2idx[k] for k in evt_keys_set], dtype=int)
    global_neg_idx_v = np.array([key2idx[k] for k in list(set(meta['_key']) - all_fault_keys)[:500]], dtype=int)
    p_m = X[evt_idx_v].mean(axis=0)
    n_m = X[global_neg_idx_v].mean(axis=0)
    p_s = X[evt_idx_v].std(axis=0); n_s = X[global_neg_idx_v].std(axis=0)
    all_effects[evt] = np.abs(p_m - n_m) / (np.sqrt((p_s**2 + n_s**2)/2) + 1e-8)

# Pairwise correlation of effect vectors
from matplotlib.colors import LinearSegmentedColormap
corr_mat = np.zeros((3, 3))
for i, e1 in enumerate(events):
    for j, e2 in enumerate(events):
        corr_mat[i, j] = np.corrcoef(all_effects[e1], all_effects[e2])[0, 1]
im = ax.imshow(corr_mat, cmap='RdBu_r', vmin=-1, vmax=1)
ax.set_xticks(range(3)); ax.set_xticklabels(events, fontsize=7)
ax.set_yticks(range(3)); ax.set_yticklabels(events, fontsize=7)
for i in range(3):
    for j in range(3):
        ax.text(j, i, f'{corr_mat[i,j]:.2f}', ha='center', va='center', fontsize=10,
                color='white' if abs(corr_mat[i,j]) > 0.5 else 'black')
ax.set_title('Feature effect correlation between events', fontsize=9)
plt.colorbar(im, ax=ax, shrink=0.8)

# Per-event PR-AUC in LOPO
ax = fig.add_subplot(4, 3, 11)
event_names = []
event_prs = []
for evt in events:
    evt_data = ej_labels[ej_labels['matched_event_id'] == evt]
    evt_keys_set = set(evt_data['_key']) & ej_keys
    evt_idx_v = np.array([key2idx[k] for k in evt_keys_set], dtype=int)

    # Train on other events + normals, test on this event
    train_idx = np.array([i for i in range(len(pos_idx)) if i not in
                          [j for j, k in enumerate(pos_idx) if meta.iloc[k]['_key'] in evt_keys_set]])
    X_tr = np.vstack([X[pos_idx[train_idx]], X[neg_idx]])
    y_tr = np.array([1]*len(train_idx) + [0]*len(neg_idx))
    X_te = X[evt_idx_v]
    y_te = np.ones(len(evt_idx_v))

    # Combine with normals for evaluation
    X_te_full = np.vstack([X_te, X[neg_idx]])
    y_te_full = np.array([1]*len(evt_idx_v) + [0]*len(neg_idx))

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te_full)

    rf = RandomForestClassifier(n_estimators=500, max_depth=8, min_samples_leaf=3,
                                 class_weight='balanced', random_state=42, n_jobs=-1)
    rf.fit(X_tr_s, y_tr)
    pred = rf.predict_proba(X_te_s)[:, 1]
    pr = average_precision_score(y_te_full, pred)

    event_names.append(evt); event_prs.append(pr)
    print(f"\n  Leave-{evt}-out: PR-AUC={pr:.3f}")

ax.bar(event_names, event_prs, color=['#1f77b4', '#ff7f0e', '#d62728'])
ax.set_ylabel('PR-AUC'); ax.set_title('Per-event LOPO: train on others, test on event')
for i, (n, p) in enumerate(zip(event_names, event_prs)):
    ax.text(i, p + 0.01, f'{p:.3f}', ha='center', fontsize=10)

# Score distribution
ax = fig.add_subplot(4, 3, 12)
X_all_ej = np.vstack([X[pos_idx], X[neg_idx]])
y_all_ej = np.array([1]*len(pos_idx) + [0]*len(neg_idx))
pass_ids_all = np.array(list(meta.iloc[i]['pass_id'] for i in pos_idx) +
                         list(meta.iloc[i]['pass_id'] for i in neg_idx))

all_scores = []
for tp in ej_passes:
    test_m = pass_ids_all == tp
    train_m = ~test_m
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_all_ej[train_m])
    X_te_s = scaler.transform(X_all_ej[test_m])
    rf = RandomForestClassifier(n_estimators=500, max_depth=8, min_samples_leaf=3,
                                 class_weight='balanced', random_state=42, n_jobs=-1)
    rf.fit(X_tr_s, y_all_ej[train_m])
    pred = rf.predict_proba(X_te_s)[:, 1]
    all_scores.extend(zip(y_all_ej[test_m], pred, [tp]*len(pred)))

y_s = np.array([s[0] for s in all_scores])
p_s = np.array([s[1] for s in all_scores])
ax.hist(p_s[y_s == 0], bins=15, alpha=0.5, color='blue', density=True, label=f'Normal')
ax.hist(p_s[y_s == 1], bins=15, alpha=0.6, color='red', density=True, label=f'Exp Joint')
ax.set_xlabel('RF Score'); ax.set_title('LOPO Score Distribution')
ax.legend(fontsize=7)

plt.suptitle('EXPANSION JOINT REPLACEMENT — Per-Event Deep Analysis (strict60)',
             fontsize=14, y=1.01)
plt.tight_layout()
figpath = OUT / "expansion_joint_deep_analysis.png"
plt.savefig(figpath, dpi=150, bbox_inches='tight')
plt.close()
print(f"\nSaved: {figpath}")

# ── Feature axis breakdown across events ────────────────────────
print(f"\n{'='*70}")
print("AXIS BREAKDOWN: Top-10 per event by axis")
print(f"{'='*70}")

for evt in events:
    evt_data = ej_labels[ej_labels['matched_event_id'] == evt]
    evt_keys_set = set(evt_data['_key']) & ej_keys
    evt_idx_v = np.array([key2idx[k] for k in evt_keys_set], dtype=int)

    global_neg_idx_v = np.array([key2idx[k] for k in list(set(meta['_key']) - all_fault_keys)[:500]], dtype=int)
    p_m = X[evt_idx_v].mean(axis=0); n_m = X[global_neg_idx_v].mean(axis=0)
    p_s = X[evt_idx_v].std(axis=0); n_s = X[global_neg_idx_v].std(axis=0)
    effect_v = np.abs(p_m - n_m) / (np.sqrt((p_s**2 + n_s**2)/2) + 1e-8)

    for axis in ['z', 'y', 'x']:
        ax_idx = [i for i, n in enumerate(ALL_FEAT) if f'{axis}_' in n]
        top5_ax = np.argsort(effect_v[ax_idx])[-5:][::-1]
        top_names = [f"{ALL_FEAT[ax_idx[i]]}({effect_v[ax_idx[i]]:.2f})" for i in top5_ax]
        print(f"  {evt} {axis}: {', '.join(top_names)}")

print(f"\nDone. Results: {OUT}")
