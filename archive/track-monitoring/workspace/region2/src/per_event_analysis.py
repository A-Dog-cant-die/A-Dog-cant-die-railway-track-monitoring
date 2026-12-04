"""
Per-event feature analysis for all rail replacement types
================================================================
Uses parquet metadata to identify normal windows (all windows NOT in positive labels).
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import json, warnings
warnings.filterwarnings("ignore")

plt.rcParams.update({'font.size': 9, 'figure.dpi': 150})

WORKSPACE = Path("d:/RAILWAY/workspace/region2")
DATA = WORKSPACE / "data_processed/features_new_benchmark_40/windows/250"
OUT = WORKSPACE / "experiments/results/per_event_analysis"
OUT.mkdir(parents=True, exist_ok=True)

N_BLOCKS=10; FEAT_PER_AXIS=20; N_AXES=3
AXIS_NAMES=['x','y','z']
FEAT_NAMES=['mean','std','rms','peak','p2p','energy','skew','kurt','zcr','crest',
            'psd_0_50','psd_50_200','psd_200_1k','psd_total',
            'dwt_l1','dwt_l2','dwt_l3','dwt_approx','env_rms','env_peak']

def feat_name(block, axis, fname):
    return f"b{block}_{axis}_{fname}"

all_feat_names = []
for b in range(N_BLOCKS):
    for a in AXIS_NAMES:
        for f in FEAT_NAMES:
            all_feat_names.append(feat_name(b, a, f))

print("Loading data...")
X = np.load(DATA / "feature_vectors_seq.npz")['vectors'].astype(np.float32)
meta = pd.read_parquet(DATA / "features_windows_250.parquet")

# Build key: pass_id + center_pos
labels = pd.read_csv(WORKSPACE / "experiments/data/labels_strict90.csv")
labels = labels[labels['window_size'] == 250]
labels['_key'] = labels['pass_id'] + '_' + labels['center_pos'].round(1).astype(str)
meta['_key'] = meta['pass_id'] + '_' + meta['center_pos'].round(1).astype(str)

# IMPORTANT: labels_strict90 contains ALL windows. maintenance_type=nan → normal window
# Only windows with non-null maintenance_type are positive (fault) windows
fault_labels = labels[labels['maintenance_type'].notna()].copy()
pos_keys_all = set(fault_labels['_key'])
meta_idx = {k: i for i, k in enumerate(meta['_key'].values)}

print(f"Feature matrix: {X.shape}, Windows: {len(meta)}")
print(f"Fault (positive) labels: {len(fault_labels)}, Normal: {len(labels) - len(fault_labels)}")
print(f"Keys matched: {len(pos_keys_all & set(meta['_key']))}")

for fault_type in ['point_replacement', 'expansion_joint_replacement',
                    'frog_replacement', 'rail_concrete_replacement']:
    pos_labels = fault_labels[fault_labels['maintenance_type'] == fault_type]
    if len(pos_labels) == 0:
        continue

    print(f"\n{'='*70}")
    print(f"FAULT TYPE: {fault_type}")
    print(f"{'='*70}")

    pos_passes = sorted(pos_labels['pass_id'].unique())
    event_ids = sorted(pos_labels['matched_event_id'].unique())
    pos_keys = set(pos_labels['_key']) & set(meta_idx.keys())

    print(f"Events: {event_ids}")
    print(f"Positive passes: {pos_passes}")

    n_events = len(event_ids)
    fig, axes = plt.subplots(n_events, 4, figsize=(20, 5*max(n_events,1)))
    if n_events == 1: axes = axes.reshape(1, -1)

    event_summaries = {}

    for e_idx, evt in enumerate(event_ids):
        evt_labels = pos_labels[pos_labels['matched_event_id'] == evt]
        evt_keys = set(evt_labels['_key']) & set(meta_idx.keys())
        # An event may span multiple passes
        evt_passes = sorted(evt_labels['pass_id'].unique())
        evt_date = evt_labels['maintenance_date'].iloc[0]

        evt_pos_idx = np.array([meta_idx[k] for k in evt_keys], dtype=int)

        # Normal windows = ALL windows from event passes MINUS all positive labels
        evt_neg_keys = set()
        for p in evt_passes:
            pass_keys = set(meta[meta['pass_id'] == p]['_key'])
            evt_neg_keys |= (pass_keys - pos_keys_all)
        evt_neg_idx = np.array([meta_idx[k] for k in evt_neg_keys if k in meta_idx], dtype=int)

        positions = sorted([float(k.split('_')[-1]) for k in evt_keys])

        print(f"\n  Event {evt}: passes={evt_passes}, date={evt_date}")
        print(f"    Pos={len(evt_pos_idx)}, Neg={len(evt_neg_idx)}, positions={positions}")

        # Panel 1: z-RMS along track
        ax = axes[e_idx, 0]
        z_rms_idx = [i for i, n in enumerate(all_feat_names) if 'z_rms' in n]
        neg_rms = X[evt_neg_idx][:, z_rms_idx].mean(axis=1)
        neg_pos = [float(k.split('_')[-1]) for k in evt_neg_keys]
        ax.scatter(neg_pos, neg_rms, c='blue', s=8, alpha=0.4, label=f'Normal (n={len(evt_neg_idx)})')
        pos_rms = X[evt_pos_idx][:, z_rms_idx].mean(axis=1)
        ax.scatter(positions, pos_rms, c='red', s=80, marker='x', linewidths=2.5,
                  label=f'Fault (n={len(evt_pos_idx)})', zorder=5)
        ax.set_xlabel('Position (m)'); ax.set_ylabel('Mean z-RMS')
        ax.set_title(f'{evt}: z-RMS | {evt_passes} | {evt_date}')
        ax.legend(fontsize=6)

        # Panel 2: Top-15 discriminative features
        ax = axes[e_idx, 1]
        pos_mean = X[evt_pos_idx].mean(axis=0)
        neg_mean = X[evt_neg_idx].mean(axis=0)
        pos_std = X[evt_pos_idx].std(axis=0); neg_std = X[evt_neg_idx].std(axis=0)
        pool_std = np.sqrt((pos_std**2 + neg_std**2) / 2) + 1e-8
        effect = np.abs(pos_mean - neg_mean) / pool_std
        top15 = np.argsort(effect)[-15:][::-1]
        names = [all_feat_names[i] for i in top15]; vals = effect[top15]
        colors = ['#d62728' if 'z_' in n else ('#ff7f0e' if 'y_' in n else '#1f77b4') for n in names]
        ax.barh(range(15), vals[::-1], color=colors[::-1], height=0.7)
        ax.set_yticks(range(15))
        ax.set_yticklabels([names[i] for i in range(14,-1,-1)], fontsize=5)
        ax.set_xlabel('Effect size (|Δ|/σ_pool)'); ax.axvline(x=1.0, color='gray', ls='--', alpha=0.5)
        ax.set_title(f'{evt}: Top-15 features (n_effect>1.0={(effect>1).sum()}/600)')

        # Panel 3: z,y,x RMS by block
        ax = axes[e_idx, 2]
        for axis, color in [('z','#d62728'), ('y','#ff7f0e'), ('x','#1f77b4')]:
            rms_idx = [i for i,n in enumerate(all_feat_names) if f'{axis}_rms' in n]
            ax.plot(range(len(rms_idx)), X[evt_pos_idx][:,rms_idx].mean(axis=0),
                   color=color, marker='o', ms=3, label=f'{axis}-fault', lw=1.5)
            ax.plot(range(len(rms_idx)), X[evt_neg_idx][:,rms_idx].mean(axis=0),
                   color=color, marker='s', ms=3, ls='--', label=f'{axis}-normal', lw=1, alpha=0.6)
        ax.set_xlabel('Block (25m each)'); ax.set_ylabel('RMS')
        ax.set_title(f'{evt}: RMS by block'); ax.legend(fontsize=5, ncol=2)

        # Panel 4: Best feature distribution
        ax = axes[e_idx, 3]
        top_idx = top15[0]
        ax.hist(X[evt_neg_idx][:,top_idx], bins=20, alpha=0.5, color='blue', label='Normal', density=True)
        ax.hist(X[evt_pos_idx][:,top_idx], bins=max(3,len(evt_pos_idx)), alpha=0.7,
               color='red', label='Fault', density=True)
        ax.set_xlabel(all_feat_names[top_idx])
        ax.set_title(f'{evt}: Best feature ({all_feat_names[top_idx]})')
        ax.legend(fontsize=7)

        event_summaries[evt] = {
            'passes': evt_passes, 'date': str(evt_date),
            'n_pos': len(evt_pos_idx), 'n_neg': len(evt_neg_idx),
            'positions': positions,
            'n_large_effects': int((effect>1.0).sum()),
            'top5': [(all_feat_names[i], float(effect[i])) for i in top15[:5]],
        }
        print(f"    Top3: {', '.join(f'{all_feat_names[i]}({effect[i]:.1f})' for i in top15[:3])}")
        print(f"    Features effect>1.0: {(effect>1).sum()}/600, max_effect={effect.max():.1f}")

    plt.tight_layout()
    figpath = OUT / f"per_event_{fault_type}.png"
    plt.savefig(figpath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {figpath}")

    with open(OUT / f"summary_{fault_type}.json", 'w') as f:
        json.dump({'fault_type': fault_type, 'events': event_summaries}, f, indent=2)

# ── Cross-fault-type comparison ──
print(f"\n{'='*70}")
print("CROSS-TYPE COMPARISON")

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
all_types_data = {}

for ft in ['point_replacement','expansion_joint_replacement','frog_replacement','rail_concrete_replacement']:
    sub = fault_labels[fault_labels['maintenance_type']==ft]
    keys = set(sub['_key']) & set(meta_idx.keys())
    if not keys: continue
    idx = [meta_idx[k] for k in keys]
    all_types_data[ft] = {'idx': idx, 'mean': X[idx].mean(axis=0)}

# Panel 1: Overall feature mean correlation between fault types
ax = axes[0,0]
type_names = list(all_types_data.keys())
means = np.array([all_types_data[t]['mean'] for t in type_names])
corr = np.corrcoef(means)
im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
ax.set_xticks(range(len(type_names))); ax.set_xticklabels([t[:15] for t in type_names], fontsize=7, rotation=30)
ax.set_yticks(range(len(type_names))); ax.set_yticklabels([t[:15] for t in type_names], fontsize=7)
for i in range(len(type_names)):
    for j in range(len(type_names)):
        ax.text(j,i,f'{corr[i,j]:.2f}',ha='center',va='center',fontsize=8)
ax.set_title('Feature mean correlation between fault types')

# Panel 2: Feature-wise effect size comparison (each type vs global normal)
ax = axes[0,1]
all_normal_keys = set(meta['_key']) - pos_keys_all
normal_idx = [meta_idx[k] for k in list(all_normal_keys)[:300]]
normal_mean = X[normal_idx].mean(axis=0)
for i, (ft, d) in enumerate(all_types_data.items()):
    effect = np.abs(d['mean'] - normal_mean) / (X[d['idx']].std(axis=0) + 1e-8)
    ax.hist(effect, bins=50, alpha=0.4, label=f'{ft[:20]} (n>1.0={(effect>1).sum()})', histtype='stepfilled')
ax.set_xlabel('Effect size (vs global normal)'); ax.set_ylabel('Feature count')
ax.set_title('Effect size distribution by fault type'); ax.legend(fontsize=6)

# Panel 3: RMS energy comparison across types
ax = axes[0,2]
z_rms_idx = [i for i,n in enumerate(all_feat_names) if 'z_rms' in n]
for ft, d in all_types_data.items():
    block_rms = d['mean'][z_rms_idx]
    ax.plot(range(len(z_rms_idx)), block_rms, marker='.', ms=2, label=ft[:20], alpha=0.8)
ax.plot(range(len(z_rms_idx)), normal_mean[z_rms_idx], 'k--', lw=2, label='Global normal')
ax.set_xlabel('Block'); ax.set_ylabel('Mean z-RMS')
ax.set_title('z-RMS profile by fault type'); ax.legend(fontsize=6)

# Panel 4-6: Per-axis feature breakdown
for p_idx, axis in enumerate(['z','y','x']):
    ax = axes[1, p_idx]
    feat_idx = [i for i,n in enumerate(all_feat_names) if f'{axis}_' in n and 'rms' in n]
    x_labels = [all_feat_names[i].replace(f'{axis}_','').replace('_rms','') for i in feat_idx]
    for ft, d in all_types_data.items():
        vals = d['mean'][feat_idx]
        ax.plot(range(len(feat_idx)), vals, marker='.', ms=3, label=ft[:15], alpha=0.8)
    ax.plot(range(len(feat_idx)), normal_mean[feat_idx], 'k--', lw=2, label='Normal')
    ax.set_xticks(range(len(feat_idx))); ax.set_xticklabels(x_labels, fontsize=6, rotation=45)
    ax.set_title(f'{axis}-axis RMS by block'); ax.legend(fontsize=5)

plt.tight_layout()
figpath = OUT / "cross_type_comparison.png"
plt.savefig(figpath, dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved: {figpath}")

print(f"\nDone. Results in {OUT}")
