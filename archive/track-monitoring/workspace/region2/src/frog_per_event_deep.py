"""Frog replacement per-event deep analysis."""
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

WORKSPACE = Path("d:/RAILWAY/workspace/region2")
DATA = WORKSPACE / "data_processed/features_new_benchmark_40/windows/250"

N_BLOCKS=10; AXES=['x','y','z']
FEATS=['mean','std','rms','peak','p2p','energy','skew','kurt','zcr','crest',
       'psd_0_50','psd_50_200','psd_200_1k','psd_total',
       'dwt_l1','dwt_l2','dwt_l3','dwt_approx','env_rms','env_peak']
ALL_FEAT=[f'b{b}_{a}_{f}' for b in range(N_BLOCKS) for a in AXES for f in FEATS]

X = np.load(DATA / 'feature_vectors_seq.npz')['vectors'].astype(np.float32)
meta = pd.read_parquet(DATA / 'features_windows_250.parquet')
meta['_key'] = meta['pass_id'] + '_' + meta['center_pos'].round(1).astype(str)
key2idx = {k:i for i,k in enumerate(meta['_key'].values)}

labels = pd.read_csv(WORKSPACE / 'data_processed/labels_strict60.csv')
labels = labels[labels['window_size']==250].copy()
labels['_key'] = labels['pass_id'] + '_' + labels['center_pos'].round(1).astype(str)

frog = labels[labels['maintenance_type']=='frog_replacement']
frog_keys = set(frog['_key']) & set(key2idx.keys())
frog_passes = sorted(frog['pass_id'].unique())

all_fault_keys = set(labels[labels['maintenance_type'].notna()]['_key'])
global_neg = np.array([key2idx[k] for k in list(set(meta['_key']) - all_fault_keys)[:500]], dtype=int)

print('='*70)
print('FROG_REPLACEMENT - PER-EVENT DEEP ANALYSIS (strict60)')
print('='*70)

for evt in ['E001', 'E013']:
    evt_data = frog[frog['matched_event_id']==evt]
    evt_keys_set = set(evt_data['_key']) & frog_keys
    evt_idx = np.array([key2idx[k] for k in evt_keys_set], dtype=int)
    evt_pass = sorted(evt_data['pass_id'].unique())
    positions = sorted(evt_data['center_pos'].round(0).unique())
    dates = sorted(evt_data['maintenance_date'].dropna().unique())

    p_mean = X[evt_idx].mean(axis=0)
    n_mean = X[global_neg].mean(axis=0)
    p_std = X[evt_idx].std(axis=0); n_std = X[global_neg].std(axis=0)
    effect = np.abs(p_mean - n_mean) / (np.sqrt((p_std**2+n_std**2)/2) + 1e-8)
    top15 = np.argsort(effect)[-15:][::-1]

    print(f'\n--- {evt} ---')
    print(f'  Windows: {len(evt_idx)}, Pass: {evt_pass}, Date: {dates}')
    print(f'  Positions: [{positions[0]:.0f}-{positions[-1]:.0f}], span={positions[-1]-positions[0]:.0f}m')
    print(f'  Effect>1.0: {(effect>1).sum()}/600, max={effect.max():.2f}')
    print(f'  Top10 features:')
    for i in top15[:10]:
        axis_tag = 'Z' if 'z_' in ALL_FEAT[i] else ('Y' if 'y_' in ALL_FEAT[i] else 'X')
        print(f'    [{axis_tag}] {ALL_FEAT[i]:<35} effect={effect[i]:.2f}')

    for axis in ['z','y','x']:
        ax_idx = [i for i,n in enumerate(ALL_FEAT) if f'{axis}_' in n]
        n_big = (effect[ax_idx]>1.0).sum()
        top3 = np.argsort(effect[ax_idx])[-3:][::-1]
        names = [f'{ALL_FEAT[ax_idx[i]]}({effect[ax_idx[i]]:.1f})' for i in top3]
        print(f'  {axis}-axis: {n_big}/200 >1.0, top: {", ".join(names)}')

# Cross-event consistency
print(f'\n{"="*70}')
print('CROSS-EVENT CONSISTENCY')
print(f'{"="*70}')

e001_keys_v = set(frog[frog['matched_event_id']=='E001']['_key']) & frog_keys
e013_keys_v = set(frog[frog['matched_event_id']=='E013']['_key']) & frog_keys
e001_idx = np.array([key2idx[k] for k in e001_keys_v], dtype=int)
e013_idx = np.array([key2idx[k] for k in e013_keys_v], dtype=int)

e001_eff = np.abs(X[e001_idx].mean(0) - X[global_neg].mean(0)) / \
           (np.sqrt((X[e001_idx].std(0)**2 + X[global_neg].std(0)**2)/2) + 1e-8)
e013_eff = np.abs(X[e013_idx].mean(0) - X[global_neg].mean(0)) / \
           (np.sqrt((X[e013_idx].std(0)**2 + X[global_neg].std(0)**2)/2) + 1e-8)

r = np.corrcoef(e001_eff, e013_eff)[0,1]
print(f'Effect correlation E001 vs E013: r={r:.3f}')

both_strong = (e001_eff > 0.8) & (e013_eff > 0.8)
print(f'Features strong (>0.8) in BOTH: {both_strong.sum()}/600')
if both_strong.sum() > 0:
    shared = np.argsort(e001_eff + e013_eff)[-8:][::-1]
    for i in shared:
        if both_strong[i]:
            print(f'  {ALL_FEAT[i]:<35} E001={e001_eff[i]:.1f} E013={e013_eff[i]:.1f}')

e001_only = (e001_eff > 1.0) & (e013_eff < 0.5)
print(f'Features strong in E001 only (>1.0 vs <0.5): {e001_only.sum()}/600')
if e001_only.sum() > 0:
    for i in np.argsort(e001_eff)[-5:][::-1]:
        if e001_only[i]:
            print(f'  {ALL_FEAT[i]:<35} E001={e001_eff[i]:.1f} E013={e013_eff[i]:.1f}')

e013_only = (e013_eff > 1.0) & (e001_eff < 0.5)
print(f'Features strong in E013 only (>1.0 vs <0.5): {e013_only.sum()}/600')
if e013_only.sum() > 0:
    for i in np.argsort(e013_eff)[-5:][::-1]:
        if e013_only[i]:
            print(f'  {ALL_FEAT[i]:<35} E001={e001_eff[i]:.1f} E013={e013_eff[i]:.1f}')

# Cross-event generalization
print(f'\n{"="*70}')
print('CROSS-EVENT GENERALIZATION')
print(f'{"="*70}')

for train_evt, test_evt in [('E001','E013'), ('E013','E001')]:
    train_keys = set(frog[frog['matched_event_id']==train_evt]['_key']) & frog_keys
    test_keys = set(frog[frog['matched_event_id']==test_evt]['_key']) & frog_keys
    train_pass = list(set(frog[frog['matched_event_id']==train_evt]['pass_id']))
    test_pass = list(set(frog[frog['matched_event_id']==test_evt]['pass_id']))

    train_neg = set()
    for p in train_pass:
        train_neg |= (set(meta[meta['pass_id']==p]['_key']) - all_fault_keys)
    test_neg = set()
    for p in test_pass:
        test_neg |= (set(meta[meta['pass_id']==p]['_key']) - all_fault_keys)

    # Exclude test event from training positives
    train_idx_list = list(train_keys) + list(train_neg & set(key2idx.keys()))
    test_idx_list = list(test_keys) + list(test_neg & set(key2idx.keys()))
    train_idx = np.array([key2idx[k] for k in train_idx_list], dtype=int)
    test_idx = np.array([key2idx[k] for k in test_idx_list], dtype=int)

    X_tr = X[train_idx]; y_tr = np.array([1]*len(train_keys) + [0]*(len(train_idx)-len(train_keys)))
    X_te = X[test_idx]; y_te = np.array([1]*len(test_keys) + [0]*(len(test_idx)-len(test_keys)))

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr); X_te_s = scaler.transform(X_te)

    rf = RandomForestClassifier(n_estimators=500, max_depth=8, min_samples_leaf=3,
                                 class_weight='balanced', random_state=42, n_jobs=-1)
    rf.fit(X_tr_s, y_tr)
    pred = rf.predict_proba(X_te_s)[:, 1]
    pr = average_precision_score(y_te, pred)
    roc = roc_auc_score(y_te, pred)
    print(f'Train {train_evt} (n={len(train_idx)}) -> Test {test_evt} (n={len(test_idx)}): PR-AUC={pr:.4f} ROC-AUC={roc:.4f}')

print('\nDone.')
