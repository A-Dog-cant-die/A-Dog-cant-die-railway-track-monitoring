"""
Full comparison: all normalization combinations for cross-region generalization.
"""
import sys, warnings, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score
import xgboost as xgb

warnings.filterwarnings('ignore')
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT = Path("d:/RAILWAY")

def build_labels(features_df, labels_df):
    df = features_df.copy()
    df['_key'] = (df['pass_id'] + '_' + df['center_pos'].round(1).astype(str))
    key2idx = {k: i for i, k in enumerate(df['_key'].values)}
    tgt = labels_df[labels_df['maintenance_type'].str.contains('tamping', na=False)].copy()
    tgt['_key'] = tgt['pass_id'] + '_' + tgt['center_pos'].round(1).astype(str)
    pos_set = set(tgt['_key']) & set(key2idx.keys())
    pos_idx = np.array([key2idx[k] for k in pos_set], dtype=int)
    all_keys = list(df['_key'])
    neg_pool = [k for k in all_keys if k not in pos_set]
    neg_idx = np.array([key2idx[k] for k in neg_pool], dtype=int)
    all_idx = np.concatenate([pos_idx, neg_idx])
    y = np.array([1]*len(pos_idx) + [0]*len(neg_idx))
    return all_idx, y

def get_feat_cols(df):
    return [c for c in df.columns
            if c not in ('pass_id', 'center_pos', '_key', 'date_str', 'direction')
            and df[c].dtype in ('float64', 'float32')]

def eval_both_directions(r5_path, r8_path, n_comp=50):
    r5_labels = pd.read_csv(ROOT / "workspace/region5/data_processed/labels_strict60_region5.csv")
    r8_labels = pd.read_csv(ROOT / "workspace/region8/data_processed/labels_strict60_region8.csv")
    r5_f = pd.read_parquet(r5_path); r8_f = pd.read_parquet(r8_path)

    r5_idx, r5_y = build_labels(r5_f, r5_labels)
    r8_idx, r8_y = build_labels(r8_f, r8_labels)

    common = sorted(set(get_feat_cols(r5_f)) & set(get_feat_cols(r8_f)))
    n_comp = min(n_comp, len(common))

    r5_X = np.nan_to_num(r5_f[common].values.astype(np.float32)[r5_idx], nan=0.0, posinf=0.0, neginf=0.0)
    r8_X = np.nan_to_num(r8_f[common].values.astype(np.float32)[r8_idx], nan=0.0, posinf=0.0, neginf=0.0)

    results = {}

    # R5→R8
    sc = StandardScaler(); pc = PCA(n_components=n_comp, random_state=42)
    r5s = sc.fit_transform(r5_X); r8s = sc.transform(r8_X)
    r5p = pc.fit_transform(r5s); r8p = pc.transform(r8s)
    neg, pos = (r5_y==0).sum(), max((r5_y==1).sum(),1)
    clf = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                            subsample=0.8, colsample_bytree=0.8,
                            scale_pos_weight=neg/pos, random_state=42, verbosity=0, n_jobs=1)
    clf.fit(r5p, r5_y)
    proba = clf.predict_proba(r8p)[:,1]
    results['R5→R8'] = (average_precision_score(r8_y, proba), roc_auc_score(r8_y, proba))

    # R8→R5
    sc2 = StandardScaler(); pc2 = PCA(n_components=n_comp, random_state=42)
    r8s2 = sc2.fit_transform(r8_X); r5s2 = sc2.transform(r5_X)
    r8p2 = pc2.fit_transform(r8s2); r5p2 = pc2.transform(r5s2)
    neg2, pos2 = (r8_y==0).sum(), max((r8_y==1).sum(),1)
    clf2 = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                             subsample=0.8, colsample_bytree=0.8,
                             scale_pos_weight=neg2/pos2, random_state=42, verbosity=0, n_jobs=1)
    clf2.fit(r8p2, r8_y)
    proba2 = clf2.predict_proba(r5p2)[:,1]
    results['R8→R5'] = (average_precision_score(r5_y, proba2), roc_auc_score(r5_y, proba2))

    return results, len(common)

# ── Configs ──
BASE = ROOT / "workspace"
configs = [
    ("Raw",                    BASE/"region5/data_processed/features_region5_cochlear_v3.parquet",
                               BASE/"region8/data_processed/features_region8_cochlear_v3.parquet"),
    ("+Speed",                 BASE/"region5/data_processed/features_region5_cochlear_v3_spd.parquet",
                               BASE/"region8/data_processed/features_region8_cochlear_v3_spd.parquet"),
    ("+MAD",                   BASE/"region5/data_processed/features_region5_cochlear_v3_norm.parquet",
                               BASE/"region8/data_processed/features_region8_cochlear_v3_norm.parquet"),
    ("+MAD+CORAL",             BASE/"region5/data_processed/features_region5_cochlear_v3_norm_coral.parquet",
                               BASE/"region8/data_processed/features_region8_cochlear_v3_norm.parquet"),
    ("+Speed+MAD",             BASE/"region5/data_processed/features_region5_cochlear_v3_spd_norm.parquet",
                               BASE/"region8/data_processed/features_region8_cochlear_v3_spd_norm.parquet"),
    ("+Speed+MAD+CORAL",       BASE/"region5/data_processed/features_region5_cochlear_v3_spd_norm_coral.parquet",
                               BASE/"region8/data_processed/features_region8_cochlear_v3_spd_norm.parquet"),
]

print("=" * 85)
print("CROSS-REGION: ALL NORMALIZATION COMBINATIONS (XGBoost + PCA50)")
print("=" * 85)
print(f"{'Method':<22} {'Common':>7} {'R5→R8 PR':>10} {'R5→R8 ROC':>10} {'R8→R5 PR':>10} {'R8→R5 ROC':>10} {'Mean PR':>10}")
print("-" * 85)

all_results = {}
for name, r5p, r8p in configs:
    t0 = time.time()
    res, n_com = eval_both_directions(r5p, r8p)
    elapsed = time.time() - t0
    mean_pr = (res['R5→R8'][0] + res['R8→R5'][0]) / 2
    all_results[name] = res
    print(f"{name:<22} {n_com:>7} {res['R5→R8'][0]:>10.4f} {res['R5→R8'][1]:>10.4f} "
          f"{res['R8→R5'][0]:>10.4f} {res['R8→R5'][1]:>10.4f} {mean_pr:>10.4f}  ({elapsed:.0f}s)")

# Within-region reference
print(f"\n{'='*85}")
print("REFERENCE: Within-Region LOPO (XGBoost, PCA50)")
print(f"  R5 LOPO: PR-AUC = 0.9278 ± 0.0783")
print(f"  R8 LOPO: PR-AUC = 0.7809 ± 0.1783")
