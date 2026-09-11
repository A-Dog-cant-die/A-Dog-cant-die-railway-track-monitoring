"""
Compare cross-region generalization across normalization methods.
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
    """Build y array matching features."""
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
            and df[c].dtype in ('float64', 'float32', 'int64', 'int32')]

def eval_cross_region(experiment_name, r5_path, r8_path, n_comp=50):
    """Run R5→R8 and R8→R5 with XGBoost."""
    r5_labels = pd.read_csv(ROOT / "workspace/region5/data_processed/labels_strict60_region5.csv")
    r8_labels = pd.read_csv(ROOT / "workspace/region8/data_processed/labels_strict60_region8.csv")

    r5_f = pd.read_parquet(r5_path)
    r8_f = pd.read_parquet(r8_path)

    r5_idx, r5_y = build_labels(r5_f, r5_labels)
    r8_idx, r8_y = build_labels(r8_f, r8_labels)

    common = sorted(set(get_feat_cols(r5_f)) & set(get_feat_cols(r8_f)))

    r5_X = np.nan_to_num(r5_f[common].values.astype(np.float32)[r5_idx], nan=0.0, posinf=0.0, neginf=0.0)
    r8_X = np.nan_to_num(r8_f[common].values.astype(np.float32)[r8_idx], nan=0.0, posinf=0.0, neginf=0.0)

    results = {}

    # R5 → R8
    scaler = StandardScaler(); pca = PCA(n_components=min(n_comp, len(common)), random_state=42)
    r5_X_s = scaler.fit_transform(r5_X); r8_X_s = scaler.transform(r8_X)
    r5_X_pca = pca.fit_transform(r5_X_s); r8_X_pca = pca.transform(r8_X_s)

    neg = (r5_y == 0).sum(); pos = max((r5_y == 1).sum(), 1)
    clf = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                            subsample=0.8, colsample_bytree=0.8,
                            scale_pos_weight=neg/pos, random_state=42, verbosity=0, n_jobs=1)
    clf.fit(r5_X_pca, r5_y)
    proba = clf.predict_proba(r8_X_pca)[:, 1]
    results['R5→R8'] = (average_precision_score(r8_y, proba), roc_auc_score(r8_y, proba))

    # R8 → R5
    scaler2 = StandardScaler(); pca2 = PCA(n_components=min(n_comp, len(common)), random_state=42)
    r8_X_s2 = scaler2.fit_transform(r8_X); r5_X_s2 = scaler2.transform(r5_X)
    r8_X_pca2 = pca2.fit_transform(r8_X_s2); r5_X_pca2 = pca2.transform(r5_X_s2)

    neg2 = (r8_y == 0).sum(); pos2 = max((r8_y == 1).sum(), 1)
    clf2 = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                             subsample=0.8, colsample_bytree=0.8,
                             scale_pos_weight=neg2/pos2, random_state=42, verbosity=0, n_jobs=1)
    clf2.fit(r8_X_pca2, r8_y)
    proba2 = clf2.predict_proba(r5_X_pca2)[:, 1]
    results['R8→R5'] = (average_precision_score(r5_y, proba2), roc_auc_score(r5_y, proba2))

    print(f"\n{'='*60}")
    print(f"  {experiment_name}")
    print(f"  Features: r5={r5_f.shape}, r8={r8_f.shape}, common={len(common)}")
    for direction, (pr, roc) in results.items():
        print(f"  {direction}: PR-AUC={pr:.4f}, ROC-AUC={roc:.4f}")

    return results

# ── Main ──
print("=" * 70)
print("CROSS-REGION: NORMALIZATION COMPARISON")
print("=" * 70)

configs = [
    ("Raw (baseline)",
     ROOT / "workspace/region5/data_processed/features_region5_cochlear_v3.parquet",
     ROOT / "workspace/region8/data_processed/features_region8_cochlear_v3.parquet"),
    ("Per-location MAD",
     ROOT / "workspace/region5/data_processed/features_region5_cochlear_v3_norm.parquet",
     ROOT / "workspace/region8/data_processed/features_region8_cochlear_v3_norm.parquet"),
    ("MAD + CORAL",
     ROOT / "workspace/region5/data_processed/features_region5_cochlear_v3_norm_coral.parquet",
     ROOT / "workspace/region8/data_processed/features_region8_cochlear_v3_norm.parquet"),
]

all_results = {}
for name, r5_path, r8_path in configs:
    t0 = time.time()
    all_results[name] = eval_cross_region(name, r5_path, r8_path)
    print(f"  Time: {time.time()-t0:.1f}s")

print(f"\n{'='*70}")
print("SUMMARY")
print(f"{'='*70}")
print(f"{'Method':<25} {'R5→R8 PR-AUC':>14} {'R5→R8 ROC':>12} {'R8→R5 PR-AUC':>14} {'R8→R5 ROC':>12}")
print("-"*80)
for name, res in all_results.items():
    r58_pr, r58_roc = res['R5→R8']
    r85_pr, r85_roc = res['R8→R5']
    print(f"{name:<25} {r58_pr:>14.4f} {r58_roc:>12.4f} {r85_pr:>14.4f} {r85_roc:>12.4f}")
