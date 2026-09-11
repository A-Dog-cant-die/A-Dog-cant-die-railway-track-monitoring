"""
Quick evaluation of v2 normalization (robust clipping + bidirectional CORAL).
"""
import sys, warnings, time, os
warnings.filterwarnings('ignore')
os.environ['PYTHONIOENCODING'] = 'utf-8'
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score
import xgboost as xgb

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

def eval_pair(train_df, test_df, train_labels, test_labels, n_comp=50):
    train_idx, train_y = build_labels(train_df, train_labels)
    test_idx, test_y = build_labels(test_df, test_labels)
    common = sorted(set(get_feat_cols(train_df)) & set(get_feat_cols(test_df)))
    n_comp = min(n_comp, len(common))

    train_X = np.nan_to_num(train_df[common].values.astype(np.float32)[train_idx], nan=0.0, posinf=0.0, neginf=0.0)
    test_X = np.nan_to_num(test_df[common].values.astype(np.float32)[test_idx], nan=0.0, posinf=0.0, neginf=0.0)
    train_X = np.clip(train_X, -50, 50); test_X = np.clip(test_X, -50, 50)

    sc = StandardScaler(); pc = PCA(n_components=n_comp, random_state=42)
    tr_s = sc.fit_transform(train_X); te_s = sc.transform(test_X)
    tr_p = pc.fit_transform(tr_s); te_p = pc.transform(te_s)

    neg, pos = (train_y==0).sum(), max((train_y==1).sum(), 1)
    clf = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                            subsample=0.8, colsample_bytree=0.8,
                            scale_pos_weight=neg/pos, random_state=42, verbosity=0, n_jobs=1)
    clf.fit(tr_p, train_y)
    proba = clf.predict_proba(te_p)[:, 1]
    return average_precision_score(test_y, proba), roc_auc_score(test_y, proba)

# Load
r5_labels = pd.read_csv(ROOT / "workspace/region5/data_processed/labels_strict60_region5.csv")
r8_labels = pd.read_csv(ROOT / "workspace/region8/data_processed/labels_strict60_region8.csv")

# Configs to test
configs = {
    'Raw': (
        ROOT/'workspace/region5/data_processed/features_region5_cochlear_v3.parquet',
        ROOT/'workspace/region8/data_processed/features_region8_cochlear_v3.parquet'
    ),
    'MAD v2 (robust)': (
        ROOT/'workspace/region5/data_processed/features_region5_cochlear_v3_norm_v2.parquet',
        ROOT/'workspace/region8/data_processed/features_region8_cochlear_v3_norm_v2.parquet'
    ),
    'MAD v2 + CORAL R5->R8': (
        ROOT/'workspace/region5/data_processed/features_region5_cochlear_v3_norm_v2_coral58.parquet',
        ROOT/'workspace/region8/data_processed/features_region8_cochlear_v3_norm_v2.parquet'
    ),
    'MAD v2 + CORAL R8->R5': (
        ROOT/'workspace/region5/data_processed/features_region5_cochlear_v3_norm_v2.parquet',
        ROOT/'workspace/region8/data_processed/features_region8_cochlear_v3_norm_v2_coral85.parquet'
    ),
}

print("=" * 80)
print("V2 NORMALIZATION EVALUATION (robust clipping + bidirectional CORAL)")
print("=" * 80)
print(f"{'Method':<30} {'R5->R8 PR':>10} {'R5->R8 ROC':>10} {'R8->R5 PR':>10} {'R8->R5 ROC':>10}")
print("-" * 80)

for name, (r5_path, r8_path) in configs.items():
    t0 = time.time()
    r5_f = pd.read_parquet(r5_path); r8_f = pd.read_parquet(r8_path)

    # R5->R8
    pr58, roc58 = eval_pair(r5_f, r8_f, r5_labels, r8_labels)
    # R8->R5
    pr85, roc85 = eval_pair(r8_f, r5_f, r8_labels, r5_labels)

    print(f"{name:<30} {pr58:>10.4f} {roc58:>10.4f} {pr85:>10.4f} {roc85:>10.4f}  ({time.time()-t0:.0f}s)")

print(f"\nReference: Within-region R5=0.9278, R8=0.7809")
