"""
Cross-Region Generalization: R5 ↔ R8 tamping detection.
Train on one region, test on the other.
"""
import sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
import xgboost as xgb

warnings.filterwarnings('ignore')
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT = Path("d:/RAILWAY")
R5_DIR = ROOT / "workspace/region5"
R8_DIR = ROOT / "workspace/region8"

print("=" * 80)
print("CROSS-REGION GENERALIZATION: Region 5 ↔ Region 8")
print("=" * 80)

# ── Load R5 data ──
print("\nLoading Region 5...")
r5_features = pd.read_parquet(R5_DIR / "data_processed/features_region5_cochlear_v3.parquet")
r5_labels = pd.read_csv(R5_DIR / "data_processed/labels_strict60_region5.csv")
print(f"  Features: {r5_features.shape}")
print(f"  Labels: {len(r5_labels)}")

# ── Load R8 data ──
print("\nLoading Region 8...")
r8_features = pd.read_parquet(R8_DIR / "data_processed/features_region8_cochlear_v3.parquet")
r8_labels = pd.read_csv(R8_DIR / "data_processed/labels_strict60_region8.csv")
print(f"  Features: {r8_features.shape}")
print(f"  Labels: {len(r8_labels)}")

# ── Find common feature columns ──
r5_feat_cols = [c for c in r5_features.columns if c not in ('pass_id', 'center_pos', '_key')]
r8_feat_cols = [c for c in r8_features.columns if c not in ('pass_id', 'center_pos', '_key')]
common_cols = sorted(set(r5_feat_cols) & set(r8_feat_cols))
print(f"\n  R5 feature cols: {len(r5_feat_cols)}")
print(f"  R8 feature cols: {len(r8_feat_cols)}")
print(f"  Common cols: {len(common_cols)}")

# ── Build label arrays ──
def build_label_keys(features_df, labels_df, tamping_only=True):
    """Build positive/negative key sets matching eval_full_negatives.py logic."""
    df = features_df.copy()
    df['_key'] = (df['pass_id'] + '_' + df['center_pos'].round(1).astype(str))
    key2idx = {k: i for i, k in enumerate(df['_key'].values)}

    if tamping_only:
        tgt = labels_df[labels_df['maintenance_type'].str.contains('tamping', na=False)].copy()
    else:
        tgt = labels_df.copy()
    tgt['_key'] = tgt['pass_id'] + '_' + tgt['center_pos'].round(1).astype(str)
    pos_set = set(tgt['_key']) & set(key2idx.keys())

    pos_idx = np.array([key2idx[k] for k in pos_set], dtype=int)
    all_keys = list(df['_key'])
    neg_pool = [k for k in all_keys if k not in pos_set]
    neg_idx = np.array([key2idx[k] for k in neg_pool], dtype=int)

    all_idx = np.concatenate([pos_idx, neg_idx])
    y = np.array([1]*len(pos_idx) + [0]*len(neg_idx))
    return all_idx, y

r5_idx, r5_y = build_label_keys(r5_features, r5_labels)
r8_idx, r8_y = build_label_keys(r8_features, r8_labels)

print(f"\nRegion 5: {len(r5_idx)} samples, {r5_y.sum():.0f} pos ({r5_y.mean()*100:.1f}%)")
print(f"Region 8: {len(r8_idx)} samples, {r8_y.sum():.0f} pos ({r8_y.mean()*100:.1f}%)")

# ── Prepare raw data ──
r5_X_raw = r5_features[common_cols].values.astype(np.float32)[r5_idx]
r8_X_raw = r8_features[common_cols].values.astype(np.float32)[r8_idx]

# Replace inf/nan
r5_X_raw = np.nan_to_num(r5_X_raw, nan=0.0, posinf=0.0, neginf=0.0)
r8_X_raw = np.nan_to_num(r8_X_raw, nan=0.0, posinf=0.0, neginf=0.0)

r5_pass_arr = r5_features['pass_id'].values[r5_idx]
r8_pass_arr = r8_features['pass_id'].values[r8_idx]

N_COMP = 50

# ── Build classifier factory (scale_pos_weight computed per experiment) ──
def make_classifiers(train_y):
    """Return classifiers with scale_pos_weight set for training labels."""
    neg = (train_y == 0).sum()
    pos = max((train_y == 1).sum(), 1)
    return {
        'kNN': KNeighborsClassifier(n_neighbors=5),
        'LR': LogisticRegression(C=1.0, max_iter=2000),
        'XGBoost': xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=neg/pos,
            random_state=42, verbosity=0, n_jobs=1),
        'RF': RandomForestClassifier(
            n_estimators=200, max_depth=15, min_samples_leaf=4,
            class_weight='balanced', random_state=42, n_jobs=-1),
    }

# ═══════════════════════════════════════════════════════════════════
# Experiment 1: R5 → R8 (train on R5, test on R8)
# ═══════════════════════════════════════════════════════════════════
print(f"\n{'='*80}")
print("EXPERIMENT 1: R5 (train) → R8 (test)")
print(f"{'='*80}")

# Scale + PCA: fit on R5 (training)
scaler = StandardScaler()
r5_X_s = scaler.fit_transform(r5_X_raw)
r8_X_s = scaler.transform(r8_X_raw)
pca = PCA(n_components=N_COMP, random_state=42)
r5_X = pca.fit_transform(r5_X_s)
r8_X = pca.transform(r8_X_s)
print(f"After PCA: R5 train={r5_X.shape}, R8 test={r8_X.shape}")

for clf_name, clf in make_classifiers(r5_y).items():
    clf.fit(r5_X, r5_y)
    proba = clf.predict_proba(r8_X)[:, 1]
    pr = average_precision_score(r8_y, proba)
    roc = roc_auc_score(r8_y, proba)
    acc = ((proba >= 0.5) == r8_y).mean()
    print(f"  {clf_name:>10s}: PR-AUC={pr:.4f}, ROC-AUC={roc:.4f}, Acc={acc:.4f}")

# ═══════════════════════════════════════════════════════════════════
# Experiment 2: R8 → R5 (train on R8, test on R5)
# ═══════════════════════════════════════════════════════════════════
print(f"\n{'='*80}")
print("EXPERIMENT 2: R8 (train) → R5 (test)")
print(f"{'='*80}")

# Scale + PCA: fit on R8 (training)
scaler2 = StandardScaler()
r8_X_s2 = scaler2.fit_transform(r8_X_raw)
r5_X_s2 = scaler2.transform(r5_X_raw)
pca2 = PCA(n_components=N_COMP, random_state=42)
r8_X2 = pca2.fit_transform(r8_X_s2)
r5_X2 = pca2.transform(r5_X_s2)
print(f"After PCA: R8 train={r8_X2.shape}, R5 test={r5_X2.shape}")

for clf_name, clf in make_classifiers(r8_y).items():
    clf.fit(r8_X2, r8_y)
    proba = clf.predict_proba(r5_X2)[:, 1]
    pr = average_precision_score(r5_y, proba)
    roc = roc_auc_score(r5_y, proba)
    acc = ((proba >= 0.5) == r5_y).mean()
    print(f"  {clf_name:>10s}: PR-AUC={pr:.4f}, ROC-AUC={roc:.4f}, Acc={acc:.4f}")

# ═══════════════════════════════════════════════════════════════════
# Experiment 3: Within-region LOPO baselines (for reference)
# ═══════════════════════════════════════════════════════════════════
print(f"\n{'='*80}")
print("EXPERIMENT 3: Within-Region LOPO (reference baselines)")
print(f"{'='*80}")

def lopo_eval_per_region(X_raw, y, pass_arr, n_folds=50):
    """Run LOPO on a single region with proper scaling per fold."""
    pos_per_pass = {p: int(y[pass_arr==p].sum()) for p in np.unique(pass_arr)}
    fold_passes = sorted([p for p, c in pos_per_pass.items() if c >= 5],
                         key=lambda p: -pos_per_pass[p])[:n_folds]
    results = {}
    for clf_name in ['kNN', 'LR', 'XGBoost', 'RF']:
        scores = []
        for tp in fold_passes:
            te = pass_arr == tp; tr = ~te
            if te.sum() < 2 or y[tr].sum() < 1: continue
            try:
                scaler = StandardScaler()
                X_tr = scaler.fit_transform(X_raw[tr])
                X_te = scaler.transform(X_raw[te])
                pca = PCA(n_components=min(N_COMP, X_tr.shape[1]), random_state=42)
                X_tr_pca = pca.fit_transform(X_tr)
                X_te_pca = pca.transform(X_te)
                clfs = make_classifiers(y[tr])
                clf = clfs[clf_name]
                clf.fit(X_tr_pca, y[tr])
                proba = clf.predict_proba(X_te_pca)[:, 1]
                scores.append(average_precision_score(y[te], proba))
            except Exception:
                scores.append(np.nan)
        valid = [s for s in scores if not np.isnan(s)]
        results[clf_name] = (np.mean(valid), np.std(valid), len(valid))
    return results

print("\nR5 LOPO (within-region)...")
r5_lopo = lopo_eval_per_region(r5_X_raw, r5_y, r5_pass_arr)
for clf_name, (pr, std, n) in r5_lopo.items():
    print(f"  {clf_name:>10s}: PR-AUC={pr:.4f}±{std:.4f} (n={n})")

print("\nR8 LOPO (within-region)...")
r8_lopo = lopo_eval_per_region(r8_X_raw, r8_y, r8_pass_arr)
for clf_name, (pr, std, n) in r8_lopo.items():
    print(f"  {clf_name:>10s}: PR-AUC={pr:.4f}±{std:.4f} (n={n})")

print(f"\n{'='*80}")
print("CROSS-REGION EVALUATION COMPLETE")
print(f"{'='*80}")
