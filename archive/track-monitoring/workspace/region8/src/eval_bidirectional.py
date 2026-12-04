"""
Bidirectional cross-region evaluation with proper per-direction CORAL alignment.

Key fix: CORAL must align SOURCE to TARGET for each direction separately.
- R5→R8 eval: CORAL(R5→R8), train on aligned R5, test on R8
- R8→R5 eval: CORAL(R8→R5), train on aligned R8, test on R5

Also includes feature-level transferability analysis.
"""
import sys, warnings, time, os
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

def coral_align_matrix(source_arr, target_arr):
    """CORAL alignment: returns source aligned to target covariance."""
    X_s = source_arr.astype(np.float64)
    X_t = target_arr.astype(np.float64)
    mean_s = np.mean(X_s, axis=0, keepdims=True)
    mean_t = np.mean(X_t, axis=0, keepdims=True)
    X_s_c = X_s - mean_s
    X_t_c = X_t - mean_t
    cov_s = (X_s_c.T @ X_s_c) / (max(len(X_s_c), 1) - 1)
    cov_t = (X_t_c.T @ X_t_c) / (max(len(X_t_c), 1) - 1)
    reg = 1e-6 * np.eye(X_s.shape[1])
    eig_s, vec_s = np.linalg.eigh(cov_s + reg)
    eig_t, vec_t = np.linalg.eigh(cov_t + reg)
    sqrt_inv_s = vec_s @ np.diag(1.0 / np.sqrt(np.maximum(eig_s, 1e-10))) @ vec_s.T
    sqrt_t = vec_t @ np.diag(np.sqrt(np.maximum(eig_t, 1e-10))) @ vec_t.T
    return (X_s_c @ sqrt_inv_s @ sqrt_t + mean_t).astype(np.float32)


def eval_direction(train_X, train_y, test_X, test_y, name, n_comp=50):
    """Train on train_X, evaluate on test_X. Returns (pr_auc, roc_auc)."""
    n_comp = min(n_comp, train_X.shape[1], train_X.shape[0] - 2)
    # PCA on train
    sc = StandardScaler(); pc = PCA(n_components=n_comp, random_state=42)
    train_s = sc.fit_transform(train_X); test_s = sc.transform(test_X)
    train_p = pc.fit_transform(train_s); test_p = pc.transform(test_s)
    neg, pos = (train_y == 0).sum(), max((train_y == 1).sum(), 1)
    clf = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                            subsample=0.8, colsample_bytree=0.8,
                            scale_pos_weight=neg/pos, random_state=42, verbosity=0, n_jobs=1)
    clf.fit(train_p, train_y)
    proba = clf.predict_proba(test_p)[:, 1]
    return average_precision_score(test_y, proba), roc_auc_score(test_y, proba), clf


# ── Feature-level transferability ──
def feature_transferability(train_X, train_y, test_X, test_y, feat_names, top_k=30):
    """
    Per-feature transferability: train single-feature XGBoost,
    measure PR-AUC gap between train and test.
    """
    results = []
    for i, name in enumerate(feat_names):
        tr = train_X[:, i:i+1]; te = test_X[:, i:i+1]
        neg, pos = (train_y == 0).sum(), max((train_y == 1).sum(), 1)
        clf = xgb.XGBClassifier(n_estimators=50, max_depth=3, learning_rate=0.1,
                                scale_pos_weight=neg/pos, random_state=42, verbosity=0, n_jobs=1)
        clf.fit(tr, train_y)
        pr_train = average_precision_score(train_y, clf.predict_proba(tr)[:, 1])
        pr_test = average_precision_score(test_y, clf.predict_proba(te)[:, 1])
        gap = pr_train - pr_test
        results.append((name, pr_train, pr_test, gap))
    results.sort(key=lambda x: -x[3])  # Sort by gap (largest degradation)
    return results


# ── Load data ──
print("=" * 90)
print("BIDIRECTIONAL CROSS-REGION WITH PROPER CORAL ALIGNMENT")
print("=" * 90)

r5_labels = pd.read_csv(ROOT / "workspace/region5/data_processed/labels_strict60_region5.csv")
r8_labels = pd.read_csv(ROOT / "workspace/region8/data_processed/labels_strict60_region8.csv")

# Load RAW and MAD-normalized features
r5_raw = pd.read_parquet(ROOT / "workspace/region5/data_processed/features_region5_cochlear_v3.parquet")
r8_raw = pd.read_parquet(ROOT / "workspace/region8/data_processed/features_region8_cochlear_v3.parquet")
r5_mad = pd.read_parquet(ROOT / "workspace/region5/data_processed/features_region5_cochlear_v3_norm.parquet")
r8_mad = pd.read_parquet(ROOT / "workspace/region8/data_processed/features_region8_cochlear_v3_norm.parquet")

# Labels
r5_idx, r5_y = build_labels(r5_raw, r5_labels)
r8_idx, r8_y = build_labels(r8_raw, r8_labels)

common = sorted(set(get_feat_cols(r5_raw)) & set(get_feat_cols(r8_raw)))
print(f"Common features: {len(common)}")
print(f"R5: {len(r5_idx)} samples (pos={r5_y.sum()}), R8: {len(r8_idx)} samples (pos={r8_y.sum()})")

# Extract arrays
r5_raw_X = np.nan_to_num(r5_raw[common].values.astype(np.float32)[r5_idx], nan=0.0, posinf=0.0, neginf=0.0)
r8_raw_X = np.nan_to_num(r8_raw[common].values.astype(np.float32)[r8_idx], nan=0.0, posinf=0.0, neginf=0.0)
r5_mad_X = np.nan_to_num(r5_mad[common].values.astype(np.float32)[r5_idx], nan=0.0, posinf=0.0, neginf=0.0)
r8_mad_X = np.nan_to_num(r8_mad[common].values.astype(np.float32)[r8_idx], nan=0.0, posinf=0.0, neginf=0.0)

# ── 1. Raw baseline ──
print("\n" + "=" * 90)
print("[1] RAW FEATURES (baseline)")
print("-" * 90)
pr58_raw, roc58_raw, _ = eval_direction(r5_raw_X, r5_y, r8_raw_X, r8_y, "R5→R8 RAW")
pr85_raw, roc85_raw, _ = eval_direction(r8_raw_X, r8_y, r5_raw_X, r5_y, "R8→R5 RAW")
print(f"  R5→R8: PR={pr58_raw:.4f}, ROC={roc58_raw:.4f}")
print(f"  R8→R5: PR={pr85_raw:.4f}, ROC={roc85_raw:.4f}")

# ── 2. MAD-only ──
print("\n[2] MAD-ONLY (per-location normalization)")
print("-" * 90)
pr58_mad, roc58_mad, _ = eval_direction(r5_mad_X, r5_y, r8_mad_X, r8_y, "R5→R8 MAD")
pr85_mad, roc85_mad, _ = eval_direction(r8_mad_X, r8_y, r5_mad_X, r5_y, "R8→R5 MAD")
print(f"  R5→R8: PR={pr58_mad:.4f}, ROC={roc58_mad:.4f}")
print(f"  R8→R5: PR={pr85_mad:.4f}, ROC={roc85_mad:.4f}")

# ── 3. Bidirectional CORAL ──
print("\n[3] MAD + BIDIRECTIONAL CORAL")
print("-" * 90)
t0 = time.time()
# R5→R8 direction: align R5 to R8
r5_aligned_58 = coral_align_matrix(r5_mad_X, r8_mad_X)
# R8→R5 direction: align R8 to R5
r8_aligned_85 = coral_align_matrix(r8_mad_X, r5_mad_X)
print(f"  CORAL alignment: {time.time()-t0:.1f}s")

pr58_coral, roc58_coral, clf58 = eval_direction(r5_aligned_58, r5_y, r8_mad_X, r8_y, "R5→R8 CORAL")
pr85_coral, roc85_coral, clf85 = eval_direction(r8_aligned_85, r8_y, r5_mad_X, r5_y, "R8→R5 CORAL")
print(f"  R5→R8: PR={pr58_coral:.4f}, ROC={roc58_coral:.4f}")
print(f"  R8→R5: PR={pr85_coral:.4f}, ROC={roc85_coral:.4f}")

# ── 4. Feature transferability ──
print("\n" + "=" * 90)
print("[4] FEATURE TRANSFERABILITY ANALYSIS (MAD features)")
print("=" * 90)
print("Top 30 features with largest train→test PR-AUC drop:\n")

feat_gaps = feature_transferability(r5_mad_X, r5_y, r8_mad_X, r8_y, common, top_k=30)

# Parse feature names into groups
def classify_feat(name):
    """Classify feature by type."""
    if 'centroid' in name or 'spread' in name or 'skew' in name or 'kurt' in name or 'flatness' in name or 'slope' in name:
        return 'spectral_shape (频谱形状)'
    if 'corr_' in name:
        return 'inter_ch_corr (通道相关性)'
    if 'mod_' in name:
        return 'modulation (调制特征)'
    if 'b0_' in name or 'b1_' in name or 'b2_' in name or 'b3_' in name:
        return 'band_energy (频带能量)'
    if 'env_' in name:
        return 'ch_envelope (通道包络)'
    if 'ce_' in name or 'energy' in name or 'rms' in name or 'power' in name:
        return 'ch_energy (通道能量)'
    return 'other'

print(f"{'Feature':<40} {'Train PR':>9} {'Test PR':>9} {'Gap':>8} {'Type'}")
print("-" * 110)
for name, pr_tr, pr_te, gap in feat_gaps[:30]:
    ftype = classify_feat(name)
    print(f"{name:<40} {pr_tr:>9.4f} {pr_te:>9.4f} {gap:>8.4f}  {ftype}")

# Group-level summary
from collections import defaultdict
groups = defaultdict(list)
for name, pr_tr, pr_te, gap in feat_gaps:
    groups[classify_feat(name)].append(gap)

print(f"\n{'─'*80}")
print("Feature group transferability summary (mean gap):")
for gtype, gaps in sorted(groups.items(), key=lambda x: -np.mean(x[1])):
    print(f"  {gtype:<50}: mean_gap={np.mean(gaps):.4f}, n={len(gaps)}")

# ── Summary table ──
print("\n" + "=" * 90)
print("SUMMARY: BIDIRECTIONAL COMPARISON")
print("=" * 90)
print(f"{'Method':<30} {'R5→R8 PR':>10} {'R5→R8 ROC':>10} {'R8→R5 PR':>10} {'R8→R5 ROC':>10} {'Mean PR':>10}")
print("-" * 90)
results = [
    ("Raw", pr58_raw, roc58_raw, pr85_raw, roc85_raw),
    ("MAD", pr58_mad, roc58_mad, pr85_mad, roc85_mad),
    ("MAD + Bidirectional CORAL", pr58_coral, roc58_coral, pr85_coral, roc85_coral),
]
for name, p58, r58, p85, r85 in results:
    print(f"{name:<30} {p58:>10.4f} {r58:>10.4f} {p85:>10.4f} {r85:>10.4f} {(p58+p85)/2:>10.4f}")

print(f"\nWithin-Region Reference:")
print(f"  R5 LOPO: PR-AUC = 0.9278")
print(f"  R8 LOPO: PR-AUC = 0.7809")
print(f"\nCross/Within ratio:")
print(f"  R5→R8 (best={max(pr58_coral, pr58_mad):.4f}) / R8 LOPO = {max(pr58_coral, pr58_mad)/0.7809:.1%}")
print(f"  R8→R5 (best={max(pr85_coral, pr85_mad):.4f}) / R5 LOPO = {max(pr85_coral, pr85_mad)/0.9278:.1%}")

# ── Save CORAL-aligned features ──
print("\n[Saving bidirectional CORAL-aligned features...]")
# R5 aligned to R8
r5_full_mad = pd.read_parquet(ROOT / "workspace/region5/data_processed/features_region5_cochlear_v3_norm.parquet")
feat_mask_r5 = [c in common for c in r5_full_mad.columns if c in common]
# We only aligned the label-matched subset, create full alignment
r5_full_aligned = r5_full_mad.copy()
r5_all_feat = np.nan_to_num(r5_full_mad[common].values.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
r8_all_feat = np.nan_to_num(r8_mad[common].values.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
r5_aligned_full = coral_align_matrix(r5_all_feat, r8_all_feat)
r5_full_aligned[common] = r5_aligned_full
out = ROOT / "workspace/region5/data_processed/features_region5_cochlear_v3_norm_coral_bi.parquet"
r5_full_aligned.to_parquet(out, index=False)

# R8 aligned to R5
r8_full_mad = pd.read_parquet(ROOT / "workspace/region8/data_processed/features_region8_cochlear_v3_norm.parquet")
r5_mad_all = np.nan_to_num(r5_mad[common].values.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
r8_mad_all = np.nan_to_num(r8_full_mad[common].values.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
r8_full_aligned = r8_full_mad.copy()
r8_aligned_full = coral_align_matrix(r8_mad_all, r5_mad_all)
r8_full_aligned[common] = r8_aligned_full
out = ROOT / "workspace/region8/data_processed/features_region8_cochlear_v3_norm_coral_bi.parquet"
r8_full_aligned.to_parquet(out, index=False)
print("  Done.")
