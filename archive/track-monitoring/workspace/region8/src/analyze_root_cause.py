"""
Root cause analysis: WHY does cross-region generalization fail?
Specifically: why R8→R5 (0.32) >> R5→R8 (0.11)?

Hypotheses tested:
1. Feature variance asymmetry (one region has much larger variance)
2. Per-feature discriminability mismatch (different features matter in each region)
3. PCA subspace alignment (principal angles between region subspaces)
4. Label structure asymmetry (spatial concentration of tamping events)
5. Feature-label correlation sign flip (same feature means opposite things)
6. Sample size effect (more data → better generalization?)
"""
import sys, warnings, os
warnings.filterwarnings('ignore')

# Fix encoding issues on Windows
os.environ['PYTHONIOENCODING'] = 'utf-8'
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
import xgboost as xgb

ROOT = Path('d:/RAILWAY')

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

print("Loading data...")
r5_labels = pd.read_csv(ROOT / 'workspace/region5/data_processed/labels_strict60_region5.csv')
r8_labels = pd.read_csv(ROOT / 'workspace/region8/data_processed/labels_strict60_region8.csv')

# Use MAD-normalized features for this analysis
r5_f = pd.read_parquet(ROOT / 'workspace/region5/data_processed/features_region5_cochlear_v3_norm.parquet')
r8_f = pd.read_parquet(ROOT / 'workspace/region8/data_processed/features_region8_cochlear_v3_norm.parquet')

r5_idx, r5_y = build_labels(r5_f, r5_labels)
r8_idx, r8_y = build_labels(r8_f, r8_labels)

common = sorted(set(get_feat_cols(r5_f)) & set(get_feat_cols(r8_f)))
print(f'Common features: {len(common)}')

r5_X = np.nan_to_num(r5_f[common].values.astype(np.float32)[r5_idx], nan=0.0, posinf=0.0, neginf=0.0)
r8_X = np.nan_to_num(r8_f[common].values.astype(np.float32)[r8_idx], nan=0.0, posinf=0.0, neginf=0.0)

print(f'R5: {r5_X.shape}, pos={r5_y.sum()}, neg={(r5_y==0).sum()}, prevalence={r5_y.sum()/len(r5_y):.4f}')
print(f'R8: {r8_X.shape}, pos={r8_y.sum()}, neg={(r8_y==0).sum()}, prevalence={r8_y.sum()/len(r8_y):.4f}')

# ═══════════════════════════════════════════════════
# ROOT CAUSE 1: Feature variance comparison
# ═══════════════════════════════════════════════════
print('\n' + '='*70)
print('ROOT CAUSE 1: Feature variance per region')
print('='*70)
r5_var = np.var(r5_X, axis=0)
r8_var = np.var(r8_X, axis=0)
var_ratio = r5_var / (r8_var + 1e-10)
print(f'R5 mean var: {np.mean(r5_var):.4f}  (MAD-normalized, should be ~1)')
print(f'R8 mean var: {np.mean(r8_var):.4f}  (MAD-normalized, should be ~1)')
print(f'Var ratio R5/R8: median={np.median(var_ratio):.2f}, mean={np.mean(var_ratio):.2f}')
print(f'Features with R5_var > 2*R8_var: {np.sum(var_ratio > 2)}/{len(var_ratio)} ({100*np.sum(var_ratio > 2)/len(var_ratio):.1f}%)')
print(f'Features with R8_var > 2*R5_var: {np.sum(var_ratio < 0.5)}/{len(var_ratio)} ({100*np.sum(var_ratio < 0.5)/len(var_ratio):.1f}%)')

# ═══════════════════════════════════════════════════
# ROOT CAUSE 2: Within-region per-feature AUC
# ═══════════════════════════════════════════════════
print('\n' + '='*70)
print('ROOT CAUSE 2: Per-feature discriminability match')
print('='*70)

# Sample subset for speed (846 features x many samples is slow)
np.random.seed(42)
sample_n = min(5000, min(len(r5_X), len(r8_X)))
r5_sample_idx = np.random.choice(len(r5_X), sample_n, replace=False)
r8_sample_idx = np.random.choice(len(r8_X), sample_n, replace=False)

def feat_auc_batch(X, y, feat_names):
    scores = []
    for i in range(min(len(feat_names), X.shape[1])):
        neg, pos = (y==0).sum(), max((y==1).sum(), 1)
        clf = xgb.XGBClassifier(n_estimators=50, max_depth=3, learning_rate=0.1,
                                scale_pos_weight=neg/pos, random_state=42, verbosity=0, n_jobs=1)
        clf.fit(X[:, i:i+1], y)
        try:
            auc = roc_auc_score(y, clf.predict_proba(X[:, i:i+1])[:, 1])
        except:
            auc = 0.5
        scores.append((feat_names[i], auc))
    scores.sort(key=lambda x: -x[1])
    return scores

print(f'Computing per-feature AUC on {sample_n} samples...')
r5_disc = feat_auc_batch(r5_X[r5_sample_idx], r5_y[r5_sample_idx], common)
r8_disc = feat_auc_batch(r8_X[r8_sample_idx], r8_y[r8_sample_idx], common)

r5_disc_d = dict(r5_disc)
r8_disc_d = dict(r8_disc)

# Correlation between per-feature discriminability in R5 vs R8
r5_vals = np.array([r5_disc_d.get(c, 0.5) for c in common])
r8_vals = np.array([r8_disc_d.get(c, 0.5) for c in common])
corr_disc = np.corrcoef(r5_vals, r8_vals)[0, 1]
print(f'Per-feature AUC correlation R5 vs R8: r={corr_disc:.4f}')
print(f'R5 mean per-feature AUC: {np.mean(r5_vals):.4f}')
print(f'R8 mean per-feature AUC: {np.mean(r8_vals):.4f}')

# Top features
print(f'\nTop-10 R5 features (single-feature AUC):')
for c, a in r5_disc[:10]:
    print(f'  {c:<50} AUC={a:.4f}')
print(f'\nTop-10 R8 features (single-feature AUC):')
for c, a in r8_disc[:10]:
    print(f'  {c:<50} AUC={a:.4f}')

overlap_30 = set([c for c, _ in r5_disc[:30]]) & set([c for c, _ in r8_disc[:30]])
print(f'\nOverlap in top-30: {len(overlap_30)}/30')

# ═══════════════════════════════════════════════════
# ROOT CAUSE 3: PCA subspace principal angles
# ═══════════════════════════════════════════════════
print('\n' + '='*70)
print('ROOT CAUSE 3: PCA subspace alignment (principal angles)')
print('='*70)
sc = StandardScaler()
r5_s = sc.fit_transform(r5_X); r8_s = sc.fit_transform(r8_X)
n_pca = min(50, min(r5_s.shape) - 2)
pc = PCA(n_components=n_pca, random_state=42)
r5_p = pc.fit_transform(r5_s); r8_p = pc.transform(r8_s)

# Principal angles
r5_p_c = r5_p - np.mean(r5_p, axis=0); r8_p_c = r8_p - np.mean(r8_p, axis=0)
cross = r5_p_c.T @ r8_p_c / (max(len(r5_p_c), 1) - 1)

# Normalize to get canonical correlations
U, S, Vt = np.linalg.svd(cross, full_matrices=False)
# S values are singular values of cross-covariance
# For normalized data, these approximate canonical correlations
principal_angles_deg = np.arccos(np.clip(S, 0, 1)) * 180 / np.pi
print(f'PCA dimensions: {n_pca}')
print(f'First 10 principal angles (degrees, 0=aligned):')
for i in range(min(10, len(principal_angles_deg))):
    print(f'  PC{i+1}: {principal_angles_deg[i]:.1f} deg')
print(f'Mean principal angle: {np.mean(principal_angles_deg):.1f} deg')
print(f'Min (best aligned): {np.min(principal_angles_deg):.1f} deg')
print(f'Max (worst aligned): {np.max(principal_angles_deg):.1f} deg')

# Explained variance check
r5_ev = pc.explained_variance_ratio_
print(f'\nR5 PCA top-10 explained variance: {np.sum(r5_ev[:10]):.1%}')

# ═══════════════════════════════════════════════════
# ROOT CAUSE 4: Label spatial structure
# ═══════════════════════════════════════════════════
print('\n' + '='*70)
print('ROOT CAUSE 4: Label spatial distribution')
print('='*70)
r5_f_sub = r5_f.iloc[r5_idx].copy()
r5_f_sub['y'] = r5_y
# Bin every 10m
r5_f_sub['pos_bin'] = np.round(r5_f_sub['center_pos'] / 10) * 10
r5_pos_rate = r5_f_sub.groupby('pos_bin')['y'].agg(['mean', 'count'])
r5_pos_rate = r5_pos_rate[r5_pos_rate['count'] >= 5]  # min 5 samples per bin

r8_f_sub = r8_f.iloc[r8_idx].copy()
r8_f_sub['y'] = r8_y
r8_f_sub['pos_bin'] = np.round(r8_f_sub['center_pos'] / 10) * 10
r8_pos_rate = r8_f_sub.groupby('pos_bin')['y'].agg(['mean', 'count'])
r8_pos_rate = r8_pos_rate[r8_pos_rate['count'] >= 5]

print(f'R5: {len(r5_pos_rate)} populated bins (>=5 samples)')
print(f'  Tamping bins (>0 rate): {np.sum(r5_pos_rate["mean"] > 0)}')
print(f'  Max pos rate: {r5_pos_rate["mean"].max():.3f}')
print(f'  Mean pos rate (in positive bins): {r5_pos_rate[r5_pos_rate["mean"]>0]["mean"].mean():.3f}')
print(f'R8: {len(r8_pos_rate)} populated bins (>=5 samples)')
print(f'  Tamping bins (>0 rate): {np.sum(r8_pos_rate["mean"] > 0)}')
print(f'  Max pos rate: {r8_pos_rate["mean"].max():.3f}')
print(f'  Mean pos rate (in positive bins): {r8_pos_rate[r8_pos_rate["mean"]>0]["mean"].mean():.3f}')

# ═══════════════════════════════════════════════════
# ROOT CAUSE 5: Feature-label correlation sign flip
# ═══════════════════════════════════════════════════
print('\n' + '='*70)
print('ROOT CAUSE 5: Feature-label correlation consistency')
print('='*70)
n_feat_check = min(200, len(common))
r5_corr = np.array([np.corrcoef(r5_X[:, i], r5_y.astype(float))[0, 1] for i in range(n_feat_check)])
r8_corr = np.array([np.corrcoef(r8_X[:, i], r8_y.astype(float))[0, 1] for i in range(n_feat_check)])

same_sign = np.sum(r5_corr * r8_corr > 0)
diff_sign = np.sum(r5_corr * r8_corr < 0)
zero_r5 = np.sum(np.abs(r5_corr) < 1e-8)
zero_r8 = np.sum(np.abs(r8_corr) < 1e-8)
print(f'First {n_feat_check} features:')
print(f'  Same sign: {same_sign} ({same_sign/n_feat_check:.1%})')
print(f'  Opposite sign: {diff_sign} ({diff_sign/n_feat_check:.1%})')
print(f'  R5 near-zero: {zero_r5}, R8 near-zero: {zero_r8}')
print(f'  R5 mean |corr|: {np.mean(np.abs(r5_corr)):.4f}')
print(f'  R8 mean |corr|: {np.mean(np.abs(r8_corr)):.4f}')
print(f'  Correlation of correlations: r={np.corrcoef(r5_corr, r8_corr)[0,1]:.4f}')

# ═══════════════════════════════════════════════════
# ROOT CAUSE 6: Sample size effect
# ═══════════════════════════════════════════════════
print('\n' + '='*70)
print('ROOT CAUSE 6: Sample size effect')
print('='*70)
print(f'R5 training samples: {len(r5_X)} (passes={r5_f["pass_id"].nunique()})')
print(f'R8 training samples: {len(r8_X)} (passes={r8_f["pass_id"].nunique()})')
print(f'R5 positive samples: {r5_y.sum()}')
print(f'R8 positive samples: {r8_y.sum()}')

# Test: subsample R5 to match R8 size, measure R5→R8 performance
from sklearn.metrics import average_precision_score

def quick_eval(train_X, train_y, test_X, test_y, n_comp=30):
    n_comp = min(n_comp, train_X.shape[1], train_X.shape[0]-2)
    sc = StandardScaler(); pc = PCA(n_components=n_comp, random_state=42)
    tr_s = sc.fit_transform(train_X); te_s = sc.transform(test_X)
    tr_p = pc.fit_transform(tr_s); te_p = pc.transform(te_s)
    neg, pos = (train_y==0).sum(), max((train_y==1).sum(), 1)
    clf = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                            scale_pos_weight=neg/pos, random_state=42, verbosity=0, n_jobs=1)
    clf.fit(tr_p, train_y)
    proba = clf.predict_proba(te_p)[:, 1]
    return average_precision_score(test_y, proba)

# Subsample R5 to match R8 size
np.random.seed(42)
r5_sub_n = len(r8_X)
# Keep all positives, subsample negatives
r5_pos_mask = r5_y == 1
r5_neg_mask = r5_y == 0
r5_pos_idx_all = np.where(r5_pos_mask)[0]
r5_neg_idx_all = np.where(r5_neg_mask)[0]

n_pos_needed = min(len(r5_pos_idx_all), int(r5_sub_n * (r5_y.sum()/len(r5_y))))
n_neg_needed = r5_sub_n - n_pos_needed

r5_sub_pos = np.random.choice(r5_pos_idx_all, n_pos_needed, replace=False)
r5_sub_neg = np.random.choice(r5_neg_idx_all, n_neg_needed, replace=False)
r5_sub_idx = np.concatenate([r5_sub_pos, r5_sub_neg])

r5_X_sub = r5_X[r5_sub_idx]
r5_y_sub = r5_y[r5_sub_idx]
print(f'\nSubsampled R5 to match R8: {r5_X_sub.shape[0]} samples, pos={r5_y_sub.sum()}')

pr_original = quick_eval(r5_X, r5_y, r8_X, r8_y)
pr_subsampled = quick_eval(r5_X_sub, r5_y_sub, r8_X, r8_y)
print(f'R5->R8 PR (full R5, {len(r5_X)} samples): {pr_original:.4f}')
print(f'R5->R8 PR (subsampled R5, {len(r5_X_sub)} samples): {pr_subsampled:.4f}')

# ═══════════════════════════════════════════════════
# SUMMARY
# ═══════════════════════════════════════════════════
print('\n' + '='*70)
print('ROOT CAUSE SUMMARY')
print('='*70)
print(f"""
1. VARIANCE ASYMMETRY: R5/R8 var ratio mean={np.mean(var_ratio):.2f}
   -> {'SIGNIFICANT - features have different scale across regions' if np.mean(var_ratio) > 1.5 or np.mean(var_ratio) < 0.67 else 'MODERATE'}

2. FEATURE DISCRIMINABILITY: Cross-region rank correlation r={corr_disc:.4f}
   -> {'CRITICAL - different features matter in each region' if corr_disc < 0.3 else 'MODERATE' if corr_disc < 0.6 else 'GOOD - same features work'}

3. PCA SUBSPACE: Mean principal angle={np.mean(principal_angles_deg):.1f} deg
   -> {'CRITICAL - subspaces are orthogonal' if np.mean(principal_angles_deg) > 60 else 'SIGNIFICANT - large subspace mismatch' if np.mean(principal_angles_deg) > 30 else 'MODERATE'}

4. CORRELATION CONSISTENCY: {diff_sign/n_feat_check:.1%} features have opposite sign
   -> {'CRITICAL - same feature means opposite thing' if diff_sign/n_feat_check > 0.2 else 'SIGNIFICANT' if diff_sign/n_feat_check > 0.1 else 'ACCEPTABLE'}

5. SAMPLE SIZE: R5 {len(r5_X)} vs R8 {len(r8_X)}
   Full PR={pr_original:.4f}, Subsampled PR={pr_subsampled:.4f}
""")
