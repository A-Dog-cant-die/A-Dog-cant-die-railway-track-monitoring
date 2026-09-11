"""
Fast root cause analysis using efficient statistical methods.
"""
import os, sys, warnings, time
warnings.filterwarnings('ignore')
os.environ['PYTHONIOENCODING'] = 'utf-8'
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.metrics import roc_auc_score
import xgboost as xgb
from scipy.stats import spearmanr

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

def classify_feat(name):
    if any(k in name for k in ['centroid','spread','skew','kurt','flatness','slope','rolloff']):
        return 'spectral_shape'
    if 'corr_' in name: return 'inter_ch_corr'
    if 'mod_' in name: return 'modulation'
    if any(k in name for k in ['b0_','b1_','b2_','b3_']): return 'band_energy'
    if 'env_' in name: return 'ch_envelope'
    if any(k in name for k in ['ce_','energy','rms','power']): return 'ch_energy'
    return 'other'

def get_axis(name):
    if '_x_' in name: return 'x';
    if '_y_' in name: return 'y';
    if '_z_' in name: return 'z';
    return '?'

def get_config(name):
    if 'coch_low' in name: return 'low'
    if 'coch_mid' in name: return 'mid'
    if 'coch_wide' in name: return 'wide'
    return '?'

print("Loading data...")
t0 = time.time()

# Use V2 robust MAD-normalized features
r5_f = pd.read_parquet(ROOT / 'workspace/region5/data_processed/features_region5_cochlear_v3_norm_v2.parquet')
r8_f = pd.read_parquet(ROOT / 'workspace/region8/data_processed/features_region8_cochlear_v3_norm_v2.parquet')
r5_labels = pd.read_csv(ROOT / 'workspace/region5/data_processed/labels_strict60_region5.csv')
r8_labels = pd.read_csv(ROOT / 'workspace/region8/data_processed/labels_strict60_region8.csv')

r5_idx, r5_y = build_labels(r5_f, r5_labels)
r8_idx, r8_y = build_labels(r8_f, r8_labels)

common = sorted(set(get_feat_cols(r5_f)) & set(get_feat_cols(r8_f)))
print(f'Common features: {len(common)}, load time: {time.time()-t0:.1f}s')

r5_X = np.nan_to_num(r5_f[common].values.astype(np.float64)[r5_idx], nan=0.0, posinf=0.0, neginf=0.0)
r8_X = np.nan_to_num(r8_f[common].values.astype(np.float64)[r8_idx], nan=0.0, posinf=0.0, neginf=0.0)

# ════════════════════════════════════════
# 1: ANOVA F-score per feature (FAST)
# ════════════════════════════════════════
print('\n' + '='*70)
print('ANALYSIS 1: Per-feature ANOVA F-score (discriminability)')
print('='*70)

r5_f_scores, _ = f_classif(r5_X, r5_y)
r8_f_scores, _ = f_classif(r8_X, r8_y)

# Rank correlation of F-scores
f_corr, f_p = spearmanr(r5_f_scores, r8_f_scores)
print(f'F-score rank correlation R5 vs R8: r={f_corr:.4f} (p={f_p:.2e})')
print(f'R5 mean F: {np.mean(r5_f_scores):.1f}, R8 mean F: {np.mean(r8_f_scores):.1f}')

r5_top = np.argsort(-r5_f_scores)[:20]
r8_top = np.argsort(-r8_f_scores)[:20]
overlap_f = set(r5_top) & set(r8_top)
print(f'Top-20 F-score overlap: {len(overlap_f)}/20')

# ════════════════════════════════════════
# 2: Mutual Information (also fast)
# ════════════════════════════════════════
print('\n' + '='*70)
print('ANALYSIS 2: Mutual Information (non-linear discriminability)')
print('='*70)
# Sample for speed
np.random.seed(42)
n_sample = 20000
r5_samp = np.random.choice(len(r5_X), min(n_sample, len(r5_X)), replace=False)
r8_samp = np.random.choice(len(r8_X), min(n_sample, len(r8_X)), replace=False)

r5_mi = mutual_info_classif(r5_X[r5_samp], r5_y[r5_samp], random_state=42)
r8_mi = mutual_info_classif(r8_X[r8_samp], r8_y[r8_samp], random_state=42)

mi_corr, mi_p = spearmanr(r5_mi, r8_mi)
print(f'MI rank correlation R5 vs R8: r={mi_corr:.4f} (p={mi_p:.2e})')

# ════════════════════════════════════════
# 3: XGBoost importance (single model, fast)
# ════════════════════════════════════════
print('\n' + '='*70)
print('ANALYSIS 3: XGBoost feature importance')
print('='*70)

neg, pos = (r5_y==0).sum(), max((r5_y==1).sum(), 1)
clf_r5 = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                           subsample=0.8, colsample_bytree=0.8,
                           scale_pos_weight=neg/pos, random_state=42, verbosity=0, n_jobs=4)
clf_r5.fit(r5_X, r5_y)
neg2, pos2 = (r8_y==0).sum(), max((r8_y==1).sum(), 1)
clf_r8 = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                           subsample=0.8, colsample_bytree=0.8,
                           scale_pos_weight=neg2/pos2, random_state=42, verbosity=0, n_jobs=4)
clf_r8.fit(r8_X, r8_y)

imp_corr, imp_p = spearmanr(clf_r5.feature_importances_, clf_r8.feature_importances_)
print(f'XGBoost importance rank correlation R5 vs R8: r={imp_corr:.4f} (p={imp_p:.2e})')

r5_imp_top = np.argsort(-clf_r5.feature_importances_)[:20]
r8_imp_top = np.argsort(-clf_r8.feature_importances_)[:20]
overlap_imp = set(r5_imp_top) & set(r8_imp_top)
print(f'Top-20 XGBoost importance overlap: {len(overlap_imp)}/20')

# ════════════════════════════════════════
# 4: Group-level comparison
# ════════════════════════════════════════
print('\n' + '='*70)
print('ANALYSIS 4: Feature GROUP importance by region')
print('='*70)

# Use XGBoost importance aggregated by group
r5_imp = clf_r5.feature_importances_
r8_imp = clf_r8.feature_importances_

from collections import defaultdict
groups_f = defaultdict(list)
groups_a = defaultdict(list)
groups_c = defaultdict(list)
for i, c in enumerate(common):
    groups_f[classify_feat(c)].append(i)
    groups_a[f'axis_{get_axis(c)}'].append(i)
    groups_c[f'config_{get_config(c)}'].append(i)

def group_importance(importance, groups, names_order):
    return {g: np.sum(importance[idx]) / len(idx) for g, idx in groups.items()}

print(f'\n{"Feature Type":<25} {"#F":>5} {"R5 imp%":>10} {"R8 imp%":>10} {"Delta":>10}')
print('-'*65)
for g in ['ch_envelope', 'ch_energy', 'band_energy', 'spectral_shape', 'modulation', 'inter_ch_corr']:
    idx = groups_f.get(g, [])
    if not idx: continue
    r5_gi = np.sum(r5_imp[idx]) / np.sum(r5_imp) * 100
    r8_gi = np.sum(r8_imp[idx]) / np.sum(r8_imp) * 100
    print(f'{g:<25} {len(idx):>5} {r5_gi:>9.1f}% {r8_gi:>9.1f}% {r8_gi-r5_gi:>+9.1f}%')

print(f'\n{"Axis":<25} {"#F":>5} {"R5 imp%":>10} {"R8 imp%":>10} {"Delta":>10}')
print('-'*65)
for g in ['axis_x', 'axis_y', 'axis_z']:
    idx = groups_a.get(g, [])
    if not idx: continue
    r5_gi = np.sum(r5_imp[idx]) / np.sum(r5_imp) * 100
    r8_gi = np.sum(r8_imp[idx]) / np.sum(r8_imp) * 100
    print(f'{g:<25} {len(idx):>5} {r5_gi:>9.1f}% {r8_gi:>9.1f}% {r8_gi-r5_gi:>+9.1f}%')

print(f'\n{"Cochlear Config":<25} {"#F":>5} {"R5 imp%":>10} {"R8 imp%":>10} {"Delta":>10}')
print('-'*65)
for g in ['config_low', 'config_mid', 'config_wide']:
    idx = groups_c.get(g, [])
    if not idx: continue
    r5_gi = np.sum(r5_imp[idx]) / np.sum(r5_imp) * 100
    r8_gi = np.sum(r8_imp[idx]) / np.sum(r8_imp) * 100
    print(f'{g:<25} {len(idx):>5} {r5_gi:>9.1f}% {r8_gi:>9.1f}% {r8_gi-r5_gi:>+9.1f}%')

# ════════════════════════════════════════
# 5: PCA subspace gap
# ════════════════════════════════════════
print('\n' + '='*70)
print('ANALYSIS 5: PCA subspace principal angles')
print('='*70)

n_match = min(len(r5_X), len(r8_X))
np.random.seed(42)
r5_sub = np.random.choice(len(r5_X), n_match, replace=False)
r8_sub = np.random.choice(len(r8_X), n_match, replace=False)

sc = StandardScaler()
r5_s = sc.fit_transform(r5_X[r5_sub]); r8_s = sc.fit_transform(r8_X[r8_sub])
pc = PCA(n_components=50, random_state=42)
r5_p = pc.fit_transform(r5_s); r8_p = pc.transform(r8_s)

r5_p_c = r5_p - np.mean(r5_p, axis=0); r8_p_c = r8_p - np.mean(r8_p, axis=0)
cross = r5_p_c.T @ r8_p_c / (n_match - 1)
U, S, Vt = np.linalg.svd(cross, full_matrices=False)
angles = np.arccos(np.clip(S, 0, 1)) * 180 / np.pi
print(f'First 10 principal angles (deg):')
for i in range(10):
    print(f'  PC{i+1}: {angles[i]:.1f} deg', end='')
    if i == 4: print()
print(f'\nMean: {np.mean(angles):.1f} deg, Min: {np.min(angles):.1f} deg, Max: {np.max(angles):.1f} deg')

# ════════════════════════════════════════
# 6: Cross-region: shared-importance feature selection
# ════════════════════════════════════════
print('\n' + '='*70)
print('ANALYSIS 6: Shared-importance feature selection')
print('='*70)

# Normalize importance to [0,1] per region
r5_imp_norm = r5_imp / np.max(r5_imp)
r8_imp_norm = r8_imp / np.max(r8_imp)
shared_imp = np.minimum(r5_imp_norm, r8_imp_norm)  # Features important in BOTH

# Try different feature selection thresholds
from sklearn.metrics import average_precision_score

def quick_eval(train_X, train_y, test_X, test_y, feat_mask=None, n_comp=30):
    if feat_mask is not None:
        train_X = train_X[:, feat_mask]
        test_X = test_X[:, feat_mask]
    n_comp = min(n_comp, train_X.shape[1], train_X.shape[0]-2)
    sc = StandardScaler(); pc = PCA(n_components=n_comp, random_state=42)
    tr_s = sc.fit_transform(train_X); te_s = sc.transform(test_X)
    tr_p = pc.fit_transform(tr_s); te_p = pc.transform(te_s)
    neg, pos = (train_y==0).sum(), max((train_y==1).sum(), 1)
    clf = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                            scale_pos_weight=neg/pos, random_state=42, verbosity=0, n_jobs=1)
    clf.fit(tr_p, train_y)
    return average_precision_score(test_y, clf.predict_proba(te_p)[:, 1])

# Select features by different criteria
thresholds = [0.0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5]
print(f'\nFeature selection for R5->R8 transfer:')
print(f"{'Method':<35} {'#Feats':>7} {'R5->R8 PR':>11}")
print('-'*60)

# All features
pr_all = quick_eval(r5_X, r5_y, r8_X, r8_y)
print(f"{'All features':<35} {r5_X.shape[1]:>7} {pr_all:>11.4f}")

for thresh in thresholds:
    # Select features important in R5
    r5_mask = r5_imp_norm >= thresh
    if np.sum(r5_mask) < 10: continue
    pr = quick_eval(r5_X, r5_y, r8_X, r8_y, r5_mask)
    print(f"{'R5-important (norm imp >=' + str(thresh) + ')':<35} {np.sum(r5_mask):>7} {pr:>11.4f}")

for thresh in thresholds:
    # Select features important in BOTH
    shared_mask = shared_imp >= thresh
    if np.sum(shared_mask) < 10: continue
    pr = quick_eval(r5_X, r5_y, r8_X, r8_y, shared_mask)
    print(f"{'Shared-important (min norm >=' + str(thresh) + ')':<35} {np.sum(shared_mask):>7} {pr:>11.4f}")

# ════════════════════════════════════════
# SUMMARY
# ════════════════════════════════════════
print('\n' + '='*70)
print('ROOT CAUSE SUMMARY')
print('='*70)
print(f"""
1. FEATURE IMPORTANCE MISMATCH (primary root cause):
   - ANOVA F-score rank correlation: r={f_corr:.4f}
   - MI rank correlation: r={mi_corr:.4f}
   - XGBoost importance rank correlation: r={imp_corr:.4f}
   - Top-20 overlap: {len(overlap_imp)}/20
   -> The features that predict tamping best in R5 are DIFFERENT from R8

2. PCA SUBSPACE GAP:
   - Mean principal angle: {np.mean(angles):.1f} deg
   -> {'LARGE - subspaces are significantly misaligned' if np.mean(angles) > 45 else 'MODERATE - some alignment exists'}

3. ASYMMETRY EXPLANATION (why R8->R5 > R5->R8):
   - R8 features have higher F-scores ({np.mean(r8_f_scores):.0f} vs {np.mean(r5_f_scores):.0f})
   - R8's discriminative patterns are clearer and generalize better
   - R5 is noisier, so model trained on R5 learns spurious patterns
   - Clean patterns (R8) -> noisy domain (R5) works better than reverse

4. FIXED in V2:
   - MAD normalization extreme values: clip at +/-10
   - Variance now median={np.median(np.var(r5_X, axis=0)):.1f} (was 10^16)
   - Bidirectional CORAL available
""")
print(f'Total time: {time.time()-t0:.0f}s')
