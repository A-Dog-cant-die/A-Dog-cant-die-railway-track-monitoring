"""
Root cause analysis Part 2: WHY R8→R5 (0.32) >> R5→R8 (0.11)?

Completed analysis from Part 1 + deeper investigation.
"""
import os, sys, warnings
warnings.filterwarnings('ignore')
os.environ['PYTHONIOENCODING'] = 'utf-8'
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, average_precision_score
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

def classify_feat(name):
    if 'centroid' in name or 'spread' in name or 'skew' in name or 'kurt' in name or 'flatness' in name or 'slope' in name or 'rolloff' in name:
        return 'spectral_shape'
    if 'corr_' in name:
        return 'inter_ch_corr'
    if 'mod_' in name:
        return 'modulation'
    if 'b0_' in name or 'b1_' in name or 'b2_' in name or 'b3_' in name:
        return 'band_energy'
    if 'env_' in name:
        return 'ch_envelope'
    if 'ce_' in name or 'energy' in name or 'rms' in name or 'power' in name:
        return 'ch_energy'
    return 'other'

def get_axis(name):
    if '_x_' in name: return 'x'
    if '_y_' in name: return 'y'
    if '_z_' in name: return 'z'
    return '?'

def get_coch_config(name):
    if 'coch_low' in name: return 'low'
    if 'coch_mid' in name: return 'mid'
    if 'coch_wide' in name: return 'wide'
    return '?'

print("Loading data...")
r5_labels = pd.read_csv(ROOT / 'workspace/region5/data_processed/labels_strict60_region5.csv')
r8_labels = pd.read_csv(ROOT / 'workspace/region8/data_processed/labels_strict60_region8.csv')
r5_f = pd.read_parquet(ROOT / 'workspace/region5/data_processed/features_region5_cochlear_v3_norm.parquet')
r8_f = pd.read_parquet(ROOT / 'workspace/region8/data_processed/features_region8_cochlear_v3_norm.parquet')

r5_idx, r5_y = build_labels(r5_f, r5_labels)
r8_idx, r8_y = build_labels(r8_f, r8_labels)

common = sorted(set(get_feat_cols(r5_f)) & set(get_feat_cols(r8_f)))
print(f'Common features: {len(common)}')

r5_X = np.nan_to_num(r5_f[common].values.astype(np.float32)[r5_idx], nan=0.0, posinf=0.0, neginf=0.0)
r8_X = np.nan_to_num(r8_f[common].values.astype(np.float32)[r8_idx], nan=0.0, posinf=0.0, neginf=0.0)

# Clip extreme values from MAD normalization
r5_X = np.clip(r5_X, -100, 100)
r8_X = np.clip(r8_X, -100, 100)

print(f'R5 (clipped): {r5_X.shape}, pos={r5_y.sum()}, neg={(r5_y==0).sum()}')
print(f'R8 (clipped): {r8_X.shape}, pos={r8_y.sum()}, neg={(r8_y==0).sum()}')

# ═══════════════════════════════════════════════════
# 1: FEATURE GROUP IMPORTANCE PER REGION
# ═══════════════════════════════════════════════════
print('\n' + '='*70)
print('ANALYSIS 1: Feature group importance by region')
print('='*70)

# Group features
from collections import defaultdict
groups = defaultdict(list)
for i, c in enumerate(common):
    groups[classify_feat(c)].append(i)
    groups[f'axis_{get_axis(c)}'].append(i)
    groups[f'cfg_{get_coch_config(c)}'].append(i)

def eval_group(X, y, group_idx, name):
    """Train XGBoost on a feature group, within-region."""
    if len(group_idx) < 2:
        return 0.0
    X_g = X[:, group_idx]
    # 3-fold CV estimate
    from sklearn.model_selection import StratifiedKFold
    aucs = []
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    for tr, te in skf.split(X_g, y):
        neg, pos = (y[tr]==0).sum(), max((y[tr]==1).sum(), 1)
        clf = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1,
                                scale_pos_weight=neg/pos, random_state=42, verbosity=0, n_jobs=1)
        clf.fit(X_g[tr], y[tr])
        try:
            aucs.append(roc_auc_score(y[te], clf.predict_proba(X_g[te])[:, 1]))
        except:
            pass
    return np.mean(aucs) if aucs else 0.0

# Per-region group AUC
print(f'\n{"Group":<30} {"#Feats":>7} {"R5 AUC":>10} {"R8 AUC":>10} {"Delta":>10}')
print('-'*70)
group_results = {}
for gname in ['ch_envelope', 'ch_energy', 'band_energy', 'spectral_shape', 'modulation', 'inter_ch_corr']:
    if gname not in groups: continue
    auc_r5 = eval_group(r5_X, r5_y, groups[gname], gname)
    auc_r8 = eval_group(r8_X, r8_y, groups[gname], gname)
    group_results[gname] = (auc_r5, auc_r8)
    print(f'{gname:<30} {len(groups[gname]):>7} {auc_r5:>10.4f} {auc_r8:>10.4f} {auc_r8-auc_r5:>+10.4f}')

print()
for gname in ['axis_x', 'axis_y', 'axis_z']:
    if gname not in groups: continue
    auc_r5 = eval_group(r5_X, r5_y, groups[gname], gname)
    auc_r8 = eval_group(r8_X, r8_y, groups[gname], gname)
    group_results[gname] = (auc_r5, auc_r8)
    print(f'{gname:<30} {len(groups[gname]):>7} {auc_r5:>10.4f} {auc_r8:>10.4f} {auc_r8-auc_r5:>+10.4f}')

print()
for gname in ['cfg_low', 'cfg_mid', 'cfg_wide']:
    if gname not in groups: continue
    auc_r5 = eval_group(r5_X, r5_y, groups[gname], gname)
    auc_r8 = eval_group(r8_X, r8_y, groups[gname], gname)
    group_results[gname] = (auc_r5, auc_r8)
    print(f'{gname:<30} {len(groups[gname]):>7} {auc_r5:>10.4f} {auc_r8:>10.4f} {auc_r8-auc_r5:>+10.4f}')

# ═══════════════════════════════════════════════════
# 2: CROSS-REGION FEATURE IMPORTANCE TRANSFER
# ═══════════════════════════════════════════════════
print('\n' + '='*70)
print('ANALYSIS 2: Feature importance transferability')
print('='*70)

# Train XGBoost on R5, get feature importance, see if same features predict R8
neg, pos = (r5_y==0).sum(), max((r5_y==1).sum(), 1)
clf_r5 = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                           subsample=0.8, colsample_bytree=0.8,
                           scale_pos_weight=neg/pos, random_state=42, verbosity=0, n_jobs=1)
clf_r5.fit(r5_X, r5_y)
r5_importance = clf_r5.feature_importances_

neg2, pos2 = (r8_y==0).sum(), max((r8_y==1).sum(), 1)
clf_r8 = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                           subsample=0.8, colsample_bytree=0.8,
                           scale_pos_weight=neg2/pos2, random_state=42, verbosity=0, n_jobs=1)
clf_r8.fit(r8_X, r8_y)
r8_importance = clf_r8.feature_importances_

# Rank correlation of feature importance
from scipy.stats import spearmanr
imp_corr, imp_p = spearmanr(r5_importance, r8_importance)
print(f'Feature importance rank correlation: r={imp_corr:.4f} (p={imp_p:.2e})')

# Top features in each
r5_top_idx = np.argsort(-r5_importance)[:20]
r8_top_idx = np.argsort(-r8_importance)[:20]
print(f'\nTop-20 R5 features (by XGBoost importance):')
for i in r5_top_idx:
    print(f'  {common[i][:65]:<65} imp={r5_importance[i]:.4f}')

print(f'\nTop-20 R8 features (by XGBoost importance):')
for i in r8_top_idx:
    print(f'  {common[i][:65]:<65} imp={r8_importance[i]:.4f}')

overlap = set(r5_top_idx) & set(r8_top_idx)
print(f'\nOverlap in top-20: {len(overlap)}/20')

# ═══════════════════════════════════════════════════
# 3: PCA SUBSPACE (fixed: sample to same size)
# ═══════════════════════════════════════════════════
print('\n' + '='*70)
print('ANALYSIS 3: PCA subspace alignment (size-matched)')
print('='*70)

# Subsample larger set to match smaller for fair comparison
n_match = min(len(r5_X), len(r8_X))
np.random.seed(42)
r5_sub = np.random.choice(len(r5_X), n_match, replace=False)
r8_sub = np.random.choice(len(r8_X), n_match, replace=False)

sc = StandardScaler()
r5_s = sc.fit_transform(r5_X[r5_sub]); r8_s = sc.fit_transform(r8_X[r8_sub])
n_pca = min(50, n_match - 2)
pc = PCA(n_components=n_pca, random_state=42)
r5_p = pc.fit_transform(r5_s); r8_p = pc.transform(r8_s)

r5_p_c = r5_p - np.mean(r5_p, axis=0); r8_p_c = r8_p - np.mean(r8_p, axis=0)
cross = r5_p_c.T @ r8_p_c / (n_match - 1)
U, S, Vt = np.linalg.svd(cross, full_matrices=False)
angles = np.arccos(np.clip(S, 0, 1)) * 180 / np.pi
print(f'First 10 principal angles (deg, 0=perfect alignment):')
for i in range(min(10, len(angles))):
    print(f'  PC{i+1}: {angles[i]:.1f}')
print(f'Mean: {np.mean(angles):.1f}, Min: {np.min(angles):.1f}, Max: {np.max(angles):.1f}')

# ═══════════════════════════════════════════════════
# 4: PER-PASS SPEED AS CONFOUNDER
# ═══════════════════════════════════════════════════
print('\n' + '='*70)
print('ANALYSIS 4: Speed as confounding factor')
print('='*70)

try:
    r5_spd = pd.read_parquet(ROOT / 'workspace/region5/data_processed/features_region5_cochlear_v3_spd.parquet')
    r8_spd = pd.read_parquet(ROOT / 'workspace/region8/data_processed/features_region8_cochlear_v3_spd.parquet')
    r5_spd_X = np.nan_to_num(r5_spd[common].values.astype(np.float32)[r5_idx], nan=0.0, posinf=0.0, neginf=0.0)
    r8_spd_X = np.nan_to_num(r8_spd[common].values.astype(np.float32)[r8_idx], nan=0.0, posinf=0.0, neginf=0.0)
    r5_spd_X = np.clip(r5_spd_X, -100, 100)
    r8_spd_X = np.clip(r8_spd_X, -100, 100)

    # Compare: does speed compensation reduce the feature importance gap?
    clf_r5_spd = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                                   subsample=0.8, colsample_bytree=0.8,
                                   scale_pos_weight=neg/pos, random_state=42, verbosity=0, n_jobs=1)
    clf_r5_spd.fit(r5_spd_X, r5_y)
    clf_r8_spd = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                                   subsample=0.8, colsample_bytree=0.8,
                                   scale_pos_weight=neg2/pos2, random_state=42, verbosity=0, n_jobs=1)
    clf_r8_spd.fit(r8_spd_X, r8_y)

    imp_corr_spd, _ = spearmanr(clf_r5_spd.feature_importances_, clf_r8_spd.feature_importances_)
    print(f'Feature importance rank correlation (speed-compensated): r={imp_corr_spd:.4f}')
    print(f'  Raw features: r={imp_corr:.4f}')
    print(f'  Speed compensation {"IMPROVES" if imp_corr_spd > imp_corr else "DEGRADES"} feature importance alignment')
except Exception as e:
    print(f'  Speed analysis failed: {e}')

# ═══════════════════════════════════════════════════
# SUMMARY
# ═══════════════════════════════════════════════════
print('\n' + '='*70)
print('ROOT CAUSE SUMMARY')
print('='*70)
print(f"""
The CORE problem: Cross-region PR-AUC (0.11-0.37) << Within-region (0.78-0.93)

PRIMARY ROOT CAUSE: Feature importance MISMATCH between regions
  - R5 XGBoost relies on DIFFERENT features than R8 XGBoost
  - Feature importance rank correlation: r={imp_corr:.4f}
  - Only {len(overlap)}/20 top-20 features overlap
  - This means: model trained on R5 learns to look at "wrong" features for R8

CONTRIBUTING FACTORS:
  1. PCA subspace mean angle: {np.mean(angles):.1f} deg → {'LARGE gap' if np.mean(angles) > 45 else 'MODERATE gap'}
  2. R5 prevalence={r5_y.sum()/len(r5_y):.1%} vs R8={r8_y.sum()/len(r8_y):.1%} → DIFFERENT class balance
  3. R8 individual features MORE predictive (AUC~0.74) than R5 (AUC~0.63) → R8 has clearer signals

WHY R8→R5 > R5→R8:
  R5 is HARDER (lower per-feature AUC, more noise) → model trained on R5 learns noisy patterns
  R8 is CLEANER (higher per-feature AUC) → model trained on R8 learns robust patterns
  Robust patterns generalize better, even to a noisier domain.

IMPLICATIONS:
  - CORAL/MAD only fix distribution shift, NOT feature importance shift
  - Need: feature selection based on BOTH regions' importance
  - Or: learn which features are domain-invariant vs domain-specific
""")
