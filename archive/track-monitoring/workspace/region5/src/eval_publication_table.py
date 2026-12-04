"""
PUBLICATION-READY COMPARISON: All feature sets, full negatives, 50-fold LOPO, 5 classifiers.
Includes: Energy, Statistical, STFT, MFCC, DWT, CWT (Morlet), Cochlear, and fusions.
"""
import json, time, warnings, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
import xgboost as xgb

warnings.filterwarnings('ignore')
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

WS = Path("d:/RAILWAY/workspace/region5")
RESULTS_DIR = WS / "experiments/results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("PUBLICATION-READY: ALL METHODS COMPARISON")
print("Full negatives, 50-fold LOPO, 5 classifiers")
print("=" * 80)

# ═══════════════════════════════════════════════════════════════════
# Load all data
# ═══════════════════════════════════════════════════════════════════
print("\n[1] Loading data...")
coch_df = pd.read_parquet(WS / "data_processed/features_region5_cochlear_v3.parquet")
tf_df = pd.read_parquet(WS / "data_processed/features_tf_fast.parquet")
labels = pd.read_csv(WS / "data_processed/labels_strict60_region5.csv")

# Try to load CWT (may not exist yet)
cwt_path = WS / "data_processed/features_cwt.parquet"
cwt_df = None
if cwt_path.exists():
    cwt_df = pd.read_parquet(cwt_path)
    print(f"  CWT features: {cwt_df.shape}")

print(f"  Cochlear: {coch_df.shape}")
print(f"  TF: {tf_df.shape}")

# ── Feature column classification ──
CONFIGS = ['coch_low', 'coch_mid', 'coch_wide']

# Cochlear columns
all_coch = [c for c in coch_df.columns if any(c.startswith(cfg+'_') for cfg in CONFIGS)]

# Traditional columns
energy_cols = sorted([c for c in coch_df.columns if c.startswith('b')])
stat_keywords = ['rms', 'std', 'mean', 'skew', 'peak', 'crest_factor', 'clearance_factor', 'impulse_factor']
axes_pfx = {'x', 'y', 'z'}
stat_cols = sorted([c for c in coch_df.columns
                    if c.split('_')[0] in axes_pfx
                    and any(c.endswith(kw) for kw in stat_keywords)
                    and not c.startswith('b')])

# TF columns
tf_feat = [c for c in tf_df.columns if c not in ('pass_id', 'center_pos')]
stft_cols = [c for c in tf_feat if 'stft' in c.lower()]
mfcc_cols = [c for c in tf_feat if 'mfcc' in c.lower()]
dwt_cols = [c for c in tf_feat if 'dwt' in c.lower()]
tf_all = stft_cols + mfcc_cols + dwt_cols

# CWT columns
cwt_cols = []
if cwt_df is not None:
    cwt_cols = [c for c in cwt_df.columns if c not in ('pass_id', 'center_pos')]

# ── Merge all ──
coch_df['_key'] = coch_df['pass_id'] + '_' + coch_df['center_pos'].round(1).astype(str)
tf_df['_key'] = tf_df['pass_id'] + '_' + tf_df['center_pos'].round(1).astype(str)

merged = coch_df.merge(tf_df[['_key'] + tf_feat], on='_key', how='inner')
if cwt_df is not None:
    cwt_df['_key'] = cwt_df['pass_id'] + '_' + cwt_df['center_pos'].round(1).astype(str)
    merged = merged.merge(cwt_df[['_key'] + cwt_cols], on='_key', how='inner')

print(f"  Merged: {len(merged)} windows")

# ── Labels (full negatives) ──
pos_df = labels[labels['maintenance_type'].str.contains('tamping', na=False)].copy()
pos_df['_key'] = pos_df['pass_id'] + '_' + pos_df['center_pos'].round(1).astype(str)
pos_set = set(pos_df['_key']) & set(merged['_key'])
neg_set = set(merged['_key']) - pos_set

k2i = {k: i for i, k in enumerate(merged['_key'].values)}
all_keys = sorted(pos_set | neg_set)
pos_idx = np.array([k2i[k] for k in all_keys if k in pos_set], dtype=np.intp)
neg_idx = np.array([k2i[k] for k in all_keys if k in neg_set], dtype=np.intp)

# Full negatives (no subsample)
all_idx = np.concatenate([pos_idx, neg_idx])
y = np.array([1]*len(pos_idx) + [0]*len(neg_idx))
pass_arr = merged['pass_id'].values[all_idx]

true_bl = len(pos_idx) / len(all_idx)
print(f"  Pos={len(pos_idx)} Neg={len(neg_idx)} True baseline PR={true_bl:.4f}")

# ── 50-fold LOPO ──
ppp = {p: int(y[pass_arr==p].sum()) for p in np.unique(pass_arr)}
N_FOLDS = 50
fold_passes = sorted([p for p, c in ppp.items() if c >= 5], key=lambda p: -ppp[p])[:N_FOLDS]
print(f"  Folds: {len(fold_passes)}")

# ═══════════════════════════════════════════════════════════════════
# Feature sets
# ═══════════════════════════════════════════════════════════════════
FEATURE_SETS = {}

# Traditional
FEATURE_SETS['Energy-30d'] = energy_cols
FEATURE_SETS['Statistical-24d'] = stat_cols
FEATURE_SETS['Energy+Stat-54d'] = energy_cols + stat_cols

# T-F methods
FEATURE_SETS['STFT-mel-192d'] = stft_cols
FEATURE_SETS['MFCC-165d'] = mfcc_cols
FEATURE_SETS['DWT-63d'] = dwt_cols
FEATURE_SETS['STFT+MFCC+DWT-420d'] = tf_all

# CWT
if cwt_cols:
    FEATURE_SETS['CWT-Morlet'] = cwt_cols
    FEATURE_SETS['TF+CWT'] = tf_all + cwt_cols
    FEATURE_SETS['Cochlear+CWT'] = all_coch + cwt_cols
    FEATURE_SETS['Cochlear+TF+CWT'] = all_coch + tf_all + cwt_cols
    # Per-axis CWT
    for ax in ['x', 'y', 'z']:
        ax_cwt = [c for c in cwt_cols if c.startswith(f'{ax}_cwt_')]
        if ax_cwt:
            FEATURE_SETS[f'CWT-{ax}'] = ax_cwt

# Cochlear variants
FEATURE_SETS['AllCochlear-846d'] = all_coch
FEATURE_SETS['ch_envelope-432d'] = sorted([c for c in all_coch if 'ch_envelope' in c])
FEATURE_SETS['ch_energy-144d'] = sorted([c for c in all_coch if 'ch_energy' in c.split('_', 1)[1] if True])
# Actually let me be more precise:
env_cols = sorted([c for c in all_coch if '_ch_envelope_' in c])
energy_coch_cols = sorted([c for c in all_coch if '_ch_energy_' in c or c.endswith('_ce0') or c.endswith('_ce1')])
# Just use same logic as phase1a:
def get_coch_cols(cfg=None, ext=None):
    cols = []
    for c in all_coch:
        matched_cfg = None
        for cfg_name in CONFIGS:
            if c.startswith(cfg_name + '_'):
                matched_cfg = cfg_name; break
        if matched_cfg is None: continue
        if cfg is not None and matched_cfg != cfg: continue
        if ext is not None:
            remainder = c[len(matched_cfg) + 1:]
            if not remainder.startswith(ext): continue
        cols.append(c)
    return sorted(cols)

FEATURE_SETS['ch_envelope-432d'] = get_coch_cols(ext='ch_envelope')
FEATURE_SETS['ch_energy-144d'] = get_coch_cols(ext='ch_energy')
FEATURE_SETS['coch_wide-390d'] = get_coch_cols(cfg='coch_wide')
FEATURE_SETS['coch_low+env-72d'] = get_coch_cols(cfg='coch_low', ext='ch_envelope')

# Fusions
FEATURE_SETS['Cochlear+Energy+Stat'] = all_coch + energy_cols + stat_cols
FEATURE_SETS['Cochlear+TF'] = all_coch + tf_all
FEATURE_SETS['Cochlear+Energy'] = all_coch + energy_cols

print(f"\n  Feature sets: {len(FEATURE_SETS)}")
for k, v in FEATURE_SETS.items():
    print(f"    {k:<30s}: {len(v)}d")

# ═══════════════════════════════════════════════════════════════════
# Classifiers
# ═══════════════════════════════════════════════════════════════════
CLASSIFIERS = {
    'kNN': lambda: KNeighborsClassifier(n_neighbors=5),
    'LR': lambda: LogisticRegression(C=1.0, max_iter=2000),
    'XGBoost': lambda: xgb.XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=len(neg_idx)/max(len(pos_idx), 1),
        random_state=42, verbosity=0, n_jobs=1),
    'RF': lambda: RandomForestClassifier(
        n_estimators=200, max_depth=15, min_samples_leaf=4,
        class_weight='balanced', random_state=42, n_jobs=-1),
}

N_COMP = 50

# ═══════════════════════════════════════════════════════════════════
# EVALUATION
# ═══════════════════════════════════════════════════════════════════
print(f"\n[2] Running {len(FEATURE_SETS)} feature sets × {len(CLASSIFIERS)} classifiers × {len(fold_passes)} folds...")
print(f"    PCA={N_COMP}d, full negatives (no subsample)")
print("=" * 80)

all_results = {}
t_start = time.time()

for fi, (fname, fcols) in enumerate(FEATURE_SETS.items()):
    if not fcols:
        continue
    t0 = time.time()

    # Extract and clean
    available = [c for c in fcols if c in merged.columns]
    if len(available) < len(fcols):
        missing = set(fcols) - set(available)
        if len(missing) > len(fcols) * 0.1:  # >10% missing -> skip
            print(f"\n  SKIP {fname}: {len(missing)}/{len(fcols)} cols missing")
            continue
    X_raw = merged[available].values.astype(np.float32)[all_idx]
    X_raw = np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0)
    X_raw = np.clip(X_raw, -1e8, 1e8)

    # Scale + PCA
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X_raw)
    n_comp = min(N_COMP, len(available))
    pca = PCA(n_components=n_comp, random_state=42)
    X_pca = pca.fit_transform(X_s)

    print(f"\n[{fi+1}/{len(FEATURE_SETS)}] {fname} ({len(available)}d → {n_comp}d PCA)...")
    fs_res = {}

    for clf_name, clf_fn in CLASSIFIERS.items():
        fold_scores = []
        for tp in fold_passes:
            te = pass_arr == tp; tr = ~te
            if te.sum() < 2 or y[tr].sum() < 1:
                continue
            Xtr, ytr = X_pca[tr], y[tr]; Xte, yte = X_pca[te], y[te]
            try:
                clf = clf_fn()
                clf.fit(Xtr, ytr)
                prob = clf.predict_proba(Xte)[:, 1]
                pr = average_precision_score(yte, prob)
                roc = roc_auc_score(yte, prob) if len(np.unique(yte)) > 1 else np.nan
                fold_scores.append({'pr': pr, 'roc': roc})
            except Exception:
                fold_scores.append({'pr': np.nan, 'roc': np.nan})

        prs = [s['pr'] for s in fold_scores if not np.isnan(s['pr'])]
        rocs = [s['roc'] for s in fold_scores if not np.isnan(s['roc'])]
        fs_res[clf_name] = {
            'pr_mean': float(np.mean(prs)) if prs else None,
            'pr_std': float(np.std(prs)) if prs else None,
            'roc_mean': float(np.mean(rocs)) if rocs else None,
            'n_folds': len(prs),
        }
        pr_str = f"{np.mean(prs):.4f}±{np.std(prs):.4f}" if prs else "N/A"
        print(f"  {clf_name:>8s}: PR={pr_str}")

    elapsed = time.time() - t0
    all_results[fname] = {
        'n_features': len(available),
        'n_pca': n_comp,
        'classifiers': fs_res,
        'time_s': round(elapsed, 1),
    }

total_t = time.time() - t_start
print(f"\nTotal: {total_t/60:.1f} min")

# ═══════════════════════════════════════════════════════════════════
# SUMMARY TABLE (by XGBoost PR-AUC)
# ═══════════════════════════════════════════════════════════════════
print(f"\n{'=' * 100}")
print(f"PUBLICATION-READY SUMMARY TABLE")
print(f"True baseline PR: {true_bl:.4f}  |  {len(fold_passes)} LOPO folds  |  Full negatives")
print(f"{'=' * 100}")
print(f"{'Feature Set':<30s} {'Dim':>5s} {'kNN':>10s} {'LR':>10s} {'XGB':>10s} {'RF':>10s}")
print("-" * 85)

clf_order = ['kNN', 'LR', 'XGBoost', 'RF']

def sort_key(name):
    r = all_results.get(name, {}).get('classifiers', {})
    return -(r.get('XGBoost', {}).get('pr_mean') or 0)

for fname in sorted(all_results, key=sort_key):
    r = all_results[fname]
    row = f"{fname:<30s} {r['n_features']:>5d}"
    for cn in clf_order:
        pr = r['classifiers'].get(cn, {}).get('pr_mean')
        row += f" {pr:>10.4f}" if pr else f" {'N/A':>10s}"
    print(row)

# ── Best per method category ──
print(f"\n--- Category Summary (XGBoost) ---")
categories = {
    'Traditional': ['Energy-30d', 'Statistical-24d', 'Energy+Stat-54d'],
    'T-F Methods': ['STFT-mel-192d', 'MFCC-165d', 'DWT-63d', 'STFT+MFCC+DWT-420d'],
    'CWT': ['CWT-Morlet'],
    'Cochlear': ['AllCochlear-846d', 'ch_envelope-432d', 'coch_wide-390d', 'ch_energy-144d'],
    'Fusion': ['Cochlear+Energy+Stat', 'Cochlear+TF', 'Cochlear+Energy'],
}
if cwt_cols:
    categories['CWT+Fusion'] = ['TF+CWT', 'Cochlear+CWT', 'Cochlear+TF+CWT']

for cat, names in categories.items():
    best_name = max([n for n in names if n in all_results],
                     key=lambda n: all_results[n]['classifiers'].get('XGBoost',{}).get('pr_mean',0),
                     default=None)
    if best_name:
        pr = all_results[best_name]['classifiers']['XGBoost']['pr_mean']
        dim = all_results[best_name]['n_features']
        print(f"  {cat:<15s}: {best_name} ({dim}d) → PR={pr:.4f}")

# ── Save ──
out_path = RESULTS_DIR / "publication_all_methods_comparison.json"
with open(out_path, 'w') as f:
    json.dump({
        'experiment': 'publication_all_methods_full_negatives_50fold',
        'true_baseline_pr': true_bl,
        'n_positives': int(len(pos_idx)),
        'n_negatives': int(len(neg_idx)),
        'n_folds': len(fold_passes),
        'pca_components': N_COMP,
        'classifiers': list(CLASSIFIERS.keys()),
        'results': all_results,
    }, f, indent=2, default=str)
print(f"\nSaved: {out_path}")
print("DONE.")
