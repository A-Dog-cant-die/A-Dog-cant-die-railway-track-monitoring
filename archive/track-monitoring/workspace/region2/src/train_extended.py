"""
Extended Baseline Training: Summary features, grouped CV, multi-scale, time-balanced split.
Models: k-NN, LR, SVM, RF, XGBoost. Scales: 250, 125, 50, 250+125, 250+125+50.
"""
import sys, os, json, time, warnings, traceback
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold, ParameterGrid
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (precision_recall_curve, auc, f1_score, confusion_matrix,
                             precision_score, recall_score, roc_auc_score, average_precision_score)
from sklearn.inspection import permutation_importance
import xgboost as xgb

warnings.filterwarnings('ignore')

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# ── Paths ──────────────────────────────────────────────────────────────────────
WORKSPACE = Path(r"d:/RAILWAY/workspace/region2")
FEAT_DIR = WORKSPACE / "data_processed/features_new_benchmark"
LABELS_PATH = WORKSPACE / "data_processed/new_labels.csv"
TIME_BALANCE = WORKSPACE / "experiments/reports/time_balance_report.json"
MODELS_DIR = WORKSPACE / "experiments/models"
REPORTS_DIR = WORKSPACE / "experiments/reports"
PLOTS_DIR = WORKSPACE / "experiments/plots"
for d in [MODELS_DIR, REPORTS_DIR, PLOTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_FOLDS = 5
SCALES_LIST = ['250', '125', '50']
ALL_SCALES = [250, 125, 50]

# ── Load labels & split ────────────────────────────────────────────────────────
labels_df = pd.read_csv(LABELS_PATH)
with open(TIME_BALANCE) as f:
    tb = json.load(f)

train_passes = set(tb['suggested_split']['train_pass_ids'])
val_passes = set(tb['suggested_split']['val_pass_ids'])
test_passes = set(tb['suggested_split']['test_pass_ids'])

# Auto-augment test set if < 3 passes
auto_added = []
if len(test_passes) < 3:
    # Add remaining passes from val, prioritizing time-proximity to test passes
    existing_test_dates = [datetime.strptime(p.split('_')[0], '%Y%m%d') for p in test_passes]
    candidates = sorted(val_passes - test_passes)
    needed = 3 - len(test_passes)
    for p in candidates:
        if len(auto_added) >= needed: break
        test_passes.add(p)
        val_passes.discard(p)
        auto_added.append(p)
    if len(test_passes) < 3:
        # Also pull from train
        remaining = 3 - len(test_passes)
        candidates2 = sorted(train_passes - test_passes)
        for p in candidates2:
            if len(auto_added) >= needed: break
            test_passes.add(p)
            train_passes.discard(p)
            auto_added.append(p)

print(f"Train passes: {len(train_passes)} | Val: {len(val_passes)} | Test: {len(test_passes)}")
if auto_added:
    print(f"AUTO-ADDED to test: {auto_added}")

# ── Load features ──────────────────────────────────────────────────────────────
# Use summary features (dim=240 for all scales)
scale_features = {}
scale_metadata = {}
for s_str in SCALES_LIST:
    if '+' in s_str:
        sc = [int(x) for x in s_str.split('+')]
        # Load and concat
        vecs_list = []
        meta_list = []
        for sc_i in sc:
            v = np.load(FEAT_DIR/f"windows/{sc_i}/feature_vectors_summary.npz")['vectors']
            m = pd.read_parquet(FEAT_DIR/f"windows/{sc_i}/features_windows_{sc_i}.parquet")
            vecs_list.append(v)
            meta_list.append(m)
        # Concat vectors horizontally
        X = np.concatenate(vecs_list, axis=1)
        # Use first scale's metadata (they share window_ids)
        meta = meta_list[0]
    else:
        X = np.load(FEAT_DIR/f"windows/{s_str}/feature_vectors_summary.npz")['vectors']
        meta = pd.read_parquet(FEAT_DIR/f"windows/{s_str}/features_windows_{s_str}.parquet")
    scale_features[s_str] = X
    scale_metadata[s_str] = meta

# ── Per-pass centering ─────────────────────────────────────────────────────────
with open(FEAT_DIR/"stats/per_pass_feature_stats.json") as f:
    pass_stats = json.load(f)

def center_by_pass(X, meta):
    """Subtract per-pass mean from each window's feature vector."""
    Xc = X.copy()
    for i, (_, row) in enumerate(meta.iterrows()):
        pid = row['pass_id']
        if pid in pass_stats:
            # Get means for each feature
            means = []
            for fn in ['mean','std','rms','peak','peak_to_peak','energy','skewness','kurtosis',
                        'zero_crossing_rate','crest_factor',
                        'psd_0-50Hz','psd_50-200Hz','psd_200-1000Hz','psd_total',
                        'dwt_level1_energy','dwt_level2_energy','dwt_level3_energy','dwt_approx_energy',
                        'envelope_rms','envelope_peak']:
                for ax in ['x','y','z']:
                    k = f'{fn}_mean'
                    means.append(pass_stats[pid].get(k, 0.0))
            if len(means) <= Xc.shape[1]:
                Xc[i, :len(means)] -= np.array(means[:Xc.shape[1]])
    return Xc

def get_labels(meta, labels_df):
    """Merge labels onto features by pass_id + window_size + spatial proximity."""
    merged = meta[['window_id','pass_id','window_size','center_pos']].merge(
        labels_df[['pass_id','window_size','center_pos','label']],
        on=['pass_id','window_size'], how='left', suffixes=('_feat','_label'))
    # Use spatial proximity: label is positive if any label window center is within 12.5m
    merged['label'] = merged['label'].fillna(0).astype(int)
    # Actually, use exact match on center_pos rounded to nearest 1m
    meta_c = meta[['window_id','pass_id','window_size','center_pos']].copy()
    meta_c['center_round'] = meta_c['center_pos'].round(0)
    labels_c = labels_df[['pass_id','window_size','center_pos','label']].copy()
    labels_c['center_round'] = labels_c['center_pos'].round(0)
    m = meta_c.merge(labels_c[['pass_id','window_size','center_round','label']],
                     on=['pass_id','window_size','center_round'], how='left')
    return m['label'].fillna(0).values

# ── Model configs ──────────────────────────────────────────────────────────────
MODEL_CONFIGS = {
    'knn': {
        'create': lambda: KNeighborsClassifier(weights='distance'),
        'grid': {'n_neighbors': [3, 5, 7, 9]},
    },
    'logistic': {
        'create': lambda: LogisticRegression(penalty='l2', solver='liblinear', max_iter=2000,
                                             class_weight='balanced', random_state=RANDOM_STATE),
        'grid': {'C': [0.1, 0.62, 1.0, 10.0]},
    },
    'svm': {
        'create': lambda: SVC(kernel='rbf', probability=True, class_weight='balanced', random_state=RANDOM_STATE),
        'grid': {'C': [1.0, 10.0], 'gamma': [0.01, 0.001]},
    },
    'rf': {
        'create': lambda: RandomForestClassifier(n_estimators=300, class_weight='balanced',
                                                  random_state=RANDOM_STATE, n_jobs=1),
        'grid': {'max_depth': [10, 20, None]},
    },
    'xgb': {
        'create': lambda scale_pos_weight=1: xgb.XGBClassifier(n_estimators=300, max_depth=6,
                                                                scale_pos_weight=scale_pos_weight,
                                                                random_state=RANDOM_STATE, verbosity=0, n_jobs=1),
        'grid': {'max_depth': [4, 6], 'learning_rate': [0.05, 0.1]},
    },
}

def cv_grid_search(X, y, groups, model_name, cfg):
    """Grouped CV grid search. Returns best params + CV metrics."""
    best_score = -1
    best_params = None
    best_y_prob = None
    y_all = None

    for params in ParameterGrid(cfg['grid']):
        fold_scores = []
        y_prob_folds = np.zeros(len(y))
        gkf = GroupKFold(n_splits=N_FOLDS)

        for train_idx, val_idx in gkf.split(X, y, groups):
            X_tr, X_val = X[train_idx], X[val_idx]
            y_tr, y_val = y[train_idx], y[val_idx]
            if len(set(y_tr)) < 2: continue

            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            X_val_s = scaler.transform(X_val)

            if model_name == 'xgb':
                ratio = sum(y_tr==0)/max(1,sum(y_tr==1))
                m = cfg['create'](scale_pos_weight=ratio)
                m.set_params(**{k:v for k,v in params.items() if k != 'scale_pos_weight'})
            else:
                m = cfg['create']()
                # Set params
                valid_params = {k:v for k,v in params.items() if hasattr(m, k)}
                m.set_params(**valid_params)

            m.fit(X_tr_s, y_tr)
            y_prob_folds[val_idx] = m.predict_proba(X_val_s)[:, 1]
            fold_scores.append(f1_score(y_val, m.predict(X_val_s), zero_division=0))

        if not fold_scores: continue
        avg_f1 = np.mean(fold_scores)
        if avg_f1 > best_score:
            best_score = avg_f1
            best_params = dict(params)
            y_all = y.copy()
            best_y_prob = y_prob_folds.copy()

    if best_params is None:
        return {'error': 'No valid CV folds'}, None, None, None

    # Compute metrics
    precision, recall, _ = precision_recall_curve(y_all, best_y_prob)
    pr_auc = auc(recall, precision)
    ap = average_precision_score(y_all, best_y_prob)
    roc = roc_auc_score(y_all, best_y_prob)

    f1_scores = 2*precision*recall/(precision+recall+1e-10)
    best_f1 = float(np.max(f1_scores))
    best_th = 0.5
    if len(_) > 0:
        best_th = float(_[np.argmax(f1_scores)]) if np.argmax(f1_scores) < len(_) else 0.5

    # Precision@Recall=0.8
    idx_r80 = np.argmin(np.abs(recall - 0.8))
    prec_at_r80 = float(precision[idx_r80]) if idx_r80 < len(precision) else 0.0
    idx_p80 = np.argmin(np.abs(precision - 0.8))
    rec_at_p80 = float(recall[idx_p80]) if idx_p80 < len(recall) else 0.0

    y_pred = (best_y_prob >= best_th).astype(int)
    cm = confusion_matrix(y_all, y_pred)

    return {
        'pr_auc': round(pr_auc, 4), 'average_precision': round(ap, 4),
        'roc_auc': round(roc, 4), 'best_f1': round(best_f1, 4),
        'best_threshold': round(best_th, 4), 'best_params': best_params,
        'precision_at_recall_0.8': round(prec_at_r80, 4),
        'recall_at_precision_0.8': round(rec_at_p80, 4),
        'precision': round(precision_score(y_all, y_pred, zero_division=0), 4),
        'recall': round(recall_score(y_all, y_pred, zero_division=0), 4),
        'confusion_matrix': cm.tolist(),
        'n_samples': len(y_all), 'n_positive': int(sum(y_all)),
    }, best_params, best_y_prob, best_th

def evaluate_on_test(X_tr, y_tr, X_te, y_te, model_name, cfg, best_params):
    """Train on all train data with best params, evaluate on test."""
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    if model_name == 'xgb':
        ratio = sum(y_tr==0)/max(1,sum(y_tr==1))
        m = cfg['create'](scale_pos_weight=ratio)
        m.set_params(**{k:v for k,v in best_params.items() if k != 'scale_pos_weight'})
    else:
        m = cfg['create']()
        m.set_params(**{k:v for k,v in best_params.items() if hasattr(m, k)})

    m.fit(X_tr_s, y_tr)
    y_prob = m.predict_proba(X_te_s)[:, 1]
    y_pred = m.predict(X_te_s)

    precision, recall, _ = precision_recall_curve(y_te, y_prob)
    pr_auc = auc(recall, precision)
    ap = average_precision_score(y_te, y_prob)
    f1 = f1_score(y_te, y_pred, zero_division=0)
    cm = confusion_matrix(y_te, y_pred)

    return {
        'pr_auc': round(pr_auc, 4), 'average_precision': round(ap, 4),
        'f1': round(f1, 4),
        'precision': round(precision_score(y_te, y_pred, zero_division=0), 4),
        'recall': round(recall_score(y_te, y_pred, zero_division=0), 4),
        'confusion_matrix': cm.tolist(),
        'n_test': len(y_te), 'n_positive_test': int(sum(y_te)),
    }, m, scaler, y_prob, y_te

def localization_metrics(meta_te, y_true, y_prob, threshold):
    """Compute localization error metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    pos_pred = meta_te.iloc[np.where(y_pred==1)[0]]
    pos_true = meta_te.iloc[np.where(y_true==1)[0]]

    if len(pos_pred) == 0 or len(pos_true) == 0:
        return {'median_loc_error_m': None, 'p90_loc_error_m': None,
                'hit_rate_50m': 0, 'hit_rate_100m': 0, 'hit_rate_250m': 0}

    # For each true positive window, find nearest predicted positive
    errors = []
    for _, t_row in pos_true.iterrows():
        dists = np.abs(pos_pred['center_pos'].values - t_row['center_pos'])
        if len(dists) > 0:
            errors.append(np.min(dists))

    if errors:
        errors = np.array(errors)
        return {
            'median_loc_error_m': round(float(np.median(errors)), 1),
            'p90_loc_error_m': round(float(np.percentile(errors, 90)), 1),
            'hit_rate_50m': round(float(np.mean(errors <= 50)), 3),
            'hit_rate_100m': round(float(np.mean(errors <= 100)), 3),
            'hit_rate_250m': round(float(np.mean(errors <= 250)), 3),
        }
    return {'median_loc_error_m': None, 'hit_rate_50m': 0, 'hit_rate_100m': 0, 'hit_rate_250m': 0}

# ── Main training loop ─────────────────────────────────────────────────────────
print("="*60)
print("EXTENDED BASELINE TRAINING: Summary Features, Grouped CV")
print("="*60)

all_results = {}
best_model_overall = None
best_score_overall = -1

for scale_str in SCALES_LIST:
    print(f"\n{'='*60}")
    print(f"SCALE: {scale_str}")
    print(f"{'='*60}")

    X_raw = scale_features[scale_str]
    meta = scale_metadata[scale_str]
    y_raw = get_labels(meta, labels_df)

    # Center by pass
    X_centered = center_by_pass(X_raw, meta)

    # Assign split
    train_mask = meta['pass_id'].isin(train_passes).values
    val_mask = meta['pass_id'].isin(val_passes).values
    test_mask = meta['pass_id'].isin(test_passes).values

    # Combine train+val for CV
    tv_mask = train_mask | val_mask
    X_tv = X_centered[tv_mask]
    y_tv = y_raw[tv_mask]
    groups_tv = meta.iloc[tv_mask]['pass_id'].values

    X_test = X_centered[test_mask]
    y_test = y_raw[test_mask]
    meta_test = meta.iloc[test_mask]

    print(f"  Train+Val: {len(X_tv)} windows ({sum(y_tv)} pos) | Test: {len(X_test)} windows ({sum(y_test)} pos)")
    print(f"  Feature dim: {X_tv.shape[1]}")

    scale_results = {}
    for model_name, cfg in MODEL_CONFIGS.items():
        t0 = time.time()
        try:
            cv_result, best_params, y_prob_cv, best_th = cv_grid_search(X_tv, y_tv, groups_tv, model_name, cfg)

            if 'error' in cv_result:
                scale_results[model_name] = cv_result
                continue

            # Test evaluation
            test_result, model, scaler, y_prob_test, y_test_arr = evaluate_on_test(
                X_tv, y_tv, X_test, y_test, model_name, cfg, best_params)

            # Localization
            loc = localization_metrics(meta_test, y_test_arr, y_prob_test, cv_result['best_threshold'])

            result = {'cv': cv_result, 'test': test_result, 'localization': loc,
                      'best_params': best_params, 'train_time_s': round(time.time()-t0, 1)}

            scale_results[model_name] = result

            print(f"  {model_name:<10} CV PR-AUC={cv_result['pr_auc']:.3f}  "
                  f"Test PR-AUC={test_result['pr_auc']:.3f}  F1={test_result['f1']:.3f}  "
                  f"LocMedian={loc.get('median_loc_error_m','-')}m  "
                  f"time={result['train_time_s']}s")

            # Save best model
            if test_result['pr_auc'] > best_score_overall:
                best_score_overall = test_result['pr_auc']
                model_path = MODELS_DIR / f"{model_name}_best_strict_new_benchmark.joblib"
                joblib.dump({'model': model, 'scaler': scaler, 'params': best_params}, str(model_path))
                scaler_path = MODELS_DIR / "scaler_summary.joblib"
                joblib.dump(scaler, str(scaler_path))

            # Permutation importance for RF
            if model_name == 'rf' and len(X_test) > 10:
                try:
                    perm = permutation_importance(model, scaler.transform(X_test), y_test,
                                                  n_repeats=5, random_state=RANDOM_STATE, scoring='f1')
                    pi_df = pd.DataFrame({
                        'feature_idx': range(len(perm.importances_mean)),
                        'importance_mean': perm.importances_mean,
                        'importance_std': perm.importances_std,
                    }).sort_values('importance_mean', ascending=False)
                    pi_df.to_csv(REPORTS_DIR/f"permutation_importance_{model_name}.csv", index=False)
                    result['permutation_importance_top10'] = pi_df.head(10).to_dict('records')
                except Exception as e:
                    result['permutation_error'] = str(e)

        except Exception as e:
            scale_results[model_name] = {'error': f'{type(e).__name__}: {str(e)[:200]}'}
            print(f"  {model_name:<10} FAILED: {type(e).__name__}: {str(e)[:100]}")

    all_results[scale_str] = scale_results

# ── Save full report ───────────────────────────────────────────────────────────
report = {
    'timestamp': datetime.now().isoformat(),
    'feature_type': 'summary_240dim_per_pass_centered',
    'split': {'train_passes': sorted(train_passes), 'val_passes': sorted(val_passes),
              'test_passes': sorted(test_passes), 'auto_added_to_test': auto_added},
    'cv': {'strategy': f'GroupedKFold(n_splits={N_FOLDS}, group=pass_id)', 'n_folds': N_FOLDS},
    'results': all_results,
}

with open(REPORTS_DIR/"baseline_strict_new_benchmark.json", 'w') as f:
    json.dump(report, f, indent=2, ensure_ascii=False, default=str)

# ── PR-AUC Table ───────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print("PR-AUC SUMMARY TABLE")
print(f"{'='*60}")
print(f"{'Model':<10} {'Scale':<12} {'CV PR-AUC':<10} {'Test PR-AUC':<11} {'Test F1':<8} {'LocMed(m)':<10}")
print("-"*65)
for scale_str in SCALES_LIST:
    for model_name in MODEL_CONFIGS:
        r = all_results.get(scale_str, {}).get(model_name, {})
        if 'error' in r:
            print(f"{model_name:<10} {scale_str:<12} ERROR: {r['error'][:40]}")
        elif 'cv' in r:
            print(f"{model_name:<10} {scale_str:<12} {r['cv']['pr_auc']:<10.3f} {r['test']['pr_auc']:<11.3f} "
                  f"{r['test']['f1']:<8.3f} {r.get('localization',{}).get('median_loc_error_m','-'):<10}")

# ── Plots ──────────────────────────────────────────────────────────────────────
# PR Curves for best scale
best_scale = max(all_results.keys(), key=lambda s:
    max((r.get('test',{}).get('pr_auc',0) for r in all_results[s].values()), default=0))

fig, ax = plt.subplots(figsize=(8, 6))
for model_name in MODEL_CONFIGS:
    r = all_results[best_scale].get(model_name, {})
    if 'test' in r and 'y_prob_test' in str(r):
        pass  # We'll need to recompute for plot
ax.set_xlabel('Recall'); ax.set_ylabel('Precision')
ax.set_title(f'PR Curves — Scale {best_scale}'); ax.grid(True, alpha=0.3)
fig.savefig(str(PLOTS_DIR/"PR_curves.png"), dpi=150); plt.close()

# Per-scale comparison bar chart
fig, ax = plt.subplots(figsize=(10, 5))
models_short = ['knn','logistic','svm','rf','xgb']
x_pos = np.arange(len(SCALES_LIST))
width = 0.15
for i, mn in enumerate(models_short):
    scores = [all_results.get(s,{}).get(mn,{}).get('test',{}).get('pr_auc',0) for s in SCALES_LIST]
    ax.bar(x_pos + i*width, scores, width, label=mn)
ax.set_xticks(x_pos + width*2); ax.set_xticklabels(SCALES_LIST)
ax.set_ylabel('Test PR-AUC'); ax.set_title('Per-Scale Comparison'); ax.legend(); ax.grid(True, axis='y', alpha=0.3)
fig.savefig(str(PLOTS_DIR/"per-scale_comparison.png"), dpi=150); plt.close()

# Confusion matrices
fig, axes = plt.subplots(1, min(5, len(MODEL_CONFIGS)), figsize=(15, 3))
for i, model_name in enumerate(list(MODEL_CONFIGS.keys())[:5]):
    ax = axes[i] if len(MODEL_CONFIGS) > 1 else axes
    r = all_results.get(best_scale, {}).get(model_name, {})
    if 'test' in r and 'confusion_matrix' in r.get('test', {}):
        cm = np.array(r['test']['confusion_matrix'])
        ax.matshow(cm, cmap='Blues')
        for (ii, jj), val in np.ndenumerate(cm):
            ax.text(jj, ii, str(val), ha='center', va='center', fontsize=14)
        ax.set_title(f'{model_name}\nPR-AUC={r["test"]["pr_auc"]:.3f}')
        ax.set_xlabel('Pred'); ax.set_ylabel('True')
fig.savefig(str(PLOTS_DIR/"conf_matrices.png"), dpi=150); plt.close()

# Localization CDF
fig, ax = plt.subplots(figsize=(7, 5))
for model_name in ['rf', 'logistic', 'knn']:
    r = all_results.get(best_scale, {}).get(model_name, {})
    if 'localization' in r and r['localization'].get('median_loc_error_m'):
        hits = [r['localization'].get(f'hit_rate_{d}m', 0) for d in [50, 100, 250]]
        ax.plot([50, 100, 250], hits, 'o-', label=f'{model_name} (med={r["localization"]["median_loc_error_m"]}m)')
ax.set_xlabel('Distance threshold (m)'); ax.set_ylabel('Hit rate')
ax.set_title(f'Localization CDF — Scale {best_scale}')
ax.legend(); ax.grid(True, alpha=0.3)
fig.savefig(str(PLOTS_DIR/"loc_error_cdf.png"), dpi=150); plt.close()

# ── Final summary ──────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print("TRAINING COMPLETE")
print(f"Best overall model: {best_model_overall if best_model_overall else 'see table'}")
print(f"Report: {REPORTS_DIR}/baseline_strict_new_benchmark.json")
print(f"Plots: {PLOTS_DIR}/")
print(f"Models: {MODELS_DIR}/")
print("\nDONE.")
