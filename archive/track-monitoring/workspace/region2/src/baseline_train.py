"""
Baseline Training: k-NN, LR, SVM, RandomForest on energy-only features.
Grouped CV by pass_id. Evaluates strict and loose label modes.
"""
import sys, os, json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
import joblib
from datetime import datetime

from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.metrics import (precision_recall_curve, auc, f1_score, confusion_matrix,
                             precision_score, recall_score, roc_auc_score, classification_report)
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────────────────────────────
WORKSPACE = Path(r"d:/RAILWAY/workspace/region2")
PER_PASS_DIR = WORKSPACE / "data_processed/windows_benchmark_multiscale"
MASTER_MANIFEST = WORKSPACE / "data_processed/manifest_windows_benchmark_multiscale.csv"
LABELS_STRICT = WORKSPACE / "data_processed/labels_benchmark_strict.csv"
LABELS_LOOSE = WORKSPACE / "data_processed/labels_benchmark_loose.csv"
MODELS_DIR = WORKSPACE / "experiments/models"
REPORTS_DIR = WORKSPACE / "experiments/reports"
for d in [MODELS_DIR, REPORTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Parameters ─────────────────────────────────────────────────────────────────
RANDOM_STATE = 42
N_FOLDS = 5
SCALES = [50, 125, 250]

MODEL_CONFIGS = {
    'knn': {
        'model': lambda: KNeighborsClassifier(weights='distance'),
        'params': {'n_neighbors': [3, 5, 7, 9]},
    },
    'logistic': {
        'model': lambda: LogisticRegression(penalty='l2', solver='liblinear', max_iter=2000, class_weight='balanced', random_state=RANDOM_STATE),
        'params': {'C': [0.1, 0.62, 1.0, 10.0]},
    },
    'svm': {
        'model': lambda: SVC(kernel='rbf', probability=True, class_weight='balanced', random_state=RANDOM_STATE),
        'params': {'C': [1.0, 10.0], 'gamma': [0.01, 0.001]},
    },
    'rf': {
        'model': lambda: RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=RANDOM_STATE, n_jobs=1),
        'params': {'max_depth': [None, 10, 20]},
    },
}

# ── Helper: load features from HDF5 ────────────────────────────────────────────
def load_features_from_hdf5(pass_ids):
    """Load all feature vectors from per-pass HDF5 files, return DataFrame."""
    rows = []
    for pid in pass_ids:
        h5_path = PER_PASS_DIR / f"{pid}.h5"
        if not h5_path.exists():
            print(f"  WARNING: {h5_path} not found")
            continue
        with h5py.File(str(h5_path), 'r') as f:
            for grp_name in f.keys():
                grp = f[grp_name]
                fv = grp['feature_vector'][:]
                rows.append({
                    'window_id': grp.attrs['window_id'],
                    'pass_id': pid,
                    'window_size': int(grp.attrs['window_size']),
                    'center_pos': float(grp.attrs['center_pos']),
                    'feature_vector': fv,
                    'feature_vector_length': int(grp.attrs['feature_vector_length']),
                })
    return pd.DataFrame(rows)

def train_and_evaluate(X, y, groups, model_name, model_fn, param_grid, scale_name='all'):
    """Train with GroupKFold, return best model + metrics."""
    best_score = -1
    best_model = None
    best_params = None
    all_y_true = []
    all_y_prob = []
    fold_metrics = []

    group_kfold = GroupKFold(n_splits=N_FOLDS)

    for C_val in param_grid.get('C', [None]):
        for gamma_val in param_grid.get('gamma', [None]):
            for k_val in param_grid.get('n_neighbors', [None]):
                for d_val in param_grid.get('max_depth', [None]):
                    # Build model
                    kwargs = {'random_state': RANDOM_STATE} if 'random_state' in model_fn.__code__.co_varnames else {}
                    if C_val is not None: kwargs['C'] = C_val
                    if gamma_val is not None: kwargs['gamma'] = gamma_val
                    if k_val is not None: kwargs['n_neighbors'] = k_val
                    if d_val is not None: kwargs['max_depth'] = d_val

                    model = model_fn()
                    # Override params
                    if C_val is not None and hasattr(model, 'C'): model.C = C_val
                    if gamma_val is not None and hasattr(model, 'gamma'): model.gamma = gamma_val
                    if k_val is not None and hasattr(model, 'n_neighbors'): model.n_neighbors = k_val
                    if d_val is not None and hasattr(model, 'max_depth'): model.max_depth = d_val

                    # Re-create with correct params
                    if model_name == 'knn':
                        model = KNeighborsClassifier(n_neighbors=k_val or 5, weights='distance')
                    elif model_name == 'logistic':
                        model = LogisticRegression(C=C_val or 1.0, penalty='l2', solver='liblinear',
                                                   max_iter=2000, class_weight='balanced', random_state=RANDOM_STATE)
                    elif model_name == 'svm':
                        model = SVC(C=C_val or 1.0, gamma=gamma_val or 0.01, kernel='rbf',
                                   probability=True, class_weight='balanced', random_state=RANDOM_STATE)
                    elif model_name == 'rf':
                        model = RandomForestClassifier(n_estimators=200, max_depth=d_val, class_weight='balanced',
                                                       random_state=RANDOM_STATE, n_jobs=1)

                    y_pred_prob = np.zeros(len(y))
                    y_pred = np.zeros(len(y))
                    fold_scores = []

                    for fold_i, (train_idx, val_idx) in enumerate(group_kfold.split(X, y, groups)):
                        X_tr, X_val = X[train_idx], X[val_idx]
                        y_tr, y_val = y[train_idx], y[val_idx]

                        # Handle edge case: only 1 class in training
                        if len(set(y_tr)) < 2:
                            continue

                        scaler = StandardScaler()
                        X_tr_s = scaler.fit_transform(X_tr)
                        X_val_s = scaler.transform(X_val)

                        model.fit(X_tr_s, y_tr)
                        y_pred_prob[val_idx] = model.predict_proba(X_val_s)[:, 1]
                        y_pred[val_idx] = model.predict(X_val_s)

                        if len(set(y_val)) >= 2:
                            fold_scores.append(f1_score(y_val, y_pred[val_idx], zero_division=0))

                    if len(fold_scores) == 0:
                        continue

                    avg_f1 = np.mean(fold_scores)
                    if avg_f1 > best_score:
                        best_score = avg_f1
                        best_params = {'C': C_val, 'gamma': gamma_val, 'n_neighbors': k_val, 'max_depth': d_val}
                        all_y_true = y.copy()
                        all_y_prob = y_pred_prob.copy()
                        # Refit on all data for best model
                        scaler = StandardScaler()
                        X_s = scaler.fit_transform(X)
                        model.fit(X_s, y)
                        best_model = (model, scaler)

    if best_model is None or len(all_y_true) == 0 or len(set(all_y_true)) < 2:
        return {'model_name': model_name, 'scale': scale_name, 'error': 'No valid model', 'best_params': best_params}

    # Metrics
    precision, recall, thresholds = precision_recall_curve(all_y_true, all_y_prob)
    pr_auc = auc(recall, precision)
    roc_auc = roc_auc_score(all_y_true, all_y_prob)

    # F1 at best threshold
    f1_scores = 2 * precision * recall / (precision + recall + 1e-10)
    best_f1_idx = np.argmax(f1_scores)
    best_f1 = f1_scores[best_f1_idx]
    best_threshold = thresholds[best_f1_idx] if best_f1_idx < len(thresholds) else 0.5

    # Precision @ recall=0.8
    target_recall = 0.8
    idx_r80 = np.argmin(np.abs(recall - target_recall))
    prec_at_r80 = precision[idx_r80] if idx_r80 < len(precision) else 0.0

    # Recall @ precision=0.8
    target_prec = 0.8
    idx_p80 = np.argmin(np.abs(precision - target_prec))
    rec_at_p80 = recall[idx_p80] if idx_p80 < len(recall) else 0.0

    y_pred_best = (all_y_prob >= best_threshold).astype(int)
    cm = confusion_matrix(all_y_true, y_pred_best)

    result = {
        'model_name': model_name,
        'scale': scale_name,
        'best_params': {k: v for k, v in best_params.items() if v is not None},
        'pr_auc': round(pr_auc, 4),
        'roc_auc': round(roc_auc, 4),
        'best_f1': round(float(best_f1), 4),
        'best_threshold': round(float(best_threshold), 4),
        'precision_at_recall_0.8': round(float(prec_at_r80), 4),
        'recall_at_precision_0.8': round(float(rec_at_p80), 4),
        'precision': round(precision_score(all_y_true, y_pred_best, zero_division=0), 4),
        'recall': round(recall_score(all_y_true, y_pred_best, zero_division=0), 4),
        'confusion_matrix': cm.tolist(),
        'n_samples': len(all_y_true),
        'n_positive': int(sum(all_y_true)),
        'n_negative': int(len(all_y_true) - sum(all_y_true)),
    }

    # Permutation importance for best model
    if model_name in ['rf', 'logistic']:
        try:
            perm = permutation_importance(best_model[0], best_model[1].transform(X), y,
                                          n_repeats=5, random_state=RANDOM_STATE, scoring='f1')
            result['permutation_importance_mean'] = perm.importances_mean.tolist()
            result['permutation_importance_std'] = perm.importances_std.tolist()
        except Exception:
            pass

    return result

# ── Main ───────────────────────────────────────────────────────────────────────
print("="*60)
print("BASELINE TRAINING: Energy-only features, Grouped CV")
print("="*60)

for label_mode, label_path in [('strict', LABELS_STRICT), ('loose', LABELS_LOOSE)]:
    print(f"\n{'='*60}")
    print(f"LABEL MODE: {label_mode}")
    print(f"{'='*60}")

    # Load labels
    labels_df = pd.read_csv(label_path)
    pass_ids = sorted(labels_df['pass_id'].unique())
    print(f"Passes: {pass_ids}")
    print(f"Labels: {labels_df['label'].value_counts().to_dict()}")

    if labels_df['label'].nunique() < 2:
        print("SKIP: Only 1 class present. Cannot train classifier.")
        continue

    # Load features from HDF5
    features_df = load_features_from_hdf5(pass_ids)
    if len(features_df) == 0:
        print("SKIP: No features loaded.")
        continue

    # Merge labels and features — use only label columns we need
    label_cols = ['window_id', 'pass_id', 'label', 'matched_event_id', 'maintenance_type', 'spatial_dist_m', 'time_diff_days']
    labels_subset = labels_df[[c for c in label_cols if c in labels_df.columns]]
    merged = labels_subset.merge(features_df[['window_id', 'feature_vector', 'window_size']], on='window_id', how='inner')
    print(f"Merged: {len(merged)} windows")

    # ── All-scales (combined) ────────────────────────────────────────────
    print(f"\n--- All Scales Combined ---")
    X_list = [np.array(v) for v in merged['feature_vector']]
    # Pad to max length
    max_len = max(len(v) for v in X_list)
    X = np.zeros((len(X_list), max_len))
    for i, v in enumerate(X_list):
        X[i, :len(v)] = v
    y = merged['label'].values
    groups = merged['pass_id'].values

    all_scale_results = []
    for m_name, m_cfg in MODEL_CONFIGS.items():
        print(f"  Training {m_name}...")
        r = train_and_evaluate(X, y, groups, m_name, m_cfg['model'], m_cfg['params'], 'all')
        all_scale_results.append(r)
        if 'error' not in r:
            print(f"    PR-AUC={r['pr_auc']:.3f}  F1={r['best_f1']:.3f}  P@R08={r['precision_at_recall_0.8']:.3f}")

    # ── Per-scale ────────────────────────────────────────────────────────
    per_scale_results = {}
    for scale in SCALES:
        merged_s = merged[merged['window_size'] == scale]
        if len(merged_s) < 10 or merged_s['label'].nunique() < 2:
            print(f"\n--- Scale {scale}m: SKIP (insufficient data: {len(merged_s)} windows, {merged_s['label'].nunique()} classes)")
            continue

        print(f"\n--- Scale {scale}m: {len(merged_s)} windows ---")
        X_list_s = [np.array(v) for v in merged_s['feature_vector']]
        max_len_s = max(len(v) for v in X_list_s)
        X_s = np.zeros((len(X_list_s), max_len_s))
        for i, v in enumerate(X_list_s):
            X_s[i, :len(v)] = v
        y_s = merged_s['label'].values
        groups_s = merged_s['pass_id'].values

        scale_results = []
        for m_name, m_cfg in MODEL_CONFIGS.items():
            print(f"  Training {m_name}...")
            r = train_and_evaluate(X_s, y_s, groups_s, m_name, m_cfg['model'], m_cfg['params'], str(scale))
            scale_results.append(r)
            if 'error' not in r:
                print(f"    PR-AUC={r['pr_auc']:.3f}  F1={r['best_f1']:.3f}  P@R08={r['precision_at_recall_0.8']:.3f}")
        per_scale_results[str(scale)] = scale_results

    # ── Save outputs ─────────────────────────────────────────────────────
    output = {
        'label_mode': label_mode,
        'timestamp': datetime.now().isoformat(),
        'n_samples': len(merged),
        'n_passes': len(pass_ids),
        'feature_type': 'energy_only_triaxial_concat',
        'cv_strategy': f'GroupedKFold(n_splits={N_FOLDS}, group=pass_id)',
        'all_scales': all_scale_results,
        'per_scale': per_scale_results,
    }

    report_path = REPORTS_DIR / f"baseline_results_{label_mode}.json"
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nReport saved: {report_path}")

    # ── Best model summary ───────────────────────────────────────────────
    valid_results = [r for r in all_scale_results if 'error' not in r]
    if valid_results:
        best = max(valid_results, key=lambda r: r['pr_auc'])
        print(f"\nBEST MODEL ({label_mode}): {best['model_name']}  PR-AUC={best['pr_auc']:.3f}  F1={best['best_f1']:.3f}")
        print(f"  Params: {best['best_params']}")
        print(f"  CM: {best['confusion_matrix']}")

# ── Summary table ──────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"RESULTS SUMMARY")
print(f"{'='*60}")

for label_mode in ['strict', 'loose']:
    report_path = REPORTS_DIR / f"baseline_results_{label_mode}.json"
    if not report_path.exists():
        continue
    with open(report_path, 'r') as f:
        data = json.load(f)

    print(f"\n{label_mode.upper()} MODE:")
    print(f"{'Model':<12} {'Scale':<6} {'PR-AUC':<8} {'F1':<8} {'P@R0.8':<8} {'R@P0.8':<8} {'Params'}")
    print("-"*90)
    for r in data['all_scales']:
        if 'error' in r:
            print(f"{r['model_name']:<12} {'all':<6} ERROR: {r['error']}")
        else:
            print(f"{r['model_name']:<12} {'all':<6} {r['pr_auc']:<8.3f} {r['best_f1']:<8.3f} "
                  f"{r['precision_at_recall_0.8']:<8.3f} {r['recall_at_precision_0.8']:<8.3f} "
                  f"{r['best_params']}")

    # Per-scale
    for scale, results in data.get('per_scale', {}).items():
        for r in results:
            if 'error' in r: continue
            print(f"{r['model_name']:<12} {scale+'m':<6} {r['pr_auc']:<8.3f} {r['best_f1']:<8.3f} "
                  f"{r['precision_at_recall_0.8']:<8.3f} {r['recall_at_precision_0.8']:<8.3f} "
                  f"{r['best_params']}")

print("\nDONE.")
