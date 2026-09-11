"""
Region 5 LOPO evaluation — reads saved features and labels.
Alisjahbana (2024) pipeline: signal energy + PCA top-50 + kNN/LR/SVM.
"""
import json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings('ignore')

WORKSPACE = Path("d:/RAILWAY/workspace/region5")

features_df = pd.read_parquet(WORKSPACE / "data_processed/features_region5_energy.parquet")
labels_df = pd.read_csv(WORKSPACE / "data_processed/labels_strict60_region5.csv")

feat_cols = [c for c in features_df.columns if c.startswith('b')]
print(f"Features: {len(features_df)} records, {len(feat_cols)} cols")
print(f"Labels: {len(labels_df)}")

# Build key mapping
features_df['_key'] = (features_df['pass_id'] + '_' +
                        features_df['center_pos'].round(1).astype(str))
key2idx = {k: i for i, k in enumerate(features_df['_key'].values)}

# Focus on tamping
for target in ['tamping', 'surfacing']:
    print(f"\n{'='*60}")
    print(f"Target: {target}")
    print(f"{'='*60}")

    tgt_labels = labels_df[labels_df['maintenance_type'].str.contains(target, na=False)]
    tgt_labels['_key'] = (tgt_labels['pass_id'] + '_' +
                           tgt_labels['center_pos'].round(1).astype(str))
    pos_key_set = set(tgt_labels['_key']) & set(key2idx.keys())
    print(f"Positive windows: {len(pos_key_set)}")

    if len(pos_key_set) < 3:
        print("SKIP: too few positives")
        continue

    pos_idx = np.array([key2idx[k] for k in pos_key_set], dtype=int)

    # Subsample negatives
    all_keys = list(features_df['_key'])
    neg_pool = [k for k in all_keys if k not in pos_key_set]
    rng = np.random.RandomState(42)
    MAX_NEG = 10000
    if len(neg_pool) > MAX_NEG:
        neg_idx = np.array([key2idx[neg_pool[i]] for i in
                           rng.choice(len(neg_pool), MAX_NEG, replace=False)], dtype=int)
    else:
        neg_idx = np.array([key2idx[k] for k in neg_pool], dtype=int)

    # Build dataset
    X_all = features_df[feat_cols].values.astype(np.float32)
    all_idx = np.concatenate([pos_idx, neg_idx])
    y_all = np.array([1]*len(pos_idx) + [0]*len(neg_idx))
    pass_ids_all = features_df['pass_id'].values[all_idx]
    all_unique_passes = np.unique(pass_ids_all)

    # Select evaluation passes (need >=5 positives to be test fold)
    pos_per_pass = {}
    for p in all_unique_passes:
        mask = pass_ids_all == p
        pos_per_pass[p] = int(y_all[mask].sum())

    MAX_FOLDS = 60
    fold_passes = sorted([p for p, c in pos_per_pass.items() if c >= 5],
                         key=lambda p: -pos_per_pass[p])[:MAX_FOLDS]

    print(f"Dataset: {len(all_idx)} samples ({len(pos_idx)}+, {len(neg_idx)}-)")
    print(f"Passes with >=5 positives: {len([p for p,c in pos_per_pass.items() if c>=5])}")
    print(f"Using {len(fold_passes)} LOPO folds")

    if len(fold_passes) < 3:
        print("SKIP: too few folds")
        continue

    # Scale + PCA
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_all[all_idx])
    pca = PCA(n_components=min(50, len(feat_cols)), random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    results = {'knn': [], 'lr': [], 'svm': []}
    for fi, tp in enumerate(fold_passes):
        test_mask = pass_ids_all == tp
        train_mask = ~test_mask
        if test_mask.sum() < 2 or y_all[train_mask].sum() < 1:
            continue

        X_tr, y_tr = X_pca[train_mask], y_all[train_mask]
        X_te, y_te = X_pca[test_mask], y_all[test_mask]
        has_both = len(np.unique(y_te)) > 1

        # kNN
        knn = KNeighborsClassifier(n_neighbors=min(5, len(y_tr)-1))
        knn.fit(X_tr, y_tr)
        pk = knn.predict_proba(X_te)[:, 1]
        results['knn'].append({'pr': average_precision_score(y_te, pk),
                               'roc': roc_auc_score(y_te, pk) if has_both else np.nan,
                               'n': len(y_te), 'n_pos': int(y_te.sum())})

        # LR
        lr = LogisticRegression(C=1.0, max_iter=2000)
        lr.fit(X_tr, y_tr)
        pl = lr.predict_proba(X_te)[:, 1]
        results['lr'].append({'pr': average_precision_score(y_te, pl),
                              'roc': roc_auc_score(y_te, pl) if has_both else np.nan,
                              'n': len(y_te), 'n_pos': int(y_te.sum())})

        # LinearSVM
        svm = CalibratedClassifierCV(
            LinearSVC(C=1.0, max_iter=5000, dual=False, random_state=42), cv=3)
        svm.fit(X_tr, y_tr)
        ps = svm.predict_proba(X_te)[:, 1]
        results['svm'].append({'pr': average_precision_score(y_te, ps),
                               'roc': roc_auc_score(y_te, ps) if has_both else np.nan,
                               'n': len(y_te), 'n_pos': int(y_te.sum())})

        if (fi + 1) % 15 == 0:
            print(f"  [{fi+1}/{len(fold_passes)}] {tp}: "
                  f"kNN={results['knn'][-1]['pr']:.3f} "
                  f"LR={results['lr'][-1]['pr']:.3f} "
                  f"SVM={results['svm'][-1]['pr']:.3f}")

    # Summary
    print(f"\n{'Model':<10} {'Mean PR-AUC':>12} {'Std PR':>10} {'Mean ROC':>12} {'Folds':>6}")
    print("-" * 55)
    for model in ['knn', 'lr', 'svm']:
        if results[model]:
            prs = [r['pr'] for r in results[model]]
            rocs = [r['roc'] for r in results[model] if not np.isnan(r['roc'])]
            print(f"{model.upper():<10} {np.mean(prs):>12.4f} {np.std(prs):>10.4f} "
                  f"{np.mean(rocs) if rocs else np.nan:>12.4f} {len(prs):>6}")

    # Save
    with open(WORKSPACE / f"experiments/results/lopo_{target}_region5.json", 'w') as f:
        json.dump({m: results[m] for m in results}, f, indent=2, default=str)

print("\nDone.")
