"""
Region 5 LOPO evaluation v2 — balanced negatives, permutation test, pooled eval.
Alisjahbana (2024) pipeline: signal energy + PCA + kNN/LR/SVM.
"""
import json, time, warnings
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
RNG = np.random.RandomState(42)

features_df = pd.read_parquet(WORKSPACE / "data_processed/features_region5_energy.parquet")
labels_df = pd.read_csv(WORKSPACE / "data_processed/labels_strict60_region5.csv")

feat_cols = [c for c in features_df.columns if c.startswith('b')]
print(f"Features: {len(features_df)} records, {len(feat_cols)} cols")
print(f"Labels: {len(labels_df)}")

features_df['_key'] = (features_df['pass_id'] + '_' +
                        features_df['center_pos'].round(1).astype(str))
key2idx = {k: i for i, k in enumerate(features_df['_key'].values)}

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
    all_keys = list(features_df['_key'])
    neg_pool = [k for k in all_keys if k not in pos_key_set]

    # Use ALL negatives for proper evaluation
    neg_idx = np.array([key2idx[k] for k in neg_pool], dtype=int)
    print(f"Negatives: {len(neg_idx)}")

    X_all = features_df[feat_cols].values.astype(np.float32)
    all_idx = np.concatenate([pos_idx, neg_idx])
    y_all = np.array([1]*len(pos_idx) + [0]*len(neg_idx))
    pass_ids_all = features_df['pass_id'].values[all_idx]

    # Select evaluation passes
    pos_per_pass = {}
    for p in np.unique(pass_ids_all):
        mask = pass_ids_all == p
        pos_per_pass[p] = int(y_all[mask].sum())

    MAX_FOLDS = 50
    fold_passes = sorted([p for p, c in pos_per_pass.items() if c >= 5],
                         key=lambda p: -pos_per_pass[p])[:MAX_FOLDS]
    print(f"Passes with >=5 positives: {len([p for p,c in pos_per_pass.items() if c>=5])}")
    print(f"Dataset: {len(all_idx)} ({len(pos_idx)}+ / {len(neg_idx)}-), "
          f"baseline PR-AUC={len(pos_idx)/len(all_idx):.4f}")
    print(f"Using {len(fold_passes)} LOPO folds")

    if len(fold_passes) < 3:
        print("SKIP: too few folds")
        continue

    # Scale + PCA
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_all[all_idx])
    pca = PCA(n_components=min(50, len(feat_cols)), random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    print(f"PCA explained variance: {pca.explained_variance_ratio_.sum():.3f}")

    # ── LOPO Evaluation ──
    results = {'knn': [], 'lr': [], 'svm': []}
    all_y_true, all_y_knn, all_y_lr, all_y_svm = [], [], [], []

    t0 = time.time()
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
        results['knn'].append({'test_pass': tp, 'pr': average_precision_score(y_te, pk),
                               'roc': roc_auc_score(y_te, pk) if has_both else np.nan,
                               'n_test': len(y_te), 'n_pos': int(y_te.sum())})
        all_y_true.extend(y_te); all_y_knn.extend(pk)

        # LR
        lr = LogisticRegression(C=1.0, max_iter=2000)
        lr.fit(X_tr, y_tr)
        pl = lr.predict_proba(X_te)[:, 1]
        results['lr'].append({'test_pass': tp, 'pr': average_precision_score(y_te, pl),
                              'roc': roc_auc_score(y_te, pl) if has_both else np.nan,
                              'n_test': len(y_te), 'n_pos': int(y_te.sum())})
        all_y_lr.extend(pl)

        # LinearSVM (on subsampled negatives for speed)
        svm = CalibratedClassifierCV(
            LinearSVC(C=1.0, max_iter=5000, dual=False, random_state=42), cv=3)
        svm.fit(X_tr, y_tr)
        ps = svm.predict_proba(X_te)[:, 1]
        results['svm'].append({'test_pass': tp, 'pr': average_precision_score(y_te, ps),
                               'roc': roc_auc_score(y_te, ps) if has_both else np.nan,
                               'n_test': len(y_te), 'n_pos': int(y_te.sum())})
        all_y_svm.extend(ps)

        if (fi + 1) % 15 == 0:
            elapsed = time.time() - t0
            print(f"  [{fi+1}/{len(fold_passes)}] {tp[-12:]}: "
                  f"kNN={results['knn'][-1]['pr']:.3f} "
                  f"LR={results['lr'][-1]['pr']:.3f} "
                  f"SVM={results['svm'][-1]['pr']:.3f} "
                  f"({elapsed:.0f}s)")

    elapsed = time.time() - t0
    print(f"  Completed in {elapsed:.0f}s")

    # ── Per-fold summary ──
    print(f"\n{'Model':<10} {'Mean PR':>10} {'Std PR':>10} {'Mean ROC':>10} {'Pooled PR':>10} {'Pooled ROC':>10} {'Folds':>6}")
    print("-" * 72)
    for model, all_preds in [('knn', all_y_knn), ('lr', all_y_lr), ('svm', all_y_svm)]:
        if results[model]:
            prs = [r['pr'] for r in results[model]]
            rocs = [r['roc'] for r in results[model] if not np.isnan(r['roc'])]
            pooled_pr = average_precision_score(all_y_true, all_preds)
            pooled_roc = roc_auc_score(all_y_true, all_preds)
            print(f"{model.upper():<10} {np.mean(prs):>10.4f} {np.std(prs):>10.4f} "
                  f"{np.mean(rocs) if rocs else np.nan:>10.4f} {pooled_pr:>10.4f} {pooled_roc:>10.4f} {len(prs):>6}")

    # ── Worst/best folds ──
    for model in ['knn', 'lr', 'svm']:
        worst = sorted(results[model], key=lambda x: x['pr'])[:3]
        best = sorted(results[model], key=lambda x: -x['pr'])[:3]
        print(f"\n{model} worst folds: {[(r['test_pass'][-12:], round(r['pr'], 3)) for r in worst]}")
        print(f"{model} best folds:  {[(r['test_pass'][-12:], round(r['pr'], 3)) for r in best]}")

    # ── Permutation test (kNN only, 200 shuffles) ──
    print(f"\n{'='*50}")
    print("PERMUTATION TEST (kNN, 200 shuffles)")
    print(f"{'='*50}")
    N_PERM = 200
    perm_prs = []
    t0 = time.time()

    for pi in range(N_PERM):
        y_shuffled = y_all.copy()
        RNG.shuffle(y_shuffled)

        fold_prs = []
        for tp in fold_passes:
            test_mask = pass_ids_all == tp
            train_mask = ~test_mask
            if test_mask.sum() < 2 or y_shuffled[train_mask].sum() < 1:
                continue
            knn = KNeighborsClassifier(n_neighbors=5)
            knn.fit(X_pca[train_mask], y_shuffled[train_mask])
            pk = knn.predict_proba(X_pca[test_mask])[:, 1]
            if len(np.unique(y_shuffled[test_mask])) > 1:
                fold_prs.append(average_precision_score(y_shuffled[test_mask], pk))

        if fold_prs:
            perm_prs.append(np.mean(fold_prs))

        if (pi + 1) % 50 == 0:
            print(f"  [{pi+1}/{N_PERM}] mean perm PR={np.mean(perm_prs):.4f} "
                  f"(real={np.mean([r['pr'] for r in results['knn']]):.4f}) "
                  f"({time.time()-t0:.0f}s)")

    perm_prs = np.array(perm_prs)
    real_mean = np.mean([r['pr'] for r in results['knn']])
    p_value = (perm_prs >= real_mean).mean()
    print(f"\nPermutation results: mean={perm_prs.mean():.4f}±{perm_prs.std():.4f}")
    print(f"Real kNN PR-AUC: {real_mean:.4f}")
    print(f"Permutation p-value: {p_value:.4f} ({'SIGNIFICANT' if p_value < 0.05 else 'NOT significant'})")

    # Save
    out = {m: results[m] for m in results}
    out['permutation'] = {'n': N_PERM, 'mean': float(perm_prs.mean()),
                          'std': float(perm_prs.std()), 'p_value': float(p_value)}
    with open(WORKSPACE / f"experiments/results/lopo_{target}_region5_v2.json", 'w') as f:
        json.dump(out, f, indent=2, default=str)

print("\nDone.")
