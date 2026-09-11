"""Compare energy-only, statistical-only, and combined features on Region 5."""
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
WS = Path("d:/RAILWAY/workspace/region5")

features_df = pd.read_parquet(WS / "data_processed/features_region5_combined.parquet")
labels_df = pd.read_csv(WS / "data_processed/labels_strict60_region5.csv")

energy_cols = [c for c in features_df.columns if c.startswith('b')]
stat_cols = [c for c in features_df.columns if any(c.endswith(s) for s in
    ['rms','std','mean','skew','peak','crest_factor','clearance_factor','impulse_factor'])]
stat_cols = [c for c in stat_cols if not c.startswith('b')]  # exclude energy cols

feature_sets = {
    'energy (30)': energy_cols,
    'statistical (24)': stat_cols,
    'combined (54)': energy_cols + stat_cols,
}

features_df['_key'] = (features_df['pass_id'] + '_' +
                        features_df['center_pos'].round(1).astype(str))
key2idx = {k: i for i, k in enumerate(features_df['_key'].values)}
X_cache = features_df  # all features pre-loaded

for target in ['tamping', 'surfacing']:
    print(f"\n{'='*70}")
    print(f"TARGET: {target}")
    print(f"{'='*70}")

    tgt = labels_df[labels_df['maintenance_type'].str.contains(target, na=False)]
    tgt['_key'] = tgt['pass_id'] + '_' + tgt['center_pos'].round(1).astype(str)
    pos_set = set(tgt['_key']) & set(key2idx.keys())
    if len(pos_set) < 3: continue

    pos_idx = np.array([key2idx[k] for k in pos_set], dtype=int)
    neg_pool = [k for k in features_df['_key'] if k not in pos_set]
    rng = np.random.RandomState(42)
    N_NEG = 20000
    neg_idx = np.array([key2idx[neg_pool[i]] for i in
                       rng.choice(len(neg_pool), N_NEG, replace=False)], dtype=int)

    all_idx = np.concatenate([pos_idx, neg_idx])
    y_all = np.array([1]*len(pos_idx) + [0]*len(neg_idx))
    pass_arr = features_df['pass_id'].values[all_idx]

    pos_per_pass = {p: int(y_all[pass_arr==p].sum()) for p in np.unique(pass_arr)}
    fold_passes = sorted([p for p,c in pos_per_pass.items() if c>=5],
                         key=lambda p:-pos_per_pass[p])[:40]
    baseline_pr = len(pos_idx) / len(all_idx)
    print(f"Positives: {len(pos_idx)}, Negatives: {N_NEG}, Baseline PR: {baseline_pr:.4f}")
    print(f"Folds: {len(fold_passes)}")

    print(f"\n{'Feature Set':<20} {'kNN PR':>10} {'LR PR':>10} {'SVM PR':>10} {'kNN ROC':>10} {'Time':>8}")
    print("-" * 72)

    for fname, fcols in feature_sets.items():
        X = X_cache[fcols].values.astype(np.float32)
        # Scale + PCA
        scaler = StandardScaler()
        X_s = scaler.fit_transform(X[all_idx])
        pca = PCA(n_components=min(50, len(fcols)), random_state=42)
        X_pca = pca.fit_transform(X_s)

        res = {'knn': [], 'lr': [], 'svm': []}
        t0 = time.time()
        for tp in fold_passes:
            te = pass_arr == tp; tr = ~te
            if te.sum()<2 or y_all[tr].sum()<1: continue
            Xtr, ytr = X_pca[tr], y_all[tr]
            Xte, yte = X_pca[te], y_all[te]
            hb = len(np.unique(yte))>1

            knn = KNeighborsClassifier(n_neighbors=min(5,len(ytr)-1))
            knn.fit(Xtr, ytr); pk = knn.predict_proba(Xte)[:,1]
            res['knn'].append({'pr': average_precision_score(yte,pk),
                               'roc': roc_auc_score(yte,pk) if hb else np.nan})

            lr = LogisticRegression(C=1.0, max_iter=2000)
            lr.fit(Xtr, ytr); pl = lr.predict_proba(Xte)[:,1]
            res['lr'].append({'pr': average_precision_score(yte,pl),
                              'roc': roc_auc_score(yte,pl) if hb else np.nan})

            svm = CalibratedClassifierCV(
                LinearSVC(C=1.0,max_iter=5000,dual=False,random_state=42), cv=3)
            svm.fit(Xtr, ytr); ps = svm.predict_proba(Xte)[:,1]
            res['svm'].append({'pr': average_precision_score(yte,ps),
                               'roc': roc_auc_score(yte,ps) if hb else np.nan})

        elapsed = time.time() - t0
        knn_pr = np.mean([r['pr'] for r in res['knn']])
        lr_pr = np.mean([r['pr'] for r in res['lr']])
        svm_pr = np.mean([r['pr'] for r in res['svm']])
        knn_roc = np.mean([r['roc'] for r in res['knn'] if not np.isnan(r['roc'])])
        print(f"{fname:<20} {knn_pr:>10.4f} {lr_pr:>10.4f} {svm_pr:>10.4f} {knn_roc:>10.4f} {elapsed:>7.0f}s")

        # Save
        with open(WS / f"experiments/results/{target}_{fname.split()[0]}_comparison.json", 'w') as f:
            json.dump({m: res[m] for m in res}, f, indent=2, default=str)

print("\nDone.")
