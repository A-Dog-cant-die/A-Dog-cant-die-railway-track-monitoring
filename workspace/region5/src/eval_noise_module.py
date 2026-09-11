"""
Evaluate the first-principles noise module: does removing pass-gain + location-gain
improve tamping detection (within-region, same 25-fold LOPO + full-negative protocol)?

Also prints a diagnostic: fraction of variance explained by pass/location gain,
before vs after normalization (should drop sharply if the module works).
"""
import sys, os, time, warnings, json
warnings.filterwarnings('ignore')
os.environ['PYTHONIOENCODING'] = 'utf-8'
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score
import xgboost as xgb

sys.path.insert(0, str(Path('d:/RAILWAY/workspace/region5/src')))
from noise_module import noise_normalize, cochlear_cols

WS = Path('d:/RAILWAY/workspace/region5')
RES = WS / 'experiments/results'

def build_labels(feat_df, labels_df):
    df = feat_df.copy()
    df['_key'] = df['pass_id'] + '_' + df['center_pos'].round(1).astype(str)
    k2i = {k: i for i, k in enumerate(df['_key'].values)}
    tgt = labels_df[labels_df['maintenance_type'].str.contains('tamping', na=False)].copy()
    tgt['_key'] = tgt['pass_id'] + '_' + tgt['center_pos'].round(1).astype(str)
    pos_set = set(tgt['_key']) & set(k2i.keys())
    neg_set = set(df['_key']) - pos_set
    all_keys = sorted(pos_set | neg_set)
    pos_idx = np.array([k2i[k] for k in all_keys if k in pos_set], dtype=np.intp)
    neg_idx = np.array([k2i[k] for k in all_keys if k in neg_set], dtype=np.intp)
    rng = np.random.RandomState(42)
    max_neg = len(pos_idx) * 3
    if len(neg_idx) > max_neg:
        neg_idx = neg_idx[rng.choice(len(neg_idx), max_neg, replace=False)]
    all_idx = np.concatenate([pos_idx, neg_idx])
    y = np.array([1]*len(pos_idx) + [0]*len(neg_idx))
    return all_idx, y

def variance_explained(df, cols, pass_arr, loc_arr):
    """Fraction of total (log-scale) variance explained by pass vs location."""
    X = np.log1p(np.maximum(df[cols].values, 0.0))
    tot = np.var(X)
    pass_mean = pd.DataFrame(X).groupby(pd.Series(pass_arr)).transform('mean').values
    loc_mean = pd.DataFrame(X).groupby(pd.Series(loc_arr)).transform('mean').values
    return 100*np.var(pass_mean)/tot, 100*np.var(loc_mean)/tot

def lopo_eval(df, cols, all_idx, y, pass_arr, n_folds=25):
    X = np.nan_to_num(df[cols].values.astype(np.float32)[all_idx], nan=0.0, posinf=0.0, neginf=0.0)
    X = np.clip(X, -1e8, 1e8)
    ppp = {p: int(y[pass_arr == p].sum()) for p in np.unique(pass_arr)}
    fold_passes = sorted([p for p, c in ppp.items() if c >= 5], key=lambda p: -ppp[p])[:n_folds]
    prs, rocs = [], []
    for tp in fold_passes:
        te = pass_arr == tp; tr = ~te
        if te.sum() < 2 or y[tr].sum() < 1:
            continue
        sc = StandardScaler()
        X_tr = sc.fit_transform(X[tr]); X_te = sc.transform(X[te])
        pw = (len(y[tr]) - y[tr].sum()) / max(y[tr].sum(), 1)
        m = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                              scale_pos_weight=pw, random_state=42, verbosity=0, n_jobs=-1)
        m.fit(X_tr, y[tr])
        prob = m.predict_proba(X_te)[:, 1]
        prs.append(average_precision_score(y[te], prob))
        if len(np.unique(y[te])) > 1:
            rocs.append(roc_auc_score(y[te], prob))
    return {'pr_mean': float(np.mean(prs)), 'pr_std': float(np.std(prs)),
            'roc_mean': float(np.mean(rocs)) if rocs else None,
            'n_folds': len(prs), 'pr_folds': prs, 'roc_folds': rocs}

def run_region(region):
    feat_df = pd.read_parquet(WS.parent / f'region{region}/data_processed/features_region{region}_cochlear_v3.parquet')
    labels_df = pd.read_csv(WS.parent / f'region{region}/data_processed/labels_strict60_region{region}.csv')
    cols = cochlear_cols(feat_df)
    all_idx, y = build_labels(feat_df, labels_df)
    pass_arr = feat_df['pass_id'].values[all_idx]
    loc_arr = feat_df['center_pos'].round(1).values[all_idx]

    print(f"\n{'='*70}\nRegion {region}: {len(cols)} cochlear features, pos={int(y.sum())}, neg={int((y==0).sum())}\n{'='*70}", flush=True)

    # diagnostic: variance before
    vp_raw, vl_raw = variance_explained(feat_df.iloc[all_idx], cols, pass_arr, loc_arr)
    print(f"[诊断] 归一化前: pass 增益解释 {vp_raw:.1f}% 方差, 位置增益 {vl_raw:.1f}%", flush=True)

    # apply noise module
    norm_df = noise_normalize(feat_df, cols, verbose=True)
    vp_norm, vl_norm = variance_explained(norm_df.iloc[all_idx], cols, pass_arr, loc_arr)
    print(f"[诊断] 归一化后: pass 增益解释 {vp_norm:.1f}% 方差, 位置增益 {vl_norm:.1f}%", flush=True)

    # evaluate raw vs normalized (same deterministic folds -> paired per-fold lists)
    t0 = time.time()
    raw = lopo_eval(feat_df, cols, all_idx, y, pass_arr)
    print(f"[XGBoost] Raw           : PR={raw['pr_mean']:.4f}±{raw['pr_std']:.4f}  ROC={raw['roc_mean']:.4f}  [{time.time()-t0:.0f}s]", flush=True)
    t0 = time.time()
    norm = lopo_eval(norm_df, cols, all_idx, y, pass_arr)
    print(f"[XGBoost] Noise-normalized: PR={norm['pr_mean']:.4f}±{norm['pr_std']:.4f}  ROC={norm['roc_mean']:.4f}  [{time.time()-t0:.0f}s]", flush=True)
    print(f"[结果] ΔPR = {norm['pr_mean']-raw['pr_mean']:+.4f}  ΔROC = {norm['roc_mean']-raw['roc_mean']:+.4f}", flush=True)

    return {'region': region,
            'raw': raw, 'norm': norm,
            'vp_raw_pass': vp_raw, 'vp_raw_loc': vl_raw,
            'vp_norm_pass': vp_norm, 'vp_norm_loc': vl_norm}

if __name__ == '__main__':
    RES.mkdir(parents=True, exist_ok=True)
    out_path = RES / 'noise_module_eval.json'
    results = {}
    if out_path.exists():
        results = json.loads(out_path.read_text(encoding='utf-8'))
    for r in ['5', '8']:
        if r in results:
            print(f"\nR{r}: 已有结果, 跳过", flush=True)
            continue
        results[r] = run_region(r)
        # incremental save so a kill after R5 keeps R5's result
        with open(out_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"[保存] 已写入 {out_path.name} (R{r} 完成)", flush=True)
    print("\n=== 汇总 ===", flush=True)
    for r in ['5', '8']:
        if r not in results:
            continue
        m = results[r]
        raw, norm = m['raw'], m['norm']
        print(f"R{r}: Raw PR={raw['pr_mean']:.4f} -> 除噪 PR={norm['pr_mean']:.4f} (Δ{norm['pr_mean']-raw['pr_mean']:+.4f})  "
              f"| pass方差 {m['vp_raw_pass']:.0f}%->{m['vp_norm_pass']:.0f}%, 位置方差 {m['vp_raw_loc']:.0f}%->{m['vp_norm_loc']:.0f}%", flush=True)
