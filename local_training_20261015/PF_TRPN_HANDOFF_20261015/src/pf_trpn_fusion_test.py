"""Fusion probe: retain v11 record features and append GPS-aligned PF tokens."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "source_v12" / "src"
sys.path.insert(0, str(SRC))
from fast_pair_solver import DEFAULT_OPTIONS, solve_pair_differences  # noqa: E402


def pair_weights(y, dates):
    pos, neg = y == 1, y == 0
    up, cp = np.unique(dates[pos], return_counts=True)
    un, cn = np.unique(dates[neg], return_counts=True)
    cm = dict(zip(up, cp)); nm = dict(zip(un, cn)); P = int(pos.sum() * neg.sum())
    q = P / (len(up) * len(un) * np.asarray([cm[d] for d in dates[pos]], float)[:, None] * np.asarray([nm[d] for d in dates[neg]], float)[None, :])
    q = q.ravel(); return q / q.mean()


def fit_pair(z, y, dates):
    q = pair_weights(y, dates)
    dif = (z[y == 1, None, :] - z[None, y == 0, :]).reshape(-1, z.shape[1])
    est, diag = solve_pair_differences(dif, q, effective_C=0.00225 * 3822 / (2 * len(dif)), l1_ratio=0.1, options=DEFAULT_OPTIONS)
    return est.coef_.ravel(), diag


def metrics(y, dates, score):
    ap = float(average_precision_score(y, score)); cut = np.sort(score)[-26]
    above = score > cut; ties = score == cut
    sel = above.astype(float) + ties * (26 - int(above.sum())) / int(ties.sum())
    hard = score >= cut
    counts = pd.Series(dates).value_counts()
    dw = np.asarray([1.0 / counts[d] for d in dates], float)
    return {"pooled_AP": ap, "mAP_record_single_positive": ap, "date_equal_weight_AP": float(average_precision_score(y, score, sample_weight=dw)), "ROC_AUC": float(roc_auc_score(y, score)), "precision_at_26": float((sel*y).sum()/26), "recall_at_26": float((sel*y).sum()/y.sum()), "F1_at_26": float(f1_score(y, hard, zero_division=0)), "top26_negative_weight": float(sel[y==0].sum())}


def standardize(train, test):
    keep = train.std(0) > 1e-6 * np.maximum(1, np.abs(train.mean(0)))
    mu = train[:, keep].mean(0); sd = train[:, keep].std(0)
    return (train[:, keep]-mu)/sd, (test[:, keep]-mu)/sd, int(keep.sum())


def tf_pool(raw, robust, train_mask, ytr, use_robust=False):
    a = robust if use_robust else raw
    tr = a[train_mask]; te = a[~train_mask]
    mu = tr.reshape(-1, tr.shape[-1]).mean(0); sd = tr.reshape(-1, tr.shape[-1]).std(0); sd = np.where(sd > 1e-8, sd, 1.0)
    tr = (tr-mu)/sd; te = (te-mu)/sd
    q = tr[ytr == 1].mean(1).mean(0) - tr[ytr == 0].mean(1).mean(0)
    def top1(a): return a[np.argmax(a @ q)]
    return np.stack([top1(x) for x in tr]), np.stack([top1(x) for x in te]), tr.mean(1), te.mean(1)


def main():
    started = time.perf_counter()
    root_in = ROOT / "source_v12" / "inputs"
    m = pd.read_csv(root_in / "split_manifest.csv", float_precision="round_trip")
    m = m[m.side.isin(["training", "evaluation"])].reset_index(drop=True)
    tr = m.side.eq("training").to_numpy(); y = m.label.to_numpy(int); dates = m.calendar_date.to_numpy(str)
    raw = np.load(root_in / "RAW.npy").astype(float); pca = np.load(root_in / "PCA_COMPONENT.npy").astype(float)
    rows = m.matrix_row_index.to_numpy(int); x = np.c_[raw[rows], pca[rows]]
    xbtr, xbev, d = standardize(x[tr], x[~tr])
    gps = np.load(ROOT / "pf_trpn_gps_tf_test" / "GPS_ALIGNED_TF_INPUT.npz")
    tf_raw, tf_rob = gps["raw"], gps["robust"]
    ytr, yev = y[tr], y[~tr]; dtr, dev = dates[tr], dates[~tr]
    rows_out = []
    score_store = {}

    def run(name, a, b):
        w, diag = fit_pair(a, ytr, dtr)
        score = b @ w
        score_store[name] = score
        rows_out.append({"variant": name, "dimensions": int(a.shape[1]), **metrics(yev, dev, score), "active_coefficients": int(diag["active_coefficients"])})

    run("v11_parallel_reference", xbtr, xbev)
    mean_cache = {}
    for robust_flag, name in [(False, "rawTF"), (True, "robustTF")]:
        top_tr, top_ev, mean_tr, mean_ev = tf_pool(tf_raw, tf_rob, tr, ytr, robust_flag)
        mean_cache[name] = (mean_tr, mean_ev)
        run(name + "_fusion_mean", np.c_[xbtr, mean_tr], np.c_[xbev, mean_ev])
        run(name + "_fusion_SIA_top1", np.c_[xbtr, top_tr], np.c_[xbev, top_ev])
    run("raw_plus_robust_TF_fusion_mean", np.c_[xbtr, mean_cache["rawTF"][0], mean_cache["robustTF"][0]], np.c_[xbev, mean_cache["rawTF"][1], mean_cache["robustTF"][1]])

    rng = np.random.default_rng(20261015)
    date_arr = np.asarray(dev)
    pos_dates = np.unique(date_arr[yev == 1]); neg_dates = np.unique(date_arr[yev == 0])
    grouped = {dd: np.flatnonzero(date_arr == dd) for dd in np.unique(date_arr)}
    boot_diff = []
    for _ in range(2000):
        chosen = np.r_[rng.choice(pos_dates, len(pos_dates), replace=True), rng.choice(neg_dates, len(neg_dates), replace=True)]
        idx = np.concatenate([grouped[d0] for d0 in chosen])
        boot_diff.append(average_precision_score(yev[idx], score_store["raw_plus_robust_TF_fusion_mean"][idx]) - average_precision_score(yev[idx], score_store["v11_parallel_reference"][idx]))
    result = {"protocol": {"records": int(len(m)), "training_records": int(ytr.size), "evaluation_records": int(yev.size), "base_dimensions": d, "added_dimensions": 51, "input": "v11 PARALLEL + GPS-aligned raw/robust TF SIA token"}, "results": rows_out, "bootstrap_stratified_by_date": {"replicates": 2000, "comparison": "raw_plus_robust_TF_fusion_mean - v11_parallel_reference pooled AP", "point_difference": float(rows_out[-1]["pooled_AP"] - rows_out[0]["pooled_AP"]), "ci95_percentile": [float(np.percentile(boot_diff, 2.5)), float(np.percentile(boot_diff, 97.5))]}, "limitations": ["PF additions still use weak record labels for query learning", "no interval centerness or independent region labels"], "elapsed_seconds": float(time.perf_counter()-started)}
    out = ROOT / "pf_trpn_fusion_test"; out.mkdir(exist_ok=True)
    (out / "RESULTS.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(rows_out).to_csv(out / "RESULTS.csv", index=False, float_format="%.12g")
    np.savez_compressed(out / "SCORES.npz", **{k: v for k, v in score_store.items()})
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
