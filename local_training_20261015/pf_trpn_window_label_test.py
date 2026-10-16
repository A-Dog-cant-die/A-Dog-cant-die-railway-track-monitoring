"""Window-level PF-RPN proxy using the existing Region5 strict60 labels.

This is a separate interval-candidate task from the v12 record-level calendar
association task. Train/evaluation passes are inherited from v12 (2014/2015),
while the window target comes only from strict60 maintenance-event labels.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
WORK = Path(r"D:\RAILWAY\workspace\region5\data_processed")


def eval_metrics(y, score):
    ap = float(average_precision_score(y, score))
    k = max(1, int(round(0.01 * len(y))))
    idx = np.argsort(score)[::-1][:k]
    pred = np.zeros(len(y), dtype=int)
    pred[idx] = 1
    return {
        "AP_mAP_single_positive": ap,
        "ROC_AUC": float(roc_auc_score(y, score)),
        "precision_at_top1pct": float(precision_score(y, pred, zero_division=0)),
        "recall_at_top1pct": float(recall_score(y, pred, zero_division=0)),
        "F1_at_top1pct": float(f1_score(y, pred, zero_division=0)),
        "positive_windows": int(y.sum()),
        "windows": int(len(y)),
    }


def pass_short(parsed):
    t = str(parsed).split("|")
    return "_".join([t[1], t[2], t[3], t[5]])


def main():
    started = time.perf_counter()
    manifest = pd.read_csv(ROOT / "source_v12" / "inputs" / "split_manifest.csv", float_precision="round_trip")
    manifest["short_pass"] = manifest.parsed_pass_id.map(pass_short)
    # One v12 record can repeat a physical pass; keep one deterministic row for
    # the interval task and ensure a pass never crosses train/evaluation sides.
    pass_map = manifest.drop_duplicates("short_pass").set_index("short_pass")["side"].to_dict()
    pass_map = {k: v for k, v in pass_map.items() if v in {"training", "evaluation"}}

    windows_path = WORK / "windows_region5.parquet"
    labels_path = WORK / "labels_strict60_region5.csv"
    feature_path = WORK / "features_tf_fast.parquet"
    windows = pd.read_parquet(windows_path)
    windows["side"] = windows.pass_id.map(pass_map)
    windows = windows[windows.side.notna()].copy()
    labels = pd.read_csv(labels_path, usecols=["pass_id", "center_pos"]).drop_duplicates()
    labels["window_y"] = 1
    windows = windows.merge(labels, on=["pass_id", "center_pos"], how="left")
    windows["window_y"] = windows.window_y.fillna(0).astype(int)
    feature_names = pq.ParquetFile(feature_path).schema.names
    stft_cols = [c for c in feature_names if "_stft_" in c]
    if not stft_cols:
        raise RuntimeError("No STFT columns found")
    feats = pd.read_parquet(feature_path, columns=["pass_id", "center_pos", *stft_cols])
    data = windows.merge(feats, on=["pass_id", "center_pos"], how="inner", validate="one_to_one")
    train = data.side.eq("training").to_numpy()
    test = data.side.eq("evaluation").to_numpy()
    x = data[stft_cols].to_numpy(float)
    x[~np.isfinite(x)] = 0.0
    xtr, xte = x[train], x[test]
    ytr, yte = data.window_y.to_numpy(int)[train], data.window_y.to_numpy(int)[test]
    mu = xtr.mean(0); sd = xtr.std(0); sd = np.where(sd > 1e-8, sd, 1.0)
    ztr, zte = (xtr - mu) / sd, (xte - mu) / sd
    rows = []

    def record(name, score):
        rows.append({"variant": name, "feature_dim": int(ztr.shape[1]), **eval_metrics(yte, score)})

    lr = LogisticRegression(C=0.25, class_weight="balanced", max_iter=400, solver="lbfgs")
    lr.fit(ztr, ytr)
    record("STFT_logistic_all", lr.decision_function(zte))

    q0 = ztr[ytr == 1].mean(0) - ztr[ytr == 0].mean(0)
    record("SIA_query_all", zte @ q0)
    for k in (32, 64, 128):
        idx = np.argsort(np.abs(q0))[::-1][:k]
        lr_k = LogisticRegression(C=0.25, class_weight="balanced", max_iter=400, solver="lbfgs")
        lr_k.fit(ztr[:, idx], ytr)
        record(f"SIA_LR_top{k}", lr_k.decision_function(zte[:, idx]))

    # Cascade residual query: select a first query direction, remove its
    # projection, then learn a complementary direction from residuals.
    den = max(float(q0 @ q0), 1e-12)
    rtr = ztr - ((ztr @ q0)[:, None] / den) * q0[None, :]
    rte = zte - ((zte @ q0)[:, None] / den) * q0[None, :]
    q1 = rtr[ytr == 1].mean(0) - rtr[ytr == 0].mean(0)
    record("SIA_CSP_query", zte @ q0 + rte @ q1)
    idx1 = np.argsort(np.abs(q0))[::-1][:64]
    idx2 = np.argsort(np.abs(q1))[::-1]
    idx2 = np.asarray([i for i in idx2 if i not in set(idx1)], dtype=int)[:64]
    idx_csp = np.r_[idx1, idx2]
    lr_csp = LogisticRegression(C=0.25, class_weight="balanced", max_iter=400, solver="lbfgs")
    lr_csp.fit(ztr[:, idx_csp], ytr)
    record("SIA_CSP_LR_64plus64", lr_csp.decision_function(zte[:, idx_csp]))

    result = {
        "protocol": {
            "task": "window-level strict60 event candidate ranking",
            "train_side": "v12 training passes (2014)",
            "evaluation_side": "v12 evaluation passes (2015)",
            "input": "precomputed features_tf_fast STFT columns",
            "stft_dimensions": int(len(stft_cols)),
            "passes": int(data.pass_id.nunique()),
            "train_windows": int(train.sum()),
            "evaluation_windows": int(test.sum()),
        },
        "results": rows,
        "limitations": [
            "strict60 is a maintenance-event window label, separate from v12 calendar-association labels",
            "this evaluates window ranking, not official PF-RPN image proposal recall",
            "interval IoU mAP is not computed because labels provide positive windows rather than canonical event boxes",
        ],
        "elapsed_seconds": float(time.perf_counter() - started),
    }
    out = ROOT / "pf_trpn_window_label_test"
    out.mkdir(exist_ok=True)
    (out / "RESULTS.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(out / "RESULTS.csv", index=False, float_format="%.12g")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
