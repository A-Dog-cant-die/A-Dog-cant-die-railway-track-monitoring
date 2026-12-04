"""Lightweight PF-RPN transferability probe for the railway record task.

This is deliberately a record-level proxy, not the official image PF-RPN:
feature columns are treated as candidate tokens, so no interval centerness or
box mAP is claimed. All feature selection is fitted on the fixed training
partition only; the evaluation partition is used once for reporting.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "source_v12" / "src"
sys.path.insert(0, str(SRC))
from fast_pair_solver import DEFAULT_OPTIONS, solve_pair_differences  # noqa: E402


def normalize_fit(x: np.ndarray):
    keep = x.std(0) > 1e-6 * np.maximum(1.0, np.abs(x.mean(0)))
    a = x[:, keep]
    return keep, a.mean(0), a.std(0)


def normalize_apply(x: np.ndarray, keep: np.ndarray, mean: np.ndarray, scale: np.ndarray):
    return (x[:, keep] - mean) / scale


def date_pair_weights(y: np.ndarray, dates: np.ndarray):
    pos, neg = y == 1, y == 0
    up, cp = np.unique(dates[pos], return_counts=True)
    un, cn = np.unique(dates[neg], return_counts=True)
    if set(up) & set(un):
        raise ValueError("positive and negative records share a date")
    P = int(pos.sum() * neg.sum())
    q = P / (
        len(up)
        * len(un)
        * np.array([dict(zip(up, cp))[d] for d in dates[pos]], float)[:, None]
        * np.array([dict(zip(un, cn))[d] for d in dates[neg]], float)[None, :]
    )
    q = q.ravel()
    return q / q.mean()


def fit_pair(z: np.ndarray, y: np.ndarray, dates: np.ndarray):
    q = date_pair_weights(y, dates)
    dif = (z[y == 1, None, :] - z[None, y == 0, :]).reshape(-1, z.shape[1])
    est, diag = solve_pair_differences(
        dif, q, effective_C=0.00225 * 3822 / (2 * len(dif)), l1_ratio=0.1, options=DEFAULT_OPTIONS
    )
    return est.coef_.ravel(), diag


def select_sia(z: np.ndarray, y: np.ndarray, k: int):
    """Sparse Image-Aware Adapter proxy: supervised query relevance, train only."""
    q = z[y == 1].mean(0) - z[y == 0].mean(0)
    idx = np.argsort(np.abs(q))[::-1][:k]
    return idx, q


def select_sia_csp(z: np.ndarray, y: np.ndarray, k_each: int, cascades: int = 2):
    """Cascade self-prompt proxy: each query selects residual feature tokens."""
    residual = z.copy()
    chosen: list[int] = []
    queries: list[np.ndarray] = []
    for _ in range(cascades):
        q = residual[y == 1].mean(0) - residual[y == 0].mean(0)
        if chosen:
            q[np.asarray(chosen)] = 0.0
        idx = np.argsort(np.abs(q))[::-1][:k_each]
        chosen.extend(idx.tolist())
        queries.append(q)
        # Remove the selected query direction from every record so the next
        # cascade has to find a complementary signal.
        denom = float(np.dot(q[idx], q[idx]))
        if denom > 1e-12:
            proj = residual[:, idx] @ q[idx] / denom
            residual[:, idx] -= proj[:, None] * q[idx][None, :]
    return np.asarray(chosen, dtype=int), queries


def evaluate(y: np.ndarray, dates: np.ndarray, score: np.ndarray):
    # The operational top-26 threshold is frozen from the existing protocol.
    cut = np.sort(score)[-26]
    above = score > cut
    ties = score == cut
    selected = above.astype(float) + ties * (26 - int(above.sum())) / int(ties.sum())
    hard = score >= cut
    ap = float(average_precision_score(y, score))
    date_counts = pd.Series(dates).value_counts()
    date_weight = np.array([1.0 / date_counts[d] for d in dates], dtype=float)
    return {
        "pooled_AP": ap,
        "mAP_record_single_positive": ap,
        "date_equal_weight_AP": float(average_precision_score(y, score, sample_weight=date_weight)),
        "ROC_AUC": float(roc_auc_score(y, score)),
        "precision_at_26": float((selected * y).sum() / 26.0),
        "recall_at_26": float((selected * y).sum() / y.sum()),
        "F1_at_26": float(f1_score(y, hard, zero_division=0)),
        "top26_negative_weight": float(selected[y == 0].sum()),
        "n": int(len(y)),
        "positive": int(y.sum()),
        "dates": int(pd.Series(dates).nunique()),
    }


def main():
    inp = ROOT / "source_v12" / "inputs"
    manifest = pd.read_csv(inp / "split_manifest.csv", float_precision="round_trip")
    raw = np.load(inp / "RAW.npy", allow_pickle=False).astype(float)
    pca = np.load(inp / "PCA_COMPONENT.npy", allow_pickle=False).astype(float)
    ix_tr = manifest.index[manifest.side.eq("training")].to_numpy()
    ix_ev = manifest.index[manifest.side.eq("evaluation")].to_numpy()
    # matrix_row_index is the only permitted lookup from manifest to matrices.
    tr_rows = manifest.loc[ix_tr, "matrix_row_index"].to_numpy(int)
    ev_rows = manifest.loc[ix_ev, "matrix_row_index"].to_numpy(int)
    ytr = manifest.loc[ix_tr, "label"].to_numpy(int)
    yev = manifest.loc[ix_ev, "label"].to_numpy(int)
    dtr = manifest.loc[ix_tr, "calendar_date"].to_numpy(str)
    dev = manifest.loc[ix_ev, "calendar_date"].to_numpy(str)
    xtr = np.c_[raw[tr_rows], pca[tr_rows]]
    xev = np.c_[raw[ev_rows], pca[ev_rows]]
    keep, mean, scale = normalize_fit(xtr)
    ztr = normalize_apply(xtr, keep, mean, scale)
    zev = normalize_apply(xev, keep, mean, scale)
    out = {"protocol": {"training_records": int(len(ytr)), "evaluation_records": int(len(yev)), "feature_space": "PARALLEL", "official_pf_rpn": False, "centerness_tested": False}}
    rows = []

    def run(name: str, idx: np.ndarray | None):
        a = ztr if idx is None else ztr[:, idx]
        b = zev if idx is None else zev[:, idx]
        w, diag = fit_pair(a, ytr, dtr)
        score = b @ w
        metrics = evaluate(yev, dev, score)
        rows.append({"variant": name, "selected_features": int(a.shape[1]), **metrics, "active_coefficients": int(diag["active_coefficients"]), "optimizer_success": bool(diag["optimizer_success"])})

    def run_soft(name: str, train_gate: np.ndarray, eval_gate: np.ndarray):
        a, b = ztr * train_gate[None, :], zev * eval_gate[None, :]
        w, diag = fit_pair(a, ytr, dtr)
        score = b @ w
        metrics = evaluate(yev, dev, score)
        rows.append({"variant": name, "selected_features": int(a.shape[1]), **metrics, "active_coefficients": int(diag["active_coefficients"]), "optimizer_success": bool(diag["optimizer_success"])})

    def gate_from_query(q: np.ndarray, alpha: float):
        r = np.abs(q)
        r = r / max(float(r.max()), 1e-12)
        return 1.0 + alpha * r

    run("all_features_pair_rank", None)
    sia32, _ = select_sia(ztr, ytr, 32)
    run("SIA_lite_top32", sia32)
    sia64, _ = select_sia(ztr, ytr, 64)
    run("SIA_lite_top64", sia64)
    q0 = select_sia(ztr, ytr, 32)[1]
    run_soft("SIA_soft_query_alpha0.5", gate_from_query(q0, 0.5), gate_from_query(q0, 0.5))
    run_soft("SIA_soft_query_alpha1.0", gate_from_query(q0, 1.0), gate_from_query(q0, 1.0))
    csp, csp_queries = select_sia_csp(ztr, ytr, 32, cascades=2)
    run("SIA_CSP_lite_32x2", csp)
    qc = np.abs(csp_queries[0]) + np.abs(csp_queries[1])
    run_soft("SIA_CSP_soft_alpha0.5", gate_from_query(qc, 0.5), gate_from_query(qc, 0.5))
    out["results"] = rows
    out["reference_delivery_ap"] = 0.9588539637327398
    out["selection_definition"] = "top absolute train-only positive-minus-negative standardized query; CSP removes first query projection before second selection"
    out["limitations"] = [
        "feature columns are proxies for candidate tokens, not temporal regions",
        "no interval/box labels, so CG-QS centerness and detection mAP cannot be measured",
        "evaluation is the existing fixed record-level partition; this is a feasibility probe, not an independent confirmation set",
    ]
    result_dir = ROOT / "pf_trpn_lite_test"
    result_dir.mkdir(exist_ok=True)
    (result_dir / "RESULTS.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(result_dir / "RESULTS.csv", index=False, float_format="%.12g")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
