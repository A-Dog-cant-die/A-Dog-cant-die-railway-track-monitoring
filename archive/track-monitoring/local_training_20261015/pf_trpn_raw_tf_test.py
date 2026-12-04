"""PF-RPN input-switch probe using raw three-axis vibration windows.

This keeps the fixed record labels/split from v12, but replaces the 271 global
features with deterministic local time-frequency tokens. It is an exploratory
record-level proxy because the available labels do not identify event intervals.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "source_v12" / "src"
sys.path.insert(0, str(SRC))
from fast_pair_solver import DEFAULT_OPTIONS, solve_pair_differences  # noqa: E402

DATA_ROOT = Path(r"D:\RAILWAY\railwaydata\data_files")
WINDOW_SAMPLES = 4096
WINDOW_COUNT = 8
N_BANDS = 12


def load_window(ds, start: int, stop: int):
    return np.asarray(ds[0, start:stop], dtype=np.float64)


def one_axis_features(x: np.ndarray, fs: float, robust: bool):
    x = np.asarray(x, dtype=np.float64)
    x = x - np.median(x)
    if robust:
        mad = np.median(np.abs(x))
        lim = max(8.0 * 1.4826 * mad, 1e-9)
        x = np.clip(x, -lim, lim)
    sd = float(np.std(x))
    rms = float(np.sqrt(np.mean(x * x)))
    abs_mean = float(np.mean(np.abs(x)))
    peak = float(np.max(np.abs(x)))
    crest = peak / max(rms, 1e-12)
    kurt = float(np.mean(((x - np.mean(x)) / max(sd, 1e-12)) ** 4) - 3.0)
    n = len(x)
    freq = np.fft.rfftfreq(n, d=1.0 / fs)
    power = np.abs(np.fft.rfft(x)) ** 2 / max(n, 1)
    edges = np.geomspace(2.0, max(fs / 2.0, 4.0), N_BANDS + 1)
    bands = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (freq >= lo) & (freq < hi)
        bands.append(float(np.log1p(np.mean(power[mask])) if mask.any() else 0.0))
    return np.asarray([np.log1p(rms), np.log1p(abs_mean), np.log1p(peak), crest, kurt, *bands], dtype=np.float64)


def window_features(seg: np.ndarray, fs: float, robust: bool):
    return np.concatenate([one_axis_features(seg[i], fs, robust) for i in range(3)])


def pair_weights(y: np.ndarray, dates: np.ndarray):
    pos, neg = y == 1, y == 0
    up, cp = np.unique(dates[pos], return_counts=True)
    un, cn = np.unique(dates[neg], return_counts=True)
    if set(up) & set(un):
        raise ValueError("positive and negative records share dates")
    cp_map, cn_map = dict(zip(up, cp)), dict(zip(un, cn))
    P = int(pos.sum() * neg.sum())
    q = P / (
        len(up)
        * len(un)
        * np.asarray([cp_map[d] for d in dates[pos]], float)[:, None]
        * np.asarray([cn_map[d] for d in dates[neg]], float)[None, :]
    )
    q = q.ravel()
    return q / q.mean()


def fit_pair(z: np.ndarray, y: np.ndarray, dates: np.ndarray):
    q = pair_weights(y, dates)
    dif = (z[y == 1, None, :] - z[None, y == 0, :]).reshape(-1, z.shape[1])
    est, diag = solve_pair_differences(
        dif, q, effective_C=0.00225 * 3822 / (2 * len(dif)), l1_ratio=0.1, options=DEFAULT_OPTIONS
    )
    return est.coef_.ravel(), diag


def metrics(y: np.ndarray, dates: np.ndarray, score: np.ndarray):
    score = np.asarray(score, float)
    ap = float(average_precision_score(y, score))
    counts = pd.Series(dates).value_counts()
    dw = np.asarray([1.0 / counts[d] for d in dates], float)
    cut = np.sort(score)[-26]
    above = score > cut
    ties = score == cut
    sel = above.astype(float) + ties * (26 - int(above.sum())) / int(ties.sum())
    hard = score >= cut
    return {
        "pooled_AP": ap,
        "mAP_record_single_positive": ap,
        "date_equal_weight_AP": float(average_precision_score(y, score, sample_weight=dw)),
        "ROC_AUC": float(roc_auc_score(y, score)),
        "precision_at_26": float((sel * y).sum() / 26.0),
        "recall_at_26": float((sel * y).sum() / y.sum()),
        "F1_at_26": float(f1_score(y, hard, zero_division=0)),
        "top26_negative_weight": float(sel[y == 0].sum()),
    }


def standardize(train_w: np.ndarray, eval_w: np.ndarray):
    mu = train_w.reshape(-1, train_w.shape[-1]).mean(0)
    sd = train_w.reshape(-1, train_w.shape[-1]).std(0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return (train_w - mu) / sd, (eval_w - mu) / sd


def query_from_records(w: np.ndarray, y: np.ndarray):
    record_mean = w.mean(1)
    return record_mean[y == 1].mean(0) - record_mean[y == 0].mean(0)


def top_indices(w: np.ndarray, q: np.ndarray, k: int, forbidden=None):
    scores = w @ q
    order = np.argsort(scores)[::-1]
    if forbidden is not None:
        order = np.asarray([i for i in order if i not in set(forbidden)], dtype=int)
    return order[:k], scores


def pool_top(w: np.ndarray, q: np.ndarray, k: int):
    idx, scores = top_indices(w, q, k)
    return w[idx].mean(0), idx, scores


def csp_pool(w: np.ndarray, q0: np.ndarray, k: int = 2):
    first, scores0 = top_indices(w, q0, k)
    residual = w - ((w @ q0)[:, None] / max(float(q0 @ q0), 1e-12)) * q0[None, :]
    q1 = residual.mean(0)  # replaced by train-side query in caller
    return first, residual, q1, scores0


def main():
    started = time.perf_counter()
    manifest = pd.read_csv(ROOT / "source_v12" / "inputs" / "split_manifest.csv", float_precision="round_trip")
    manifest = manifest[manifest.side.isin(["training", "evaluation"])].reset_index(drop=True)
    tr = manifest.side.eq("training").to_numpy()
    ev = ~tr
    y = manifest.label.to_numpy(int)
    dates = manifest.calendar_date.to_numpy(str)
    n = len(manifest)
    raw_tokens = np.zeros((n, WINDOW_COUNT, 3 * (5 + N_BANDS)), dtype=np.float32)
    robust_tokens = np.zeros_like(raw_tokens)
    file_root = DATA_ROOT
    cols = ["acc_c1_relative_path", "acc_c2_relative_path", "acc_c3_relative_path"]
    for ri, row in manifest.iterrows():
        paths = [file_root / str(row[c]) for c in cols]
        handles = [h5py.File(p, "r") for p in paths]
        try:
            ds = [h["save_var"] for h in handles]
            n_samples = min(int(d.shape[-1]) for d in ds)
            starts = np.linspace(0, n_samples - WINDOW_SAMPLES, WINDOW_COUNT, dtype=int)
            fs = float(row.get("stored_acc_samp", 1651.6129201621338))
            for wi, start in enumerate(starts):
                seg = np.stack([load_window(d, int(start), int(start + WINDOW_SAMPLES)) for d in ds])
                raw_tokens[ri, wi] = window_features(seg, fs, robust=False)
                robust_tokens[ri, wi] = window_features(seg, fs, robust=True)
        finally:
            for h in handles:
                h.close()
        if (ri + 1) % 50 == 0:
            print(f"extracted {ri + 1}/{n} records", flush=True)

    train_raw, eval_raw = standardize(raw_tokens[tr], raw_tokens[ev])
    train_rob, eval_rob = standardize(robust_tokens[tr], robust_tokens[ev])
    ytr, yev = y[tr], y[ev]
    dtr, dev = dates[tr], dates[ev]
    rows = []

    def run_variant(name, train_rec, eval_rec):
        w, diag = fit_pair(train_rec, ytr, dtr)
        score = eval_rec @ w
        rows.append({"variant": name, "feature_dim": int(train_rec.shape[1]), **metrics(yev, dev, score), "active_coefficients": int(diag["active_coefficients"])})

    def evaluate_query_family(prefix, tw, ew):
        q0 = query_from_records(tw, ytr)
        tr_mean, ev_mean = tw.mean(1), ew.mean(1)
        run_variant(prefix + "_mean_all_windows", tr_mean, ev_mean)
        for k in (1, 2):
            tr_pool = np.stack([pool_top(a, q0, k)[0] for a in tw])
            ev_pool = np.stack([pool_top(a, q0, k)[0] for a in ew])
            run_variant(prefix + f"_SIA_top{k}", tr_pool, ev_pool)
        # Cascade self-prompt: first query is fitted from records; second query
        # is fitted from the train-side residuals after removing the first query.
        tr_res = tw - ((tw @ q0)[:, :, None] / max(float(q0 @ q0), 1e-12)) * q0[None, None, :]
        ev_res = ew - ((ew @ q0)[:, :, None] / max(float(q0 @ q0), 1e-12)) * q0[None, None, :]
        q1 = query_from_records(tr_res, ytr)
        def csp_record(a, q_first, q_second):
            i0, _ = top_indices(a, q_first, 2)
            i1, _ = top_indices(a, q_second, 2, forbidden=i0)
            return a[np.concatenate([i0, i1])].mean(0)
        tr_csp = np.stack([csp_record(a, q0, q1) for a in tw])
        ev_csp = np.stack([csp_record(a, q0, q1) for a in ew])
        run_variant(prefix + "_SIA_CSP_2x2", tr_csp, ev_csp)
        # Soft self-prompt pooling keeps all windows but gives higher-query
        # candidates more weight. Temperature is fixed before evaluation.
        def soft_pool(a, q, tau=1.0):
            s = a @ q / max(float(tau * np.std(a @ q)), 1e-6)
            s = s - np.max(s)
            p = np.exp(s); p /= p.sum()
            return (a * p[:, None]).sum(0)
        tr_soft = np.stack([soft_pool(a, q0) for a in tw])
        ev_soft = np.stack([soft_pool(a, q0) for a in ew])
        run_variant(prefix + "_SIA_soft", tr_soft, ev_soft)

    evaluate_query_family("rawTF", train_raw, eval_raw)
    evaluate_query_family("robustTF", train_rob, eval_rob)
    result = {
        "protocol": {
            "records": int(n), "training_records": int(ytr.size), "evaluation_records": int(yev.size),
            "window_count": WINDOW_COUNT, "window_samples": WINDOW_SAMPLES, "window_fs_nominal": float(manifest.stored_acc_samp.iloc[0]),
            "token_dimension": int(raw_tokens.shape[-1]), "input": "raw three-axis vibration -> local FFT band-power tokens",
            "official_pf_rpn": False, "interval_centerness": False,
        },
        "reference_v11_pooled_AP": 0.9588539637327398,
        "results": rows,
        "limitations": [
            "record labels are assigned to all windows in a record; this is weak supervision",
            "no interval/event boundaries, so CG-QS centerness and IoU mAP are not evaluated",
            "fixed Region5 record evaluation only; no independent region labels were available",
        ],
        "elapsed_seconds": float(time.perf_counter() - started),
    }
    out = ROOT / "pf_trpn_raw_tf_test"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / "WINDOW_TF_INPUT.npz", raw=raw_tokens, robust=robust_tokens, row_index=manifest.matrix_row_index.to_numpy(int))
    (out / "RESULTS.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(out / "RESULTS.csv", index=False, float_format="%.12g")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
