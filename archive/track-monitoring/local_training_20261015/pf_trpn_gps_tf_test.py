"""GPS/mileage-aligned version of the PF-RPN raw time-frequency probe."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from pf_trpn_raw_tf_test import (  # noqa: E402
    DATA_ROOT,
    WINDOW_COUNT,
    WINDOW_SAMPLES,
    fit_pair,
    metrics,
    query_from_records,
    standardize,
    top_indices,
    window_features,
)

TRACK_ROOT = DATA_ROOT / "ground_truth_rail_layout_GPS"


def load_mat(path: Path, key: str):
    try:
        d = sio.loadmat(path).get(key)
        if d is not None:
            return np.asarray(d)
    except NotImplementedError:
        pass
    with h5py.File(path, "r") as f:
        return np.asarray(f[key][:])


def track_for(direction: str):
    name = "region5_inbound.csv" if str(direction).lower() == "inbound" else "region5_outbound.csv"
    d = pd.read_csv(TRACK_ROOT / name, header=None).to_numpy(float)
    return d[:, 0], d[:, 1], d[:, 2]


def gps_mileage_and_accel_index(gps: np.ndarray, track_m: np.ndarray, track_lat: np.ndarray, track_lon: np.ndarray, n_samples: int):
    gps = np.asarray(gps, dtype=float)
    finite = np.isfinite(gps[:, 0]) & np.isfinite(gps[:, 1]) & np.isfinite(gps[:, 4])
    gps = gps[finite]
    gps = gps[np.argsort(gps[:, 4])]
    _, keep = np.unique(gps[:, 4], return_index=True)
    gps = gps[np.sort(keep)]
    if len(gps) < 10 or gps[-1, 4] <= gps[0, 4]:
        raise ValueError("insufficient monotone GPS")
    lat0 = np.deg2rad(float(np.mean(track_lat)))
    scale = 111_000.0
    track_xy = np.c_[track_lat * scale, track_lon * np.cos(lat0) * scale]
    gps_xy = np.c_[gps[:, 1] * scale, gps[:, 0] * np.cos(lat0) * scale]
    _, nearest = cKDTree(track_xy).query(gps_xy, k=1)
    mileage = track_m[nearest].astype(float)
    # Track files are oriented in travel direction; suppress small nearest-point
    # backtracks without using any labels.
    mileage = np.maximum.accumulate(mileage)
    tsec = (gps[:, 4] - gps[0, 4]) * 86400.0
    acc_idx = tsec / max(float(tsec[-1]), 1e-12) * (n_samples - 1)
    good = np.r_[True, np.diff(mileage) > 1e-9]
    mileage, acc_idx = mileage[good], acc_idx[good]
    if len(mileage) < 4 or mileage[-1] - mileage[0] < 100.0:
        raise ValueError("GPS route span too short")
    return mileage, acc_idx


def aligned_starts(row, ds, gps):
    n_samples = min(int(d.shape[-1]) for d in ds)
    track_m, track_lat, track_lon = track_for(row.direction)
    mileage, acc_idx = gps_mileage_and_accel_index(gps, track_m, track_lat, track_lon, n_samples)
    span = float(mileage[-1] - mileage[0])
    target_m = np.linspace(mileage[0] + 0.05 * span, mileage[-1] - 0.05 * span, WINDOW_COUNT)
    centers = np.interp(target_m, mileage, acc_idx)
    starts = np.clip(np.rint(centers - WINDOW_SAMPLES / 2).astype(int), 0, n_samples - WINDOW_SAMPLES)
    return starts, n_samples, float(span)


def main():
    started = time.perf_counter()
    manifest = pd.read_csv(ROOT / "source_v12" / "inputs" / "split_manifest.csv", float_precision="round_trip")
    manifest = manifest[manifest.side.isin(["training", "evaluation"])].reset_index(drop=True)
    train_mask = manifest.side.eq("training").to_numpy()
    y = manifest.label.to_numpy(int)
    dates = manifest.calendar_date.to_numpy(str)
    n = len(manifest)
    raw = np.zeros((n, WINDOW_COUNT, 51), dtype=np.float32)
    robust = np.zeros_like(raw)
    spans = np.zeros(n, dtype=float)
    failures = []
    for ri, row in manifest.iterrows():
        gps_path = DATA_ROOT / str(row.GPS_relative_path)
        paths = [DATA_ROOT / str(row[c]) for c in ["acc_c1_relative_path", "acc_c2_relative_path", "acc_c3_relative_path"]]
        gps = load_mat(gps_path, "save_var_gps")
        handles = [h5py.File(p, "r") for p in paths]
        try:
            ds = [h["save_var"] for h in handles]
            starts, _, span = aligned_starts(row, ds, gps)
            spans[ri] = span
            fs = float(row.get("stored_acc_samp", 1651.6129201621338))
            for wi, start in enumerate(starts):
                seg = np.stack([np.asarray(d[0, int(start):int(start + WINDOW_SAMPLES)], float) for d in ds])
                raw[ri, wi] = window_features(seg, fs, robust=False)
                robust[ri, wi] = window_features(seg, fs, robust=True)
        except Exception as exc:
            failures.append({"row": int(ri), "variant_id": str(row.variant_id), "error": str(exc)})
        finally:
            for h in handles:
                h.close()
        if (ri + 1) % 50 == 0:
            print(f"aligned extracted {ri + 1}/{n}", flush=True)
    if failures:
        raise RuntimeError(f"GPS alignment failures: {failures[:3]}")

    ytr, yev = y[train_mask], y[~train_mask]
    dtr, dev = dates[train_mask], dates[~train_mask]
    rows = []

    def run_family(prefix, trw, evw):
        trw, evw = standardize(trw[train_mask], evw[~train_mask])
        q0 = query_from_records(trw, ytr)

        def run(name, tr_rec, ev_rec):
            w, diag = fit_pair(tr_rec, ytr, dtr)
            rows.append({"variant": name, "feature_dim": int(tr_rec.shape[1]), **metrics(yev, dev, ev_rec @ w), "active_coefficients": int(diag["active_coefficients"])})

        run(prefix + "_mean_all_windows", trw.mean(1), evw.mean(1))
        for k in (1, 2):
            tr_pool = np.stack([trw[i][top_indices(trw[i], q0, k)[0]].mean(0) for i in range(len(trw))])
            ev_pool = np.stack([evw[i][top_indices(evw[i], q0, k)[0]].mean(0) for i in range(len(evw))])
            run(prefix + f"_SIA_top{k}", tr_pool, ev_pool)
        tr_res = trw - ((trw @ q0)[:, :, None] / max(float(q0 @ q0), 1e-12)) * q0[None, None, :]
        ev_res = evw - ((evw @ q0)[:, :, None] / max(float(q0 @ q0), 1e-12)) * q0[None, None, :]
        q1 = query_from_records(tr_res, ytr)

        def csp_pool(a):
            i0 = top_indices(a, q0, 2)[0]
            i1 = top_indices(a, q1, 2, forbidden=i0)[0]
            return a[np.r_[i0, i1]].mean(0)

        run(prefix + "_SIA_CSP_2x2", np.stack([csp_pool(a) for a in trw]), np.stack([csp_pool(a) for a in evw]))

    run_family("gpsTF", raw, raw)
    run_family("gpsRobustTF", robust, robust)
    result = {
        "protocol": {
            "records": int(n), "training_records": int(ytr.size), "evaluation_records": int(yev.size),
            "window_count": WINDOW_COUNT, "window_samples": WINDOW_SAMPLES,
            "alignment": "GPS nearest-track mileage; 8 relative route positions per record",
            "median_route_span_m": float(np.median(spans)), "min_route_span_m": float(np.min(spans)),
            "max_route_span_m": float(np.max(spans)), "official_pf_rpn": False, "interval_centerness": False,
        },
        "reference_v11_pooled_AP": 0.9588539637327398,
        "reference_uniform_rawTF_SIA_top2_AP": 0.6633916483645355,
        "results": rows,
        "limitations": [
            "record labels remain weak supervision and do not identify event intervals",
            "relative mileage positions are aligned, but no true event-center or interval target exists",
            "fixed Region5 evaluation only; cross-region labels remain unavailable",
        ],
        "elapsed_seconds": float(time.perf_counter() - started),
    }
    out = ROOT / "pf_trpn_gps_tf_test"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / "GPS_ALIGNED_TF_INPUT.npz", raw=raw, robust=robust, row_index=manifest.matrix_row_index.to_numpy(int), route_span_m=spans)
    (out / "RESULTS.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(out / "RESULTS.csv", index=False, float_format="%.12g")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
