"""Sensitivity of the exploratory bilateral peak to assumed clock offset."""

from __future__ import annotations

import csv
from collections import defaultdict

import h5py
import numpy as np
from scipy.io import loadmat
from scipy.spatial import cKDTree

from probe import BIN_M, CORRIDOR, DATA, OUT, accel_path, write_csv


def main() -> None:
    with (OUT / "SELECTED_PASSES.csv").open(encoding="utf-8", newline="") as f:
        passes = list(csv.DictReader(f))
    track = np.loadtxt(DATA / "ground_truth_rail_layout_GPS" / "region5_outbound.csv", delimiter=",")
    latitude0 = np.deg2rad(float(np.mean(track[:, 1])))
    scale = np.array([111_320.0 * np.cos(latitude0), 111_320.0])
    tree = cKDTree(np.column_stack((track[:, 2], track[:, 1])) * scale)
    edges = np.arange(0.0, float(track[-1, 0]) + BIN_M, BIN_M)
    offsets = [-15.0, -5.0, 0.0, 5.0, 15.0]
    observed: dict[tuple[float, str, str, float], list[float]] = defaultdict(list)

    for row in passes:
        gps_name = row["variant_id"].rsplit("|", 1)[-1]
        gps = np.asarray(loadmat(DATA / "LRV4306" / "gps_data" / gps_name)["save_var_gps"], dtype=np.float64)
        with h5py.File(accel_path(gps_name), "r") as h:
            acc = np.asarray(h["save_var"], dtype=np.float64).ravel()
        acc -= np.median(acc)
        cs = np.r_[0.0, np.cumsum(acc * acc)]
        t = (gps[:, 4] - gps[0, 4]) * 86400.0
        duration = t[-1]
        gps_xy = np.column_stack(((gps[:-1, 0] + gps[1:, 0]) / 2,
                                  (gps[:-1, 1] + gps[1:, 1]) / 2)) * scale
        distance, index = tree.query(gps_xy, k=1)
        bin_idx = np.searchsorted(edges, track[index, 0], side="right") - 1
        for offset in offsets:
            sample_edges = np.rint((t - offset) / duration * len(acc)).astype(int)
            sample_edges = np.clip(sample_edges, 0, len(acc))
            lo, hi = sample_edges[:-1], sample_edges[1:]
            n = hi - lo
            rms = np.sqrt(np.maximum((cs[hi] - cs[lo]) / np.maximum(n, 1), 0.0))
            valid = (n >= 100) & (distance <= 50) & np.isfinite(rms)
            per_bin: dict[float, float] = {}
            for j in np.unique(bin_idx[valid]):
                mask = valid & (bin_idx == j)
                if int(mask.sum()) >= 2 and 0 <= j < len(edges)-1:
                    per_bin[float(edges[j])] = float(np.log10(max(np.median(rms[mask]), 1e-9)))
            if not per_bin:
                continue
            pass_median = float(np.median(list(per_bin.values())))
            for bin_start, value in per_bin.items():
                observed[(offset, row["phase"], row["direction"], bin_start)].append(value - pass_median)

    results = []
    for offset in offsets:
        candidates = []
        for bin_start in edges[:-1]:
            if not CORRIDOR[0] <= bin_start < CORRIDOR[1]:
                continue
            changes = []
            post_changes = []
            for direction in ["inbound", "outbound"]:
                keys = [(offset, phase, direction, float(bin_start))
                        for phase in ["pre", "work_window", "post"]]
                if any(len(observed[k]) < 2 for k in keys):
                    break
                pre, work, post = [float(np.median(observed[k])) for k in keys]
                changes.append(work-pre)
                post_changes.append(post-pre)
            if len(changes) == 2:
                candidates.append((float(bin_start), min(changes), *changes, *post_changes))
        candidates.sort(key=lambda x: x[1], reverse=True)
        for rank, (bin_start, minimum, inbound, outbound, inbound_post, outbound_post) in enumerate(candidates, 1):
            results.append({
                "assumed_clock_offset_seconds": offset,
                "rank": rank,
                "bin_start_m": bin_start,
                "minimum_bilateral_work_minus_pre_log10": minimum,
                "inbound_work_minus_pre_log10": inbound,
                "outbound_work_minus_pre_log10": outbound,
                "inbound_post_minus_pre_log10": inbound_post,
                "outbound_post_minus_pre_log10": outbound_post,
            })
        print("offset",offset,"top3",candidates[:3],"2100_rank",next((i for i,x in enumerate(candidates,1) if x[0]==2100),None))
    write_csv("TIME_OFFSET_SENSITIVITY.csv", results)


if __name__ == "__main__":
    main()
