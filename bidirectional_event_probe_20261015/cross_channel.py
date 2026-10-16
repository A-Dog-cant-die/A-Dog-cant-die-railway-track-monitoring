"""Check whether the exploratory location appears in all bogie axes."""

from __future__ import annotations

import csv
from collections import defaultdict

import h5py
import numpy as np
from scipy.io import loadmat
from scipy.spatial import cKDTree

from probe import BIN_M, CORRIDOR, DATA, OUT, write_csv


def channel_path(gps_name: str, channel: int):
    prefix, suffix = gps_name.split("_", 1)
    suffix = suffix.removesuffix("gps.mat")
    return DATA / "LRV4306" / "accelerometer_data" / f"{int(prefix)+channel}_{suffix}_{channel}.mat"


def main() -> None:
    with (OUT / "SELECTED_PASSES.csv").open(encoding="utf-8", newline="") as f:
        passes = list(csv.DictReader(f))
    track = np.loadtxt(DATA / "ground_truth_rail_layout_GPS" / "region5_outbound.csv", delimiter=",")
    lat0 = np.deg2rad(float(np.mean(track[:, 1])))
    scale = np.array([111_320.0 * np.cos(lat0), 111_320.0])
    tree = cKDTree(np.column_stack((track[:, 2], track[:, 1])) * scale)
    edges = np.arange(0.0, float(track[-1, 0]) + BIN_M, BIN_M)
    grouped: dict[tuple[int, str, str, float], list[float]] = defaultdict(list)
    for row in passes:
        gps_name = row["variant_id"].rsplit("|", 1)[-1]
        gps = np.asarray(loadmat(DATA / "LRV4306" / "gps_data" / gps_name)["save_var_gps"], dtype=np.float64)
        t = gps[:, 4]
        gps_xy = np.column_stack(((gps[:-1, 0] + gps[1:, 0]) / 2,
                                  (gps[:-1, 1] + gps[1:, 1]) / 2)) * scale
        distance, index = tree.query(gps_xy, k=1)
        bins = np.searchsorted(edges, track[index, 0], side="right") - 1
        for channel in [1, 2, 3]:
            with h5py.File(channel_path(gps_name, channel), "r") as h:
                acc = np.asarray(h["save_var"], dtype=np.float64).ravel()
            acc -= np.median(acc)
            cs = np.r_[0.0, np.cumsum(acc * acc)]
            sample_edges = np.rint((t-t[0]) / (t[-1]-t[0]) * len(acc)).astype(int)
            sample_edges = np.clip(sample_edges, 0, len(acc))
            lo, hi = sample_edges[:-1], sample_edges[1:]
            n = hi-lo
            rms = np.sqrt(np.maximum((cs[hi]-cs[lo]) / np.maximum(n, 1), 0))
            valid = (n>=100)&(distance<=50)&np.isfinite(rms)
            per_bin = {}
            for j in np.unique(bins[valid]):
                m = valid & (bins==j)
                if 0<=j<len(edges)-1 and int(m.sum())>=2:
                    per_bin[float(edges[j])] = float(np.log10(max(np.median(rms[m]), 1e-9)))
            if not per_bin:continue
            pass_median = float(np.median(list(per_bin.values())))
            for bin_start,value in per_bin.items():
                grouped[(channel,row["phase"],row["direction"],bin_start)].append(value-pass_median)

    out = []
    for channel in [1,2,3]:
        rows = []
        for bin_start in edges[:-1]:
            if not CORRIDOR[0] <= bin_start < CORRIDOR[1]:continue
            entry={"channel":channel,"bin_start_m":float(bin_start)}
            changes=[]
            for direction in ["inbound","outbound"]:
                keys=[(channel,phase,direction,float(bin_start)) for phase in ["pre","work_window","post"]]
                if any(len(grouped[k])<2 for k in keys):break
                pre,work,post=[float(np.median(grouped[k])) for k in keys]
                entry[f"{direction}_work_minus_pre"] = work-pre
                entry[f"{direction}_post_minus_pre"] = post-pre
                changes.append(work-pre)
            if len(changes)==2:
                entry["min_bilateral_work_minus_pre"]=min(changes)
                rows.append(entry)
        rows.sort(key=lambda r:r["min_bilateral_work_minus_pre"],reverse=True)
        for rank,row in enumerate(rows,1):
            row["rank_within_channel"]=rank
            out.append(row)
        print("channel",channel,"top3",rows[:3],"2100",next((r for r in rows if r['bin_start_m']==2100),None))
    write_csv("CROSS_CHANNEL_BILATERAL_CHANGE.csv",out)


if __name__=="__main__":main()
