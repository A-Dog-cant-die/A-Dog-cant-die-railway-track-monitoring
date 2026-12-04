"""Exploratory bidirectional DR-Train Region 5 vibration-location probe.

Uses the GPS first/last timestamps as an *unverified* acceleration clock mapping.
Outputs observations and candidate locations, never fault labels.
"""

from __future__ import annotations

import csv
from datetime import datetime, timedelta
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat
from scipy.spatial import cKDTree


ROOT = Path(r"D:\RAILWAY")
PROJECT = ROOT / "latest_regional_generalization_20261015_v2"
DATA = ROOT / "railwaydata" / "data_files"
OUT = Path(__file__).resolve().parent
DATES = {
    "2015-08-31": "pre",
    "2015-09-01": "pre",
    "2015-09-25": "pre",
    "2015-09-28": "work_window",
    "2015-09-30": "work_window",
    "2015-10-01": "work_window",
    "2015-10-02": "work_window",
    "2015-10-10": "post",
}
BIN_M = 50.0
CORRIDOR = (800.0, 2950.0)  # approximate, independently geocoded crossover corridor


def serial_to_datetime(value: float) -> datetime:
    value = float(value)
    return datetime.fromordinal(int(value)) + timedelta(days=value % 1) - timedelta(days=366)


def write_csv(name: str, rows: list[dict]) -> None:
    if not rows:
        return
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def accel_path(gps_name: str) -> Path:
    prefix, suffix = gps_name.split("_", 1)
    suffix = suffix.removesuffix("gps.mat")
    return DATA / "LRV4306" / "accelerometer_data" / f"{int(prefix)+3}_{suffix}_3.mat"


def main() -> None:
    track = np.loadtxt(DATA / "ground_truth_rail_layout_GPS" / "region5_outbound.csv", delimiter=",")
    latitude0 = np.deg2rad(float(np.mean(track[:, 1])))
    scale = np.array([111_320.0 * np.cos(latitude0), 111_320.0])
    track_xy = np.column_stack((track[:, 2], track[:, 1])) * scale
    tree = cKDTree(track_xy)
    edges = np.arange(0.0, float(track[-1, 0]) + BIN_M, BIN_M)

    with (PROJECT / "split_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        manifest = list(csv.DictReader(f))
    selected = [r for r in manifest if r["side"] == "evaluation" and r["calendar_date"] in DATES]
    selected.sort(key=lambda r: (r["calendar_date"], r["direction"], r["variant_id"]))

    passes: list[dict] = []
    profiles: list[dict] = []
    by_id: dict[str, dict] = {}
    for row in selected:
        gps_name = row["variant_id"].rsplit("|", 1)[-1]
        gps_file = DATA / "LRV4306" / "gps_data" / gps_name
        acc_file = accel_path(gps_name)
        gps = np.asarray(loadmat(gps_file)["save_var_gps"], dtype=np.float64)
        with h5py.File(acc_file, "r") as h:
            acc = np.asarray(h["save_var"], dtype=np.float64).ravel()
        t = gps[:, 4]
        if len(t) < 10 or not np.all(np.diff(t) > 0):
            raise ValueError(f"GPS time invalid: {gps_file}")
        # Array endpoints are provisionally stretched onto GPS endpoints. This is
        # exactly the unconfirmed assumption called out in the project audit.
        sample_edges = np.rint((t - t[0]) / (t[-1] - t[0]) * len(acc)).astype(int)
        sample_edges = np.clip(sample_edges, 0, len(acc))
        centered = acc - np.median(acc)
        cumulative = np.r_[0.0, np.cumsum(centered * centered)]
        start, stop = sample_edges[:-1], sample_edges[1:]
        count = stop - start
        rms = np.sqrt(np.maximum((cumulative[stop] - cumulative[start]) / np.maximum(count, 1), 0.0))
        mid_coords = (gps[:-1, :2] + gps[1:, :2]) / 2.0
        gps_xy = np.column_stack((mid_coords[:, 0], mid_coords[:, 1])) * scale
        distance, index = tree.query(gps_xy, k=1)
        mileage = track[index, 0]
        speed = (gps[:-1, 3] + gps[1:, 3]) / 2.0
        valid = (count >= 100) & (distance <= 50.0) & np.isfinite(rms) & np.isfinite(speed)
        bin_index = np.searchsorted(edges, mileage, side="right") - 1
        record = {
            "variant_id": row["variant_id"],
            "calendar_date": row["calendar_date"],
            "phase": DATES[row["calendar_date"]],
            "direction": row["direction"],
            "gps_start_field": serial_to_datetime(t[0]).isoformat(timespec="seconds"),
            "gps_end_field": serial_to_datetime(t[-1]).isoformat(timespec="seconds"),
            "gps_seconds": round((t[-1] - t[0]) * 86400.0, 3),
            "gps_points": len(gps),
            "acc_samples": len(acc),
            "valid_gps_intervals": int(valid.sum()),
            "gps_to_reference_p95_m": round(float(np.quantile(distance, .95)), 3),
            "gps_file": str(gps_file),
            "vertical_acc_file": str(acc_file),
        }
        passes.append(record)
        by_id[row["variant_id"]] = {**record, "t_start": float(t[0]), "t_end": float(t[-1])}
        for j in range(len(edges) - 1):
            mask = valid & (bin_index == j)
            if int(mask.sum()) < 2:
                continue
            profiles.append({
                "variant_id": row["variant_id"],
                "calendar_date": row["calendar_date"],
                "phase": DATES[row["calendar_date"]],
                "direction": row["direction"],
                "bin_start_m": round(float(edges[j]), 1),
                "bin_end_m": round(float(edges[j + 1]), 1),
                "gps_intervals": int(mask.sum()),
                "median_vertical_rms": float(np.median(rms[mask])),
                "log10_median_vertical_rms": float(np.log10(max(np.median(rms[mask]), 1e-9))),
                "median_reported_gps_speed": float(np.median(speed[mask])),
            })

    # Match by actual GPS time, not the parsed pass ID: that ID can recur on
    # different dates in this archive.
    pairs: list[dict] = []
    for date in sorted(DATES):
        inbound = [p for p in passes if p["calendar_date"] == date and p["direction"] == "inbound"]
        outbound = [p for p in passes if p["calendar_date"] == date and p["direction"] == "outbound"]
        used: set[str] = set()
        for inside in inbound:
            candidates = [p for p in outbound if p["variant_id"] not in used]
            if not candidates:
                continue
            def gap(p: dict) -> float:
                a, b = by_id[inside["variant_id"]], by_id[p["variant_id"]]
                if a["t_end"] <= b["t_start"]:
                    return (b["t_start"] - a["t_end"]) * 86400.0
                if b["t_end"] <= a["t_start"]:
                    return (a["t_start"] - b["t_end"]) * 86400.0
                return 0.0
            outside = min(candidates, key=gap)
            if gap(outside) > 2 * 3600:
                continue
            used.add(outside["variant_id"])
            pairs.append({
                "calendar_date": date,
                "phase": DATES[date],
                "inbound_variant_id": inside["variant_id"],
                "outbound_variant_id": outside["variant_id"],
                "inbound_start": inside["gps_start_field"],
                "outbound_start": outside["gps_start_field"],
                "gap_between_passes_minutes": round(gap(outside) / 60.0, 2),
            })

    # Median profile by phase and physical direction. These are vehicle-response
    # summaries; they do not establish which rail, asset, or defect caused them.
    profile_map: dict[tuple[str, str, float], list[float]] = {}
    for p in profiles:
        key = (p["phase"], p["direction"], p["bin_start_m"])
        profile_map.setdefault(key, []).append(p["log10_median_vertical_rms"])
    phase_profiles = []
    for key, values in sorted(profile_map.items()):
        phase, direction, bin_start = key
        phase_profiles.append({
            "phase": phase,
            "direction": direction,
            "bin_start_m": bin_start,
            "n_passes": len(values),
            "median_log10_vertical_rms": float(np.median(values)),
            "iqr_log10_vertical_rms": float(np.quantile(values, .75) - np.quantile(values, .25)),
        })

    # Complete-bin ranking is exploratory. The pre and post groups are small and
    # their measurement times are uneven. Avoid converting these ranks to labels.
    median = {k: float(np.median(v)) for k, v in profile_map.items()}
    candidate_bins = []
    for bin_start in edges[:-1]:
        if not (CORRIDOR[0] <= bin_start < CORRIDOR[1]):
            continue
        changes = {}
        complete = True
        for direction in ("inbound", "outbound"):
            keys = [(phase, direction, float(bin_start)) for phase in ("pre", "work_window", "post")]
            if not all(k in median and len(profile_map[k]) >= 2 for k in keys):
                complete = False
                break
            pre, work, post = (median[k] for k in keys)
            changes[f"{direction}_work_minus_pre_log10"] = work - pre
            changes[f"{direction}_post_minus_pre_log10"] = post - pre
            changes[f"{direction}_n_pre"] = len(profile_map[keys[0]])
            changes[f"{direction}_n_work"] = len(profile_map[keys[1]])
            changes[f"{direction}_n_post"] = len(profile_map[keys[2]])
        if complete:
            candidate_bins.append({"bin_start_m": float(bin_start), **changes})
    candidate_bins.sort(key=lambda r: min(r["inbound_work_minus_pre_log10"], r["outbound_work_minus_pre_log10"]), reverse=True)
    for rank, row in enumerate(candidate_bins, start=1):
        row["rank_by_min_bilateral_work_change"] = rank

    write_csv("SELECTED_PASSES.csv", passes)
    write_csv("NEAR_TIME_PAIRS.csv", pairs)
    write_csv("VERTICAL_50M_PROFILES.csv", profiles)
    write_csv("PHASE_MEDIAN_PROFILES.csv", phase_profiles)
    write_csv("EXPLORATORY_BILATERAL_BINS.csv", candidate_bins)
    print(f"passes={len(passes)} pairs_within_2h={len(pairs)} complete_candidate_bins={len(candidate_bins)}")
    print("top_candidate_bins", candidate_bins[:8])


if __name__ == "__main__":
    main()
