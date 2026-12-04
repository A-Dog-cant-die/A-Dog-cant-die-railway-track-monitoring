"""Test whether AHU few-shot success survives a different support recording.

Faulted support and query recordings use the same faulted bearing at different
speeds. This is stricter than same-recording support, but still is not an
independent physical-bearing test. All variants share the same source data.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from run_ahu_pam_public_grouped_baseline import (
    ROOT, CLASS_NAMES, SPEEDS, TYPE_CODES, digest, features, parse_record, score, weights,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data/public/ahu_pam_dm")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/ahu_pam_dm_cross_record_support_20261204")
    args = parser.parse_args()
    started = time.perf_counter()
    data, out = args.data.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = data / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["files"]) == 30 and not manifest["failures"]
    records = []
    for item in manifest["files"]:
        path = data / item["filename"]
        assert path.exists() and digest(path) == item["sha256"]
        records.append({"name": path.name, "path": path, **parse_record(path.name)})
    protocol = {
        "date": "2026-12-04", "dataset": "AHU PAM-Bearing, 30 direct-microphone recordings",
        "classes": CLASS_NAMES,
        "folds": "3 held-out fault types x 3 held-out query speeds; source fault bearings are other two types at other two speeds",
        "healthy_source": "the one remaining speed not used for support or query",
        "support_speed": "nearest remaining speed (lower speed wins ties); faulted support bearing has held-out fault type",
        "support": "8 first windows/class, either SAME query recording or a different-speed recording; query windows 10-49 of held-out-speed recording",
        "models": "source-only, same-recording 8/class, cross-recording 8/class; class-balanced LogisticRegression C=1; adapted fits balance source/target mass",
        "preprocessing": "20 kHz 0.5 s, 128D mean/std log-STFT; StandardScaler fit on source only",
        "selection": "all 9 folds and all 3 modes reported; no query-based selection",
        "limits": "cross-recording support shares physical bearing with query for faulty classes; healthy bearing independence unverified; clean only",
        "manifest_sha256": digest(manifest_path), "script_sha256": digest(Path(__file__)),
        "frontend_sha256": digest(ROOT / "scripts/run_ahu_pam_public_grouped_baseline.py"),
    }
    protocol_path = out / "protocol.json"
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text(encoding="utf-8")) == protocol
    protocol_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    if (out / "summary.json").exists():
        print("Already complete; retained.", flush=True)
        return
    (out / "script_snapshot.py").write_bytes(Path(__file__).read_bytes())
    all_features = {}
    with threadpool_limits(limits=2):
        for record in records:
            mat = loadmat(str(record["path"]), variable_names=["Datas", "fs"])
            assert int(mat["fs"].item()) == 20000
            wave = np.asarray(mat["Datas"], dtype=np.float32).reshape(-1)
            assert wave.shape == (500000,) and np.all(np.isfinite(wave))
            all_features[record["name"]] = features(wave.reshape(50, 10000))
        rows = []
        for held_type in TYPE_CODES:
            for held_speed in SPEEDS:
                other_speeds = [s for s in SPEEDS if s != held_speed]
                support_speed = min(other_speeds, key=lambda s: (abs(s - held_speed), s))
                healthy_source_speed = next(s for s in other_speeds if s != support_speed)
                source = [r for r in records if
                          (r["class_id"] == 0 and r["speed"] == healthy_source_speed) or
                          (r["class_id"] != 0 and r["fault_type"] != held_type and
                           r["speed"] != held_speed)]
                cross_support = [r for r in records if r["speed"] == support_speed and
                                 (r["class_id"] == 0 or r["fault_type"] == held_type)]
                test = [r for r in records if r["speed"] == held_speed and
                        (r["class_id"] == 0 or r["fault_type"] == held_type)]
                assert len(source) == 13 and len(cross_support) == len(test) == 4
                names = [set(r["name"] for r in block) for block in (source, cross_support, test)]
                assert not names[0] & names[1] and not names[0] & names[2] and not names[1] & names[2]
                assert all({r["class_id"] for r in block} == set(range(4))
                           for block in (source, cross_support, test))
                sx = np.concatenate([all_features[r["name"]] for r in source])
                sy = np.concatenate([np.full(50, r["class_id"]) for r in source])
                qx = np.concatenate([all_features[r["name"]][10:] for r in test])
                qy = np.concatenate([np.full(40, r["class_id"]) for r in test])
                scaler = StandardScaler().fit(sx)
                zs, zq = scaler.transform(sx), scaler.transform(qx)
                for mode, support_records in [
                    ("source_only", None), ("same_recording_8", test),
                    ("cross_recording_8", cross_support),
                ]:
                    if support_records is None:
                        x, y, w = zs, sy, weights(sy, len(zs))
                    else:
                        ux = np.concatenate([all_features[r["name"]][:8]
                                             for r in support_records])
                        uy = np.concatenate([np.full(8, r["class_id"])
                                             for r in support_records])
                        zsup = scaler.transform(ux)
                        x, y = np.r_[zs, zsup], np.r_[sy, uy]
                        w = np.r_[weights(sy, len(x) / 2), weights(uy, len(x) / 2)]
                    model = LogisticRegression(C=1, max_iter=3000, tol=1e-4,
                                               solver="lbfgs", random_state=20261204)
                    model.fit(x, y, sample_weight=w)
                    assert model.n_iter_.max() < 3000
                    rows.append({"heldout_fault_type": held_type, "heldout_speed": held_speed,
                                 "support_speed": support_speed, "mode": mode,
                                 **score(qy, model.predict(zq))})
                print(f"fold {held_type}/{held_speed} complete", flush=True)
    assert len(rows) == 27
    (out / "summary.json").write_text(json.dumps({"protocol": protocol,
        "metrics": rows, "runtime_seconds": time.perf_counter() - started},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"COMPLETE groups={len(rows)} seconds={time.perf_counter()-started:.1f}", flush=True)


if __name__ == "__main__":
    main()
