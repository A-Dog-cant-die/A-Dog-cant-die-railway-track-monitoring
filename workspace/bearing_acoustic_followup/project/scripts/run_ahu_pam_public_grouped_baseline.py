"""Grouped four-class acoustic baseline on AHU PAM-Bearing DM recordings.

The 9 folds leave one faulty bearing subtype and one speed out together.
Windows from one recording never cross train/support/query partitions.
Healthy recordings use distinct speeds, but the physical healthy bearing
identity is not independently replicated. This is a public protocol pilot.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
from scipy.fft import rfft
from scipy.io import loadmat
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ["healthy", "inner", "outer", "ball"]
TYPE_CODES = ["01", "02", "03"]
SPEEDS = [600, 900, 1200]
NAME = re.compile(r"^DM_L05_r(600|900|1200)_(N|IR0[123]|OR0[123]|B0[123])\.mat$")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def features(wave):
    """Match the private study's log-STFT frontend at this dataset's 20 kHz."""
    frame = np.hamming(512).astype(np.float32)
    out = []
    for start in range(0, len(wave), 64):
        x = np.asarray(wave[start:start + 64], dtype=np.float32)
        x = x - x.mean(axis=1, keepdims=True)
        frames = np.lib.stride_tricks.sliding_window_view(x, 512, axis=1)[:, ::256, :]
        power = np.abs(rfft(frames * frame, axis=-1, workers=1)) ** 2
        power = power[..., 1:].reshape(len(x), frames.shape[1], 64, 4).mean(axis=-1)
        raw = np.log(power + 1e-8).transpose(0, 2, 1)
        out.append(np.concatenate([raw.mean(axis=-1), raw.std(axis=-1)], axis=1))
    return np.concatenate(out).astype(np.float64)


def parse_record(name):
    match = NAME.fullmatch(name)
    assert match, name
    speed, state = match.groups()
    if state == "N":
        return {"class_id": 0, "speed": int(speed), "fault_type": None}
    group = state[:-2]
    class_id = {"IR": 1, "OR": 2, "B": 3}[group]
    return {"class_id": class_id, "speed": int(speed), "fault_type": state[-2:]}


def weights(labels, total_mass):
    counts = np.bincount(labels, minlength=4)
    assert np.all(counts > 0)
    return total_mass / (4 * counts[labels])


def score(actual, predicted):
    cm = confusion_matrix(actual, predicted, labels=np.arange(4))
    recall = np.diag(cm) / cm.sum(axis=1)
    return {"macro_f1": float(f1_score(actual, predicted, labels=np.arange(4),
                                       average="macro", zero_division=0)),
            "balanced_accuracy": float(recall.mean()),
            "class_recall": recall.tolist(),
            "healthy_false_alarm": float(np.mean(predicted[actual == 0] != 0)),
            "fault_to_healthy": float(np.mean(predicted[actual != 0] == 0)),
            "confusion_matrix": cm.tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data/public/ahu_pam_dm")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/ahu_pam_dm_grouped_clean_pilot_20261204")
    args = parser.parse_args()
    started = time.perf_counter()
    data = args.data.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = data / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["files"]) == 30 and not manifest["failures"]
    records = []
    for item in manifest["files"]:
        path = data / item["filename"]
        assert path.exists() and digest(path) == item["sha256"]
        records.append({"name": path.name, "path": path, **parse_record(path.name)})
    assert len({r["name"] for r in records}) == 30
    protocol = {
        "date": "2026-12-04", "dataset": "AHU PAM-Bearing official Google Drive; DM only; 30 files",
        "source": "https://github.com/Lab-of-AMFD/AHU-Parabolic-Acoustic-Mirror-Bearing-Dataset",
        "classes": CLASS_NAMES,
        "recording": "one .mat file is 25 s at 20 kHz; 50 non-overlapping 0.5 s windows",
        "features": "Hamming 512, hop 256, 64 mean-power frequency bands; time mean+std log power; 128D",
        "folds": "3 held-out fault types x 3 held-out speeds; source fault records use other two types and other two speeds; source healthy uses other two speeds; test has one recording per class at held-out speed/type",
        "target_support": "first 8 windows per test recording for privileged class-known adaptation; windows 8-9 guard; windows 10-49 common query (40/class)",
        "models": "source-only versus 8/class target support; both balanced by class, adapted model balances source/target mass; LogisticRegression C=1",
        "preprocessing": "StandardScaler fit on source only; no target query used for fitting or selection",
        "conditions": ["clean"],
        "limits": "healthy physical bearing may be shared across speeds; fault type is confounded with faulted bearing identity; no independent healthy-bearing claim",
        "manifest_sha256": digest(manifest_path), "script_sha256": digest(Path(__file__)),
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
        for i, record in enumerate(records, 1):
            mat = loadmat(str(record["path"]), variable_names=["Datas", "fs"])
            assert int(mat["fs"].item()) == 20000
            wave = np.asarray(mat["Datas"], dtype=np.float32).reshape(-1)
            assert wave.shape == (500000,) and np.all(np.isfinite(wave))
            all_features[record["name"]] = features(wave.reshape(50, 10000))
            print(f"features {i}/30", flush=True)
        rows = []
        for held_type in TYPE_CODES:
            for held_speed in SPEEDS:
                source_records = [r for r in records if r["speed"] != held_speed and
                                  (r["class_id"] == 0 or r["fault_type"] != held_type)]
                test_records = [r for r in records if r["speed"] == held_speed and
                                (r["class_id"] == 0 or r["fault_type"] == held_type)]
                assert len(source_records) == 14 and len(test_records) == 4
                assert {r["class_id"] for r in test_records} == set(range(4))
                source_x = np.concatenate([all_features[r["name"]] for r in source_records])
                source_y = np.concatenate([np.full(50, r["class_id"]) for r in source_records])
                support_x = np.concatenate([all_features[r["name"]][:8] for r in test_records])
                support_y = np.concatenate([np.full(8, r["class_id"]) for r in test_records])
                query_x = np.concatenate([all_features[r["name"]][10:] for r in test_records])
                query_y = np.concatenate([np.full(40, r["class_id"]) for r in test_records])
                assert len(source_x) == 700 and len(support_x) == 32 and len(query_x) == 160
                scaler = StandardScaler().fit(source_x)
                zs, zsup, zq = [scaler.transform(x) for x in (source_x, support_x, query_x)]
                for mode in ["source_only", "oracle_8_per_class"]:
                    if mode == "source_only":
                        x, y = zs, source_y
                        weight = weights(source_y, len(zs))
                    else:
                        x, y = np.r_[zs, zsup], np.r_[source_y, support_y]
                        weight = np.r_[weights(source_y, len(x) / 2),
                                       weights(support_y, len(x) / 2)]
                    model = LogisticRegression(C=1, max_iter=3000, tol=1e-4,
                                               solver="lbfgs", random_state=20261204)
                    model.fit(x, y, sample_weight=weight)
                    assert model.n_iter_.max() < 3000
                    pred = model.predict(zq)
                    rows.append({"heldout_fault_type": held_type, "heldout_speed": held_speed,
                                 "mode": mode, "support_per_class": 0 if mode == "source_only" else 8,
                                 **score(query_y, pred)})
                print(f"fold {held_type}/{held_speed} complete", flush=True)
    assert len(rows) == 18
    (out / "summary.json").write_text(json.dumps({"protocol": protocol,
        "metrics": rows, "runtime_seconds": time.perf_counter() - started},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"COMPLETE groups={len(rows)} seconds={time.perf_counter()-started:.1f}", flush=True)


if __name__ == "__main__":
    main()
