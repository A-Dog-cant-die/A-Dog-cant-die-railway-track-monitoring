#!/usr/bin/env python3
"""Fixed log-STFT plus envelope-feature complementarity pilot on UORED.

Run with ``--data`` pointing at the 60 authorized UORED-VAFCLS v5 CSV files.
No raw sounds, source paths, or per-record predictions are written to output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.fft import rfft
from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from run_ahu_pam_public_grouped_baseline import features as log_stft_features

LABELS = ("H", "I", "O", "B", "C")
NAME = re.compile(r"^([HIOBC])_(\d+)_(\d+)\.csv$")
REGULARIZATION = (0.01, 0.1, 1.0, 10.0)
BANDS_HZ = ((1000, 3000), (3000, 6000), (6000, 10000))
FILTERS = [butter(4, band, btype="bandpass", fs=25600, output="sos") for band in BANDS_HZ]


def envelope_features(wave: np.ndarray) -> np.ndarray:
    """3 fixed carrier bands x 64 envelope-modulation bins (2-512 Hz)."""
    wave = np.asarray(wave, dtype=np.float32)
    assert wave.ndim == 2 and wave.shape[1] == 12800
    wave = wave - wave.mean(axis=1, keepdims=True)
    taper = np.hamming(12800).astype(np.float32)
    blocks = []
    for sos in FILTERS:
        carrier = sosfiltfilt(sos, wave, axis=1)
        amplitude = np.abs(hilbert(carrier, axis=1))
        modulation = amplitude / (amplitude.mean(axis=1, keepdims=True) + 1e-8) - 1
        spectrum = np.abs(rfft(modulation * taper, axis=1, workers=1)) ** 2
        bands = spectrum[:, 1:257].reshape(len(wave), 64, 4).mean(axis=-1)
        blocks.append(np.log(bands + 1e-8))
    return np.concatenate(blocks, axis=1).astype(np.float64)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def score(records, model, scaler):
    true, pred = [], []
    for record in records:
        prob = model.predict_proba(scaler.transform(record["features"])).mean(axis=0)
        true.append(record["class_id"])
        pred.append(int(model.classes_[prob.argmax()]))
    matrix = confusion_matrix(true, pred, labels=range(5))
    recall = np.divide(np.diag(matrix), matrix.sum(axis=1),
                       out=np.zeros(5, dtype=float), where=matrix.sum(axis=1) != 0)
    return {"n_records": len(records), "macro_f1": float(f1_score(
                true, pred, labels=range(5), average="macro", zero_division=0)),
            "balanced_accuracy": float(recall.mean()),
            "class_recall": recall.tolist(),
            "healthy_false_alarm": float(np.mean(np.asarray(pred)[np.asarray(true) == 0] != 0)),
            "fault_to_healthy": float(np.mean(np.asarray(pred)[np.asarray(true) != 0] == 0)),
            "confusion_matrix": matrix.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    data, out = args.data.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted(data.rglob("*.csv"))
    if len(paths) != 60:
        raise ValueError(f"Expected 60 CSV recordings; found {len(paths)}")
    source_manifest = data.parent / "download_manifest.json"
    if source_manifest.exists():
        entries = json.loads(source_manifest.read_text(encoding="utf-8-sig"))["files"]
        checksums = {r["filename"]: r["sha256"] for r in entries}
        if set(checksums) != {p.name for p in paths}:
            raise AssertionError("Source checksum manifest and CSV list differ")
        for path in paths:
            if sha256(path) != checksums[path.name]:
                raise AssertionError(f"Checksum mismatch: {path.name}")
    records = []
    with threadpool_limits(limits=2):
        for number, path in enumerate(paths, 1):
            match = NAME.fullmatch(path.name)
            if not match:
                raise ValueError(f"Unexpected filename: {path.name}")
            code, bearing_id, stage = match.groups()
            if (code == "H" and stage != "0") or (code != "H" and stage not in ("1", "2")):
                raise ValueError(f"Unexpected stage in {path.name}")
            raw = pd.read_csv(path, usecols=["Acoustic"])["Acoustic"].to_numpy(dtype=np.float32)
            if raw.shape != (420000,) or not np.all(np.isfinite(raw)):
                raise ValueError(f"Malformed acoustic recording: {path.name}")
            wave = resample_poly(raw, 64, 105).astype(np.float32)
            if wave.shape != (256000,):
                raise AssertionError(f"Resample length differs: {path.name}")
            windows = wave.reshape(20, 12800)
            feat = np.concatenate([log_stft_features(windows), envelope_features(windows)], axis=1)
            records.append({"name": path.name, "bearing_id": int(bearing_id),
                            "code": code, "class_id": LABELS.index(code), "features": feat})
            if number % 10 == 0:
                print(f"prepared {number}/60 recordings", flush=True)

        ids_by_fault = {code: sorted({r["bearing_id"] for r in records if r["code"] == code})
                        for code in LABELS[1:]}
        if any(len(ids) != 5 for ids in ids_by_fault.values()):
            raise AssertionError(f"Expected 5 physical bearings per fault family: {ids_by_fault}")
        if len({r["bearing_id"] for r in records}) != 20:
            raise AssertionError("Expected 20 physical bearing IDs")
        result_rows = []
        for fold in range(5):
            test_ids = {ids[fold] for ids in ids_by_fault.values()}
            val_ids = {ids[(fold + 1) % 5] for ids in ids_by_fault.values()}
            train_ids = {r["bearing_id"] for r in records} - test_ids - val_ids
            if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
                raise AssertionError("Bearing ID leakage")
            train = [r for r in records if r["bearing_id"] in train_ids]
            val = [r for r in records if r["bearing_id"] in val_ids]
            test = [r for r in records if r["bearing_id"] in test_ids]
            if (len(train), len(val), len(test)) != (36, 12, 12):
                raise AssertionError("Unexpected record counts")
            x = np.concatenate([r["features"] for r in train])
            y = np.concatenate([np.full(20, r["class_id"]) for r in train])
            scaler = StandardScaler().fit(x)
            z = scaler.transform(x)
            counts = np.bincount(y, minlength=5)
            sample_weight = len(y) / (5 * counts[y])
            candidates = []
            for C in REGULARIZATION:
                model = LogisticRegression(C=C, max_iter=3000, tol=1e-4,
                                           solver="lbfgs", random_state=20261204)
                model.fit(z, y, sample_weight=sample_weight)
                if model.n_iter_.max() >= 3000:
                    raise AssertionError("Logistic regression did not converge")
                validation = score(val, model, scaler)
                candidates.append((validation["macro_f1"], C, model))
            # Deterministic tie break prefers stronger regularization.
            best = sorted(candidates, key=lambda r: (-r[0], r[1]))[0]
            test_metrics = score(test, best[2], scaler)
            result_rows.append({"fold": fold, "selected_C": best[1],
                                "validation_macro_f1": best[0], **test_metrics})
            print(f"fold={fold} C={best[1]} val_f1={best[0]:.4f} test_f1={test_metrics['macro_f1']:.4f}", flush=True)

    matrix = np.sum([np.asarray(r["confusion_matrix"]) for r in result_rows], axis=0)
    pooled_recall = np.diag(matrix) / matrix.sum(axis=1)
    summary = {"protocol": {
        "dataset": "UORED-VAFCLS v5 microphone; 60 CSV recordings, 20 physical bearings",
        "source": "https://data.mendeley.com/datasets/y2px5tg92h/5",
        "split": "Five folds: one bearing ID per fault family in test, next ID in validation, remaining 3 in train; all records/windows of a bearing remain together",
        "input": "42 kHz acoustic only; resample 64/105 to 25.6 kHz; 20 nonoverlapping 0.5 s windows per 10 s record",
        "feature": "Concatenate unchanged 128D log-STFT temporal mean+std and fixed 192D envelope modulation features (1-3/3-6/6-10 kHz carriers; 2-512 Hz modulation), 320D total",
        "model": "source StandardScaler; class-balanced logistic regression; C from [0.01,0.1,1,10] selected by validation record-level Macro-F1; average window probabilities to score each record once",
        "limits": "Within UORED rig and speed; does not test private railway source or cross-instrument transfer",
        "source_manifest_sha256": sha256(source_manifest) if source_manifest.exists() else None,
        "script_sha256": sha256(Path(__file__)),
    }, "folds": result_rows,
        "mean_fold_macro_f1": float(np.mean([r["macro_f1"] for r in result_rows])),
        "sd_fold_macro_f1": float(np.std([r["macro_f1"] for r in result_rows], ddof=1)),
        "mean_fold_balanced_accuracy": float(np.mean([r["balanced_accuracy"] for r in result_rows])),
        "mean_fold_healthy_false_alarm": float(np.mean([r["healthy_false_alarm"] for r in result_rows])),
        "pooled_confusion_matrix": matrix.tolist(),
        "pooled_class_recall": pooled_recall.tolist(),
        "runtime_seconds": time.perf_counter() - started}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"COMPLETE mean_f1={summary['mean_fold_macro_f1']:.4f} mean_healthy_false_alarm={summary['mean_fold_healthy_false_alarm']:.4f}", flush=True)


if __name__ == "__main__":
    main()
