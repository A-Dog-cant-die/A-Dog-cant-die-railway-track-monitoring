#!/usr/bin/env python3
"""Matched noise augmentation x frontend screen on bearing-grouped UORED.

Private data and ESC-50 cache paths are runtime arguments only. Results contain
aggregate metrics and protocol metadata, never source waveforms or source paths.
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

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT = SCRIPT_DIR.parent
import sys
sys.path.insert(0, str(SCRIPT_DIR))
from run_ahu_pam_public_grouped_baseline import features as log_stft_features

LABELS = ("H", "I", "O", "B", "C")
NAME = re.compile(r"^([HIOBC])_(\d+)_(\d+)\.csv$")
BANDS_HZ = ((1000, 3000), (3000, 6000), (6000, 10000))
FILTERS = [butter(4, band, btype="bandpass", fs=25600, output="sos") for band in BANDS_HZ]
REGULARIZATION = (0.01, 0.1, 1.0, 10.0)
SNR_CONDITIONS = ("clean", "-10dB", "-15dB")
FRONTENDS = ("logstft", "envelope", "fused")
REPEATS = 3
SEED = 20261205


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def envelope_features(wave: np.ndarray) -> np.ndarray:
    wave = np.asarray(wave, dtype=np.float32)
    assert wave.ndim == 2 and wave.shape[1] == 12800
    centered = wave - wave.mean(axis=1, keepdims=True)
    taper = np.hamming(12800).astype(np.float32)
    blocks = []
    for sos in FILTERS:
        carrier = sosfiltfilt(sos, centered, axis=1)
        amplitude = np.abs(hilbert(carrier, axis=1))
        modulation = amplitude / (amplitude.mean(axis=1, keepdims=True) + 1e-8) - 1
        spectrum = np.abs(rfft(modulation * taper, axis=1, workers=1)) ** 2
        bands = spectrum[:, 1:257].reshape(len(wave), 64, 4).mean(axis=-1)
        blocks.append(np.log(bands + 1e-8))
    return np.concatenate(blocks, axis=1).astype(np.float64)


def extract(wave: np.ndarray) -> dict[str, np.ndarray]:
    log = log_stft_features(wave)
    envelope = envelope_features(wave)
    return {"logstft": log, "envelope": envelope,
            "fused": np.concatenate([log, envelope], axis=1)}


def mix(signal: np.ndarray, noise: np.ndarray, snr_db: np.ndarray | float):
    x = np.asarray(signal, dtype=np.float64)
    n = np.asarray(noise, dtype=np.float64)
    xr = np.sqrt(np.mean(x * x, axis=1))
    nr = np.sqrt(np.mean(n * n, axis=1))
    snr = np.broadcast_to(np.asarray(snr_db, dtype=np.float64), (len(x),))
    if np.any(nr <= 1e-10):
        raise ValueError("Noise crop has zero energy")
    scale = xr / (nr * 10 ** (snr / 20))
    scaled_noise = n * scale[:, None]
    measured = 20 * np.log10((xr + 1e-12) /
                             (np.sqrt(np.mean(scaled_noise * scaled_noise, axis=1)) + 1e-12))
    return (x + scaled_noise).astype(np.float32), measured


def load_noise_pools(noise_dir: Path, fold: int):
    manifest = pd.read_csv(noise_dir / "noise_manifest.csv", dtype={"source_id": str})
    manifest["esc50_class"] = manifest["esc50_class"].astype(int)
    manifest["noise_index"] = pd.to_numeric(manifest["noise_index"], errors="coerce")
    included = manifest[manifest.status.astype(str).str.lower().eq("included")].copy()
    assert sorted(included.esc50_class.unique().tolist()) == list(range(50))
    counts = included.groupby("source_id").esc50_class.nunique()
    bad_ids = set(counts[counts > 1].index)
    hashes = included.groupby("source_audio_sha256").agg(
        sources=("source_id", "nunique"), pools=("pool", "nunique"),
        classes=("esc50_class", "nunique"))
    bad_hashes = set(hashes.index[(hashes > 1).any(axis=1)])
    bad_ids.update(included.loc[included.source_audio_sha256.isin(bad_hashes), "source_id"])
    clean = included[~included.source_id.isin(bad_ids) &
                     ~included.source_audio_sha256.isin(bad_hashes)].copy()

    blocks = np.array_split(np.random.default_rng(20261126).permutation(50), 5)
    test_classes = set(map(int, blocks[fold]))
    val_classes = set(map(int, blocks[(fold + 1) % 5]))
    train_classes = set(range(50)) - test_classes - val_classes
    pools, receipts, idsets, hashsets = {}, {}, {}, {}
    arrays = {"train": "noise_train.npy", "validation": "noise_val.npy", "test": "noise_test.npy"}
    class_sets = {"train": train_classes, "validation": val_classes, "test": test_classes}
    pool_names = {"train": "train", "validation": "validation", "test": "test"}
    for key, filename in arrays.items():
        raw = np.load(noise_dir / filename, mmap_mode="r")
        allrows = included[included.pool.astype(str).str.lower().eq(pool_names[key])].sort_values("noise_index")
        np.testing.assert_array_equal(allrows.noise_index.to_numpy(dtype=int), np.arange(len(raw)))
        rows = clean[clean.pool.astype(str).str.lower().eq(pool_names[key]) &
                     clean.esc50_class.isin(class_sets[key])].sort_values("noise_index")
        indices = rows.noise_index.to_numpy(dtype=int)
        pools[key] = np.asarray(raw[indices], dtype=np.float32)
        idsets[key] = set(rows.source_id)
        hashsets[key] = set(rows.source_audio_sha256)
        receipts[key] = {"clips": int(len(rows)), "classes": sorted(class_sets[key]),
                         "unique_source_ids": len(idsets[key]), "unique_hashes": len(hashsets[key])}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        assert not idsets[a] & idsets[b] and not hashsets[a] & hashsets[b]
        assert not class_sets[a] & class_sets[b]
    assert all(len(pools[k]) >= 30 for k in pools)
    return pools, {"pools": receipts, "category_sets_disjoint": True,
                   "source_ids_disjoint": True, "audio_hashes_disjoint": True}


def score_records(records, model, scaler, frontend: str):
    actual, predicted = [], []
    for record in records:
        probs = model.predict_proba(scaler.transform(record[frontend])).mean(axis=0)
        actual.append(record["class_id"])
        predicted.append(int(model.classes_[int(probs.argmax())]))
    actual = np.asarray(actual, dtype=int)
    predicted = np.asarray(predicted, dtype=int)
    cm = confusion_matrix(actual, predicted, labels=np.arange(5))
    recall = np.divide(np.diag(cm), cm.sum(axis=1), out=np.zeros(5), where=cm.sum(axis=1) > 0)
    return {"n_records": int(len(actual)),
            "macro_f1": float(f1_score(actual, predicted, labels=np.arange(5),
                                        average="macro", zero_division=0)),
            "balanced_accuracy": float(recall.mean()),
            "class_recall": recall.tolist(),
            "healthy_false_alarm": float(np.mean(predicted[actual == 0] != 0)),
            "fault_to_healthy": float(np.mean(predicted[actual != 0] == 0)),
            "confusion_matrix": cm.tolist()}


def fit_model(x, y, c):
    counts = np.bincount(y, minlength=5)
    weights = len(y) / (5 * counts[y])
    model = LogisticRegression(C=c, max_iter=3000, tol=1e-4,
                               solver="lbfgs", random_state=SEED)
    model.fit(x, y, sample_weight=weights)
    if model.n_iter_.max() >= 3000:
        raise RuntimeError("Logistic regression failed to converge")
    return model


def aggregate(rows):
    keys = ("frontend", "source_training", "target_condition")
    summaries = []
    key_values = sorted({tuple(row[k] for k in keys) for row in rows})
    for values in key_values:
        selected = [r for r in rows if tuple(r[k] for k in keys) == values]
        fold_means = []
        within_repeat_sd = []
        for fold in range(5):
            fold_rows = [r for r in selected if r["fold"] == fold]
            vals = [r["macro_f1"] for r in fold_rows]
            fold_means.append(float(np.mean(vals)))
            within_repeat_sd.append(float(np.std(vals, ddof=1)))
        summaries.append({**dict(zip(keys, values)),
                          "mean_macro_f1_fold_means": float(np.mean(fold_means)),
                          "sd_macro_f1_across_5_fold_means": float(np.std(fold_means, ddof=1)),
                          "mean_within_fold_repeat_sd": float(np.mean(within_repeat_sd)),
                          "mean_healthy_false_alarm": float(np.mean([r["healthy_false_alarm"] for r in selected])),
                          "mean_balanced_accuracy": float(np.mean([r["balanced_accuracy"] for r in selected])),
                          "fold_mean_macro_f1": fold_means,
                          "positive_fold_means": int(sum(x > 0 for x in fold_means))})
    deltas = []
    for frontend in FRONTENDS:
        for condition in SNR_CONDITIONS:
            left = {(r["fold"], r["repeat"]): r for r in rows if
                    r["frontend"] == frontend and r["source_training"] == "noise_augmented" and
                    r["target_condition"] == condition}
            right = {(r["fold"], r["repeat"]): r for r in rows if
                     r["frontend"] == frontend and r["source_training"] == "clean_only" and
                     r["target_condition"] == condition}
            fold_delta = [float(np.mean([left[(f, rep)]["macro_f1"] - right[(f, rep)]["macro_f1"]
                                          for rep in range(REPEATS)])) for f in range(5)]
            deltas.append({"contrast": "noise_augmented_minus_clean_only", "frontend": frontend,
                           "target_condition": condition,
                           "mean_delta_macro_f1": float(np.mean(fold_delta)),
                           "sd_delta_across_5_fold_means": float(np.std(fold_delta, ddof=1)),
                           "positive_folds": int(sum(x > 0 for x in fold_delta)),
                           "fold_mean_deltas": fold_delta})
    for training in ("clean_only", "noise_augmented"):
        for condition in SNR_CONDITIONS:
            for left_frontend, right_frontend in (("fused", "logstft"),
                                                  ("envelope", "logstft"),
                                                  ("fused", "envelope")):
                left = {(r["fold"], r["repeat"]): r for r in rows if
                        r["frontend"] == left_frontend and r["source_training"] == training and
                        r["target_condition"] == condition}
                right = {(r["fold"], r["repeat"]): r for r in rows if
                         r["frontend"] == right_frontend and r["source_training"] == training and
                         r["target_condition"] == condition}
                fold_delta = [float(np.mean([left[(f, rep)]["macro_f1"] - right[(f, rep)]["macro_f1"]
                                              for rep in range(REPEATS)])) for f in range(5)]
                deltas.append({"contrast": f"{left_frontend}_minus_{right_frontend}",
                               "source_training": training, "target_condition": condition,
                               "mean_delta_macro_f1": float(np.mean(fold_delta)),
                               "sd_delta_across_5_fold_means": float(np.std(fold_delta, ddof=1)),
                               "positive_folds": int(sum(x > 0 for x in fold_delta)),
                               "fold_mean_deltas": fold_delta})
    return summaries, deltas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uored-data", type=Path, required=True)
    parser.add_argument("--noise-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=PROJECT / "results/uored_matched_noise_frontend_control_20261205")
    args = parser.parse_args()
    started = time.perf_counter()
    data, noise_dir, out = args.uored_data.resolve(), args.noise_data.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted(data.rglob("*.csv"))
    if len(paths) != 60:
        raise ValueError(f"Expected 60 UORED CSV recordings; found {len(paths)}")
    source_manifest = data.parent / "download_manifest.json"
    manifest_hash = None
    if source_manifest.exists():
        entries = json.loads(source_manifest.read_text(encoding="utf-8-sig"))["files"]
        checksums = {r["filename"]: r["sha256"] for r in entries}
        if set(checksums) != {p.name for p in paths}:
            raise AssertionError("UORED manifest and recording filenames differ")
        for path in paths:
            if sha256(path) != checksums[path.name]:
                raise AssertionError(f"UORED checksum mismatch: {path.name}")
        manifest_hash = sha256(source_manifest)
    protocol = {
        "date": "2026-12-05",
        "dataset": "UORED-VAFCLS v5 microphone; 60 recordings, 20 physical bearing IDs, five labels",
        "folds": "Five bearing-grouped folds; for each fault family, hold out one bearing ID for validation and the next for test; all windows/stages of each physical ID stay in one partition; 36/12/12 recordings per train/validation/test",
        "recording": "42 kHz Acoustic; resample_poly 64/105 to 25.6 kHz; 20 adjacent nonoverlapping 0.5 s windows per 10 s recording",
        "frontends": {"logstft": "128D unchanged log-power STFT temporal mean/std",
                      "envelope": "192D relative Hilbert envelope modulation features; carriers 1-3/3-6/6-10 kHz; modulation 2-512 Hz",
                      "fused": "logstft concatenated with envelope, 320D"},
        "source_training": "clean_only versus clean plus one noisy view per source window; source augmentation SNRs are 10 windows at -10 dB and 10 at -15 dB, with identical time-position assignments across classes",
        "target_conditions": list(SNR_CONDITIONS),
        "noise_design": "ESC-50 category, source ID, and source-audio-hash disjoint train/validation/test pools; 30/10/10 categories per fold; same noise clip assignment across class recordings at each window position; three independent assignments per physical-bearing fold; same mixtures are shared by frontends and training arms",
        "selection": "LogisticRegression C in [0.01,0.1,1,10] selected separately for each frontend/training arm/target SNR using validation-record Macro-F1; no test data used in selection; class-balanced sample weights; mean 20 window probabilities for one record prediction",
        "primary_metric": "record-level Macro-F1",
        "repeats": REPEATS,
        "limits": ["Three noise assignments are repeated measurements on the same five bearing folds, not 15 independent physical replications.",
                   "Synthetic ESC-50 noise does not establish real railway microphone robustness.",
                   "UORED is a development dataset and has been used in prior screening; the results are not a blind confirmatory test.",
                   "This tests whether source noise augmentation changes the observed envelope transfer gap; it does not by itself establish a novel method."],
        "uored_download_manifest_sha256": manifest_hash,
        "noise_manifest_sha256": sha256(noise_dir / "noise_manifest.csv"),
        "script_sha256": sha256(Path(__file__)),
    }
    protocol_path = out / "protocol.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
            raise AssertionError("Existing protocol differs; choose a new output directory")
    else:
        dump(protocol_path, protocol)
    if (out / "summary.json").exists():
        print("Already complete; retained existing summary.", flush=True)
        return
    (out / "script_snapshot.py").write_bytes(Path(__file__).read_bytes())

    records = []
    with threadpool_limits(limits=2):
        for i, path in enumerate(paths, 1):
            match = NAME.fullmatch(path.name)
            if not match:
                raise ValueError(f"Unexpected UORED filename: {path.name}")
            code, bearing_id, stage = match.groups()
            if (code == "H" and stage != "0") or (code != "H" and stage not in ("1", "2")):
                raise ValueError(f"Unexpected stage in {path.name}")
            raw = pd.read_csv(path, usecols=["Acoustic"])["Acoustic"].to_numpy(dtype=np.float32)
            if raw.shape != (420000,) or not np.all(np.isfinite(raw)):
                raise ValueError(f"Malformed UORED recording: {path.name}")
            wave = resample_poly(raw, 64, 105).astype(np.float32)
            if wave.shape != (256000,):
                raise AssertionError("Unexpected resampled UORED length")
            windows = wave.reshape(20, 12800)
            records.append({"name": path.name, "bearing_id": int(bearing_id), "code": code,
                            "stage": int(stage), "class_id": LABELS.index(code), "wave": windows,
                            **extract(windows)})
            if i % 10 == 0:
                print(f"prepared {i}/60 recordings", flush=True)

        fault_ids = {code: sorted({r["bearing_id"] for r in records if r["code"] == code})
                     for code in LABELS[1:]}
        if any(len(ids) != 5 for ids in fault_ids.values()):
            raise AssertionError(f"Expected five physical bearings per fault family: {fault_ids}")
        all_ids = {r["bearing_id"] for r in records}
        if len(all_ids) != 20 or sum(map(len, fault_ids.values())) != 20:
            raise AssertionError("Fault family physical bearing IDs should be unique and total 20")

        rows, noise_audits = [], []
        for fold in range(5):
            test_ids = {fault_ids[code][fold] for code in LABELS[1:]}
            val_ids = {fault_ids[code][(fold + 1) % 5] for code in LABELS[1:]}
            train_ids = all_ids - test_ids - val_ids
            assert not train_ids & val_ids and not train_ids & test_ids and not val_ids & test_ids
            train_records = [r for r in records if r["bearing_id"] in train_ids]
            val_records = [r for r in records if r["bearing_id"] in val_ids]
            test_records = [r for r in records if r["bearing_id"] in test_ids]
            assert (len(train_records), len(val_records), len(test_records)) == (36, 12, 12)
            assert [sum(r["class_id"] == c for r in test_records) for c in range(5)] == [4, 2, 2, 2, 2]
            train_wave = np.concatenate([r["wave"] for r in train_records])
            train_y = np.concatenate([np.full(20, r["class_id"], dtype=int) for r in train_records])
            train_clean = {frontend: np.concatenate([r[frontend] for r in train_records])
                           for frontend in FRONTENDS}
            pools, pool_receipt = load_noise_pools(noise_dir, fold)
            for repeat in range(REPEATS):
                rng = np.random.default_rng(SEED + 10007 * fold + 1009 * repeat)
                train_pick = rng.choice(len(pools["train"]), size=20, replace=False)
                val_pick = rng.choice(len(pools["validation"]), size=20, replace=False)
                test_pick = rng.choice(len(pools["test"]), size=20, replace=False)
                snr_by_position = rng.permutation(np.r_[np.full(10, -10), np.full(10, -15)])
                src_noise = np.tile(pools["train"][train_pick], (len(train_records), 1))
                src_snr = np.tile(snr_by_position, len(train_records))
                noisy_source, src_measured = mix(train_wave, src_noise, src_snr)
                np.testing.assert_allclose(src_measured, src_snr, atol=1e-6)
                source_aug = extract(noisy_source)

                val_features, test_features = {}, {}
                for condition in SNR_CONDITIONS:
                    if condition == "clean":
                        val_features[condition] = val_records
                        test_features[condition] = test_records
                        continue
                    snr = int(condition.replace("dB", ""))
                    val_wave = np.concatenate([r["wave"] for r in val_records])
                    val_noise = np.tile(pools["validation"][val_pick], (len(val_records), 1))
                    noisy_val, measured = mix(val_wave, val_noise, snr)
                    np.testing.assert_allclose(measured, snr, atol=1e-6)
                    test_wave = np.concatenate([r["wave"] for r in test_records])
                    test_noise = np.tile(pools["test"][test_pick], (len(test_records), 1))
                    noisy_test, measured = mix(test_wave, test_noise, snr)
                    np.testing.assert_allclose(measured, snr, atol=1e-6)
                    val_features[condition] = []
                    test_features[condition] = []
                    val_extracted, test_extracted = extract(noisy_val), extract(noisy_test)
                    for j, record in enumerate(val_records):
                        val_features[condition].append({"class_id": record["class_id"],
                            **{k: val_extracted[k][j*20:(j+1)*20] for k in val_extracted}})
                    for j, record in enumerate(test_records):
                        test_features[condition].append({"class_id": record["class_id"],
                            **{k: test_extracted[k][j*20:(j+1)*20] for k in test_extracted}})

                noise_audits.append({"fold": fold, "repeat": repeat, **pool_receipt,
                                    "requested_source_snr_counts": {
                                        "-10dB": int(np.sum(snr_by_position == -10) * len(train_records)),
                                        "-15dB": int(np.sum(snr_by_position == -15) * len(train_records))}})
                for frontend in FRONTENDS:
                    for training in ("clean_only", "noise_augmented"):
                        scaler = StandardScaler()
                        if training == "clean_only":
                            source_x = train_clean[frontend]
                            scaler.fit(source_x)
                            y_fit = train_y
                        else:
                            source_x = np.concatenate([train_clean[frontend], source_aug[frontend]])
                            scaler.fit(source_x)
                            y_fit = np.r_[train_y, train_y]
                        z_fit = scaler.transform(source_x)
                        for condition in SNR_CONDITIONS:
                            validation = val_features[condition]
                            candidates = []
                            for c in REGULARIZATION:
                                model = fit_model(z_fit, y_fit, c)
                                metric = score_records(validation, model, scaler, frontend)
                                candidates.append((metric["macro_f1"], c))
                            best_score, best_c = sorted(candidates, key=lambda item: (-item[0], item[1]))[0]
                            final_model = fit_model(z_fit, y_fit, best_c)
                            test_metric = score_records(test_features[condition], final_model, scaler, frontend)
                            rows.append({"fold": fold, "repeat": repeat, "frontend": frontend,
                                         "source_training": training, "target_condition": condition,
                                         "selected_C": best_c, "validation_macro_f1": best_score,
                                         **test_metric})
                print(f"fold={fold} repeat={repeat} complete", flush=True)
            del train_wave, train_clean

    assert len(rows) == 5 * REPEATS * len(FRONTENDS) * 2 * len(SNR_CONDITIONS)
    summaries, deltas = aggregate(rows)
    # Recompute record-level metrics from saved confusion matrices before writing summary.
    for row in rows:
        cm = np.asarray(row["confusion_matrix"], dtype=int)
        assert cm.shape == (5, 5) and cm.sum() == 12
        assert cm.sum(axis=1).tolist() == [4, 2, 2, 2, 2]
        actual = np.repeat(np.arange(5), cm.sum(axis=1))
        predicted = np.concatenate([np.repeat(np.arange(5), cm[i]) for i in range(5)])
        value = f1_score(actual, predicted, labels=np.arange(5), average="macro", zero_division=0)
        assert abs(value - row["macro_f1"]) < 1e-12
    summary = {"protocol": protocol, "fold_repeat_metrics": rows,
               "grouped_summary": summaries, "paired_deltas": deltas,
               "noise_pool_audits": noise_audits,
               "runtime_seconds": time.perf_counter() - started}
    dump(out / "summary.json", summary)
    print(f"COMPLETE rows={len(rows)} primary_macro_f1_groups={len(summaries)} "
          f"seconds={summary['runtime_seconds']:.1f}", flush=True)


if __name__ == "__main__":
    main()
