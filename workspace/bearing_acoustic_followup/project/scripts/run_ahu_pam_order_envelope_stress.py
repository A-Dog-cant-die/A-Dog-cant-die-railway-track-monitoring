"""AHU grouped noise stress with speed-normalized envelope modulation.

Source/test bearing recordings and speed are grouped as in the public clean
pilot. Noise snippets are shared by time position across classes to avoid
making the background a class cue. Same-recording support is a diagnostic
upper bound; cross-recording support still shares faulted bearing identity.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.fft import rfft
from scipy.io import loadmat
from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from run_ahu_pam_public_grouped_baseline import (
    CLASS_NAMES, SPEEDS, TYPE_CODES, digest, features as log_features, parse_record, score, weights,
)
from run_railway_matched_nonlinear_probe import load_noise, mix

BANDS_HZ = ((1000, 3000), (3000, 6000), (6000, 9000))
FILTERS = [butter(4, band, btype="bandpass", fs=20000, output="sos") for band in BANDS_HZ]
ORDER_CENTERS = np.arange(0.5, 32.5, 0.5)
FREQUENCIES_HZ = np.arange(5001) * 2.0


def features(wave, speeds):
    """Matched log-STFT plus 192D envelope power on 0.5-32 shaft orders."""
    wave = np.asarray(wave, dtype=np.float32)
    assert wave.ndim == 2 and wave.shape[1] == 10000
    speeds = np.broadcast_to(np.asarray(speeds), (len(wave),))
    assert np.all(np.isin(speeds, SPEEDS))
    centered = wave - wave.mean(axis=1, keepdims=True)
    taper = np.hamming(10000).astype(np.float32)
    blocks = []
    for sos in FILTERS:
        carrier = sosfiltfilt(sos, centered, axis=1)
        amplitude = np.abs(hilbert(carrier, axis=1))
        modulation = amplitude / (amplitude.mean(axis=1, keepdims=True) + 1e-8) - 1
        spectrum = np.abs(rfft(modulation * taper, axis=1, workers=1)) ** 2
        order_power = np.asarray([
            np.interp(ORDER_CENTERS * speed / 60.0, FREQUENCIES_HZ, sample)
            for speed, sample in zip(speeds, spectrum)
        ])
        blocks.append(np.log(order_power + 1e-8))
    return np.concatenate([log_features(wave), *blocks], axis=1).astype(np.float64)


def fit_model(x, y, sample_weight):
    model = LogisticRegression(C=1, max_iter=3000, tol=1e-4,
                               solver="lbfgs", random_state=20261204)
    model.fit(x, y, sample_weight=sample_weight)
    assert model.n_iter_.max() < 3000
    return model


def batch(records, wave, feat, positions):
    x = np.concatenate([feat[r["name"]][positions] for r in records])
    raw = np.concatenate([wave[r["name"]][positions] for r in records])
    labels = np.concatenate([np.full(len(positions), r["class_id"]) for r in records])
    return x, raw, labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data/public/ahu_pam_dm")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/ahu_pam_dm_order_envelope_stress_20261205")
    args = parser.parse_args()
    started = time.perf_counter()
    data, out = args.data.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = data / "manifest.json"
    noise_manifest_path = ROOT / "data/noise_manifest.csv"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["files"]) == 30 and not manifest["failures"]
    assert noise_manifest_path.exists()
    records = []
    for item in manifest["files"]:
        path = data / item["filename"]
        assert path.exists() and digest(path) == item["sha256"]
        records.append({"name": path.name, "path": path, **parse_record(path.name)})
    protocol = {
        "date": "2026-12-05", "dataset": "AHU PAM-Bearing DM; 30 recordings, 4 class collapse",
        "source": "https://github.com/Lab-of-AMFD/AHU-Parabolic-Acoustic-Mirror-Bearing-Dataset",
        "classes": CLASS_NAMES,
        "folds": "3 held-out fault types x 3 held-out speeds; 13 source recordings, 4 cross-support recordings, 4 test recordings per fold, all disjoint",
        "support": "nearest other speed, 8/class, or same test recording first 8/class; query test windows 10-49 (40/class)",
        "noise": "ESC-50 prepared pools; source/target categories and source hashes disjoint via load_noise; 25.6 kHz clips resampled 25/32 to 20 kHz; 50 unique clips/pool assigned by time position, shared across class recordings",
        "noise_fold": "(3*fault_type_index + speed_index) modulo 5",
        "source_augmentation": "one noisy view per clean source window, -10/-15 dB assigned equally by shuffled time position shared across classes",
        "frontend": "Unchanged 128D log-STFT mean+std plus 192D speed-normalized envelope modulation; 1-3/3-6/6-9 kHz carriers; 0.5-32 shaft orders at 0.5-order spacing from filename speed; per-window envelope-mean normalization",
        "target_conditions": ["clean", "-10dB", "-15dB"],
        "modes": ["source_clean", "source_aug", "cross_recording_8_aug", "same_recording_8_aug"],
        "fit": "source-only class-balanced LR C=1; adapted class-balanced source/target half mass; scaler source-only",
        "selection": "all 9 folds x 3 conditions x 4 modes reported; no target query used for selection or fitting",
        "limits": "same-recording support can exploit recording identity; cross-recording support shares physical faulted bearing; healthy bearing independence unknown; background is synthetic",
        "manifest_sha256": digest(manifest_path), "noise_manifest_sha256": digest(noise_manifest_path),
        "script_sha256": digest(Path(__file__)),
        "frontend_sha256": digest(ROOT / "scripts/run_ahu_pam_public_grouped_baseline.py"),
        "noise_loader_sha256": digest(ROOT / "scripts/run_railway_matched_nonlinear_probe.py"),
    }
    protocol_path = out / "protocol.json"
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text(encoding="utf-8")) == protocol
    protocol_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    if (out / "summary.json").exists():
        print("Already complete; retained.", flush=True)
        return
    (out / "script_snapshot.py").write_bytes(Path(__file__).read_bytes())
    wave, clean_feat = {}, {}
    with threadpool_limits(limits=2):
        for record in records:
            mat = loadmat(str(record["path"]), variable_names=["Datas", "fs"])
            assert int(mat["fs"].item()) == 20000
            raw = np.asarray(mat["Datas"], dtype=np.float32).reshape(-1)
            assert raw.shape == (500000,) and np.all(np.isfinite(raw))
            wave[record["name"]] = raw.reshape(50, 10000)
            clean_feat[record["name"]] = features(wave[record["name"]], record["speed"])
        rows = []
        for type_index, held_type in enumerate(TYPE_CODES):
            for speed_index, held_speed in enumerate(SPEEDS):
                fold = type_index * 3 + speed_index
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
                sx, sw, sy = batch(source, wave, clean_feat, np.arange(50))
                tx, tw, ty = batch(test, wave, clean_feat, np.arange(50))
                cx, cw, cy = batch(cross_support, wave, clean_feat, np.arange(8))
                assert len(sx) == 650 and len(tx) == 200 and len(cx) == 32
                noise_fold = fold % 5
                pools, receipt = load_noise(noise_fold)
                assert not set(receipt["train"]["classes"]) & set(receipt["val"]["classes"])
                rng = np.random.default_rng(20261204 + 1009 * fold)
                train_pick = rng.choice(len(pools["train"]), size=50, replace=False)
                val_pick = rng.choice(len(pools["val"]), size=50, replace=False)
                train_noise = resample_poly(pools["train"][train_pick], 25, 32, axis=1)
                val_noise = resample_poly(pools["val"][val_pick], 25, 32, axis=1)
                assert train_noise.shape == val_noise.shape == (50, 10000)
                snr_position = rng.permutation(np.tile([-10, -15], 25))
                mixed_source, measured = mix(sw, np.tile(train_noise, (len(source), 1)),
                                             np.tile(snr_position, len(source)))
                np.testing.assert_allclose(measured, np.tile(snr_position, len(source)), atol=1e-6)
                augmented = features(mixed_source, np.repeat([r["speed"] for r in source], 50))
                source_x = np.r_[sx, augmented]
                source_y = np.tile(sy, 2)
                clean_scaler = StandardScaler().fit(sx)
                aug_scaler = StandardScaler().fit(source_x)
                clean_model = fit_model(clean_scaler.transform(sx), sy, weights(sy, len(sy)))
                zs = aug_scaler.transform(source_x)
                aug_model = fit_model(zs, source_y, weights(source_y, len(source_y)))
                for condition in ["clean", "-10dB", "-15dB"]:
                    if condition == "clean":
                        test_feat, cross_feat = tx, cx
                    else:
                        snr = int(condition.replace("dB", ""))
                        mixed_test, measured = mix(tw, np.tile(val_noise, (len(test), 1)), snr)
                        np.testing.assert_allclose(measured, snr, atol=1e-6)
                        test_feat = features(mixed_test, np.repeat([r["speed"] for r in test], 50))
                        mixed_cross, measured = mix(cw, np.tile(val_noise[:8], (len(cross_support), 1)), snr)
                        np.testing.assert_allclose(measured, snr, atol=1e-6)
                        cross_feat = features(mixed_cross, np.repeat([r["speed"] for r in cross_support], 8))
                    qy = np.concatenate([ty[i*50+10:(i+1)*50] for i in range(4)])
                    qx = np.concatenate([test_feat[i*50+10:(i+1)*50] for i in range(4)])
                    same_x = np.concatenate([test_feat[i*50:i*50+8] for i in range(4)])
                    same_y = np.concatenate([ty[i*50:i*50+8] for i in range(4)])
                    assert len(qy) == 160 and len(same_y) == 32
                    for mode, model, scaler in [
                        ("source_clean", clean_model, clean_scaler),
                        ("source_aug", aug_model, aug_scaler),
                    ]:
                        rows.append({"heldout_fault_type": held_type, "heldout_speed": held_speed,
                                     "noise_fold": noise_fold, "condition": condition,
                                     "mode": mode, **score(qy, model.predict(scaler.transform(qx)))})
                    zq = aug_scaler.transform(qx)
                    for mode, ux, uy in [
                        ("cross_recording_8_aug", cross_feat, cy),
                        ("same_recording_8_aug", same_x, same_y),
                    ]:
                        zsup = aug_scaler.transform(ux)
                        x, y = np.r_[zs, zsup], np.r_[source_y, uy]
                        w = np.r_[weights(source_y, len(x) / 2), weights(uy, len(x) / 2)]
                        model = fit_model(x, y, w)
                        rows.append({"heldout_fault_type": held_type, "heldout_speed": held_speed,
                                     "noise_fold": noise_fold, "condition": condition,
                                     "mode": mode, **score(qy, model.predict(zq))})
                print(f"fold {held_type}/{held_speed} complete", flush=True)
    assert len(rows) == 108
    (out / "summary.json").write_text(json.dumps({"protocol": protocol,
        "metrics": rows, "runtime_seconds": time.perf_counter() - started},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"COMPLETE groups={len(rows)} seconds={time.perf_counter()-started:.1f}", flush=True)


if __name__ == "__main__":
    main()
