"""Fixed PCEN frontend comparator on the AHU DM grouped noise protocol.

PCEN is an established audio frontend, not a proposed method. This script
changes only the frontend relative to the earlier log-STFT noise stress.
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
from scipy.signal import resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from run_ahu_pam_public_grouped_baseline import (
    CLASS_NAMES, SPEEDS, TYPE_CODES, digest, parse_record, score, weights,
)
from run_railway_matched_nonlinear_probe import load_noise, mix


def features_pcen(wave):
    """Fixed 64-band PCEN followed by per-band time mean and std (128D)."""
    frame = np.hamming(512).astype(np.float32)
    smoothing = 1 - np.exp(-256 / (20000 * 0.4))
    out = []
    for start in range(0, len(wave), 64):
        x = np.asarray(wave[start:start + 64], dtype=np.float32)
        x = x - x.mean(axis=1, keepdims=True)
        frames = np.lib.stride_tricks.sliding_window_view(x, 512, axis=1)[:, ::256, :]
        power = np.abs(rfft(frames * frame, axis=-1, workers=1)) ** 2
        band_power = power[..., 1:].reshape(len(x), frames.shape[1], 64, 4).mean(axis=-1)
        magnitude = np.sqrt(band_power + 1e-12).transpose(0, 2, 1)
        smooth = np.empty_like(magnitude)
        smooth[..., 0] = magnitude[..., 0]
        for t in range(1, magnitude.shape[-1]):
            smooth[..., t] = (1 - smoothing) * smooth[..., t - 1] + smoothing * magnitude[..., t]
        pcen = np.sqrt(magnitude / (1e-6 + smooth) ** 0.98 + 2) - np.sqrt(2)
        assert np.all(np.isfinite(pcen))
        out.append(np.concatenate([pcen.mean(axis=-1), pcen.std(axis=-1)], axis=1))
    return np.concatenate(out).astype(np.float64)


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
                        default=ROOT / "results/ahu_pam_dm_pcen_probe_20261204")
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
        "date": "2026-12-04", "dataset": "AHU PAM-Bearing DM; 30 recordings, 4 class collapse",
        "source": "https://github.com/Lab-of-AMFD/AHU-Parabolic-Acoustic-Mirror-Bearing-Dataset",
        "classes": CLASS_NAMES,
        "folds": "3 held-out fault types x 3 held-out speeds; 13 source recordings, 4 cross-support recordings, 4 test recordings per fold, all disjoint",
        "support": "nearest other speed, 8/class, or same test recording first 8/class; query test windows 10-49 (40/class)",
        "noise": "ESC-50 prepared pools; source/target categories and source hashes disjoint via load_noise; 25.6 kHz clips resampled 25/32 to 20 kHz; 50 unique clips/pool assigned by time position, shared across class recordings",
        "noise_fold": "(3*fault_type_index + speed_index) modulo 5",
        "source_augmentation": "one noisy view per clean source window, -10/-15 dB assigned equally by shuffled time position shared across classes",
        "target_conditions": ["clean", "-10dB", "-15dB"],
        "frontend": "Fixed PCEN on pooled magnitude: alpha=0.98, bias=2, power=0.5, eps=1e-6, time_constant=0.4 s; EMA resets per 0.5 s window; 128D time mean+std",
        "modes": ["pcen_source_aug", "pcen_cross_recording_8_aug"],
        "fit": "source-only class-balanced LR C=1; adapted class-balanced source/target half mass; scaler source-only",
        "selection": "all 9 folds x 3 conditions x 2 PCEN modes reported; no target query used for selection or fitting",
        "limits": "PCEN parameters fixed from established audio frontend, not tuned here; cross-recording support shares physical faulted bearing; healthy bearing independence unknown; background is synthetic",
        "manifest_sha256": digest(manifest_path), "noise_manifest_sha256": digest(noise_manifest_path),
        "script_sha256": digest(Path(__file__)),
        "helper_sha256": digest(ROOT / "scripts/run_ahu_pam_public_grouped_baseline.py"),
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
            clean_feat[record["name"]] = features_pcen(wave[record["name"]])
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
                augmented = features_pcen(mixed_source)
                source_x = np.r_[sx, augmented]
                source_y = np.tile(sy, 2)
                aug_scaler = StandardScaler().fit(source_x)
                zs = aug_scaler.transform(source_x)
                aug_model = fit_model(zs, source_y, weights(source_y, len(source_y)))
                for condition in ["clean", "-10dB", "-15dB"]:
                    if condition == "clean":
                        test_feat, cross_feat = tx, cx
                    else:
                        snr = int(condition.replace("dB", ""))
                        mixed_test, measured = mix(tw, np.tile(val_noise, (len(test), 1)), snr)
                        np.testing.assert_allclose(measured, snr, atol=1e-6)
                        test_feat = features_pcen(mixed_test)
                        mixed_cross, measured = mix(cw, np.tile(val_noise[:8], (len(cross_support), 1)), snr)
                        np.testing.assert_allclose(measured, snr, atol=1e-6)
                        cross_feat = features_pcen(mixed_cross)
                    qy = np.concatenate([ty[i*50+10:(i+1)*50] for i in range(4)])
                    qx = np.concatenate([test_feat[i*50+10:(i+1)*50] for i in range(4)])
                    assert len(qy) == 160
                    zq = aug_scaler.transform(qx)
                    rows.append({"heldout_fault_type": held_type, "heldout_speed": held_speed,
                                 "noise_fold": noise_fold, "condition": condition,
                                 "mode": "pcen_source_aug", **score(qy, aug_model.predict(zq))})
                    zsup = aug_scaler.transform(cross_feat)
                    x, y = np.r_[zs, zsup], np.r_[source_y, cy]
                    w = np.r_[weights(source_y, len(x) / 2), weights(cy, len(x) / 2)]
                    model = fit_model(x, y, w)
                    rows.append({"heldout_fault_type": held_type, "heldout_speed": held_speed,
                                 "noise_fold": noise_fold, "condition": condition,
                                 "mode": "pcen_cross_recording_8_aug", **score(qy, model.predict(zq))})
                print(f"fold {held_type}/{held_speed} complete", flush=True)
    assert len(rows) == 54
    (out / "summary.json").write_text(json.dumps({"protocol": protocol,
        "metrics": rows, "runtime_seconds": time.perf_counter() - started},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"COMPLETE groups={len(rows)} seconds={time.perf_counter()-started:.1f}", flush=True)


if __name__ == "__main__":
    main()
