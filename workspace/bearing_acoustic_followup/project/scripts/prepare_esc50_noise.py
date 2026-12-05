#!/usr/bin/env python3
"""Rebuild source-disjoint ESC-50 noise pools from authorized ``*.mat`` audio.

The input tree must contain the original ESC-50-style filenames
``fold-source_id-variant-class.mat`` and an ``audio`` array sampled at 44.1 kHz.
No raw sounds are shipped in this repository. This script writes only to the
requested output directory. ``--verify-existing`` reads it without changes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

SEED = 20261101
CROP_SAMPLES = 22050
OUTPUT_SAMPLES = 12800
POOLS = ("train", "validation", "test")
FIELDS = ("relative_path", "filename", "source_id", "esc50_class", "pool",
          "source_samples", "source_rms", "status", "crop_start_44100hz",
          "crop_samples_44100hz", "noise_index", "crop_rms", "source_audio_sha256")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--verify-existing", action="store_true")
    args = parser.parse_args()
    source_dir = args.source_dir.resolve()
    out_dir = args.out_dir.resolve()
    paths = sorted(source_dir.rglob("*.mat"), key=lambda p: (p.name, str(p.parent)))
    if not paths:
        raise FileNotFoundError(f"No .mat sounds found under {source_dir}")
    groups: dict[str, list[tuple[Path, int]]] = defaultdict(list)
    for path in paths:
        fields = path.stem.split("-")
        if len(fields) != 4 or not fields[1].isdigit() or not fields[3].isdigit():
            raise ValueError(f"Unexpected ESC-50 filename: {path.name}")
        groups[fields[1]].append((path, int(fields[3])))
    strata: dict[int, list[str]] = defaultdict(list)
    for source_id, entries in groups.items():
        strata[min(category for _, category in entries)].append(source_id)
    rng = np.random.default_rng(SEED)
    source_pool: dict[str, str] = {}
    for category in sorted(strata):
        ids = sorted(strata[category])
        ids = [ids[i] for i in rng.permutation(len(ids))]
        n_train = round(0.6 * len(ids))
        n_val = round(0.2 * len(ids))
        for index, source_id in enumerate(ids):
            source_pool[source_id] = (
                "train" if index < n_train else
                "validation" if index < n_train + n_val else "test"
            )

    if args.verify_existing:
        old_rows = {}
        with (out_dir / "noise_manifest.csv").open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                if row["filename"] in old_rows:
                    raise ValueError(f"Duplicate filename in manifest: {row['filename']}")
                old_rows[row["filename"]] = row
        old_arrays = {pool: np.load(out_dir / f"noise_{'val' if pool == 'validation' else pool}.npy", mmap_mode="r")
                      for pool in POOLS}
        if set(old_rows) != {p.name for p in paths}:
            raise AssertionError("Source filenames and existing manifest differ")
    else:
        names = ["noise_train.npy", "noise_val.npy", "noise_test.npy", "noise_manifest.csv"]
        if any((out_dir / name).exists() for name in names):
            raise FileExistsError("Output files already exist; use --verify-existing or a new directory")
        out_dir.mkdir(parents=True, exist_ok=True)

    generated: dict[str, list[np.ndarray]] = {pool: [] for pool in POOLS}
    rows: list[dict] = []
    max_diff = {pool: 0.0 for pool in POOLS}
    included_count = Counter()
    for number, path in enumerate(paths, 1):
        fields = path.stem.split("-")
        source_id, category = fields[1], int(fields[3])
        pool = source_pool[source_id]
        audio = np.asarray(loadmat(path, variable_names=["audio"])["audio"], dtype=np.float32).reshape(-1)
        rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))) if len(audio) else 0.0
        row = dict(relative_path=path.relative_to(source_dir).as_posix(), filename=path.name,
                   source_id=source_id, esc50_class=category, pool=pool,
                   source_samples=len(audio), source_rms=rms, status="",
                   crop_start_44100hz="", crop_samples_44100hz="", noise_index="",
                   crop_rms="", source_audio_sha256=hashlib.sha256(audio.tobytes()).hexdigest())
        if len(audio) < CROP_SAMPLES or not np.isfinite(audio).all() or rms <= 1e-10:
            row["status"] = "excluded_short_nonfinite_or_zero"
        else:
            max_start = len(audio) - CROP_SAMPLES
            for _ in range(32):
                start = int(rng.integers(0, max_start + 1))
                crop = audio[start:start + CROP_SAMPLES]
                if float(np.sqrt(np.mean(crop.astype(np.float64) ** 2))) > 1e-10:
                    break
            else:
                peak = int(np.argmax(np.abs(audio)))
                start = max(0, min(max_start, peak - CROP_SAMPLES // 2))
                crop = audio[start:start + CROP_SAMPLES]
            resampled = resample_poly(crop, 256, 441).astype(np.float32)
            if resampled.shape != (OUTPUT_SAMPLES,):
                raise ValueError(f"Unexpected resampled shape for {path.name}: {resampled.shape}")
            resampled -= resampled.mean(dtype=np.float64)
            crop_rms = float(np.sqrt(np.mean(resampled.astype(np.float64) ** 2)))
            if crop_rms <= 1e-10:
                row["status"] = "excluded_zero_after_resampling"
            else:
                index = included_count[pool]
                included_count[pool] += 1
                row.update(status="included", crop_start_44100hz=start,
                           crop_samples_44100hz=CROP_SAMPLES, noise_index=index,
                           crop_rms=crop_rms)
                if args.verify_existing:
                    old = old_rows[path.name]
                    for key in ("source_id", "esc50_class", "pool", "status",
                                "crop_start_44100hz", "crop_samples_44100hz",
                                "noise_index", "source_audio_sha256"):
                        if str(row[key]) != str(old[key]):
                            raise AssertionError(f"{path.name}: {key} differs: {row[key]} != {old[key]}")
                    reference = old_arrays[pool][index]
                    diff = float(np.max(np.abs(resampled - reference)))
                    max_diff[pool] = max(max_diff[pool], diff)
                    np.testing.assert_allclose(resampled, reference, rtol=0, atol=1e-6)
                else:
                    generated[pool].append(resampled)
        if args.verify_existing and row["status"] != "included":
            if row["status"] != old_rows[path.name]["status"]:
                raise AssertionError(f"{path.name}: exclusion status differs")
        rows.append(row)
        if number % 500 == 0:
            print(f"processed {number}/{len(paths)}", flush=True)

    if args.verify_existing:
        for pool in POOLS:
            if included_count[pool] != len(old_arrays[pool]):
                raise AssertionError(f"{pool}: count mismatch")
        print(f"VERIFIED {len(paths)} files; included {dict(included_count)}; max_abs_diff={max_diff}")
    else:
        for pool in POOLS:
            filename = f"noise_{'val' if pool == 'validation' else pool}.npy"
            np.save(out_dir / filename, np.asarray(generated[pool], dtype=np.float32))
        with (out_dir / "noise_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        (out_dir / "noise_qc.json").write_text(json.dumps({
            "seed": SEED, "source_file_count": len(paths), "source_id_count": len(groups),
            "included_counts": dict(included_count),
            "resample": "scipy.signal.resample_poly 256/441; subtract float64 mean",
            "noise_sample_rate_hz": 25600, "clip_samples": OUTPUT_SAMPLES,
        }, indent=2), encoding="utf-8")
        print(f"WROTE {len(paths)} files; included {dict(included_count)}")


if __name__ == "__main__":
    main()
