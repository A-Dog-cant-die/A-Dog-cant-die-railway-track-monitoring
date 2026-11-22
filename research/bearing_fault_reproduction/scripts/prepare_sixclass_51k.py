#!/usr/bin/env python
"""Prepare a grouped six-class, 51.2 kHz adaptation from the 25.6 kHz archive.

The raw source contains 0.5 s recordings at 25.6 kHz. We retain the six
categories matching the user-confirmed ontology, split by source recording,
resample each recording to 51.2 kHz, then cut it into five non-overlapping
0.1 s windows. All windows from one source recording stay in one split.
"""
import argparse
import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

SOURCE_TO_TARGET = {1: 0, 3: 1, 4: 2, 6: 3, 7: 4, 8: 5}
CLASS_NAMES = [
    "healthy", "inner_race_moderate", "inner_race_severe",
    "outer_race_moderate", "outer_race_severe", "rolling_element_fault",
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source-zip", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20261121)
    a = p.parse_args()
    out = a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with a.source_zip.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)
    source_hash = digest.hexdigest()

    with zipfile.ZipFile(a.source_zip) as zf:
        members = [n for n in zf.namelist() if n.lower().endswith(".txt")]
        grouped = {k: [] for k in SOURCE_TO_TARGET}
        for name in members:
            parts = name.replace("\\", "/").split("/")
            if len(parts) < 3:
                continue
            m = re.match(r"(\d+)_", parts[-2])
            if m and int(m.group(1)) in SOURCE_TO_TARGET:
                grouped[int(m.group(1))].append(name)

        # Split by source file before creating within-file windows.
        rng = np.random.default_rng(a.seed)
        file_splits = {}
        file_counts = {}
        for folder_id, paths in grouped.items():
            paths = sorted(paths)
            order = rng.permutation(len(paths))
            n = len(paths)
            n_train, n_val = int(n * 0.70), int(n * 0.15)
            for rank, idx in enumerate(order):
                split = "train" if rank < n_train else ("validation" if rank < n_train + n_val else "test")
                file_splits[paths[int(idx)]] = split
            file_counts[str(SOURCE_TO_TARGET[folder_id])] = n

        records = []
        for folder_id, paths in grouped.items():
            target = SOURCE_TO_TARGET[folder_id]
            for path in sorted(paths):
                raw = np.loadtxt(io.BytesIO(zf.read(path)), dtype=np.float64)
                if raw.ndim != 2 or raw.shape[1] < 2:
                    raise ValueError(f"Expected time and signal columns in {path}: {raw.shape}")
                signal = raw[:, 1].astype(np.float32)
                if not np.isfinite(signal).all() or float(np.std(signal)) == 0:
                    raise ValueError(f"Nonfinite/constant signal: {path}")
                signal = resample_poly(signal, 2, 1).astype(np.float32)
                if signal.size != 25600:
                    raise ValueError(f"Expected 0.5 s after 2x resampling: {path}, got {signal.size}")
                split = file_splits[path]
                group = path
                for chunk in range(5):
                    s = signal[chunk * 5120:(chunk + 1) * 5120]
                    records.append((s, target, split, group, folder_id, path, chunk))

    n = len(records)
    signals = np.lib.format.open_memmap(out / "signals.npy", mode="w+", dtype=np.float32, shape=(n, 5120))
    labels = np.empty(n, dtype=np.int64)
    split_codes = {"train": 0, "validation": 1, "test": 2}
    splits = np.empty(n, dtype=np.int8)
    manifest_path = out / "signal_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["row", "label", "class_name", "split", "source_group", "source_folder_id", "source_file", "chunk_0based"])
        split_class_counts = Counter()
        for i, (signal, label, split, group, folder_id, source_file, chunk) in enumerate(records):
            signals[i] = signal
            labels[i] = label
            splits[i] = split_codes[split]
            split_class_counts[(split, label)] += 1
            w.writerow([i, label, CLASS_NAMES[label], split, group, folder_id, source_file, chunk])
    signals.flush()
    np.save(out / "labels.npy", labels)
    np.save(out / "split.npy", splits)

    meta = {
        "status": "prepared",
        "source_archive_sha256": source_hash,
        "source_sample_rate_hz": 25600,
        "model_sample_rate_hz": 51200,
        "source_recording_duration_s": 0.5,
        "window_duration_s": 0.1,
        "windows_per_source_recording": 5,
        "resampling": "scipy.signal.resample_poly(up=2, down=1), applied to each full recording before windowing",
        "group_split": "source recording; per class 70/15/15; seed recorded below",
        "seed": a.seed,
        "source_folder_to_target_label": SOURCE_TO_TARGET,
        "class_names": CLASS_NAMES,
        "selected_source_recordings_per_class": file_counts,
        "n_windows": n,
        "split_codes": split_codes,
        "split_class_window_counts": {f"{s}:{c}": v for (s, c), v in sorted(split_class_counts.items())},
        "limitations": [
            "This is a six-class method adaptation, not an exact source-data reproduction: the source archive is 25.6 kHz, not the paper's 51.2 kHz dataset.",
            "The source recordings are 0.5 s and are resampled to 51.2 kHz before being cut into five 0.1 s windows.",
            "Mild inner- and outer-race faults are excluded to match the user-confirmed six-class label ontology.",
        ],
    }
    (out / "DATA_READY.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
