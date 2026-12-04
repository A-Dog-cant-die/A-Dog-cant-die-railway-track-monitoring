"""Download and validate AHU PAM-Bearing direct-microphone .mat recordings.

Official dataset: https://github.com/Lab-of-AMFD/AHU-Parabolic-Acoustic-Mirror-Bearing-Dataset
Only the 30 DM recordings are downloaded. Raw audio remains outside Git.
Requires: gdown, scipy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import gdown
from scipy.io import loadmat, whosmat

FOLDER_URL = "https://drive.google.com/drive/folders/1Ul3F-i-szqncYjdr7SBZS-g7-fdw6eT0"
ROOT = Path(__file__).resolve().parents[1]


def check_mat(path: Path) -> dict:
    shapes = {name: tuple(shape) for name, shape, _ in whosmat(str(path))}
    assert shapes.get("Datas") == (500000, 1), (path.name, shapes)
    assert shapes.get("fs") == (1, 1), (path.name, shapes)
    fs = int(loadmat(str(path), variable_names=["fs"])["fs"].item())
    assert fs == 20000, (path.name, fs)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"filename": path.name, "bytes": path.stat().st_size,
            "sha256": digest.hexdigest(), "samples": 500000, "sample_rate": fs}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "data/public/ahu_pam_dm")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    entries = gdown.download_folder(url=FOLDER_URL, skip_download=True,
                                    use_cookies=False, quiet=True)
    assert entries is not None
    dm = [entry for entry in entries
          if entry.path.replace("\\", "/").startswith("Raw data/DM/")
          and entry.path.lower().endswith(".mat")]
    assert len(dm) == 30, f"Expected 30 direct-microphone files; found {len(dm)}"
    assert len({Path(e.path).name for e in dm}) == 30
    rows, failures = [], []
    for index, entry in enumerate(sorted(dm, key=lambda e: e.path), 1):
        target = output / Path(entry.path).name
        record = None
        if target.exists():
            try:
                record = check_mat(target)
            except Exception:
                record = None
        if record is None:
            tmp = target.with_name(target.name + ".download")
            for attempt in range(1, 4):
                try:
                    got = gdown.download(id=entry.id, output=str(tmp),
                                          quiet=True, use_cookies=False)
                    assert got is not None and tmp.exists()
                    record = check_mat(tmp)
                    os.replace(tmp, target)
                    record["filename"] = target.name
                    break
                except Exception as exc:
                    if attempt == 3:
                        failures.append({"filename": target.name, "error": str(exc)})
                    else:
                        time.sleep(attempt)
        if record is not None:
            record["source_path"] = entry.path.replace("\\", "/")
            record["source_id"] = entry.id
            rows.append(record)
        print(f"{index}/30 {target.name}: {'OK' if record else 'FAILED'}", flush=True)
    manifest = {"source": FOLDER_URL, "subset": "DM only", "files": rows,
                "failures": failures}
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Validated {len(rows)}/30 files; failures={len(failures)}", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
