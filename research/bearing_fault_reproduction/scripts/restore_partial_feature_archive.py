#!/usr/bin/env python
"""Restore completed rows from a compact, lossless partial-feature archive."""
import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np


def read_npy_header(stream):
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        return np.lib.format.read_array_header_1_0(stream)
    if version == (2, 0):
        return np.lib.format.read_array_header_2_0(stream)
    raise ValueError(f"Unsupported NPY header version: {version}")


def restore(archive_path: Path, out_dir: Path, force: bool) -> None:
    with zipfile.ZipFile(archive_path, "r") as archive:
        manifest = json.loads(archive.read("archive_manifest.json"))
        if manifest.get("format_version") != 1:
            raise ValueError("Unsupported partial-feature archive format")
        out_dir.mkdir(parents=True, exist_ok=True)

        for shard in manifest["shards"]:
            name = shard["name"]
            rows = int(shard["rows"])
            feature_shape = tuple(shard["feature_shape"])
            dtype = np.dtype(shard["dtype"])
            indices_name = f"{name}.completed_indices.npy"
            done_name = f"{name}.done.npy"
            features_name = f"{name}.completed_features.npy"
            out_path = out_dir / f"{name}.npy"
            done_path = out_dir / f"{name}.done.npy"
            if not force and (out_path.exists() or done_path.exists()):
                raise FileExistsError(
                    f"{out_path.name} or {done_path.name} exists; pass --force to overwrite"
                )

            indices = np.load(io.BytesIO(archive.read(indices_name)), allow_pickle=False)
            done = np.load(io.BytesIO(archive.read(done_name)), allow_pickle=False)
            if done.shape != (rows,) or not np.array_equal(np.flatnonzero(done), indices):
                raise ValueError(f"Done bitmap and completed indices disagree for {name}")

            target = np.lib.format.open_memmap(
                out_path, mode="w+", dtype=dtype, shape=(rows, *feature_shape)
            )
            target[:] = 0
            row_bytes = int(np.prod(feature_shape)) * dtype.itemsize
            actual_hash = hashlib.sha256()
            with archive.open(features_name, "r") as src:
                shape, fortran_order, stored_dtype = read_npy_header(src)
                if shape != (len(indices), *feature_shape) or fortran_order:
                    raise ValueError(f"Unexpected compact feature shape for {name}: {shape}")
                if stored_dtype != dtype:
                    raise ValueError(f"Unexpected compact feature dtype for {name}: {stored_dtype}")
                for compact_row, original_row in enumerate(indices):
                    block = src.read(row_bytes)
                    if len(block) != row_bytes:
                        raise EOFError(f"Truncated feature row {compact_row} in {features_name}")
                    actual_hash.update(block)
                    target[int(original_row)] = np.frombuffer(block, dtype=dtype).reshape(feature_shape)
                if src.read(1):
                    raise ValueError(f"Unexpected trailing bytes in {features_name}")

            if actual_hash.hexdigest() != shard["completed_features_sha256"]:
                target._mmap.close()
                raise ValueError(f"Feature checksum mismatch for {name}")
            target.flush()
            target._mmap.close()
            np.save(done_path, done.astype(np.uint8), allow_pickle=False)
            print(f"Restored {name}: {len(indices)}/{rows} completed rows", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="compact partial-feature ZIP")
    parser.add_argument("--out-dir", type=Path, required=True, help="destination run directory")
    parser.add_argument("--force", action="store_true", help="overwrite existing shard and bitmap files")
    args = parser.parse_args()
    restore(args.archive, args.out_dir, args.force)


if __name__ == "__main__":
    main()
