"""Reassemble a split GitHub Release asset and verify its original SHA256."""

import argparse
import csv
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent


def table(name):
    with (HERE / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", type=Path, required=True, help="Directory with downloaded Release parts")
    parser.add_argument("--source", required=True, help="source_path from release_assets_20261016.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    original = next((r for r in table("release_assets_20261016.csv") if r["source_path"] == args.source), None)
    if original is None:
        raise SystemExit("Source path not found in manifest")
    parts = sorted(
        (r for r in table("release_asset_parts_20261016.csv") if r["source_path"] == args.source),
        key=lambda r: int(r["part_index"]),
    )
    if not parts or len(parts) != int(parts[0]["part_count"]):
        raise SystemExit("Incomplete part manifest")
    if args.output.exists():
        raise SystemExit("Output already exists")
    temporary = args.output.with_name(args.output.name + ".partial")
    if temporary.exists():
        raise SystemExit("Partial output already exists")
    full_hash = hashlib.sha256()
    with temporary.open("wb") as output:
        for part in parts:
            source = args.assets / part["part_name"]
            part_hash = hashlib.sha256()
            size = 0
            with source.open("rb") as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    output.write(block)
                    part_hash.update(block)
                    full_hash.update(block)
                    size += len(block)
            if size != int(part["bytes"]) or part_hash.hexdigest() != part["sha256"]:
                raise SystemExit(f"Part verification failed: {source.name}")
    if temporary.stat().st_size != int(original["bytes"]) or full_hash.hexdigest() != original["sha256"]:
        raise SystemExit("Reassembled file does not match original SHA256")
    temporary.replace(args.output)
    print(f"Verified {args.output} ({original['bytes']} bytes)")


if __name__ == "__main__":
    main()
