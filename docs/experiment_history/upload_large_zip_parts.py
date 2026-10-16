"""Upload large existing ZIPs as verified byte ranges to the same release."""

import csv
import hashlib
import math
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

import upload_existing_zips as common

PART_SIZE = 48 * 1024 * 1024
PART_MANIFEST = Path(__file__).with_name("release_asset_parts_20261016.csv")
PART_FIELDS = [
    "source_path", "part_name", "part_index", "part_count", "offset",
    "bytes", "sha256", "remote_asset_id", "remote_digest",
]


def session(token):
    client = requests.Session()
    client.headers.update({
        "Authorization": "Bearer " + token,
        "Accept": "application/vnd.github+json",
        "User-Agent": "railway-experiment-history",
        "X-GitHub-Api-Version": "2022-11-28",
    })
    return client


def upload_part(job, token, upload_url, release_id, prior_assets):
    source, original_name, index, count = job
    offset = index * PART_SIZE
    length = min(PART_SIZE, source.stat().st_size - offset)
    name = f"{original_name}.part{index + 1:03d}-of-{count:03d}"
    with tempfile.TemporaryDirectory(prefix="release_part_", dir=common.ROOT) as tmp:
        part = Path(tmp) / "part.bin"
        h = hashlib.sha256()
        with source.open("rb") as original, part.open("wb") as output:
            original.seek(offset)
            remaining = length
            while remaining:
                block = original.read(min(8 * 1024 * 1024, remaining))
                if not block:
                    raise RuntimeError(f"Premature EOF in {source}")
                output.write(block)
                h.update(block)
                remaining -= len(block)
        expected = "sha256:" + h.hexdigest()
        client = session(token)
        existing = prior_assets.get(name)
        for attempt in range(3):
            if existing and existing.get("size") == length and existing.get("digest") == expected:
                break
            if existing:
                common.api(client, "DELETE", f"/releases/assets/{existing['id']}")
                existing = None
            try:
                with part.open("rb") as stream:
                    response = client.post(
                        upload_url,
                        params={"name": name},
                        data=stream,
                        headers={"Content-Type": "application/octet-stream", "Content-Length": str(length)},
                        timeout=(30, 900),
                    )
                if response.status_code != 201:
                    raise RuntimeError(f"Part {name}: HTTP {response.status_code} {response.text[:250]}")
                existing = response.json()
                if existing.get("size") != length or existing.get("digest") != expected:
                    raise RuntimeError(f"Remote part verification failed: {name}")
                break
            except (requests.RequestException, RuntimeError):
                if attempt == 2:
                    raise
                time.sleep(2 * (attempt + 1))
                asset_list = common.api(client, "GET", f"/releases/{release_id}/assets?per_page=100")
                existing = next((a for a in asset_list if a["name"] == name), None)
        return {
            "source_path": str(source.relative_to(common.ROOT)).replace("\\", "/"),
            "part_name": name,
            "part_index": index + 1,
            "part_count": count,
            "offset": offset,
            "bytes": length,
            "sha256": h.hexdigest(),
            "remote_asset_id": existing["id"],
            "remote_digest": existing["digest"],
        }


def write_part_manifest(rows):
    with PART_MANIFEST.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=PART_FIELDS)
        writer.writeheader()
        writer.writerows(sorted(rows.values(), key=lambda r: (r["source_path"], int(r["part_index"]))))


def main():
    with common.MANIFEST.open(newline="", encoding="utf-8") as stream:
        originals = list(csv.DictReader(stream))
    large = [r for r in originals if int(r["bytes"]) > common.DIRECT_UPLOAD_LIMIT]
    if not large:
        raise RuntimeError("No large assets in manifest")
    token = common.credential()
    client = session(token)
    releases = common.api(client, "GET", "/releases?per_page=100")
    release = next((r for r in releases if r["tag_name"] == common.TAG), None)
    if not release or not release["draft"]:
        raise RuntimeError("Expected draft release")
    release_id = release["id"]
    upload_url = release["upload_url"].split("{", 1)[0]
    assets = {a["name"]: a for a in common.api(client, "GET", f"/releases/{release_id}/assets?per_page=100")}
    for row in large:
        stale = assets.get(row["asset_name"])
        if stale:
            common.api(client, "DELETE", f"/releases/assets/{stale['id']}")
            print("removed incomplete whole-file asset " + row["asset_name"], flush=True)
    jobs = []
    for row in large:
        source = common.ROOT / row["source_path"]
        if common.digest(source) != row["sha256"]:
            raise RuntimeError(f"Source hash changed: {source}")
        count = math.ceil(source.stat().st_size / PART_SIZE)
        jobs.extend((source, row["asset_name"], i, count) for i in range(count))
    print(f"large_assets={len(large)} parts={len(jobs)}", flush=True)
    done = {}
    if PART_MANIFEST.exists():
        with PART_MANIFEST.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                done[row["part_name"]] = row
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(upload_part, job, token, upload_url, release_id, assets) for job in jobs]
        for completed, future in enumerate(as_completed(futures), 1):
            record = future.result()
            done[record["part_name"]] = record
            write_part_manifest(done)
            print(f"[{completed}/{len(jobs)}] verified {record['part_name']}", flush=True)

    for row in large:
        matches = [r for r in done.values() if r["source_path"] == row["source_path"]]
        matches.sort(key=lambda r: int(r["part_index"]))
        expected_count = math.ceil(int(row["bytes"]) / PART_SIZE)
        if len(matches) != expected_count or sum(int(r["bytes"]) for r in matches) != int(row["bytes"]):
            raise RuntimeError(f"Part coverage mismatch: {row['source_path']}")
        if any(r["remote_digest"] != "sha256:" + r["sha256"] for r in matches):
            raise RuntimeError(f"Remote part digest mismatch: {row['source_path']}")
        row["remote_asset_id"] = ";".join(str(r["remote_asset_id"]) for r in matches)
        row["remote_digest"] = "sha256:" + row["sha256"]
    if any(r["remote_digest"] != "sha256:" + r["sha256"] for r in originals):
        raise RuntimeError("One or more small release assets are still unverified")
    with common.MANIFEST.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(originals[0]))
        writer.writeheader()
        writer.writerows(originals)
    release = common.api(client, "PATCH", f"/releases/{release_id}", json={"draft": False})
    print("published=" + release["html_url"], flush=True)


if __name__ == "__main__":
    main()
