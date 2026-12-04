"""Verify every release asset against the committed SHA256 manifests."""

import csv
import math
from collections import defaultdict

import requests

import upload_existing_zips as common
from upload_large_zip_parts import PART_MANIFEST, PART_SIZE


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main():
    client = requests.Session()
    client.headers.update({
        "Authorization": "Bearer " + common.credential(),
        "Accept": "application/vnd.github+json",
        "User-Agent": "railway-experiment-history",
    })
    releases = common.api(client, "GET", "/releases?per_page=100")
    release = next((r for r in releases if r["tag_name"] == common.TAG), None)
    if not release or release["draft"]:
        raise RuntimeError("Release is missing or still a draft")
    assets = {a["name"]: a for a in common.api(client, "GET", f"/releases/{release['id']}/assets?per_page=100")}
    originals = read_csv(common.MANIFEST)
    parts = read_csv(PART_MANIFEST)
    by_source = defaultdict(list)
    for row in parts:
        by_source[row["source_path"]].append(row)
        asset = assets.get(row["part_name"])
        if not asset or asset["state"] != "uploaded":
            raise RuntimeError(f"Missing remote part: {row['part_name']}")
        if asset["size"] != int(row["bytes"]) or asset.get("digest") != "sha256:" + row["sha256"]:
            raise RuntimeError(f"Remote part mismatch: {row['part_name']}")
    for row in originals:
        if row["remote_digest"] != "sha256:" + row["sha256"]:
            raise RuntimeError(f"Incomplete original manifest: {row['source_path']}")
        if int(row["bytes"]) <= common.DIRECT_UPLOAD_LIMIT:
            asset = assets.get(row["asset_name"])
            if not asset or asset["state"] != "uploaded":
                raise RuntimeError(f"Missing remote asset: {row['asset_name']}")
            if asset["size"] != int(row["bytes"]) or asset.get("digest") != row["remote_digest"]:
                raise RuntimeError(f"Remote asset mismatch: {row['asset_name']}")
        else:
            selected = sorted(by_source[row["source_path"]], key=lambda r: int(r["part_index"]))
            expected_count = math.ceil(int(row["bytes"]) / PART_SIZE)
            if len(selected) != expected_count or sum(int(x["bytes"]) for x in selected) != int(row["bytes"]):
                raise RuntimeError(f"Part coverage mismatch: {row['source_path']}")
            if [int(x["part_index"]) for x in selected] != list(range(1, expected_count + 1)):
                raise RuntimeError(f"Part order mismatch: {row['source_path']}")
    print(f"Verified release {release['html_url']}: {len(originals)} original files, {len(parts)} parts, {len(assets)} assets")


if __name__ == "__main__":
    main()
