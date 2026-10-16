"""Upload existing railway delivery ZIPs to a GitHub release.

No new local archives are created. Credentials are read from Git Credential
Manager in memory and are never printed or written to disk.
"""

import csv
import hashlib
import subprocess
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
REPO = "A-Dog-cant-die/A-Dog-cant-die-railway-track-monitoring"
TAG = "rail-experiment-history-20261016"
API = f"https://api.github.com/repos/{REPO}"
MANIFEST = Path(__file__).with_name("release_assets_20261016.csv")
DIRECT_UPLOAD_LIMIT = 100_000_000


def credential():
    result = subprocess.run(
        ["git", "credential", "fill"],
        input="protocol=https\nhost=github.com\n\n",
        text=True,
        capture_output=True,
        check=True,
    )
    fields = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    if not fields.get("password"):
        raise RuntimeError("No GitHub credential available")
    return fields["password"]


def candidates():
    items = list(ROOT.glob("*.zip"))
    for base in [
        ROOT / "workspace" / "region5" / "experiments",
        ROOT / "workspace" / "region5" / "paper",
    ]:
        items.extend(base.rglob("*.zip"))
    return sorted({p.resolve() for p in items if p.is_file()})


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def asset_name(path):
    rel = path.relative_to(ROOT)
    return path.name if len(rel.parts) == 1 else "__".join(rel.parts)


def api(session, method, path, **kwargs):
    for attempt in range(5):
        try:
            response = session.request(method, API + path, timeout=(30, 1800), **kwargs)
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))
            continue
        if response.status_code in (429, 502, 503, 504) and attempt < 4:
            time.sleep(2 * (attempt + 1))
            continue
        if response.status_code >= 400:
            raise RuntimeError(f"GitHub {method} {path}: {response.status_code} {response.text[:350]}")
        return response.json() if response.content else {}
    raise RuntimeError("GitHub API retry exhausted")


def main():
    paths = candidates()
    names = [asset_name(p) for p in paths]
    if len(names) != len(set(names)):
        raise RuntimeError("Asset names collide")
    records = [
        {
            "source_path": str(p.relative_to(ROOT)).replace("\\", "/"),
            "asset_name": asset_name(p),
            "bytes": p.stat().st_size,
            "sha256": digest(p),
            "remote_asset_id": "",
            "remote_digest": "",
        }
        for p in paths
    ]
    fields = list(records[0])
    with MANIFEST.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    print(f"manifest={MANIFEST} assets={len(records)} bytes={sum(r['bytes'] for r in records)}", flush=True)

    session = requests.Session()
    session.headers.update({
        "Authorization": "Bearer " + credential(),
        "Accept": "application/vnd.github+json",
        "User-Agent": "railway-experiment-history",
        "X-GitHub-Api-Version": "2022-11-28",
    })
    releases = api(session, "GET", "/releases?per_page=100")
    release = next((r for r in releases if r["tag_name"] == TAG), None)
    if release is None:
        release = api(session, "POST", "/releases", json={
            "tag_name": TAG,
            "target_commitish": "main",
            "name": "Railway experiment history through 2026-10-16",
            "body": "Existing delivery archives and experiment packages. See docs/experiment_history/release_assets_20261016.csv for original paths and SHA256. Raw public dataset is not mirrored here.",
            "draft": True,
            "prerelease": False,
        })
    release_id = release["id"]
    upload_url = release["upload_url"].split("{", 1)[0]
    assets = {a["name"]: a for a in api(session, "GET", f"/releases/{release_id}/assets?per_page=100")}
    for i, (path, record) in enumerate(zip(paths, records), 1):
        name = record["asset_name"]
        if record["bytes"] > DIRECT_UPLOAD_LIMIT:
            print(f"[{i}/{len(paths)}] defer parts {name} ({record['bytes'] / 1e6:.1f} MB)", flush=True)
            continue
        existing = assets.get(name)
        if existing and existing["size"] == record["bytes"] and existing.get("digest") == "sha256:" + record["sha256"]:
            print(f"[{i}/{len(paths)}] verified {name}", flush=True)
        else:
            if existing:
                api(session, "DELETE", f"/releases/assets/{existing['id']}")
            print(f"[{i}/{len(paths)}] upload {name} ({record['bytes'] / 1e6:.1f} MB)", flush=True)
            with path.open("rb") as stream:
                response = session.post(
                    upload_url,
                    params={"name": name},
                    data=stream,
                    headers={"Content-Type": "application/zip", "Content-Length": str(record["bytes"])},
                    timeout=(30, 3600),
                )
            if response.status_code != 201:
                raise RuntimeError(f"Upload {name}: {response.status_code} {response.text[:350]}")
            existing = response.json()
            if existing["size"] != record["bytes"]:
                raise RuntimeError(f"Remote size mismatch for {name}")
            if existing.get("digest") and existing["digest"] != "sha256:" + record["sha256"]:
                raise RuntimeError(f"Remote SHA256 mismatch for {name}")
            assets[name] = existing
            print(f"[{i}/{len(paths)}] uploaded id={existing['id']}", flush=True)
        record["remote_asset_id"] = existing["id"]
        record["remote_digest"] = existing.get("digest", "")
        with MANIFEST.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)

    if all(r["remote_digest"] == "sha256:" + r["sha256"] for r in records):
        release = api(session, "PATCH", f"/releases/{release_id}", json={"draft": False})
        print("published=" + release["html_url"], flush=True)
    else:
        print("draft release awaiting large-file parts", flush=True)


if __name__ == "__main__":
    main()
