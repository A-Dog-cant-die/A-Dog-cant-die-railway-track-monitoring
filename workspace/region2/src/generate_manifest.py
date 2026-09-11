"""
Generate data_manifest.csv for Region 2 raw DR-Train .mat files.
Filtered to Region 2 only. SHA256 for GPS + key accel groups.
"""

import os, sys, hashlib, logging
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import h5py
import scipy.io as sio

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ACCEL_DIR = Path(r"d:/RAILWAY/railwaydata/data_files/LRV4306/accelerometer_data")
GPS_DIR   = Path(r"d:/RAILWAY/railwaydata/data_files/LRV4306/gps_data")
OUT_DIR   = Path(r"d:/RAILWAY/workspace/region2/data_processed")
LOG_DIR   = Path(r"d:/RAILWAY/workspace/region2/experiments/logs")
SCRIPTS_DIR = Path(r"d:/RAILWAY/workspace/region2/experiments")

EXPECTED_FS = 6400
REGION = 2
SHA256_GROUPS = {1, 2, 5, 6}
EXCLUDE_PASS_IDS = {"20140124_2"}

OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)
SCRIPTS_DIR.mkdir(parents=True, exist_ok=True)

log_path = LOG_DIR / "data_manifest_errors.log"
logging.basicConfig(filename=str(log_path), level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("manifest")


def sha256_file(fp: Path) -> str:
    h = hashlib.sha256()
    with open(fp, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def parse_r2_filename(fp: Path) -> dict:
    """Parse: 10037_20140911_1_2_2_1_1.mat → prefix, date, field2, daily_pass, region, group, sensor"""
    parts = fp.stem.split('_')
    info = {
        'filename': fp.name, 'prefix': parts[0] if len(parts) > 0 else None,
        'date_str': parts[1] if len(parts) > 1 else None,
        'field2': parts[2] if len(parts) > 2 else None,
        'daily_pass': int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else None,
        'region': int(parts[4]) if len(parts) > 4 and parts[4].replace('gps', '').isdigit() else None,
        'group': None, 'sensor': None,
    }
    if len(parts) >= 7:
        info['group'] = int(parts[5]) if parts[5].isdigit() else None
        info['sensor'] = int(parts[6].replace('gps', '')) if parts[6].replace('gps', '').isdigit() else None
    elif len(parts) >= 6:
        info['sensor'] = int(parts[5].replace('gps', '')) if parts[5].replace('gps', '').isdigit() else None
    info['pass_id'] = f"{info['date_str']}_{info['daily_pass']}" if info['date_str'] and info['daily_pass'] else None
    return info


def load_mat_metadata(fp: Path, is_gps: bool = False) -> dict:
    result = {'n_samples': 0, 'gps_point_count': 0, 'gps_present': False,
              'first_timestamp': None, 'last_timestamp': None,
              'duration_seconds': None, 'sampling_rate_hz': None, 'notes': ''}
    notes = []
    try:
        try:
            mat = sio.loadmat(str(fp))
            key = 'save_var_gps' if is_gps else 'save_var'
            alt = 'save_var' if is_gps else 'save_var_gps'
            data = mat.get(key)
            if data is None:
                data = mat.get(alt)
            if data is None:
                notes.append(f"no_save_var")
                result['notes'] = '; '.join(notes)
                return result
        except NotImplementedError:
            with h5py.File(str(fp), 'r') as f:
                key = 'save_var_gps' if is_gps else 'save_var'
                alt = 'save_var' if is_gps else 'save_var_gps'
                ds = f.get(key)
                if ds is None:
                    ds = f.get(alt)
                if ds is None:
                    notes.append(f"no_save_var")
                    result['notes'] = '; '.join(notes)
                    return result
                data = ds[:]

        if data is None or data.size == 0:
            notes.append("empty"); result['notes'] = '; '.join(notes); return result

        result['n_samples'] = int(np.prod(data.shape)) if hasattr(data, 'shape') and data.ndim > 0 else len(data)

        if is_gps and data.ndim == 2 and data.shape[1] >= 5:
            result['gps_point_count'] = data.shape[0]
            result['gps_present'] = True
            ts = data[:, 4]
            if len(ts) > 0:
                t0, t1 = float(ts[0]), float(ts[-1])
                dur = (t1 - t0) * 86400.0
                result['first_timestamp'] = _datenum_iso(t0)
                result['last_timestamp'] = _datenum_iso(t1)
                result['duration_seconds'] = round(dur, 1) if dur > 0 else None
                if dur > 0: result['sampling_rate_hz'] = round(result['n_samples'] / dur)
        elif is_gps and data.ndim == 1:
            result['gps_point_count'] = len(data); result['gps_present'] = True
            notes.append("gps_1d")
        elif not is_gps:
            result['sampling_rate_hz'] = EXPECTED_FS
            result['duration_seconds'] = round(result['n_samples'] / EXPECTED_FS, 1)
    except Exception as e:
        notes.append(f"err:{str(e)[:80]}")
        log.error(f"{fp.name}: {e}")

    result['notes'] = '; '.join(notes) if notes else ''
    return result


def _datenum_iso(dn: float) -> str:
    try:
        s = (dn - 719529.0) * 86400.0
        return (datetime(1970, 1, 1) + pd.Timedelta(seconds=float(s))).strftime('%Y-%m-%dT%H:%M:%S')
    except: return None


def main():
    print("=" * 60)
    print("REGION 2 DATA MANIFEST")
    print("=" * 60)

    # Filter Region 2 files
    r2_accel = [f for f in sorted(ACCEL_DIR.glob("*.mat"))
                if len(f.stem.split('_')) >= 6 and f.stem.split('_')[4] == str(REGION)]
    r2_gps   = [f for f in sorted(GPS_DIR.glob("*.mat"))
                if len(f.stem.split('_')) >= 6 and f.stem.split('_')[4].replace('gps', '') == str(REGION)]

    print(f"Region 2 accel: {len(r2_accel)}  |  GPS: {len(r2_gps)}  |  Total: {len(r2_accel)+len(r2_gps)}")

    rows = []
    n_sha256 = 0
    all_files = [(fp, 'gps') for fp in r2_gps] + [(fp, 'accelerometer') for fp in r2_accel]

    for i, (fp, ftype) in enumerate(all_files):
        info = parse_r2_filename(fp)
        if info.get('pass_id') in EXCLUDE_PASS_IDS:
            continue

        fsize = fp.stat().st_size
        do_sha = (ftype == 'gps') or (info.get('group') in SHA256_GROUPS)
        fhash = sha256_file(fp) if do_sha else "DEFERRED"
        if do_sha: n_sha256 += 1

        is_gps = (ftype == 'gps')
        meta = load_mat_metadata(fp, is_gps=is_gps)
        if not is_gps and meta.get('sampling_rate_hz'):
            meta['duration_seconds'] = round(meta['n_samples'] / meta['sampling_rate_hz'], 1)

        rows.append({
            'filename': info['filename'], 'filesize_bytes': fsize, 'sha256': fhash,
            'vehicle_id': 'LRV4306', 'date_str': info['date_str'],
            'daily_pass': info['daily_pass'], 'region': info['region'],
            'group': info['group'], 'sensor': info['sensor'],
            'pass_id': info['pass_id'], 'file_type': ftype,
            'first_timestamp': meta['first_timestamp'], 'last_timestamp': meta['last_timestamp'],
            'duration_seconds': meta['duration_seconds'], 'n_samples': meta['n_samples'],
            'sampling_rate_hz': meta['sampling_rate_hz'],
            'gps_point_count': meta['gps_point_count'], 'gps_present': meta['gps_present'],
            'notes': meta['notes'],
        })

        if (i + 1) % 500 == 0:
            print(f"  [{i+1}/{len(all_files)}] SHA256: {n_sha256}")

    df = pd.DataFrame(rows)
    print(f"\nDone. {len(df)} rows, {n_sha256} SHA256 computed, {len(df)-n_sha256} deferred.")

    # FS mismatch
    df['fs_mismatch'] = False
    for idx in df.index:
        c = df.at[idx, 'sampling_rate_hz']
        ft = df.at[idx, 'file_type']
        if ft == 'accelerometer' and c is not None and c != EXPECTED_FS:
            df.at[idx, 'fs_mismatch'] = True
        elif ft == 'gps' and c is not None and c not in (1, None):
            df.at[idx, 'fs_mismatch'] = True

    # Save
    mp = OUT_DIR / "data_manifest.csv"
    df.to_csv(mp, index=False, encoding='utf-8-sig')
    (OUT_DIR / "manifest_path.txt").write_text(str(mp), encoding='utf-8')
    print(f"Saved: {mp}")

    # ── SHA256 verify script ──────────────────────────────────────────
    lines = ["#!/bin/bash", "# Verify SHA256 checksums from data_manifest.csv",
             "# Run from the directory containing your .mat files", ""]
    verified = df[df['sha256'] != 'DEFERRED']
    for _, r in verified.iterrows():
        lines.append("echo '" + r['sha256'] + "  " + r['filename'] + "' | sha256sum -c -")
    script = SCRIPTS_DIR / "verify_sha256.sh"
    script.write_text('\n'.join(lines), encoding='utf-8', newline='\n')
    print(f"SHA256 script: {script}")

    # ── Summary ──────────────────────────────────────────────────────
    a = df[df['file_type'] == 'accelerometer']
    g = df[df['file_type'] == 'gps']

    print(f"\n{'='*60}\nSUMMARY\n{'='*60}")
    print(f"Total files:     {len(df)}  (accel: {len(a)}, GPS: {len(g)})")
    print(f"Unique passes:   {df['pass_id'].nunique()}  |  dates: {df['date_str'].nunique()}")
    if len(g) > 0 and g['first_timestamp'].notna().any():
        print(f"GPS date range:  {g['first_timestamp'].min()} → {g['last_timestamp'].max()}")

    print(f"\nSensor groups:   {sorted(a['group'].dropna().unique())}")
    for grp in sorted(a['group'].dropna().unique()):
        sub = a[a['group'] == grp]
        print(f"  Group {grp}: sensors {sorted(sub['sensor'].dropna().unique())}, {len(sub)} files")

    mism = df[df['fs_mismatch']]
    print(f"\nFS mismatches:   {len(mism)}")
    if len(mism) > 0:
        for _, r in mism.head(10).iterrows():
            print(f"  {r['filename']}: {r['sampling_rate_hz']} Hz")

    nr = df[(df['notes'].str.strip() != '') & (~df['notes'].str.contains('gps_1d', na=False))]
    print(f"\nNeeds review:    {len(nr)}")
    if len(nr) > 0:
        for note, cnt in nr['notes'].value_counts().head(10).items():
            print(f"  [{cnt:4d}] {note[:120]}")

    # ── First 20 rows ─────────────────────────────────────────────────
    cols = ['filename', 'filesize_bytes', 'date_str', 'daily_pass', 'group',
            'sensor', 'file_type', 'first_timestamp', 'last_timestamp',
            'n_samples', 'sampling_rate_hz', 'gps_point_count', 'sha256', 'notes']
    print(f"\n{'='*60}\nFIRST 20 ROWS\n{'='*60}")
    print(df[[c for c in cols if c in df.columns]].head(20).to_csv(index=False))

    # ── Error log ─────────────────────────────────────────────────────
    if log_path.exists() and log_path.stat().st_size > 0:
        print(f"\n{'='*60}\nERROR LOG (first 20 lines)\n{'='*60}")
        for i, line in enumerate(log_path.read_text(encoding='utf-8').splitlines()):
            if i >= 20: break
            print(line)

    # ── Recs ──────────────────────────────────────────────────────────
    print(f"\n{'='*60}\nRECOMMENDATIONS\n{'='*60}")
    print(f"- Region 2: {g['pass_id'].nunique()} GPS passes, {len(a[a['group']==1])} bogie files.")
    print(f"- SHA256 deferred for {len(df)-n_sha256} non-critical files (groups outside {SHA256_GROUPS}).")
    print(f"- Excluded: {EXCLUDE_PASS_IDS}")
    if len(mism) > 0: print(f"- {len(mism)} FS mismatches — investigate.")
    print(f"- Paper uses 1.6 kHz; decimate(4) for exact reproduction.")
    print(f"\nManifest: {mp}")
    print("Done. Review the manifest, then proceed to data_prep.")


if __name__ == "__main__":
    main()
