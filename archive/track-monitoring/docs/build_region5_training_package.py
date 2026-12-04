"""Build a portable data archive without modifying research inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def digest_file(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    project = args.project_root.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source_dir = project / 'workspace/region5/data_processed'
    files = {}
    for name in ['features_region5_cochlear_v3.parquet', 'labels_strict60_region5.csv', 'windows_region5.parquet']:
        files['data/' + name] = source_dir / name
    for name in ['maintenance_event_spatial_candidates_all.csv', 'location_spatial_mapping_candidates.csv', 'three_type_location_campaigns.csv']:
        files['tables/' + name] = project / 'railwaydata' / name
    frozen = json.loads((project / 'workspace/region5/experiments/results/e8_region5_cross_year/run_20260912_110320/run_manifest.json').read_text(encoding='utf-8'))
    hashes = {}
    for rel, path in files.items():
        hashes[rel] = digest_file(path)
        expected = frozen['input_sha256'].get(path.name)
        if expected and hashes[rel] != expected:
            raise ValueError('Frozen input hash mismatch: ' + path.name)
        print('SOURCE_HASH_OK', rel, flush=True)

    feature_path = files['data/features_region5_cochlear_v3.parquet']
    parquet = pq.ParquetFile(feature_path)
    columns = sorted(f.name for f in parquet.schema_arrow
                     if f.name.startswith(('coch_low_', 'coch_mid_', 'coch_wide_'))
                     and f.type in (pa.float32(), pa.float64()))
    assert len(columns) == 846
    frozen_summary = json.loads((project / 'workspace/region5/experiments/results/e8_region5_cross_year/run_20260912_110320/summary.json').read_text(encoding='utf-8'))
    assert columns == frozen_summary['feature_columns'], 'Feature order differs from frozen summary'
    meta = pd.read_parquet(feature_path, columns=['pass_id', 'center_pos'])
    assert not meta.isna().any().any()
    keys = meta['pass_id'] + '_' + meta['center_pos'].round(1).astype(str)
    assert keys.is_unique
    labels = pd.read_csv(files['data/labels_strict60_region5.csv'])
    target = labels[labels['maintenance_type'].str.contains('tamping', na=False)]
    positives = set(target['pass_id'] + '_' + target['center_pos'].round(1).astype(str))
    y = keys.isin(positives)
    years = meta['pass_id'].str[:4]
    stats = {}
    for year in sorted(years.unique()):
        mask = years == year
        stats[year] = dict(windows=int(mask.sum()), passes=int(meta.loc[mask, 'pass_id'].nunique()),
                           positive=int(y[mask].sum()), negative=int((~y[mask]).sum()))
    assert stats['2014'] == dict(windows=43074, passes=215, positive=16110, negative=26964)
    assert stats['2015'] == dict(windows=47613, passes=221, positive=14339, negative=33274)
    table_shapes = {rel: list(pd.read_csv(path).shape) for rel, path in files.items() if path.suffix == '.csv'}
    metadata = dict(package_date='2026-10-10', reference_run='run_20260912_110320',
                    feature_shape=[parquet.metadata.num_rows, len(parquet.schema_arrow)],
                    selected_feature_count=len(columns), year_counts=stats, csv_shapes=table_shapes,
                    source_bytes={rel: path.stat().st_size for rel, path in files.items()},
                    frozen_feature_and_label_hashes_verified=True,
                    feature_order_matches_frozen_summary=True,
                    note='2015 is development data. Zero labels in other years do not establish health.')
    generated = {
        'README_TRAINING_CN.md': (project / 'docs/region5_training_package_readme.md').read_bytes(),
        'verify_package.py': (project / 'docs/verify_region5_training_package.py').read_bytes(),
        'feature_columns.json': (json.dumps(columns, indent=2) + '\n').encode('utf-8'),
        'DATA_INFO.json': (json.dumps(metadata, indent=2, ensure_ascii=False) + '\n').encode('utf-8'),
    }
    for name, content in generated.items():
        (output / name).write_bytes(content)
        hashes[name] = hashlib.sha256(content).hexdigest()
    manifest = ''.join(hashes[name] + '  ' + name + '\n' for name in sorted(hashes)).encode('utf-8')
    (output / 'MANIFEST_SHA256.txt').write_bytes(manifest)
    archive_path = output / 'region5_training_data_20261010.zip'
    prefix = 'region5_training_data/'
    with zipfile.ZipFile(archive_path, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=3, allowZip64=True) as archive:
        for name, path in files.items():
            print('PACKING', name, flush=True)
            archive.write(path, prefix + name)
        for name, content in generated.items():
            archive.writestr(prefix + name, content)
        archive.writestr(prefix + 'MANIFEST_SHA256.txt', manifest)
    with zipfile.ZipFile(archive_path) as archive:
        assert set(archive.namelist()) == {prefix + p for p in hashes} | {prefix + 'MANIFEST_SHA256.txt'}
        for name, expected in hashes.items():
            h = hashlib.sha256()
            with archive.open(prefix + name) as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    h.update(block)
            assert h.hexdigest() == expected, name
        assert archive.read(prefix + 'MANIFEST_SHA256.txt') == manifest
    for rel, path in files.items():
        assert digest_file(path) == hashes[rel], 'Source changed while packaging: ' + rel
    result = dict(status='verified', archive=archive_path.name, bytes=archive_path.stat().st_size,
                  sha256=digest_file(archive_path), archive_files=len(hashes) + 1,
                  payload_hashes_verified=len(hashes), sources_unchanged=True,
                  feature_count=846, year_counts=stats)
    (output / 'PACKAGE_VERIFICATION.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
