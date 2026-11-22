#!/usr/bin/env python
"""Select one deterministic 0.1 s window per independent source recording."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-run', type=Path, required=True,
                        help='five-window preparation folder with signals.npy and signal_manifest.csv')
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=20261122)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with (args.source_run / 'signal_manifest.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    groups = defaultdict(list)
    for row in rows:
        groups[row['source_group']].append(row)

    selected = []
    for group, items in sorted(groups.items()):
        items.sort(key=lambda row: int(row['chunk_0based']))
        digest = hashlib.sha256(f'{args.seed}:{group}'.encode('utf-8')).digest()
        selected.append(items[int.from_bytes(digest[:4], 'little') % len(items)])

    source_signals = np.load(args.source_run / 'signals.npy', mmap_mode='r')
    signals = np.lib.format.open_memmap(
        args.out_dir / 'signals.npy', mode='w+', dtype=np.float32,
        shape=(len(selected), source_signals.shape[1]))
    labels = np.empty(len(selected), dtype=np.int64)
    split_codes = {'train': 0, 'validation': 1, 'test': 2}
    splits = np.empty(len(selected), dtype=np.int8)
    class_names = {}
    split_counts = Counter()
    manifest_path = args.out_dir / 'signal_manifest.csv'
    with manifest_path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['row', 'label', 'class_name', 'split', 'source_group',
                         'source_folder_id', 'source_file', 'chunk_0based'])
        for index, row in enumerate(selected):
            old_row = int(row['row'])
            label = int(row['label'])
            split = row['split']
            signals[index] = source_signals[old_row]
            labels[index] = label
            splits[index] = split_codes[split]
            class_names[label] = row['class_name']
            split_counts[(split, label)] += 1
            writer.writerow([index, label, row['class_name'], split,
                             row['source_group'], row['source_folder_id'],
                             row['source_file'], row['chunk_0based']])
    signals.flush()
    np.save(args.out_dir / 'labels.npy', labels)
    np.save(args.out_dir / 'split.npy', splits)

    summary = {
        'status': 'prepared_one_window_per_source_recording',
        'seed': args.seed,
        'window_selection': 'one deterministic SHA-256-selected crop per source recording',
        'source_recording_groups': len(groups),
        'n_windows': len(selected),
        'class_names': {str(k): v for k, v in sorted(class_names.items())},
        'split_codes': split_codes,
        'split_class_counts': {f'{split}:{label}': count
                               for (split, label), count in sorted(split_counts.items())},
    }
    (args.out_dir / 'DATA_READY.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
