#!/usr/bin/env python
"""Split a feature memmap into contiguous resumable worker shards."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--features', type=Path, required=True,
                        help='feature memmap shaped [N, channels, time]')
    parser.add_argument('--done', type=Path, required=True,
                        help='Boolean completion bitmap for the full feature memmap')
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--num-shards', type=int, default=2)
    args = parser.parse_args()
    if args.num_shards < 1:
        parser.error('--num-shards must be positive')
    source = np.load(args.features, mmap_mode='r')
    done = np.load(args.done)
    if source.ndim != 3 or len(done) != len(source):
        raise ValueError('feature array and completion bitmap have incompatible shapes')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ranges = np.array_split(np.arange(len(source)), args.num_shards)
    summary = []
    for shard, indexes in enumerate(ranges):
        if len(indexes) == 0:
            continue
        path = args.out_dir / f'auditory_features_part{shard}.npy'
        part = np.lib.format.open_memmap(
            path, mode='w+', dtype=np.float32,
            shape=(len(indexes), *source.shape[1:]))
        part_done = done[indexes].copy()
        for local_index in np.flatnonzero(part_done):
            part[local_index] = source[indexes[local_index]]
        part.flush()
        np.save(path.with_suffix('.done.npy'), part_done)
        summary.append({
            'shard': shard,
            'start': int(indexes[0]),
            'stop_exclusive': int(indexes[-1]) + 1,
            'rows': len(indexes),
            'reused': int(part_done.sum()),
            'pending': int((~part_done).sum()),
            'output': path.name,
        })
    (args.out_dir / 'SHARD_READY.json').write_text(
        json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
