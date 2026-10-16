"""Verify all packaged file hashes, without third-party dependencies."""
import hashlib
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    entries = (root / 'MANIFEST_SHA256.txt').read_text(encoding='utf-8').splitlines()
    for line in entries:
        expected, relative = line.split('  ', 1)
        path = (root / relative).resolve()
        if root not in path.parents:
            raise ValueError('Invalid manifest path')
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError('Hash mismatch: ' + relative)
        print('PASS', relative)
    print('All', len(entries), 'payload hashes verified.')


if __name__ == '__main__':
    main()
