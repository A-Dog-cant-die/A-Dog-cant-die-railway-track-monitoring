#!/usr/bin/env python3
"""UORED v2 source-only integrity, small-batch fit and CPU timing preflight.

This reads training-bearing recordings only, and does not access outer-test
recording content or print/save individual labels, samples, or predictions.
The output is an aggregate engineering receipt, not a model score.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.fft import rfft
from scipy.signal import resample_poly
from torchvision.models import resnet18

from run_uored_grouped_logstft_baseline import LABELS, NAME
from run_uored_matched_noise_frontend import load_noise_pools, mix


def sha256(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def spectrogram(waves):
    x = np.asarray(waves, dtype=np.float32)
    x = x - x.mean(axis=1, keepdims=True)
    frames = np.lib.stride_tricks.sliding_window_view(x, 512, axis=1)[:, ::256, :]
    power = np.abs(rfft(frames * np.hamming(512).astype(np.float32), axis=-1, workers=1)) ** 2
    bands = power[..., 1:].reshape(len(x), frames.shape[1], 64, 4).mean(axis=-1)
    return np.log(bands + 1e-8).transpose(0, 2, 1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--uored-data', type=Path, required=True)
    ap.add_argument('--noise-data', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    start = time.perf_counter()
    paths = sorted(args.uored_data.rglob('*.csv'))
    assert len(paths) == 60
    meta = []
    for path in paths:
        m = NAME.fullmatch(path.name)
        assert m
        code, bearing, stage = m.groups()
        assert (code == 'H' and stage == '0') or (code != 'H' and stage in ('1', '2'))
        meta.append((path, code, int(bearing)))
    fault_ids = {c: sorted({bid for _, code, bid in meta if code == c}) for c in LABELS[1:]}
    assert all(len(v) == 5 for v in fault_ids.values())
    assert len(set().union(*map(set, fault_ids.values()))) == 20
    test_ids = {ids[0] for ids in fault_ids.values()}
    val_ids = {ids[1] for ids in fault_ids.values()}
    train_ids = set(range(1, 21)) - test_ids - val_ids
    assert len(train_ids) == 12 and not (test_ids & val_ids)
    counts = [sum(bid in ids for _, _, bid in meta) for ids in (train_ids, val_ids, test_ids)]
    assert counts == [36, 12, 12]
    source_manifest = json.loads((args.uored_data.parent / 'download_manifest.json').read_text(encoding='utf-8-sig'))
    checksums = {r['filename']: r['sha256'] for r in source_manifest['files']}
    assert set(checksums) == {p.name for p in paths}
    source = [(p, code, bid) for p, code, bid in meta if bid in train_ids]
    # Read all source files and verify their recorded hashes; outer records are not opened.
    waves, y = [], []
    for p, code, _ in source:
        assert sha256(p) == checksums[p.name]
        x = pd.read_csv(p, usecols=['Acoustic'])['Acoustic'].to_numpy(dtype=np.float32)
        assert x.shape == (420000,) and np.isfinite(x).all()
        wave = resample_poly(x, 64, 105).astype(np.float32).reshape(20, 12800)
        waves.append(wave[0]); y.append(LABELS.index(code))
    waves = np.stack(waves); y = np.array(y)
    pools, noise_audit = load_noise_pools(args.noise_data, fold=0)
    rng = np.random.default_rng(2026)
    picks = rng.choice(len(pools['train']), size=len(waves), replace=False)
    snr = np.resize(np.array([-10., -15.]), len(waves))
    noisy, measured = mix(waves, pools['train'][picks], snr)
    np.testing.assert_allclose(measured, snr, atol=1e-6)
    x = spectrogram(np.concatenate([waves, noisy]))
    yy = np.concatenate([y, y])
    mean = x.mean(axis=(0, 2), keepdims=True)
    std = np.maximum(x.std(axis=(0, 2), keepdims=True), 1e-6)
    x = ((x - mean) / std)[:, None, :, :]
    torch.set_num_threads(4)
    torch.manual_seed(2026)
    model = resnet18(weights=None, num_classes=5)
    model.conv1 = torch.nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    class_counts = np.bincount(yy, minlength=5)
    weights = torch.tensor(len(yy) / (5 * class_counts), dtype=torch.float32)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    xt, yt = torch.from_numpy(x), torch.from_numpy(yy).long()
    losses, train_start = [], time.perf_counter()
    for epoch in range(3):
        model.train(); perm = torch.randperm(len(yt)); sums = []
        for ids in perm.split(32):
            if len(ids) < 2: continue
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xt[ids]), yt[ids]); loss.backward(); opt.step()
            assert torch.isfinite(loss)
            sums.append(float(loss.detach()))
        losses.append(float(np.mean(sums)))
        print(f'preflight epoch={epoch+1} loss={losses[-1]:.4f}', flush=True)
    train_seconds = time.perf_counter() - train_start
    steps = 3 * ((len(yt) + 31)//32)
    # 1,440 windows per complete fold: 720 clean + 720 augmentation.
    estimated_hours = train_seconds / steps * 45 * 50 * 20 / 3600
    receipt = {
        'scope': 'source-bearing-only engineering preflight; not a generalization evaluation',
        'bearing_counts_train_validation_outer': [12, 4, 4],
        'record_counts_train_validation_outer': counts,
        'source_record_hashes_verified': len(source),
        'heldout_record_contents_read': False,
        'noise_pools': noise_audit,
        'snr_check': 'measured all assigned source mixtures within 1e-6 dB',
        'tensor_shape': list(x.shape), 'source_examples': len(yy),
        'epochs': 3, 'losses': losses, 'cpu_threads': 4,
        'train_seconds': train_seconds, 'seconds_per_step': train_seconds / steps,
        'estimated_20_fits_50_epochs_hours_training_only': estimated_hours,
        'estimate_limit': 'rough throughput estimate; excludes loading, validation and feature construction',
        'script_sha256': sha256(Path(__file__)),
        'elapsed_seconds': time.perf_counter() - start,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'preflight_receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(receipt, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
