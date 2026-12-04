"""Source-only local evidence stability and labeled-support transfer audit.

No target query waveform or label is loaded in this audit. Patch ranking uses
only clean/noisy source pairs and source labels. This is a mechanism screen,
not a fault-diagnosis model or a published generalization estimate.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from run_railway_matched_nonlinear_probe import dump, sha, load_noise, mix
from run_railway_temporal_linear_probe import raw_log_stft

OUT = ROOT / 'results/railway_local_evidence_audit_20261204'
REF = ROOT / 'results/railway_support_noise_repeat_probe_20261203'
PAIRS = [(0, 1), (0, 4)]
TOP_K = 32


def patches(wave):
    raw = raw_log_stft(wave)
    assert raw.shape[1:] == (64, 49)
    return raw.reshape(len(raw), 64, 7, 7).mean(axis=-1).reshape(len(raw), 448)


def contrast(clean, noisy, labels, pair, keep=None):
    if keep is None:
        keep = np.ones(len(labels), dtype=bool)
    a, b = pair
    xa = clean[keep & (labels == a)]
    xb = clean[keep & (labels == b)]
    na = noisy[keep & (labels == a)]
    nb = noisy[keep & (labels == b)]
    assert min(len(xa), len(xb)) >= 20
    diff = xa.mean(axis=0) - xb.mean(axis=0)
    within = (xa.var(axis=0) + xb.var(axis=0)) / 2
    nuisance = (((na - xa) ** 2).mean(axis=0) + ((nb - xb) ** 2).mean(axis=0)) / 2
    clean_score = diff ** 2 / (within + 1e-6)
    robust_score = diff ** 2 / (within + nuisance + 1e-6)
    return diff, clean_score, robust_score


def topk(values):
    return np.sort(np.lexsort((np.arange(len(values)), -values))[:TOP_K])


def transfer(source_diff, chosen, target_x, labels, pair):
    a, b = pair
    xa = target_x[labels == a]
    xb = target_x[labels == b]
    if min(len(xa), len(xb)) < 2:
        return {'count': [len(xa), len(xb)], 'sign_agreement': None, 'cosine': None}
    target_diff = xa.mean(axis=0) - xb.mean(axis=0)
    s, t = source_diff[chosen], target_diff[chosen]
    cosine = np.dot(s, t) / (np.linalg.norm(s) * np.linalg.norm(t) + 1e-12)
    return {'count': [len(xa), len(xb)],
            'sign_agreement': float(np.mean(np.sign(s) == np.sign(t))),
            'cosine': float(cosine)}


def main():
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = {
        'date': '2026-12-04',
        'task': 'Source-only 64-band x 7-time local evidence audit for healthy versus mild faults',
        'partition': 'historical training split 0; five previously viewed development folds',
        'patch': 'mean log-STFT power in 7 consecutive frames for each of 64 frequency bands; 448 positions',
        'pairs': PAIRS, 'top_k': TOP_K,
        'source_score': 'squared class-mean contrast / (mean within-class variance + paired source-noise displacement + 1e-6)',
        'source_split': 'within each class, sorted source segment positions split into first and second halves; disjoint windows',
        'transfer': 'source top-32 sign agreement and cosine with clean and -15 dB target SUPPORT contrasts only',
        'target_supports': ['oracle_class8_offset6', 'random_global64'],
        'selection': 'top patches use source labels and source paired noise only; all folds and pairs reported',
        'pilot_gate': 'For both pairs in at least 3/5 folds: early/late top-32 overlap >=16 and -15 dB support sign agreement >=0.75 under both support protocols. This is an internal mechanism screen only.',
        'limits': 'source half splits are disjoint but from the same class recordings; target supports are labeled; no query used',
        'script_sha256': sha(Path(__file__)),
        'dependency_sha256': sha(ROOT / 'scripts/run_railway_matched_nonlinear_probe.py'),
    }
    if (OUT / 'protocol.json').exists():
        assert json.loads((OUT / 'protocol.json').read_text(encoding='utf-8')) == protocol
    dump(OUT / 'protocol.json', protocol)
    if (OUT / 'summary.json').exists():
        print('Already complete; retained.', flush=True)
        return
    (OUT / 'script_snapshot.py').write_bytes(Path(__file__).read_bytes())
    y = np.load(ROOT / 'data/bearing_labels.npy')
    split = np.load(ROOT / 'data/bearing_split.npy')
    seg = np.load(ROOT / 'data/bearing_segment.npy')
    allowed = np.flatnonzero(split == 0)
    assert len(allowed) == 2720
    wave = np.load(ROOT / 'data/bearing_signals.npy', mmap_mode='r')
    rows = []
    with threadpool_limits(limits=2):
        for fold in range(5):
            receipt = json.loads((REF / f'fold{fold:02d}_receipt.json').read_text(encoding='utf-8'))
            source = np.asarray(receipt['source_indices'])
            target = np.asarray(receipt['target_indices'])
            query = np.asarray(receipt['query_indices'])
            assert not np.intersect1d(source, target).size
            pools, nr = load_noise(fold)
            assert nr == receipt['noise_pools']
            source_wave = np.asarray(wave[source], dtype=np.float32)
            source_clean = patches(source_wave)
            mixed, measured = mix(source_wave, pools['train'][receipt['source_noise_assignment']],
                                  np.asarray(receipt['source_snr']))
            np.testing.assert_allclose(measured, receipt['source_snr'], atol=1e-6)
            source_noisy = patches(mixed)
            positions = seg[source]
            early = np.zeros(len(source), dtype=bool)
            late = np.zeros(len(source), dtype=bool)
            for class_id in range(8):
                class_pos = np.unique(positions[y[source] == class_id])
                midpoint = len(class_pos) // 2
                early |= (y[source] == class_id) & np.isin(positions, class_pos[:midpoint])
                late |= (y[source] == class_id) & np.isin(positions, class_pos[midpoint:])
            assert np.all(early ^ late)
            oracle = np.flatnonzero(np.isin(seg[target], receipt['support_schedules']['6']['8']))
            eligible = np.min(np.abs(seg[target, None] - np.unique(seg[query])[None, :]), axis=1) > 2
            pp = np.flatnonzero(eligible)
            np.random.default_rng(20261203 + fold).shuffle(pp)
            random64 = pp[np.random.default_rng(20261203 + 1009 * fold).permutation(len(pp))[:64]]
            supports = {'oracle_class8_offset6': oracle, 'random_global64': random64}
            assert len(oracle) == len(random64) == 64
            assignment = np.asarray(receipt['target_noise_receipts']['0']['assignment'])
            target_support = {}
            for support_name, sp in supports.items():
                assert not np.intersect1d(target[sp], query).size
                support_wave = np.asarray(wave[target[sp]], dtype=np.float32)
                clean_support = patches(support_wave)
                mixed, measured = mix(support_wave, pools['val'][assignment[sp]], -15)
                np.testing.assert_allclose(measured, -15, atol=1e-6)
                target_support[support_name] = (clean_support, patches(mixed), y[target[sp]])
            for pair in PAIRS:
                source_diff, clean_score, robust_score = contrast(source_clean, source_noisy, y[source], pair)
                _, _, early_score = contrast(source_clean, source_noisy, y[source], pair, early)
                _, _, late_score = contrast(source_clean, source_noisy, y[source], pair, late)
                chosen = topk(robust_score)
                early_top, late_top = topk(early_score), topk(late_score)
                source_info = {
                    'source_early_late_overlap': int(len(np.intersect1d(early_top, late_top))),
                    'clean_vs_robust_overlap': int(len(np.intersect1d(topk(clean_score), chosen))),
                    'robust_score_median': float(np.median(robust_score)),
                    'robust_score_top32_median': float(np.median(robust_score[chosen])),
                    'selected_band_median': float(np.median(chosen // 7)),
                    'selected_timebin_counts': np.bincount(chosen % 7, minlength=7).tolist(),
                }
                for support_name in supports:
                    target_clean, target_noisy, support_labels = target_support[support_name]
                    rows.append({'fold': fold, 'pair': list(pair), 'support': support_name,
                                 **source_info,
                                 'clean_transfer': transfer(source_diff, chosen, target_clean, support_labels, pair),
                                 'noisy_transfer': transfer(source_diff, chosen, target_noisy, support_labels, pair)})
            print(f'fold {fold} complete', flush=True)
    assert len(rows) == 5 * len(PAIRS) * 2
    dump(OUT / 'summary.json', {'protocol': protocol, 'rows': rows,
                                'runtime_seconds': time.perf_counter() - started})
    print(f'COMPLETE rows={len(rows)} seconds={time.perf_counter()-started:.1f}', flush=True)


if __name__ == '__main__':
    main()
