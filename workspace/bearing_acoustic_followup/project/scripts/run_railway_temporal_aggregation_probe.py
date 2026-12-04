"""Prespecified temporal-aggregation diagnostic on the private train partition.

No aggregation is selected to form a method. Every preset variant, fold,
support mode, and noise condition is reported.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from run_railway_matched_nonlinear_probe import dump, sha, load_noise, mix, fit_one, score
from run_railway_temporal_linear_probe import raw_log_stft

OUT = ROOT / 'results/railway_temporal_aggregation_probe_20261204'
REF = ROOT / 'results/railway_support_noise_repeat_probe_20261203'
AGGS = ['mean_std', 'median_iqr', 'mean_upper_tail']
CONDITIONS = ['clean', '-10dB_r0', '-15dB_r0']
SUPPORTS = ['oracle_class8_offset6', 'random_global64']


def aggregate(wave):
    raw = raw_log_stft(wave)
    mean = raw.mean(axis=-1)
    median = np.median(raw, axis=-1)
    q25, q75, q90 = np.quantile(raw, [0.25, 0.75, 0.90], axis=-1)
    return {
        'mean_std': np.concatenate([mean, raw.std(axis=-1)], axis=1).astype(np.float64),
        'median_iqr': np.concatenate([median, q75 - q25], axis=1).astype(np.float64),
        'mean_upper_tail': np.concatenate([mean, q90 - median], axis=1).astype(np.float64),
    }


def main():
    start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = {
        'date': '2026-12-04', 'task': 'Diagnostic audit of prespecified log-STFT temporal aggregations',
        'bearing_partition': 'historical split 0 only; five previously viewed temporal development folds',
        'features': 'Hamming 512, hop 256, non-DC bins grouped four per 200-Hz band; all 64 bands and 49 frames',
        'aggregations': {
            'mean_std': 'time mean and population std for each band',
            'median_iqr': 'time median and q75-q25 for each band',
            'mean_upper_tail': 'time mean and q90-median for each band',
        },
        'source': 'clean plus same single noisy augmentation per source window as earlier repeat experiment',
        'target': 'clean/-10/-15 dB with target noise assignment repeat 0; same 176 queries/fold',
        'supports': SUPPORTS,
        'fit': 'StandardScaler on source clean+noisy only; balanced source/target LogisticRegression C=1',
        'selection': 'All three aggregations, five folds, three conditions, two support modes reported without choosing a winner by query score.',
        'interpretation': 'Temporal summary diagnostic only; no new method, independent bearing claim, or transient-safety guarantee.',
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
    lookup = {int(v): i for i, v in enumerate(allowed)}
    mmap = np.load(ROOT / 'data/bearing_signals.npy', mmap_mode='r')
    wave = np.asarray(mmap[allowed], dtype=np.float32)
    del mmap
    clean = aggregate(wave)
    rows = []
    anchors = 0
    with threadpool_limits(limits=2):
        for fold in range(5):
            receipt = json.loads((REF / f'fold{fold:02d}_receipt.json').read_text(encoding='utf-8'))
            previous = json.loads((REF / f'fold{fold:02d}.json').read_text(encoding='utf-8'))
            source, target, query = [np.array(receipt[n + '_indices']) for n in ('source', 'target', 'query')]
            assert len(query) == 176 and np.all(split[np.r_[source, target]] == 0)
            si = np.array([lookup[int(v)] for v in source])
            ti = np.array([lookup[int(v)] for v in target])
            qp = np.flatnonzero(np.isin(target, query))
            pools, nr = load_noise(fold)
            assert nr == receipt['noise_pools']
            mixed, measured = mix(wave[si], pools['train'][receipt['source_noise_assignment']],
                                  np.array(receipt['source_snr']))
            np.testing.assert_allclose(measured, receipt['source_snr'], atol=1e-6)
            noisy_source = aggregate(mixed)
            source_x = {name: np.r_[clean[name][si], noisy_source[name]] for name in AGGS}
            source_y = np.tile(y[source], 2)
            target_x = {'clean': {name: clean[name][ti] for name in AGGS}}
            assignment = receipt['target_noise_receipts']['0']['assignment']
            for snr in (-10, -15):
                mixed, measured = mix(wave[ti], pools['val'][assignment], snr)
                np.testing.assert_allclose(measured, snr, atol=1e-6)
                target_x[f'{snr}dB_r0'] = aggregate(mixed)
            oracle = np.flatnonzero(np.isin(seg[target], receipt['support_schedules']['6']['8']))
            eligible = np.min(np.abs(seg[target, None] - np.unique(seg[query])[None, :]), axis=1) > 2
            pp = np.flatnonzero(eligible)
            np.random.default_rng(20261203 + fold).shuffle(pp)
            random64 = pp[np.random.default_rng(20261203 + 1009 * fold).permutation(len(pp))[:64]]
            supports = dict(zip(SUPPORTS, [oracle, random64]))
            assert len(oracle) == len(random64) == 64
            for agg in AGGS:
                scaler = StandardScaler().fit(source_x[agg])
                zs = scaler.transform(source_x[agg])
                for condition in CONDITIONS:
                    zt = scaler.transform(target_x[condition][agg])
                    for support_name, sp in supports.items():
                        model, warns = fit_one('logistic_domain_balanced', np.r_[zs, zt[sp]],
                                                np.r_[source_y, y[target[sp]]], len(zs))
                        assert not warns
                        pred = model.predict(zt[qp])
                        if agg == 'mean_std' and support_name == SUPPORTS[0]:
                            prior = [r['prediction'] for r in previous['predictions'] if r['offset'] == 6 and
                                     r['support_per_class'] == 8 and r['condition'] == condition and
                                     r['method'] == 'logistic_domain_balanced']
                            np.testing.assert_array_equal(pred, prior)
                            anchors += 1
                        rows.append({'fold': fold, 'aggregation': agg, 'bands': 64, 'condition': condition,
                                     'support': support_name, 'support_class_counts': np.bincount(y[target[sp]], minlength=8).tolist(),
                                     **score(y[query], pred)})
            print(f'fold {fold} complete', flush=True)
    dump(OUT / 'summary.json', {'protocol': protocol, 'metrics': rows,
                               'raw_anchor_previous_groups': anchors,
                               'runtime_seconds': time.perf_counter() - start})
    print(f'COMPLETE groups={len(rows)} anchors={anchors} seconds={time.perf_counter()-start:.1f}', flush=True)


if __name__ == '__main__':
    main()
