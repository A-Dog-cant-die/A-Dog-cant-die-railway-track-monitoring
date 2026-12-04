"""Prespecified frequency-group diagnostic on the private train partition.

No frequency group is selected to form a method in this script. Every preset
group, fold, support mode, and noise condition is reported.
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
from run_railway_matched_nonlinear_probe import feat, dump, sha, load_noise, mix, fit_one, score

OUT = ROOT / 'results/railway_fixed_frequency_groups_probe_v2_20261204'
REF = ROOT / 'results/railway_support_noise_repeat_probe_20261203'
GROUPS = {
    'all_0_12800Hz': list(range(64)),
    'low_0_2000Hz': list(range(0, 10)),
    'lowmid_0_4000Hz': list(range(0, 20)),
    'mid_2000_4000Hz': list(range(10, 20)),
    'midhigh_2000_12800Hz': list(range(10, 64)),
    'high_4000_8000Hz': list(range(20, 40)),
    'upper_8000_12800Hz': list(range(40, 64)),
}
CONDITIONS = ['clean', '-10dB_r0', '-15dB_r0']
SUPPORTS = ['oracle_class8_offset6', 'random_global64']


def columns(bands):
    return np.asarray(bands + [b + 64 for b in bands], dtype=int)


def main():
    start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = {
        'date': '2026-12-04', 'task': 'Diagnostic audit of prespecified log-STFT frequency groups',
        'bearing_partition': 'historical split 0 only; five previously viewed temporal development folds',
        'features': 'Hamming 512, hop 256, non-DC bins grouped four per 200-Hz band; mean and std across time',
        'groups': {k: [min(v), max(v) + 1] for k, v in GROUPS.items()},
        'source': 'clean plus same single noisy augmentation per source window as earlier repeat experiment',
        'target': 'clean/-10/-15 dB with target noise assignment repeat 0; same 176 queries/fold',
        'supports': SUPPORTS,
        'fit': 'StandardScaler on selected source clean+noisy columns only; balanced source/target LogisticRegression C=1',
        'selection': 'All seven groups, five folds, three conditions, two support modes reported without choosing a winner by query score.',
        'interpretation': 'Frequency ablation only; no new method, independent bearing claim, or safe-frequency guarantee.',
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
    clean = feat(wave)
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
            source_x = np.r_[clean[si], feat(mixed)]
            source_y = np.tile(y[source], 2)
            target_x = {'clean': clean[ti]}
            assignment = receipt['target_noise_receipts']['0']['assignment']
            for snr in (-10, -15):
                mixed, measured = mix(wave[ti], pools['val'][assignment], snr)
                np.testing.assert_allclose(measured, snr, atol=1e-6)
                target_x[f'{snr}dB_r0'] = feat(mixed)
            oracle = np.flatnonzero(np.isin(seg[target], receipt['support_schedules']['6']['8']))
            eligible = np.min(np.abs(seg[target, None] - np.unique(seg[query])[None, :]), axis=1) > 2
            pp = np.flatnonzero(eligible)
            np.random.default_rng(20261203 + fold).shuffle(pp)
            random64 = pp[np.random.default_rng(20261203 + 1009 * fold).permutation(len(pp))[:64]]
            supports = dict(zip(SUPPORTS, [oracle, random64]))
            assert len(oracle) == len(random64) == 64
            for group, bands in GROUPS.items():
                col = columns(bands)
                # Keep the full-band anchor's exact array layout and numerical
                # path. Advanced column indexing can change one near-tie LR
                # prediction through floating-point operation ordering.
                subset_source = source_x if group == 'all_0_12800Hz' else source_x[:, col]
                scaler = StandardScaler().fit(subset_source)
                zs = scaler.transform(subset_source)
                for condition in CONDITIONS:
                    subset_target = target_x[condition] if group == 'all_0_12800Hz' else target_x[condition][:, col]
                    zt = scaler.transform(subset_target)
                    for name, sp in supports.items():
                        model, warns = fit_one('logistic_domain_balanced', np.r_[zs, zt[sp]],
                                                np.r_[source_y, y[target[sp]]], len(zs))
                        assert not warns
                        pred = model.predict(zt[qp])
                        if group == 'all_0_12800Hz' and name == SUPPORTS[0]:
                            prior = [r['prediction'] for r in previous['predictions'] if r['offset'] == 6 and
                                     r['support_per_class'] == 8 and r['condition'] == condition and
                                     r['method'] == 'logistic_domain_balanced']
                            np.testing.assert_array_equal(pred, prior)
                            anchors += 1
                        rows.append({'fold': fold, 'group': group, 'bands': len(bands), 'condition': condition,
                                     'support': name, 'support_class_counts': np.bincount(y[target[sp]], minlength=8).tolist(),
                                     **score(y[query], pred)})
            print(f'fold {fold} complete', flush=True)
    dump(OUT / 'summary.json', {'protocol': protocol, 'metrics': rows,
                               'raw_anchor_previous_groups': anchors,
                               'runtime_seconds': time.perf_counter() - start})
    print(f'COMPLETE groups={len(rows)} anchors={anchors} seconds={time.perf_counter()-start:.1f}', flush=True)


if __name__ == '__main__':
    main()
