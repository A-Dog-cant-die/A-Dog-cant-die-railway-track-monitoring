"""Source-only class discrimination versus paired-noise feature diagnostic.

No target-query label is used to select features. All preset variants,
folds, support modes, and noise conditions are reported.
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

OUT = ROOT / 'results/railway_source_feature_tradeoff_probe_20261204'
REF = ROOT / 'results/railway_support_noise_repeat_probe_20261203'
METHODS = ['all128', 'class_top64', 'class_noise_top64']
CONDITIONS = ['clean', '-10dB_r0', '-15dB_r0']
SUPPORTS = ['oracle_class8_offset6', 'random_global64']


def source_only_subsets(zs, source_labels):
    n = len(source_labels)
    clean = zs[:n]
    noisy = zs[n:]
    assert len(zs) == 2 * n and clean.shape[1] == 128
    means = np.stack([clean[source_labels == k].mean(axis=0) for k in range(8)])
    between = np.var(means, axis=0)
    within = np.mean(np.stack([np.var(clean[source_labels == k], axis=0) for k in range(8)]), axis=0)
    nuisance = np.mean((noisy - clean) ** 2, axis=0)
    signal = between / (within + 1e-6)
    adjusted = between / (within + nuisance + 1e-6)
    def best64(values):
        # Stable tie order, then restore original feature order for the fit.
        return np.sort(np.lexsort((np.arange(128), -values))[:64])
    return {'all128': np.arange(128), 'class_top64': best64(signal),
            'class_noise_top64': best64(adjusted)}, {
        'mean_signal': float(signal.mean()), 'mean_nuisance': float(nuisance.mean()),
        'selected_overlap': int(len(np.intersect1d(best64(signal), best64(adjusted)))),
    }


def main():
    start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = {
        'date': '2026-12-04', 'task': 'Source-only feature discrimination and paired-noise tradeoff diagnostic',
        'bearing_partition': 'historical split 0 only; five previously viewed temporal development folds',
        'features': 'Hamming 512, hop 256, non-DC bins grouped four per 200-Hz band; mean and std across time',
        'methods': {
            'all128': 'all source-standardized 128 features',
            'class_top64': 'top 64 by between-class/within-class variance on clean source',
            'class_noise_top64': 'top 64 by between-class/(within-class+paired-noise displacement) on source',
        },
        'source': 'clean plus same single noisy augmentation per source window as earlier repeat experiment',
        'target': 'clean/-10/-15 dB with target noise assignment repeat 0; same 176 queries/fold',
        'supports': SUPPORTS,
        'fit': 'StandardScaler on all source clean+noisy features only; balanced source/target LogisticRegression C=1',
        'selection': 'The 64 selected features use source data and source labels only. All methods, folds, conditions, and support modes reported.',
        'interpretation': 'Feature tradeoff diagnostic only; no new method or independent bearing claim.',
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
    source_diagnostics = []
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
            scaler = StandardScaler().fit(source_x)
            zs = scaler.transform(source_x)
            chosen, source_diag = source_only_subsets(zs, y[source])
            source_diagnostics.append({'fold': fold, **source_diag})
            for method, col in chosen.items():
                # Preserve the original numerical path for the all-feature anchor.
                subset_source = zs if method == 'all128' else zs[:, col]
                for condition in CONDITIONS:
                    zt_full = scaler.transform(target_x[condition])
                    zt = zt_full if method == 'all128' else zt_full[:, col]
                    for name, sp in supports.items():
                        model, warns = fit_one('logistic_domain_balanced', np.r_[subset_source, zt[sp]],
                                                np.r_[source_y, y[target[sp]]], len(subset_source))
                        assert not warns
                        pred = model.predict(zt[qp])
                        if method == 'all128' and name == SUPPORTS[0]:
                            prior = [r['prediction'] for r in previous['predictions'] if r['offset'] == 6 and
                                     r['support_per_class'] == 8 and r['condition'] == condition and
                                     r['method'] == 'logistic_domain_balanced']
                            np.testing.assert_array_equal(pred, prior)
                            anchors += 1
                        rows.append({'fold': fold, 'method': method, 'features': len(col), 'condition': condition,
                                     'support': name, 'support_class_counts': np.bincount(y[target[sp]], minlength=8).tolist(),
                                     **score(y[query], pred)})
            print(f'fold {fold} complete', flush=True)
    dump(OUT / 'summary.json', {'protocol': protocol, 'metrics': rows, 'source_diagnostics': source_diagnostics,
                               'raw_anchor_previous_groups': anchors,
                               'runtime_seconds': time.perf_counter() - start})
    print(f'COMPLETE groups={len(rows)} anchors={anchors} seconds={time.perf_counter()-start:.1f}', flush=True)


if __name__ == '__main__':
    main()
