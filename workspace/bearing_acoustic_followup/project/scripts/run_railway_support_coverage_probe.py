"""Offline diagnostic: early contiguous versus time-spread labeled supports.

Query windows are identical for both strategies and both budgets; every possible
support position and its +/-2 neighbors are removed from that shared query set.
No support is selected from a score, feature, prediction, or true class outcome.
"""
from __future__ import annotations
import csv
import json
import sys
import time
from pathlib import Path
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from run_railway_matched_nonlinear_probe import (feat, dump, sha, load_noise, score, fit_one,
    SEED, METHODS, CONDITIONS, mix, paired_assignment, indices_for_fold)

OUT = ROOT / 'results' / 'railway_support_coverage_probe_20261203'
POSITIONS = {'prefix': {4: [0, 1, 2, 3], 8: list(range(8))},
             'spread': {4: [0, 17, 34, 51], 8: [0, 1, 17, 18, 34, 35, 51, 52]}}


def main():
    begin = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = {
        'date': '2026-12-03', 'task': 'Offline, class-record-stratified retrospective support coverage diagnostic',
        'hypothesis': 'The earliest few seconds do not cover class-specific temporal evolution; label placement may matter more than weight or classifier complexity.',
        'source': 'private railway eight-class split==0 only; same five time folds as previous probes',
        'support_positions_zero_based_within_block': POSITIONS,
        'query_rule': 'common query across both budgets AND both strategies; remove union of all candidate supports and two time positions on EACH side',
        'query_expected': '40 per class / 320 per fold, no dropped errors or score-dependent selection',
        'comparison': '5 fixed classifiers from matched_nonlinear, same augmentation and source-fitted scaler; clean-only LDA additionally reported as an explicitly separate anchor',
        'label_budget': '4/8 labels per class; class-stratified recorded data. This is NOT a label-free class-balanced acquisition policy.',
        'timing_information': 'Spread supports include labels observed later than some queries. Offline adaptation only, not causal online/startup calibration.',
        'selection': 'All positions and classifiers fixed before this run; no query labels in fitting or support selection. All combinations reported.',
        'conditions': CONDITIONS, 'methods': METHODS, 'C': 1.0, 'rbf_gamma': 1.0 / 128,
        'source_training': 'same clean plus one fixed -10/-15 dB training-noise augmentation as matched_nonlinear',
        'target_noise': 'same paired mixtures as matched_nonlinear; support and query both observed under each condition; no clean support in noisy tasks',
        'limits': ['Repeatedly explored same-record development blocks, not independent bearing generalization.',
                   'Common query has 320 rows rather than previous 464; do not subtract scores across the two protocols.',
                   'Supports and queries are guarded by two positions, but temporal dependence can extend beyond this interval.',
                   'A positive result would support better offline labeling coverage, not algorithm novelty or journal readiness.',
                   'One noise realization per segment; no external bearing test.'],
        'script_sha256': sha(Path(__file__)),
        'dependency_sha256': sha(ROOT / 'scripts/run_railway_matched_nonlinear_probe.py'),
    }
    # JSON normalizes integer keys; compare the same representation on resume.
    protocol = json.loads(json.dumps(protocol))
    if (OUT / 'protocol.json').exists():
        assert json.loads((OUT / 'protocol.json').read_text(encoding='utf-8')) == protocol
    dump(OUT / 'protocol.json', protocol)
    if (OUT / 'summary.json').exists():
        print('Already complete; existing result retained.', flush=True)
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
    allrows, allpred, warnings_all = [], [], []
    with threadpool_limits(limits=2):
        for fold in range(5):
            checkpoint = OUT / f'fold{fold:02d}.json'
            if checkpoint.exists():
                done = json.loads(checkpoint.read_text(encoding='utf-8'))
                allrows.extend(done['metrics']); allpred.extend(done['predictions']); warnings_all.extend(done['warnings'])
                continue
            t0 = time.perf_counter()
            source, target, positions, guards = indices_for_fold(y, split, seg, fold)
            assert len(positions) == 68
            reserved = set(POSITIONS['prefix'][8]) | set(POSITIONS['spread'][8])
            excluded = {j for p in reserved for j in range(max(0, p - 2), min(len(positions), p + 3))}
            qpositions = sorted(set(range(len(positions))) - excluded)
            query = target[np.isin(seg[target], np.asarray(positions)[qpositions])]
            np.testing.assert_array_equal(np.bincount(y[query], minlength=8), np.full(8, 40))
            si = np.array([lookup[int(i)] for i in source]); ti = np.array([lookup[int(i)] for i in target])
            qp = np.flatnonzero(np.isin(target, query))
            pools, noise_receipt = load_noise(fold)
            seed = SEED + 1009 * fold
            source_assignment = paired_assignment(seg[source], len(pools['train']), seed)
            source_positions = np.unique(seg[source])
            snrs = np.resize(np.array([-10, -15]), len(source_positions))
            np.random.default_rng(seed + 55).shuffle(snrs)
            snr_lookup = dict(zip(source_positions.tolist(), snrs.tolist()))
            source_snr = np.array([snr_lookup[int(s)] for s in seg[source]])
            mixed, measured = mix(wave[si], pools['train'][source_assignment], source_snr)
            np.testing.assert_allclose(measured, source_snr, atol=1e-6)
            source_feat = np.concatenate([clean[si], feat(mixed)])
            source_labels = np.tile(y[source], 2)
            scaler = StandardScaler().fit(source_feat)
            zs = scaler.transform(source_feat)
            anchor_scaler = StandardScaler().fit(clean[si])
            zclean_source = anchor_scaler.transform(clean[si])
            target_assignment = paired_assignment(seg[target], len(pools['val']), 20261126 + 100 + fold)
            target_feat = {'clean': clean[ti]}
            for snr in (-10, -15):
                mixed, measured = mix(wave[ti], pools['val'][target_assignment], snr)
                np.testing.assert_allclose(measured, snr, atol=1e-6)
                target_feat[f'{snr}dB'] = feat(mixed)
            del mixed, pools
            receipt = {'fold': fold, 'source_indices': source.tolist(), 'target_indices': target.tolist(),
                       'query_indices': query.tolist(), 'excluded_positions': sorted(excluded), 'source_guards': guards,
                       'supports': [], 'source_noise_assignment': source_assignment.tolist(),
                       'source_snrs': source_snr.tolist(), 'target_noise_assignment': target_assignment.tolist(), 'noise_pools': noise_receipt}
            # Noise recipes must exactly match the first experiment for the same fold.
            prior = json.loads((ROOT / f'results/railway_matched_nonlinear_probe_20261203/fold{fold:02d}_receipt.json').read_text(encoding='utf-8'))
            for field in ['source_indices', 'target_indices', 'source_noise_assignment', 'source_snrs', 'target_noise_assignment', 'noise_pools']:
                assert receipt[field] == prior[field], field
            rows, predictions, warns = [], [], []
            for k in (4, 8):
                for strategy in ('prefix', 'spread'):
                    support = target[np.isin(seg[target], np.asarray(positions)[POSITIONS[strategy][k]])]
                    sp = np.flatnonzero(np.isin(target, support))
                    np.testing.assert_array_equal(np.bincount(y[support], minlength=8), np.full(8, k))
                    assert not np.intersect1d(support, query).size and not np.intersect1d(source, target).size
                    assert np.min(np.abs(seg[query, None] - seg[support][None, :])) > 2
                    receipt['supports'].append({'k': k, 'strategy': strategy, 'indices': support.tolist()})
                    for condition in CONDITIONS:
                        zt = scaler.transform(target_feat[condition])
                        xx = np.concatenate([zs, zt[sp]])
                        yy = np.r_[source_labels, y[support]]
                        methods = METHODS + (['clean_only_lda_anchor'] if condition == 'clean' else [])
                        for method in methods:
                            tm = time.perf_counter()
                            if method == 'clean_only_lda_anchor':
                                zc = anchor_scaler.transform(clean[ti])
                                model = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').fit(
                                    np.r_[zclean_source, zc[sp]], np.r_[y[source], y[support]])
                                pred = model.predict(zc[qp]); fit_warnings = []
                            else:
                                model, fit_warnings = fit_one(method, xx, yy, len(zs))
                                pred = model.predict(zt[qp])
                            row = {'fold': fold, 'support_per_class': k, 'strategy': strategy, 'condition': condition,
                                   'method': method, **score(y[query], pred), 'fit_predict_seconds': time.perf_counter() - tm}
                            rows.append(row)
                            predictions.extend({'fold': fold, 'support_per_class': k, 'strategy': strategy, 'condition': condition,
                                                'method': method, 'array_index': int(ix), 'label': int(label), 'prediction': int(p)}
                                               for ix, label, p in zip(query, y[query], pred))
                            warns.extend({'fold': fold, 'k': k, 'strategy': strategy, 'condition': condition, 'method': method, 'warning': w} for w in fit_warnings)
                            if fold == 0:
                                print(f"fold0 k={k} {strategy} {condition} {method} F1={row['macro_f1']:.4f} healthy={row['healthy_recall']:.3f}", flush=True)
            dump(OUT / f'fold{fold:02d}_receipt.json', receipt)
            done = {'metrics': rows, 'predictions': predictions, 'warnings': warns, 'seconds': time.perf_counter() - t0}
            dump(checkpoint, done)
            allrows.extend(rows); allpred.extend(predictions); warnings_all.extend(warns)
            print(f'FOLD {fold} COMPLETE {done["seconds"]:.1f}s', flush=True)
    for filename, records in [('fold_metrics.csv', allrows), ('predictions.csv', allpred)]:
        with (OUT / filename).open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    dump(OUT / 'summary.json', {'protocol': protocol, 'fold_metrics': allrows, 'warnings': warnings_all,
                               'same_noise_as_matched_probe': True, 'runtime_seconds_this_invocation': time.perf_counter() - begin})
    print(f'COMPLETE rows={len(allrows)} warnings={len(warnings_all)} time={time.perf_counter()-begin:.1f}', flush=True)


if __name__ == '__main__':
    main()

