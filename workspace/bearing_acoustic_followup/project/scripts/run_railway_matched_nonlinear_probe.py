"""Fixed ablation of target weighting and nonlinear boundaries on private data.

All five classifiers get identical source augmentation and target observations.
This is an exploratory classical baseline screen, not a proposed new method.
"""
from __future__ import annotations
import csv
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from run_internal_blocked_representation_screen import indices_for_fold
from run_railway_temporal_linear_probe import raw_log_stft, summaries
from run_baseline import mix, paired_assignment

OUT = ROOT / 'results' / 'railway_matched_nonlinear_probe_20261203'
SEED = 20261203
METHODS = ['append_lda', 'logistic_uniform', 'logistic_domain_balanced',
           'rbf_uniform', 'rbf_domain_balanced']
CONDITIONS = ['clean', '-10dB', '-15dB']


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def feat(wave):
    return summaries(raw_log_stft(wave))['raw_log_mean_std']


def load_noise(fold):
    """Same category/source rules as prior pipeline, only load train/val arrays."""
    manifest = pd.read_csv(ROOT / 'data/noise_manifest.csv', dtype={'source_id': str})
    manifest['esc50_class'] = manifest['esc50_class'].astype(int)
    manifest['noise_index'] = pd.to_numeric(manifest['noise_index'], errors='coerce')
    included = manifest[manifest.status.astype(str).str.lower().eq('included')].copy()
    assert sorted(included.esc50_class.unique().tolist()) == list(range(50))
    cnt = included.groupby('source_id').esc50_class.nunique()
    bad_ids = set(cnt[cnt > 1].index)
    hashes = included.groupby('source_audio_sha256').agg(
        sources=('source_id', 'nunique'), pools=('pool', 'nunique'), classes=('esc50_class', 'nunique'))
    bad_hashes = set(hashes.index[(hashes > 1).any(axis=1)])
    bad_ids.update(included.loc[included.source_audio_sha256.isin(bad_hashes), 'source_id'])
    clean = included[~included.source_id.isin(bad_ids) & ~included.source_audio_sha256.isin(bad_hashes)]
    blocks = np.array_split(np.random.default_rng(20261126).permutation(50), 5)
    target_classes = set(map(int, blocks[(fold + 1) % 5]))
    reserved_classes = set(map(int, blocks[fold]))
    class_sets = {'train': set(range(50)) - target_classes - reserved_classes, 'val': target_classes}
    pools, receipts, idsets, hashsets = {}, {}, {}, {}
    for key, poolname in [('train', 'train'), ('val', 'validation')]:
        raw = np.load(ROOT / f'data/noise_{key}.npy', mmap_mode='r')
        allrows = included[included.pool.astype(str).str.lower().eq(poolname)].sort_values('noise_index')
        np.testing.assert_array_equal(allrows.noise_index.to_numpy(dtype=int), np.arange(len(raw)))
        rows = clean[clean.pool.astype(str).str.lower().eq(poolname) & clean.esc50_class.isin(class_sets[key])].sort_values('noise_index')
        ix = rows.noise_index.to_numpy(dtype=int)
        pools[key] = np.asarray(raw[ix], dtype=np.float32)
        idsets[key] = set(rows.source_id)
        hashsets[key] = set(rows.source_audio_sha256)
        receipts[key] = {'raw_pool_indices': ix.tolist(), 'classes': sorted(class_sets[key]),
                         'source_ids': rows.source_id.tolist(), 'source_audio_sha256': rows.source_audio_sha256.tolist()}
    assert not idsets['train'] & idsets['val'] and not hashsets['train'] & hashsets['val']
    assert not class_sets['train'] & class_sets['val']
    return pools, receipts


def weights(ns, nt):
    n = ns + nt
    w = np.r_[np.full(ns, n / (2 * ns)), np.full(nt, n / (2 * nt))]
    np.testing.assert_allclose([w[:ns].sum(), w[ns:].sum()], [n / 2, n / 2])
    np.testing.assert_allclose(w.sum(), n)
    return w


def score(labels, pred):
    cm = confusion_matrix(labels, pred, labels=np.arange(8))
    rec = np.diag(cm) / cm.sum(axis=1)
    return {'macro_f1': float(f1_score(labels, pred, labels=np.arange(8), average='macro', zero_division=0)),
            'balanced_accuracy': float(rec.mean()), 'healthy_recall': float(rec[0]),
            'inner_mild_recall': float(rec[1]), 'outer_mild_recall': float(rec[4]),
            'inner_severe_recall': float(rec[3]), 'outer_severe_recall': float(rec[6]),
            'fault_to_healthy': float(np.mean(pred[labels != 0] == 0)),
            'class_recall': rec.tolist(), 'confusion_matrix': cm.tolist()}


def fit_one(method, x, y, ns):
    if method == 'append_lda':
        model = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')
    elif method.startswith('logistic'):
        model = LogisticRegression(C=1.0, max_iter=3000, tol=1e-4, solver='lbfgs', random_state=SEED)
    else:
        model = SVC(C=1.0, gamma=1.0 / 128, kernel='rbf', cache_size=256, tol=1e-3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        if method.endswith('domain_balanced'):
            model.fit(x, y, sample_weight=weights(ns, len(x) - ns))
        else:
            model.fit(x, y)
    if hasattr(model, 'fit_status_'):
        assert model.fit_status_ == 0
    return model, [str(w.message) for w in caught]


def main():
    begin = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = {
        'date': '2026-12-03', 'status': 'exploratory fixed-parameter ablation',
        'question': 'Are scarce target labels underweighted, and does a nonlinear boundary repair the early-block failure?',
        'private_signal_data': 'historical split==0 only, 2720 windows, five guarded time folds',
        'target_budgets': [4, 8], 'query': 'same 464 rows/fold, first eight time positions reserved and next two guarded',
        'features': '128 raw-log STFT time mean/std features; scaler fitted ONLY on each augmented source training set',
        'source_training': 'each source waveform once clean and once with fixed training-pool noise; SNR -10/-15 assigned by segment, shared across classes',
        'target_observation': 'support AND query observed at clean/-10/-15 dB separately; noisy tasks do not give models clean supports',
        'noise': 'ESC-50 external interference only; bearing signal and labels are private railway data. Training and target noise categories/source hashes disjoint. Noise test array not loaded.',
        'noise_pairing': 'same segment -> same noise index across classes; all methods share exact mixtures; support/query may share target noise source',
        'methods': METHODS, 'C': 1.0, 'rbf_gamma': 1.0 / 128,
        'weights': 'uniform=1; balanced source/target mass 50/50 with total mass equal to number of fit rows',
        'parameter_selection': 'none; all recipes fixed before scoring and all reported. No outer-query hyperparameter selection.',
        'comparability': 'Compare five methods WITHIN this run. Previous clean-only LDA is only an anchor; current LDA is retrained with identical augmentation as candidates.',
        'limits': ['Repeatedly explored development folds; no blind-test claim.',
                   'Physical bearings/acquisition groups unverified; windows/folds/noise draws are not independent bearings.',
                   'Every class has target fault labels; this is not healthy-reference-only adaptation.',
                   'Source/target temporal blocks can come from the same class recording; classwise time indices do not establish joint acquisition.',
                   'Single fixed noise realization per segment; no robust multi-realization inference or algorithmic novelty claim.'],
        'script_sha256': sha(Path(__file__)), 'sklearn': sklearn.__version__,
        'metadata_sha256': {name: sha(ROOT / 'data' / name) for name in ['bearing_labels.npy', 'bearing_split.npy', 'bearing_segment.npy', 'noise_manifest.csv']},
        'dependencies_sha256': {name: sha(ROOT / name) for name in ['run_baseline.py', 'scripts/run_internal_blocked_representation_screen.py', 'scripts/run_railway_temporal_linear_probe.py']},
    }
    if (OUT / 'protocol.json').exists():
        assert json.loads((OUT / 'protocol.json').read_text(encoding='utf-8')) == protocol, 'Protocol changed: use a new output version.'
    dump(OUT / 'protocol.json', protocol)
    if (OUT / 'summary.json').exists():
        print('Already complete; existing immutable result retained.', flush=True)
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
    clean_features = feat(wave)
    allrows, allpred, anchors, warning_rows = [], [], [], []
    with threadpool_limits(limits=2):
        for fold in range(5):
            checkpoint = OUT / f'fold{fold:02d}.json'
            if checkpoint.exists():
                done = json.loads(checkpoint.read_text(encoding='utf-8'))
                allrows.extend(done['metrics']); allpred.extend(done['predictions'])
                anchors.extend(done['clean_anchors']); warning_rows.extend(done['warnings'])
                continue
            t0 = time.perf_counter()
            source, target, positions, guards = indices_for_fold(y, split, seg, fold)
            query = target[np.isin(seg[target], positions[10:])]
            si = np.array([lookup[int(i)] for i in source]); ti = np.array([lookup[int(i)] for i in target])
            qp = np.flatnonzero(np.isin(target, query))
            assert len(query) == 464 and not np.intersect1d(source, target).size
            np.testing.assert_array_equal(np.bincount(y[query], minlength=8), np.full(8, 58))
            pools, noise_receipt = load_noise(fold)
            seed = SEED + 1009 * fold
            source_assignment = paired_assignment(seg[source], len(pools['train']), seed)
            source_positions = np.unique(seg[source])
            source_snrs = np.resize(np.array([-10, -15]), len(source_positions))
            np.random.default_rng(seed + 55).shuffle(source_snrs)
            snr_lookup = dict(zip(source_positions.tolist(), source_snrs.tolist()))
            source_snr_rows = np.array([snr_lookup[int(s)] for s in seg[source]])
            mixed, measured = mix(wave[si], pools['train'][source_assignment], source_snr_rows)
            np.testing.assert_allclose(measured, source_snr_rows, atol=1e-6)
            source_feat = np.concatenate([clean_features[si], feat(mixed)])
            source_labels = np.tile(y[source], 2)
            del mixed
            scaler = StandardScaler().fit(source_feat)
            zs = scaler.transform(source_feat)
            target_assignment = paired_assignment(seg[target], len(pools['val']), 20261126 + 100 + fold)
            target_features = {'clean': clean_features[ti]}
            for snr in (-10, -15):
                mixed, measured = mix(wave[ti], pools['val'][target_assignment], snr)
                np.testing.assert_allclose(measured, snr, atol=1e-6)
                target_features[f'{snr}dB'] = feat(mixed)
            del mixed, pools
            rec = {'fold': fold, 'source_indices': source.tolist(), 'target_indices': target.tolist(),
                   'query_indices': query.tolist(), 'guard_segments': guards, 'support_indices': {},
                   'source_noise_assignment': source_assignment.tolist(), 'source_snrs': source_snr_rows.tolist(),
                   'target_noise_assignment': target_assignment.tolist(), 'noise_pools': noise_receipt}
            rows, predrows, clean_anchors, warns = [], [], [], []
            for k in (4, 8):
                support = target[np.isin(seg[target], positions[:k])]
                sp = np.flatnonzero(np.isin(target, support))
                assert not np.intersect1d(query, support).size and min(seg[query]) > max(seg[support]) + 2
                np.testing.assert_array_equal(np.bincount(y[support], minlength=8), np.full(8, k))
                rec['support_indices'][str(k)] = support.tolist()
                anchor_scaler = StandardScaler().fit(clean_features[si])
                anchor_x = anchor_scaler.transform(np.concatenate([clean_features[si], clean_features[ti][sp]]))
                anchor = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').fit(anchor_x, np.r_[y[source], y[support]])
                anchor_pred = anchor.predict(anchor_scaler.transform(clean_features[ti][qp]))
                clean_anchors.append({'fold': fold, 'support_per_class': k, **score(y[query], anchor_pred)})
                for condition in CONDITIONS:
                    zt = scaler.transform(target_features[condition])
                    fit_x = np.concatenate([zs, zt[sp]])
                    fit_y = np.r_[source_labels, y[support]]
                    for method in METHODS:
                        tm = time.perf_counter()
                        model, warning_text = fit_one(method, fit_x, fit_y, len(zs))
                        pred = model.predict(zt[qp])
                        row = {'fold': fold, 'support_per_class': k, 'condition': condition, 'method': method,
                               **score(y[query], pred), 'fit_predict_seconds': time.perf_counter() - tm}
                        rows.append(row)
                        predrows.extend({'fold': fold, 'support_per_class': k, 'condition': condition, 'method': method,
                                         'array_index': int(ix), 'label': int(yy), 'prediction': int(pp)}
                                        for ix, yy, pp in zip(query, y[query], pred))
                        warns.extend({'fold': fold, 'k': k, 'condition': condition, 'method': method, 'warning': w} for w in warning_text)
                        print(f"fold={fold} k={k} {condition} {method} F1={row['macro_f1']:.4f} healthy={row['healthy_recall']:.3f} time={row['fit_predict_seconds']:.1f}s", flush=True)
            dump(OUT / f'fold{fold:02d}_receipt.json', rec)
            done = {'metrics': rows, 'predictions': predrows, 'clean_anchors': clean_anchors, 'warnings': warns, 'seconds': time.perf_counter() - t0}
            dump(checkpoint, done)
            allrows.extend(rows); allpred.extend(predrows); anchors.extend(clean_anchors); warning_rows.extend(warns)
            print(f'FOLD {fold} COMPLETE seconds={done["seconds"]:.1f}', flush=True)
    # Verify the clean anchor reproduces the earlier experiment on identical rows.
    old = json.loads((ROOT / 'results/railway_labeled_support_probe_20261202/summary.json').read_text(encoding='utf-8'))
    for a in anchors:
        prev = next(r for r in old['fold_metrics'] if r['fold'] == a['fold'] and r['support_per_class'] == a['support_per_class'] and r['method'] == 'append_support_lda')
        np.testing.assert_allclose(a['macro_f1'], prev['macro_f1'], atol=1e-12)
        np.testing.assert_array_equal(a['confusion_matrix'], prev['confusion_matrix'])
    for filename, records in [('fold_metrics.csv', allrows), ('predictions.csv', allpred)]:
        with (OUT / filename).open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    dump(OUT / 'summary.json', {'protocol': protocol, 'fold_metrics': allrows, 'clean_anchors': anchors,
                               'warnings': warning_rows, 'clean_anchor_matches_previous': True,
                               'runtime_seconds_this_invocation': time.perf_counter() - begin})
    print(f'COMPLETE metrics={len(allrows)} warnings={len(warning_rows)} seconds={time.perf_counter()-begin:.1f}', flush=True)


if __name__ == '__main__':
    main()

