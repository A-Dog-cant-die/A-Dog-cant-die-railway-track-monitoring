"""One-shot target label acquisition pilot with a global label budget.

Acquisition sees pool features and source-model probabilities, never pool labels.
Noise whitening is a simple mechanism probe, not an asserted new algorithm.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from run_railway_matched_nonlinear_probe import feat, dump, sha, load_noise, mix, fit_one, score

OUT = ROOT / 'results/railway_label_budget_headroom_20261203'
REF = ROOT / 'results/railway_support_noise_repeat_probe_20261203'
METHODS = []


def kcenter_order(x, n):
    # Deterministic start near the pool centroid, then farthest-first traversal.
    center = x.mean(axis=0)
    first = int(np.argmin(np.sum((x - center) ** 2, axis=1)))
    chosen, distances = [], np.full(len(x), np.inf)
    ix = first
    for _ in range(n):
        chosen.append(ix)
        distances = np.minimum(distances, np.sum((x - x[ix]) ** 2, axis=1))
        distances[chosen] = -np.inf
        ix = int(np.argmax(distances))
    return np.array(chosen)


def acquisition_order(x, prob, method, whitening, seed):
    # Intentionally no label, segment, filename, or record argument.
    if method.startswith('random'):
        return np.random.default_rng(seed + int(method[-1])).permutation(len(x))[:64]
    if method == 'least_confidence':
        return np.argsort(prob.max(axis=1), kind='stable')[:64]
    if method == 'kcenter':
        return kcenter_order(x, 64)
    if method == 'noise_whitened_kcenter':
        return kcenter_order(x @ whitening, 64)
    raise ValueError(method)


def main():
    start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = {
        'date': '2026-12-03', 'purpose': 'Privileged all-pool-label diagnostic: is target-label scarcity sufficient to explain the failure of the fixed representation? Not a fair same-budget method or an information-theoretic ceiling.',
        'private_partition': 'Historical split 0 only; repeatedly viewed development recordings.',
        'query': 'Same fixed 176 windows/fold as prior repeat experiment.',
        'pool': 'All target windows at least three segment positions from any query; identical for every method. Pool order randomly permuted before acquisition.',
        'budget': 'All eligible pool labels versus the prior 64-label privileged placement. Every condition keeps its own noisy observations; no clean target labels or waveforms supplied to noisy tasks.',
        'methods': METHODS, 'noise': 'Clean and -10/-15 dB, target noise repeat 0 only; paired methods and folds.',
        'source': 'Same clean plus one matched-noise augmentation; source-only scaler and source-only LR for acquisition confidence.',
        'fit': 'Same domain-balanced LR C=1, source/support total weight 50:50. No hyperparameter selection.',
        'whitening': 'Covariance of centered paired source noisy-minus-clean standardized features; ridge=trace(cov)/128. Symmetric inverse square root used ONLY for acquisition distances; common classifier unchanged.',
        'anchor': 'Existing class-balanced 8-per-class offset6 labels are privileged oracle placement; reported separately, not an eligible acquisition method.',
        'label_access': 'Acquisition function receives only shuffled pool features, source probabilities, whitening matrix and fixed seed. Pool labels revealed after selected indices fixed.',
        'limits': ['Offline pool-based pilot, not online deployment or an active-learning paper reproduction.',
                   'One target-noise assignment; random-acquisition repeats are not independent bearing replicates.',
                   'Known labels serve as a simulated perfect annotation oracle; no human annotation cost or noise measured.',
                   'Noise-whitened diversity is a mechanism probe, not established novelty.',
                   'No guarantee that synthetic source-noise sensitivity captures real target interference.'],
        'script_sha256': sha(Path(__file__)),
    }
    if (OUT / 'summary.json').exists():
        assert json.loads((OUT / 'protocol.json').read_text(encoding='utf-8')) == protocol
        print('Already complete.', flush=True)
        return
    dump(OUT / 'protocol.json', protocol)
    (OUT / 'script_snapshot.py').write_bytes(Path(__file__).read_bytes())
    y = np.load(ROOT / 'data/bearing_labels.npy')
    split = np.load(ROOT / 'data/bearing_split.npy')
    seg = np.load(ROOT / 'data/bearing_segment.npy')
    allowed = np.flatnonzero(split == 0)
    lookup = {int(v): i for i, v in enumerate(allowed)}
    mmap = np.load(ROOT / 'data/bearing_signals.npy', mmap_mode='r')
    wave = np.asarray(mmap[allowed], dtype=np.float32)
    del mmap
    clean = feat(wave)
    all_metrics, private_records, warnings, anchors = [], [], [], 0
    with threadpool_limits(limits=2):
        for fold in range(5):
            receipt = json.loads((REF / f'fold{fold:02d}_receipt.json').read_text(encoding='utf-8'))
            previous = json.loads((REF / f'fold{fold:02d}.json').read_text(encoding='utf-8'))
            source, target, query = [np.array(receipt[n + '_indices']) for n in ('source', 'target', 'query')]
            si = np.array([lookup[int(v)] for v in source])
            ti = np.array([lookup[int(v)] for v in target])
            qp = np.flatnonzero(np.isin(target, query))
            eligible = np.min(np.abs(seg[target, None] - np.unique(seg[query])[None, :]), axis=1) > 2
            pp = np.flatnonzero(eligible)
            np.random.default_rng(20261203 + fold).shuffle(pp)
            assert len(pp) >= 64 and not np.intersect1d(target[pp], query).size
            assert np.all(split[np.r_[source, target]] == 0)
            pools, nr = load_noise(fold)
            assert nr == receipt['noise_pools']
            mixed, measured = mix(wave[si], pools['train'][receipt['source_noise_assignment']], np.array(receipt['source_snr']))
            np.testing.assert_allclose(measured, receipt['source_snr'], atol=1e-6)
            source_noisy = feat(mixed)
            source_x = np.r_[clean[si], source_noisy]
            scaler = StandardScaler().fit(source_x)
            zs = scaler.transform(source_x)
            sy = np.tile(y[source], 2)
            delta = scaler.transform(source_noisy) - scaler.transform(clean[si])
            cov = np.cov(delta, rowvar=False)
            ridge = float(np.trace(cov) / cov.shape[0])
            vals, vecs = np.linalg.eigh(cov)
            whitening = (vecs * (np.maximum(vals, 0) + max(ridge, 1e-8)) ** -.5) @ vecs.T
            src_model, ww = fit_one('logistic_uniform', zs, sy, len(zs))
            warnings += ww
            conditions = {'clean': clean[ti]}
            for snr in (-10, -15):
                assignment = receipt['target_noise_receipts']['0']['assignment']
                mixed, measured = mix(wave[ti], pools['val'][assignment], snr)
                np.testing.assert_allclose(measured, snr, atol=1e-6)
                conditions[f'{snr}dB_r0'] = feat(mixed)
            fold_records = []
            for condition, raw in conditions.items():
                zt = scaler.transform(raw)
                probability = src_model.predict_proba(zt[pp])
                selected_orders = {m: pp[acquisition_order(zt[pp], probability, m, whitening, 20261203 + 1009 * fold)] for m in METHODS}
                oracle = np.flatnonzero(np.isin(seg[target], receipt['support_schedules']['6']['8']))
                assert set(oracle).issubset(set(pp))
                for method, order in [('all_pool_labels', pp), ('oracle_class8_offset6', oracle)]:
                    for budget in ([len(pp)] if method == 'all_pool_labels' else [64]):
                        chosen = order[:budget]
                        # This is the first access to labels of the selected target windows.
                        selected_labels = y[target[chosen]]
                        assert len(np.unique(chosen)) == budget
                        model, ww = fit_one('logistic_domain_balanced', np.r_[zs, zt[chosen]],
                                            np.r_[sy, selected_labels], len(zs))
                        warnings += ww
                        pred = model.predict(zt[qp])
                        if method.startswith('oracle'):
                            old = [r for r in previous['predictions'] if r['offset'] == 6 and r['support_per_class'] == 8 and r['condition'] == condition and r['method'] == 'logistic_domain_balanced']
                            np.testing.assert_array_equal(pred, [r['prediction'] for r in old])
                            anchors += 1
                        row = {'fold': fold, 'condition': condition, 'method': method, 'budget': budget,
                               'pool_size': len(pp), 'selected_class_counts': np.bincount(selected_labels, minlength=8).tolist(),
                               **score(y[query], pred)}
                        all_metrics.append(row)
                        fold_records.append({'condition': condition, 'method': method, 'budget': budget,
                                             'selected_indices': target[chosen].tolist(),
                                             'query_indices': query.tolist(), 'labels': y[query].tolist(),
                                             'predictions': pred.tolist()})
                        if fold == 0:
                            print(f"fold0 {condition} {method}: F1={row['macro_f1']:.3f}, healthy={row['healthy_recall']:.3f}, counts={row['selected_class_counts']}", flush=True)
            dump(OUT / f'fold{fold:02d}_private.json', {'source_indices': source.tolist(), 'pool_indices': target[pp].tolist(),
                 'query_indices': query.tolist(), 'whitening_ridge': ridge, 'records': fold_records})
            print(f'fold {fold} complete', flush=True)
    dump(OUT / 'summary.json', {'protocol': protocol, 'metrics': all_metrics, 'warnings': warnings,
         'oracle_exact_prediction_anchors': anchors, 'runtime_seconds': time.perf_counter() - start})
    print(f'COMPLETE {len(all_metrics)} groups; oracle anchors={anchors}, warnings={len(warnings)}', flush=True)


if __name__ == '__main__':
    main()

