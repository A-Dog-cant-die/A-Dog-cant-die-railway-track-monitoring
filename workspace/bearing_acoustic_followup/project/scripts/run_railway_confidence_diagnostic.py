"""Descriptive confidence/error ranking audit, not a calibrated rejection method."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from run_railway_matched_nonlinear_probe import feat, dump, sha, load_noise, mix, fit_one, score

OUT = ROOT / 'results/railway_confidence_diagnostic_20261203'
REFERENCE = ROOT / 'results/railway_support_noise_repeat_probe_20261203'


def ranking_metrics(y, pred, confidence):
    """Fixed empirical coverage ranks; query labels used only for reporting."""
    correct = pred == y
    order = np.argsort(-confidence, kind='stable')
    risks = np.cumsum(~correct[order]) / np.arange(1, len(y) + 1)
    rows = []
    for coverage in (1.0, .9, .8, .5):
        count = int(np.ceil(coverage * len(y)))
        accepted = np.zeros(len(y), dtype=bool)
        accepted[order[:count]] = True
        class_coverage = [float(accepted[y == c].mean()) for c in range(8)]
        # Refusal counts as not diagnosed: these use ALL true-class windows.
        effective_recall = [float((accepted & correct)[y == c].mean()) for c in range(8)]
        rows.append({'requested_coverage': coverage, 'actual_coverage': count / len(y),
                     'accepted_error_rate': float((~correct[accepted]).mean()),
                     'class_coverage': class_coverage,
                     'effective_class_recall': effective_recall})
    return {'error_detection_auroc': float(roc_auc_score(~correct, -confidence))
            if 0 < correct.sum() < len(y) else None,
            'aurc': float(risks.mean()), 'risk_at_coverage': rows,
            'fraction_confident_wrong_0p9': float(((confidence >= .9) & ~correct).mean()),
            'healthy_wrong_mean_confidence': float(confidence[(y == 0) & ~correct].mean())
            if ((y == 0) & ~correct).any() else None}


def main():
    start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = {
        'date': '2026-12-03', 'purpose': 'Test whether confidence ranks existing errors; no new model or deployment guarantee.',
        'data': 'Only historical bearing split 0; five guarded temporal development folds, not independent bearings.',
        'labels': 'Eight labels per class at spread offset 6; offline class-stratified schedule.',
        'query': 'Same 176 rows per fold and three target-noise assignments as support_noise_repeat.',
        'model': 'Exact domain-balanced LogisticRegression C=1, same clean plus noisy source and source scaler.',
        'confidence': 'Maximum predicted class probability; uncalibrated.',
        'selection': 'Fixed descriptive coverage 100/90/80/50 percent; no threshold selected from query labels.',
        'interpretation': 'Ranking diagnostic only. Query confidence quantiles are empirical, not source-calibrated deployment thresholds or conformal guarantees. Effective recall counts rejection as not diagnosed.',
        'script_sha256': sha(Path(__file__)),
    }
    if (OUT / 'summary.json').exists():
        assert json.loads((OUT / 'protocol.json').read_text(encoding='utf-8')) == protocol
        print('Already complete; retained.', flush=True)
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
    metrics, observations, warnings = [], [], []
    anchors = 0
    with threadpool_limits(limits=2):
        for fold in range(5):
            receipt = json.loads((REFERENCE / f'fold{fold:02d}_receipt.json').read_text(encoding='utf-8'))
            old = json.loads((REFERENCE / f'fold{fold:02d}.json').read_text(encoding='utf-8'))
            source, target, query = [np.array(receipt[n + '_indices']) for n in ('source', 'target', 'query')]
            si = np.array([lookup[int(v)] for v in source])
            ti = np.array([lookup[int(v)] for v in target])
            qp = np.flatnonzero(np.isin(target, query))
            support = target[np.isin(seg[target], receipt['support_schedules']['6']['8'])]
            sp = np.flatnonzero(np.isin(target, support))
            assert np.all(split[np.r_[source, target]] == 0)
            assert len(query) == 176 and len(support) == 64
            assert np.min(np.abs(seg[query, None] - seg[support][None, :])) > 2
            pools, noise_receipt = load_noise(fold)
            assert noise_receipt == receipt['noise_pools']
            noisy, measured = mix(wave[si], pools['train'][receipt['source_noise_assignment']],
                                  np.array(receipt['source_snr']))
            np.testing.assert_allclose(measured, receipt['source_snr'], atol=1e-6)
            source_x = np.r_[clean[si], feat(noisy)]
            scaler = StandardScaler().fit(source_x)
            zs = scaler.transform(source_x)
            source_y = np.tile(y[source], 2)
            conditions = {'clean': clean[ti]}
            for rep in range(3):
                assignment = receipt['target_noise_receipts'][str(rep)]['assignment']
                for snr in (-10, -15):
                    mixed, measured = mix(wave[ti], pools['val'][assignment], snr)
                    np.testing.assert_allclose(measured, snr, atol=1e-6)
                    conditions[f'{snr}dB_r{rep}'] = feat(mixed)
            for condition, raw in conditions.items():
                zt = scaler.transform(raw)
                model, warn = fit_one('logistic_domain_balanced', np.r_[zs, zt[sp]],
                                       np.r_[source_y, y[support]], len(zs))
                warnings += warn
                prob = model.predict_proba(zt[qp])
                pred = model.classes_[prob.argmax(axis=1)]
                oldrows = [r for r in old['predictions'] if r['offset'] == 6 and
                           r['support_per_class'] == 8 and r['condition'] == condition and
                           r['method'] == 'logistic_domain_balanced']
                assert [r['array_index'] for r in oldrows] == query.tolist()
                np.testing.assert_array_equal(pred, [r['prediction'] for r in oldrows])
                anchors += 1
                conf = prob.max(axis=1)
                metrics.append({'fold': fold, 'condition': condition, **score(y[query], pred),
                                **ranking_metrics(y[query], pred, conf)})
                observations.append({'fold': fold, 'condition': condition,
                                     'query_indices': query.tolist(), 'labels': y[query].tolist(),
                                     'predictions': pred.tolist(), 'probabilities': prob.tolist()})
                if fold == 0:
                    r = metrics[-1]
                    print(f"fold0 {condition}: F1={r['macro_f1']:.3f}, error-AUROC={r['error_detection_auroc']}, AURC={r['aurc']:.3f}", flush=True)
            print(f'fold {fold} complete', flush=True)
    dump(OUT / 'observations_private.json', observations)
    dump(OUT / 'summary.json', {'protocol': protocol, 'metrics': metrics, 'warnings': warnings,
                              'exact_prediction_anchor_groups': anchors, 'runtime_seconds': time.perf_counter() - start})
    print(f'COMPLETE: {anchors} exact prediction anchors; warnings={len(warnings)}', flush=True)


if __name__ == '__main__':
    main()

