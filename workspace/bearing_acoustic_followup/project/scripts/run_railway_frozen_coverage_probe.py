"""Exploratory frozen-CNN follow-up on the exact support-coverage mixtures.

Checkpoint epochs were previously chosen on these development blocks. Thus this
is a diagnostic for deciding what to retrain, not a valid blind confirmation.
"""
from __future__ import annotations
import csv
import json
import sys
import time
import warnings
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import deep_stft_unseen_noise_repeats as pipe
from run_railway_matched_nonlinear_probe import dump, sha, load_noise, score, weights, mix
from run_railway_reference_probe_v2 import checkpoint_path
OUT = ROOT / 'results/railway_frozen_coverage_probe_20261203'
SEEDS = [20261127, 20261128, 20261129]


def embed(model, x):
    maps, pred = [], []
    with torch.inference_mode():
        for start in range(0, len(x), 128):
            tensor = torch.from_numpy(x[start:start + 128])
            maps.append(model.features[:9](tensor).numpy())
            pred.append(model(tensor).argmax(1).numpy())
    maps = np.concatenate(maps)
    assert maps.shape[1:] == (32, 8, 7)
    return {'global32': maps.mean(axis=(2, 3)),
            'frequency256': maps.mean(axis=3).reshape(len(maps), 256)}, np.concatenate(pred)


def main():
    begin = time.perf_counter(); OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    protocol = {
        'date': '2026-12-03', 'status': 'EXPLORATORY REPRESENTATION DIAGNOSTIC; prior checkpoint-selection exposure',
        'hypothesis': 'Do existing noise-trained CNN features retain useful information lost by raw spectral statistics when time-spread supports are available?',
        'data': 'exact private-bearing source/support/query rows and noisy waveforms from support_coverage; 320 shared queries/fold; 8 supports/class prefix vs spread',
        'seeds': SEEDS, 'features': ['global32', 'frequency256'],
        'fitted_head': 'source-only StandardScaler then LogisticRegression C=1 max_iter=3000; source/target total mass 50/50 normalized to fit row count',
        'source_head_inputs': 'same clean plus one fixed noisy augmentation as classical coverage run',
        'original_head': 'unchanged frozen CNN, does not use target supports; repeated for both strategies to make unchanged anchor explicit',
        'neural_training': False,
        'limits': ['Backbone epoch was chosen using these development labels in an earlier run: NOT an unbiased performance estimate.',
                   'CNN pretraining saw dynamic noise augmentation; raw-statistics classifiers had one fixed augmentation. Cross-representation comparison is diagnostic, not equal training budget.',
                   '32 and 256 dimensions differ in capacity and retained frequency position.',
                   'Offline spread supports contain later labels; no causal online/startup claim.',
                   'Seeds, windows and these folds are not independent physical bearings.'],
        'script_sha256': sha(Path(__file__)),
        'dependencies_sha256': {p: sha(ROOT / p) for p in ['deep_stft_unseen_noise_repeats.py', 'scripts/run_railway_matched_nonlinear_probe.py', 'scripts/run_railway_reference_probe_v2.py']},
    }
    if (OUT / 'protocol.json').exists():
        assert json.loads((OUT / 'protocol.json').read_text(encoding='utf-8')) == protocol
    dump(OUT / 'protocol.json', protocol)
    if (OUT / 'summary.json').exists():
        print('Already complete.', flush=True); return
    (OUT / 'script_snapshot.py').write_bytes(Path(__file__).read_bytes())
    y = np.load(ROOT / 'data/bearing_labels.npy'); split = np.load(ROOT / 'data/bearing_split.npy')
    seg = np.load(ROOT / 'data/bearing_segment.npy'); allowed = np.flatnonzero(split == 0)
    lookup = {int(v): i for i, v in enumerate(allowed)}
    mmap = np.load(ROOT / 'data/bearing_signals.npy', mmap_mode='r')
    wave = np.asarray(mmap[allowed], dtype=np.float32); del mmap
    clean_spec = pipe.spectral(wave, 'stft')
    allrows, allpred, allwarnings = [], [], []
    with threadpool_limits(limits=2):
        for fold in range(5):
            t0 = time.perf_counter()
            receipt_path = ROOT / f'results/railway_support_coverage_probe_20261203/fold{fold:02d}_receipt.json'
            receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
            source = np.array(receipt['source_indices']); target = np.array(receipt['target_indices']); query = np.array(receipt['query_indices'])
            assert len(query) == 320 and np.all(split[np.r_[source, target]] == 0)
            si = np.array([lookup[int(i)] for i in source]); ti = np.array([lookup[int(i)] for i in target])
            qp = np.flatnonzero(np.isin(target, query))
            pools, noise_receipt = load_noise(fold); assert noise_receipt == receipt['noise_pools']
            mixed, measured = mix(wave[si], pools['train'][receipt['source_noise_assignment']], receipt['source_snrs'])
            np.testing.assert_allclose(measured, receipt['source_snrs'], atol=1e-6)
            source_spec = np.r_[clean_spec[si], pipe.spectral(mixed, 'stft')]
            target_specs = {'clean': clean_spec[ti]}
            for snr in (-10, -15):
                mixed, measured = mix(wave[ti], pools['val'][receipt['target_noise_assignment']], snr)
                np.testing.assert_allclose(measured, snr, atol=1e-6)
                target_specs[f'{snr}dB'] = pipe.spectral(mixed, 'stft')
            del mixed, pools
            for seed in SEEDS:
                outfile = OUT / f'fold{fold:02d}_seed{seed}.json'
                if outfile.exists():
                    done = json.loads(outfile.read_text(encoding='utf-8'))
                    allrows.extend(done['metrics']); allpred.extend(done['predictions']); allwarnings.extend(done['warnings']); continue
                path = checkpoint_path(seed, fold)
                checkpoint = torch.load(path, map_location='cpu', weights_only=True)
                model = pipe.SmallCNN(); model.load_state_dict(checkpoint['model']); model.eval()
                sf, unused = embed(model, source_spec)
                scalers = {name: StandardScaler().fit(z) for name, z in sf.items()}
                zs = {name: scalers[name].transform(z) for name, z in sf.items()}
                rows, predictions, warns = [], [], []
                for condition, spec in target_specs.items():
                    tf, original = embed(model, spec)
                    for strategy in ('prefix', 'spread'):
                        support = np.array(next(v['indices'] for v in receipt['supports'] if v['k'] == 8 and v['strategy'] == strategy))
                        sp = np.flatnonzero(np.isin(target, support))
                        assert not np.intersect1d(support, query).size and np.min(np.abs(seg[query, None] - seg[support][None, :])) > 2
                        pred_methods = {'original_cnn_head': original[qp]}
                        for name in sf:
                            zt = scalers[name].transform(tf[name])
                            xx = np.r_[zs[name], zt[sp]]; yy = np.r_[np.tile(y[source], 2), y[support]]
                            head = LogisticRegression(C=1.0, max_iter=3000, tol=1e-4, solver='lbfgs', random_state=20261203)
                            with warnings.catch_warnings(record=True) as caught:
                                warnings.simplefilter('always')
                                head.fit(xx, yy, sample_weight=weights(len(zs[name]), len(sp)))
                            warns.extend({'seed': seed, 'fold': fold, 'condition': condition, 'strategy': strategy, 'feature': name, 'warning': str(w.message)} for w in caught)
                            pred_methods[name + '_balanced_lr'] = head.predict(zt[qp])
                        for method, pred in pred_methods.items():
                            row = {'seed': seed, 'fold': fold, 'support_per_class': 8, 'strategy': strategy, 'condition': condition, 'method': method, **score(y[query], pred)}
                            rows.append(row)
                            predictions.extend({'seed': seed, 'fold': fold, 'strategy': strategy, 'condition': condition, 'method': method,
                                                'array_index': int(ix), 'label': int(label), 'prediction': int(p)} for ix, label, p in zip(query, y[query], pred))
                            if fold == 0 and strategy == 'spread':
                                print(f"seed={seed} fold0 spread {condition} {method} F1={row['macro_f1']:.4f} healthy={row['healthy_recall']:.3f}", flush=True)
                done = {'metrics': rows, 'predictions': predictions, 'warnings': warns,
                        'checkpoint_sha256': sha(path), 'checkpoint_epoch': checkpoint['epoch'], 'coverage_receipt_sha256': sha(receipt_path)}
                dump(outfile, done); allrows.extend(rows); allpred.extend(predictions); allwarnings.extend(warns)
            print(f'FOLD {fold} COMPLETE {time.perf_counter()-t0:.1f}s', flush=True)
    for filename, records in [('fold_metrics.csv', allrows), ('predictions.csv', allpred)]:
        with (OUT / filename).open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    dump(OUT / 'summary.json', {'protocol': protocol, 'fold_metrics': allrows, 'warnings': allwarnings, 'runtime_seconds_this_invocation': time.perf_counter()-begin})
    print(f'COMPLETE metrics={len(allrows)} warnings={len(allwarnings)} time={time.perf_counter()-begin:.1f}', flush=True)


if __name__ == '__main__':
    main()

