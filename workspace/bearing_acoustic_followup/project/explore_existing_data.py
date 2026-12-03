"""Development-only strong-baseline screen on existing bearing/noise data.

All recipes are controls or hypotheses, not claims of algorithmic novelty.
Test data are untouched by default. Dataset provenance remains same-source
time holdout plus disjoint environmental-noise classes/sources.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.fft import rfft
from sklearn.metrics import f1_score, accuracy_score, recall_score
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import deep_stft_unseen_noise_repeats as pipe
from run_baseline import mix, paired_assignment

ROOT = Path(__file__).resolve().parent
VARIANTS = {
    'fixed_log': ('log', False),
    'dynamic_log': ('log', True),
    'dynamic_fine': ('log_fine', True),
    'dynamic_pcen': ('pcen', True),
    'dynamic_modulation': ('modulation', True),
    'dynamic_residual': ('residual', True),
}
SNRS = [0, -5, -10, -15]


def features(waveforms, representation, batch=64):
    if representation == 'log':
        return pipe.spectral(waveforms, 'stft')
    result = []
    win = np.hamming(512).astype(np.float32)
    for start in range(0, len(waveforms), batch):
        wave = np.asarray(waveforms[start:start+batch], dtype=np.float32)
        wave = wave - wave.mean(axis=1, keepdims=True)
        frames = np.lib.stride_tricks.sliding_window_view(wave, 512, axis=1)[:, ::128]
        power = np.abs(rfft(frames * win, axis=-1, workers=1)) ** 2
        power = power[..., 1:].reshape(len(wave), frames.shape[1], 64, 4).mean(axis=-1)
        power = power.transpose(0, 2, 1)
        if representation in ('log_fine', 'residual'):
            out = np.log(power + 1e-8)
            if representation == 'residual':
                out = out - out.mean(axis=-1, keepdims=True)
        elif representation == 'pcen':
            power = power / (power.mean(axis=(1, 2), keepdims=True) + 1e-12)
            smooth = np.empty_like(power)
            smooth[..., 0] = power[..., 0]
            for t in range(1, power.shape[-1]):
                smooth[..., t] = 0.08 * power[..., t] + 0.92 * smooth[..., t-1]
            out = (power / ((1e-6 + smooth) ** 0.98) + 2.0) ** 0.5 - np.sqrt(2.0)
        elif representation == 'modulation':
            # Carrier-band normalized envelope modulation, not full spectral coherence.
            band_mean = power.mean(axis=-1, keepdims=True)
            normalized = (power - band_mean) / (band_mean + 1e-8)
            time_win = np.hanning(power.shape[-1]).astype(np.float32)
            mod = np.abs(rfft(normalized * time_win, axis=-1, workers=1))[..., 1:]
            mod /= time_win.sum()
            out = np.log1p(10.0 * mod)
        else:
            raise ValueError(representation)
        out = (out - out.mean(axis=(1, 2), keepdims=True)) / (out.std(axis=(1, 2), keepdims=True)+1e-6)
        result.append(out[:, None].astype(np.float32))
    return np.concatenate(result)


def augmentation(wave, segment, noise_pool, seed):
    assignments = paired_assignment(segment, len(noise_pool), seed)
    unique = np.unique(segment)
    snrs = np.resize(np.asarray(SNRS), len(unique))
    np.random.default_rng(seed + 55).shuffle(snrs)
    lookup = dict(zip(unique.tolist(), snrs.tolist()))
    target = np.array([lookup[int(s)] for s in segment])
    mixed, _ = mix(wave, noise_pool[assignments], target)
    return mixed


def scores(model, feat, labels):
    model.eval()
    probs = []
    with torch.inference_mode():
        for start in range(0, len(feat), 256):
            probs.append(torch.softmax(model(torch.from_numpy(feat[start:start+256])), dim=1).numpy())
    probs = np.concatenate(probs)
    pred = probs.argmax(axis=1)
    recall = recall_score(labels, pred, labels=np.arange(8), average=None, zero_division=0)
    return {
        'macro_f1': float(f1_score(labels, pred, labels=np.arange(8), average='macro', zero_division=0)),
        'accuracy': float(accuracy_score(labels, pred)),
        'balanced_accuracy': float(recall.mean()),
        'inner_severe_recall': float(recall[3]), 'outer_severe_recall': float(recall[6]),
        'healthy_false_fault': float(np.mean(pred[labels == 0] != 0)),
    }, probs


def run_recipe(args, variant, seed, fold, x, y, split, segments):
    representation, dynamic = VARIANTS[variant]
    outdir = args.output / f'fold{fold:02d}' / f'seed{seed}' / variant
    if (outdir / 'complete.json').exists():
        return json.loads((outdir / 'complete.json').read_text(encoding='utf-8'))
    outdir.mkdir(parents=True, exist_ok=True)
    ix = {k: np.flatnonzero(split == j) for j,k in enumerate(('train', 'val', 'test'))}
    pools, categories, noise_manifest = pipe.load_noise_category_pools(fold, 20261126)
    pipe.dump_json(outdir / 'noise_fold_manifest.json', noise_manifest)
    clean_train = features(x[ix['train']], representation)
    validation = {'clean': features(x[ix['val']], representation)}
    assignment = paired_assignment(segments[ix['val']], len(pools['val']), args.data_seed + 1)
    for snr in SNRS:
        mixed, _ = mix(x[ix['val']], pools['val'][assignment], snr)
        validation[f'{snr}dB'] = features(mixed, representation)
    torch.manual_seed(seed)
    model = pipe.SmallCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    best = -1.0
    history = []
    train_y = np.tile(y[ix['train']].astype(np.int64), 2)
    noisy_features = None
    start_total = time.time()
    for epoch in range(1, args.epochs+1):
        start = time.time()
        if dynamic or noisy_features is None:
            draw_seed = args.data_seed + (7919 * (epoch-1) if dynamic else 0)
            mixed = augmentation(x[ix['train']], segments[ix['train']], pools['train'], draw_seed)
            noisy_features = features(mixed, representation)
        xx = np.concatenate([clean_train, noisy_features])
        dataset = TensorDataset(torch.from_numpy(xx), torch.from_numpy(train_y))
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0,
                            generator=torch.Generator().manual_seed(seed + epoch))
        model.train()
        loss_sum = 0.0
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(yb)
        vals = {k: scores(model, feat, y[ix['val']])[0] for k,feat in validation.items()}
        val_mean = float(np.mean([v['macro_f1'] for v in vals.values()]))
        row = {'epoch': epoch, 'loss': loss_sum/len(dataset), 'val_mean_macro_f1': val_mean,
               **{f'val_{k}': v['macro_f1'] for k,v in vals.items()}, 'seconds': time.time()-start}
        history.append(row)
        pd.DataFrame(history).to_csv(outdir / 'history.csv', index=False)
        if val_mean > best + 1e-6:
            best = val_mean
            torch.save({'model': model.state_dict(), 'epoch': epoch, 'val_mean_macro_f1': best}, outdir / 'best.pt')
        print(f'{variant} fold={fold} seed={seed} ep={epoch} val={val_mean:.4f} low={vals["-15dB"]["macro_f1"]:.4f} seconds={time.time()-start:.1f}', flush=True)
    checkpoint = torch.load(outdir / 'best.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['model'])
    validation_scores = {k: scores(model, feat, y[ix['val']])[0] for k,feat in validation.items()}
    result = {'variant': variant, 'seed': seed, 'noise_fold': fold,
              'selected_epoch': checkpoint['epoch'], 'validation_mean_macro_f1': best,
              'validation_scores': validation_scores, 'test_evaluated': args.evaluate_test,
              'parameters': sum(p.numel() for p in model.parameters()),
              'training_seconds': time.time()-start_total, 'input_shape': list(clean_train.shape[1:]),
              'epoch_budget': args.epochs, 'data_seed': args.data_seed,
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'protocol': 'Fixed existing source-time split; disjoint noise classes and source recordings; all recipes exploratory established controls, no novel-method claim.'}
    if args.evaluate_test:
        test_scores = {}
        prediction_rows = []
        assign = paired_assignment(segments[ix['test']], len(pools['test']), args.data_seed + 2)
        for condition in ['clean'] + [f'{s}dB' for s in SNRS]:
            if condition == 'clean':
                feat = features(x[ix['test']], representation)
            else:
                mixed, _ = mix(x[ix['test']], pools['test'][assign], int(condition[:-2]))
                feat = features(mixed, representation)
            metrics, probs = scores(model, feat, y[ix['test']])
            test_scores[condition] = metrics
            for j, idx in enumerate(ix['test']):
                prediction_rows.append({'condition': condition, 'array_row': int(idx),
                    'segment': int(segments[idx]), 'true_label': int(y[idx]),
                    'predicted_label': int(probs[j].argmax()),
                    'noise_category': -1 if condition == 'clean' else int(categories['test'][assign[j]])})
        result['test_scores'] = test_scores
        pd.DataFrame(prediction_rows).to_csv(outdir / 'test_predictions.csv', index=False)
    pipe.dump_json(outdir / 'complete.json', result)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', nargs='+', choices=list(VARIANTS), default=list(VARIANTS))
    ap.add_argument('--seeds', nargs='+', type=int, default=[20261126])
    ap.add_argument('--folds', nargs='+', type=int, default=[0])
    ap.add_argument('--data-seed', type=int, default=20261126)
    ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--evaluate-test', action='store_true')
    ap.add_argument('--output', type=Path, default=ROOT/'results'/'existing_data_exploration'/'representation_screen')
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    x = np.load(pipe.DATA/'bearing_signals.npy', mmap_mode='r')
    y = np.load(pipe.DATA/'bearing_labels.npy')
    split = np.load(pipe.DATA/'bearing_split.npy')
    segments = np.load(pipe.DATA/'bearing_segment.npy')
    outputs = []
    for fold in args.folds:
        for seed in args.seeds:
            for variant in args.variants:
                result = run_recipe(args, variant, seed, fold, x, y, split, segments)
                outputs.append(result)
                pipe.dump_json(args.output/'screen_results.json', outputs)
                rows = [{k:r[k] for k in ['variant','seed','noise_fold','selected_epoch','validation_mean_macro_f1','parameters','training_seconds']} | {
                    f'val_{cond}':m['macro_f1'] for cond,m in r['validation_scores'].items()} for r in outputs]
                pd.DataFrame(rows).to_csv(args.output/'screen_summary.csv', index=False)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()

