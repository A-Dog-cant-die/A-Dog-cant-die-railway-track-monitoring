#!/usr/bin/env python3
"""A small CPU-capable STFT CNN on the locked eight-class protocol.

This is a diagnostic comparator, not the paper's ResNet34 auditory model.
Validation-based checkpoint selection precedes test evaluation. Each test
condition uses its source-disjoint fixed noise pool and segment-level pairing.
"""
import argparse
import csv
import hashlib
import json
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.fft import rfft
from scipy.sparse import csr_matrix
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, recall_score
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from run_baseline import mix, paired_assignment

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT = ROOT / 'results' / 'deep_stft_cnn'
SEED = 20261101
SNRS = [0, -5, -10, -15]


def dump_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def dump_csv(path, rows):
    if not rows:
        return
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sha256_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def load_noise_category_pools(noise_fold, split_seed):
    """Construct source/hash-disjoint train/validation/test noise categories."""
    manifest = pd.read_csv(DATA / 'noise_manifest.csv', dtype={'source_id': str})
    manifest['source_id'] = manifest['source_id'].astype(str)
    manifest['esc50_class'] = manifest['esc50_class'].astype(int)
    manifest['noise_index'] = pd.to_numeric(manifest['noise_index'], errors='coerce')
    included = manifest[manifest['status'].astype(str).str.lower().eq('included')].copy()
    categories = sorted(included['esc50_class'].unique().tolist())
    if categories != list(range(50)):
        raise ValueError(f'Expected ESC-50 categories 0..49, got {categories}')

    source_class_counts = included.groupby('source_id')['esc50_class'].nunique()
    ambiguous_ids = set(source_class_counts[source_class_counts > 1].index.astype(str))
    hash_groups = included.groupby('source_audio_sha256').agg(
        source_ids=('source_id', 'nunique'), pools=('pool', 'nunique'), classes=('esc50_class', 'nunique'))
    ambiguous_hashes = set(hash_groups.index[(hash_groups > 1).any(axis=1)])
    ambiguous_ids.update(included.loc[included['source_audio_sha256'].isin(ambiguous_hashes), 'source_id'].astype(str))
    clean = included[
        ~included['source_id'].isin(ambiguous_ids)
        & ~included['source_audio_sha256'].isin(ambiguous_hashes)
    ].copy()

    rng = np.random.default_rng(split_seed)
    shuffled = rng.permutation(np.asarray(categories, dtype=np.int64))
    folds = [list(map(int, part)) for part in np.array_split(shuffled, 5)]
    test_classes = set(folds[noise_fold])
    val_classes = set(folds[(noise_fold + 1) % 5])
    train_classes = set(categories) - test_classes - val_classes
    class_sets = {'train': train_classes, 'val': val_classes, 'test': test_classes}
    pool_names = {'train': 'train', 'val': 'validation', 'test': 'test'}
    pools = {}
    category_lookup = {}
    id_sets = {}
    hash_sets = {}
    counts = {}
    for key, manifest_pool in pool_names.items():
        raw = np.load(DATA / f'noise_{key}.npy', mmap_mode='r')
        pool_rows = clean[clean['pool'].astype(str).str.lower().eq(manifest_pool)].copy()
        pool_rows = pool_rows.sort_values('noise_index')
        all_rows = included[included['pool'].astype(str).str.lower().eq(manifest_pool)].sort_values('noise_index')
        if len(all_rows) != len(raw) or not np.array_equal(
            all_rows['noise_index'].to_numpy(dtype=np.int64), np.arange(len(raw))
        ):
            raise ValueError(f'Noise manifest does not map {key} array rows exactly')
        pool_rows = pool_rows[pool_rows['esc50_class'].isin(class_sets[key])].copy()
        indices = pool_rows['noise_index'].to_numpy(dtype=np.int64)
        if len(indices) == 0:
            raise ValueError(f'Empty noise pool for {key}')
        pools[key] = np.asarray(raw[indices], dtype=np.float32)
        category_lookup[key] = pool_rows['esc50_class'].to_numpy(dtype=np.int64)
        id_sets[key] = set(pool_rows['source_id'].astype(str))
        hash_sets[key] = set(pool_rows['source_audio_sha256'].astype(str))
        counts[key] = {
            'clips': int(len(pool_rows)),
            'unique_source_ids': int(pool_rows['source_id'].nunique()),
            'classes': sorted(map(int, pool_rows['esc50_class'].unique().tolist())),
            'per_class_clips': {str(int(k)): int(v) for k, v in pool_rows.groupby('esc50_class').size().items()},
        }
    for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        if id_sets[a] & id_sets[b] or hash_sets[a] & hash_sets[b]:
            raise ValueError(f'Noise source/hash leakage between {a} and {b}')
    payload = {
        'status': 'locked', 'noise_fold': int(noise_fold), 'split_seed': int(split_seed),
        'category_folds': folds,
        'category_sets': {k: sorted(map(int, v)) for k, v in class_sets.items()},
        'pool_counts': counts,
        'excluded_ambiguous_source_id_count': len(ambiguous_ids),
        'excluded_duplicate_or_cross_pool_audio_hash_count': len(ambiguous_hashes),
        'source_ids_disjoint': True, 'audio_hashes_disjoint': True,
        'rule': '30 noise classes for training, 10 disjoint classes for validation, 10 disjoint classes for test; ambiguous source IDs and duplicate audio hashes excluded before category assignment.',
    }
    return pools, category_lookup, payload


def mel_bank():
    """64 HTK-style Mel triangular filters, 0--12 kHz at 25.6 kHz."""
    hz_to_mel = lambda hz: 2595.0 * np.log10(1.0 + hz / 700.0)
    mel_to_hz = lambda mel: 700.0 * (10.0 ** (mel / 2595.0) - 1.0)
    edges = mel_to_hz(np.linspace(hz_to_mel(0), hz_to_mel(12000), 66))
    f = np.fft.rfftfreq(512, 1/25600)
    weights = np.zeros((64, len(f)), dtype=np.float32)
    for i in range(64):
        weights[i] = np.maximum(0.0, np.minimum((f-edges[i])/(edges[i+1]-edges[i]),
                                                (edges[i+2]-f)/(edges[i+2]-edges[i+1])))
    return csr_matrix(weights)


def spectral(x, representation, batch=64):
    """Hamming 512, hop 256; 64 linear FFT bands or 64 Mel bands."""
    win = np.hamming(512).astype(np.float32)
    bank = mel_bank() if representation == 'mel' else None
    result = []
    for i in range(0, len(x), batch):
        b = np.asarray(x[i:i + batch], dtype=np.float32)
        b = b - b.mean(axis=1, keepdims=True)
        frames = np.lib.stride_tricks.sliding_window_view(b, 512, axis=1)[:, ::256, :]
        power = np.abs(rfft(frames * win, axis=-1, workers=1)) ** 2
        if representation == 'stft':
            # 256 non-DC bins combine four-by-four to obtain 64 spectral bands.
            power = power[..., 1:].reshape(len(b), frames.shape[1], 64, 4).mean(axis=-1)
        else:
            power = bank.dot(power.reshape(-1, 257).T).T.reshape(len(b), frames.shape[1], 64)
        a = np.log(power + 1e-8).transpose(0, 2, 1)
        # Per-example centering controls recording level confounds; no fitted test stats.
        a = (a - a.mean(axis=(1,2), keepdims=True)) / (a.std(axis=(1,2), keepdims=True) + 1e-6)
        result.append(a[:,None,:,:].astype(np.float32))
    return np.concatenate(result)


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, 3, stride=2, padding=1), nn.BatchNorm2d(8), nn.ReLU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1,1)), nn.Flatten(),
        )
        self.classifier = nn.Linear(32, 8)

    def forward(self, x):
        return self.classifier(self.features(x))


def eval_pred(model, feat, bs):
    model.eval()
    res = []
    with torch.no_grad():
        for i in range(0, len(feat), bs):
            logits = model(torch.from_numpy(feat[i:i+bs]))
            res.append(logits.argmax(1).numpy())
    return np.concatenate(res)


def score(y, p):
    return {'accuracy':float(accuracy_score(y,p)), 'macro_f1':float(f1_score(y,p,average='macro')),
            'class_recall':recall_score(y,p,labels=list(range(8)),average=None,zero_division=0).tolist(),
            'confusion_matrix':confusion_matrix(y,p,labels=list(range(8))).tolist()}


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--patience', type=int, default=5)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--representation', choices=['stft','mel'], default='stft')
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--data-seed', type=int, default=None,
                    help='Fix noise-file assignments and training SNR assignment across model seeds.')
    ap.add_argument('--noise-fold', type=int, choices=range(5), default=0)
    ap.add_argument('--noise-fold-seed', type=int, default=20261126)
    ap.add_argument('--output-dir', type=Path, default=None)
    ap.add_argument('--modes', nargs='+', choices=['clean_train','noise_augmented_train'],
                    default=['clean_train','noise_augmented_train'])
    args = ap.parse_args()
    data_seed = args.seed if args.data_seed is None else args.data_seed
    OUT = args.output_dir if args.output_dir is not None else ROOT / 'results' / f'deep_{args.representation}_cnn'
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(parents=True, exist_ok=True)
    if not (DATA/'DATA_READY.json').exists():
        raise RuntimeError('DATA_READY.json not found')
    x = np.load(DATA/'bearing_signals.npy',mmap_mode='r')
    y = np.load(DATA/'bearing_labels.npy')
    split = np.load(DATA/'bearing_split.npy')
    segment = np.load(DATA/'bearing_segment.npy')
    pool, noise_category_lookup, noise_fold = load_noise_category_pools(
        args.noise_fold, args.noise_fold_seed)
    dump_json(OUT/'noise_fold_manifest.json', noise_fold)
    ix = {k:np.flatnonzero(split==j) for j,k in enumerate(['train','val','test'])}
    assignments = {k:paired_assignment(segment[ix[k]],len(pool[k]),data_seed+j) for j,k in enumerate(['train','val','test'])}
    assert [len(ix[k]) for k in ['train','val','test']] == [2720,880,880]
    print('STFT: generating all clean features',flush=True)
    clean = spectral(x,args.representation)
    print('STFT: generating augmented training features',flush=True)
    rng = np.random.default_rng(data_seed+55)
    unique = np.unique(segment[ix['train']])
    target = np.asarray((SNRS*((len(unique)+3)//4))[:len(unique)])
    rng.shuffle(target)
    lookup = dict(zip(unique.tolist(),target.tolist()))
    train_snr = np.asarray([lookup[int(s)] for s in segment[ix['train']]])
    mixed, _ = mix(x[ix['train']],pool['train'][assignments['train']],train_snr)
    augmented = spectral(mixed,args.representation)
    del mixed
    print('STFT: generating five fixed validation conditions',flush=True)
    validation = {'clean':clean[ix['val']]}
    for snr in SNRS:
        mixed, _ = mix(x[ix['val']],pool['val'][assignments['val']],snr)
        validation[f'{snr}dB'] = spectral(mixed,args.representation)
    del mixed

    histories = []
    selected = {}
    for mode in args.modes:
        print(f'Training {mode}',flush=True)
        torch.manual_seed(args.seed)
        if mode=='clean_train':
            xx,yy = clean[ix['train']],y[ix['train']]
        else:
            xx = np.concatenate([clean[ix['train']],augmented])
            yy = np.concatenate([y[ix['train']],y[ix['train']]])
        dataset = TensorDataset(torch.from_numpy(xx), torch.from_numpy(yy.astype(np.int64)))
        gen = torch.Generator().manual_seed(args.seed)
        loader = DataLoader(dataset,batch_size=args.batch_size,shuffle=True,num_workers=0,generator=gen)
        model = SmallCNN()
        optimizer = torch.optim.Adam(model.parameters(),lr=0.001)
        criterion = nn.CrossEntropyLoss()
        best = -1.0; stale=0
        for epoch in range(1,args.epochs+1):
            start = time.time()
            model.train(); loss_sum=0.0
            for xb,yb in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(xb),yb)
                loss.backward(); optimizer.step()
                loss_sum += float(loss.item()) * len(yb)
            vals = {k:float(f1_score(y[ix['val']],eval_pred(model,v,256),average='macro')) for k,v in validation.items()}
            mean_val = float(np.mean(list(vals.values())))
            row={'model':mode,'epoch':epoch,'train_loss':loss_sum/len(dataset),'mean_val_macro_f1':mean_val,
                 'val_clean':vals['clean'],'val_0dB':vals['0dB'],'val_minus5dB':vals['-5dB'],
                 'val_minus10dB':vals['-10dB'],'val_minus15dB':vals['-15dB'],'epoch_seconds':time.time()-start}
            histories.append(row); dump_csv(OUT/'training_history.csv',histories)
            print(f"{mode} epoch={epoch} loss={row['train_loss']:.4f} val_macro={mean_val:.4f} time={row['epoch_seconds']:.1f}s",flush=True)
            if mean_val > best + 1e-5:
                best=mean_val; stale=0
                torch.save({'model':model.state_dict(),'epoch':epoch,'mean_val_macro_f1':best},OUT/f'{mode}.pt')
                selected[mode]={'epoch':epoch,'mean_val_macro_f1':best}
            else:
                stale+=1
                if stale >= args.patience:
                    break

    print('Generating fixed test spectrograms only after checkpoint selection',flush=True)
    testing={'clean':clean[ix['test']]}
    measured={}
    for snr in SNRS:
        mixed, measured[f'{snr}dB'] = mix(x[ix['test']],pool['test'][assignments['test']],snr)
        testing[f'{snr}dB']=spectral(mixed,args.representation)
    all_metrics=[]; predictions=[]
    for mode in args.modes:
        model=SmallCNN()
        checkpoint = torch.load(OUT/f'{mode}.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(checkpoint['model'])
        for condition,feat in testing.items():
            pred=eval_pred(model,feat,256)
            met=score(y[ix['test']],pred)
            all_metrics.append({'model':mode,'best_epoch':checkpoint['epoch'],'condition':condition,'n':len(pred),**met})
            print(f"{mode} {condition} acc={met['accuracy']:.4f} macro_f1={met['macro_f1']:.4f}",flush=True)
            for j,raw_ix in enumerate(ix['test']):
                predictions.append({'model':mode,'condition':condition,'array_row':int(raw_ix),'segment':int(segment[raw_ix]),
                    'true_label':int(y[raw_ix]),'predicted_label':int(pred[j]),
                    'noise_index':'' if condition=='clean' else int(assignments['test'][j]),
                    'noise_category':'' if condition=='clean' else int(noise_category_lookup['test'][assignments['test'][j]]),
                    'measured_snr_db':'' if condition=='clean' else float(measured[condition][j])})
    dump_csv(OUT/'test_predictions.csv',predictions)
    dump_csv(OUT/'metrics.csv',[{k:r[k] for k in ['model','best_epoch','condition','n','accuracy','macro_f1']} for r in all_metrics])
    dump_json(OUT/'metrics.json',all_metrics)
    prepared=json.loads((DATA/'DATA_READY.json').read_text(encoding='utf-8'))
    dump_json(OUT/'run_info.json',{'seed':args.seed,'data_seed':data_seed,'fs':25600,'window_samples':12800,'representation':args.representation,'stft_window':'Hamming',
              'stft_nfft':512,'stft_hop':256,'frequency_bins':64,'input_shape':list(clean.shape[1:]),
              'mel_formula':'HTK triangular filters, 0--12000 Hz' if args.representation=='mel' else None,
              'normalization':'per-window log-spectrogram mean/std', 'model':'SmallCNN, 3 convolutional layers, not ResNet',
              'optimizer':'Adam lr=0.001','epochs_max':args.epochs,'patience':args.patience,'batch_size':args.batch_size,
              'selected':selected,'selection':'mean validation macro F1 on clean, 0, -5, -10, -15 dB',
              'training_noise':'one fixed balanced-SNR copy per training parent segment, clean copy also included',
               'noise_generalization':'ESC-50 category-disjoint train/validation/test; five-fold category holdout',
               'noise_fold':args.noise_fold,'noise_fold_seed':args.noise_fold_seed,
               'noise_category_sets':noise_fold['category_sets'],
               'noise_fold_manifest_sha256':sha256_file(OUT/'noise_fold_manifest.json'),
              'torch':torch.__version__,'numpy':np.__version__,'python':sys.version,'platform':platform.platform(),
              'archive_sha256':prepared['bearing']['archive_sha256'],
              'bearing_cache_sha256':sha256_file(DATA/'bearing_signals.npy'),
              'script_sha256':sha256_file(Path(__file__))})
    print('done:',OUT,flush=True)


if __name__=='__main__':
    main()

