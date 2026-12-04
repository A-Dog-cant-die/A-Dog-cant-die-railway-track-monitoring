"""Small fixed CPU pilot: does paired source training preserve noisy class evidence?

All representation objectives use the same residual MLP, initial weights,
minibatches, source waveforms, source noise, and target support/query protocol.
This is an exploratory mechanism screen on the repeatedly viewed development
recording, not an independent bearing validation or a novel method claim.
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from run_railway_matched_nonlinear_probe import feat, dump, sha, load_noise, mix, fit_one, score

OUT = ROOT / 'results/railway_paired_representation_pilot_20261204'
REF = ROOT / 'results/railway_support_noise_repeat_probe_20261203'
SEEDS = [20261204, 20261205, 20261206]
OBJECTIVES = ['cross_entropy', 'paired_consistency', 'class_contrastive']
SUPPORTS = ['oracle_class8_offset6', 'random_global64']
CONDITIONS = ['clean', '-10dB_r0', '-15dB_r0']
EPOCHS = 25
BATCH_SIZE = 128
LOSS_WEIGHT = 0.3


class ResidualEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 128))
        self.norm = nn.LayerNorm(128)
        self.head = nn.Linear(128, 8)

    def embed(self, x):
        return self.norm(x + 0.5 * self.block(x))

    def forward(self, x):
        z = self.embed(x)
        return z, self.head(z)


def supervised_contrastive(z, y):
    z = F.normalize(z, dim=1)
    similarity = z @ z.T / 0.2
    diag = torch.eye(len(y), dtype=torch.bool, device=z.device)
    positive = y[:, None].eq(y[None, :]) & ~diag
    similarity = similarity.masked_fill(diag, float('-inf'))
    log_all = torch.logsumexp(similarity, dim=1)
    log_pos = torch.logsumexp(similarity.masked_fill(~positive, float('-inf')), dim=1)
    valid = positive.any(dim=1)
    return (log_all[valid] - log_pos[valid]).mean()


def train_model(clean, noisy, labels, seed, objective):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = ResidualEncoder()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    a = torch.from_numpy(clean.astype(np.float32))
    b = torch.from_numpy(noisy.astype(np.float32))
    y = torch.from_numpy(labels.astype(np.int64))
    rng = np.random.default_rng(seed + 17)
    history = []
    model.train()
    for epoch in range(EPOCHS):
        running = 0.0
        for batch in np.array_split(rng.permutation(len(y)), int(np.ceil(len(y) / BATCH_SIZE))):
            z1, log1 = model(a[batch])
            z2, log2 = model(b[batch])
            ce = 0.5 * (F.cross_entropy(log1, y[batch]) + F.cross_entropy(log2, y[batch]))
            if objective == 'cross_entropy':
                extra = ce.new_zeros(())
            elif objective == 'paired_consistency':
                extra = (1.0 - F.cosine_similarity(z1, z2, dim=1)).mean()
            elif objective == 'class_contrastive':
                extra = supervised_contrastive(torch.cat([z1, z2]), torch.cat([y[batch], y[batch]]))
            else:
                raise ValueError(objective)
            loss = ce + LOSS_WEIGHT * extra
            assert torch.isfinite(loss).item()
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += float(loss.detach()) * len(batch)
        history.append(running / len(y))
    return model, history


@torch.no_grad()
def embed(model, x):
    model.eval()
    ans = []
    for chunk in np.array_split(x, int(np.ceil(len(x) / 256))):
        ans.append(model.embed(torch.from_numpy(chunk.astype(np.float32))).numpy())
    return np.concatenate(ans)


def prepare():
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
    receipt = json.loads((REF / 'fold00_receipt.json').read_text(encoding='utf-8'))
    source, target, query = [np.array(receipt[n + '_indices']) for n in ('source', 'target', 'query')]
    assert len(query) == 176 and np.all(split[np.r_[source, target]] == 0)
    si = np.array([lookup[int(v)] for v in source])
    ti = np.array([lookup[int(v)] for v in target])
    qp = np.flatnonzero(np.isin(target, query))
    pools, nr = load_noise(0)
    assert nr == receipt['noise_pools']
    source_noisy, measured = mix(wave[si], pools['train'][receipt['source_noise_assignment']],
                                 np.array(receipt['source_snr']))
    np.testing.assert_allclose(measured, receipt['source_snr'], atol=1e-6)
    source_clean_x = clean[si]
    source_noisy_x = feat(source_noisy)
    scaler = StandardScaler().fit(np.r_[source_clean_x, source_noisy_x])
    a, b = scaler.transform(source_clean_x), scaler.transform(source_noisy_x)
    target_x = {'clean': clean[ti]}
    assignment = receipt['target_noise_receipts']['0']['assignment']
    for snr in (-10, -15):
        mixed, measured = mix(wave[ti], pools['val'][assignment], snr)
        np.testing.assert_allclose(measured, snr, atol=1e-6)
        target_x[f'{snr}dB_r0'] = feat(mixed)
    target_x = {k: scaler.transform(v) for k, v in target_x.items()}
    oracle = np.flatnonzero(np.isin(seg[target], receipt['support_schedules']['6']['8']))
    eligible = np.min(np.abs(seg[target, None] - np.unique(seg[query])[None, :]), axis=1) > 2
    pp = np.flatnonzero(eligible)
    np.random.default_rng(20261203).shuffle(pp)
    random64 = pp[np.random.default_rng(20261203).permutation(len(pp))[:64]]
    assert set(oracle).issubset(set(pp))
    assert len(random64) == 64 and not set(target[random64]) & set(query)
    np.testing.assert_array_equal(np.bincount(y[target[oracle]], minlength=8), np.full(8, 8))
    return y, a, b, source, target, query, qp, target_x, {SUPPORTS[0]: oracle, SUPPORTS[1]: random64}


def main():
    start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = {
        'date': '2026-12-04', 'role': 'mechanism pilot on previously viewed training/development data',
        'bearing_partition': 'historical split 0 only', 'folds': [0], 'seeds': SEEDS,
        'query': '176 windows, identical to 2026-12-03 repeated-noise pilot',
        'source': 'same clean+one noisy source wave per window, same matched source noise assignment across all objectives',
        'target': 'same clean/-10/-15 dB observations, target-noise repeat 0',
        'support': 'either 8 labels per known class at offset 6 (privileged oracle) or fixed unlabeled-pool random global 64',
        'encoder': '128D source-only standardized log-STFT statistics -> residual MLP 128/128 -> LayerNorm -> 8-way head',
        'objectives': OBJECTIVES, 'extra_loss_weight': LOSS_WEIGHT, 'contrastive_temperature': 0.2,
        'training': {'epochs': EPOCHS, 'batch_size': BATCH_SIZE, 'optimizer': 'AdamW', 'lr': 0.001,
                     'weight_decay': 0.0001, 'source_only': True, 'no_target_query_selection': True},
        'evaluation': 'Frozen encoder, fresh source+support balanced logistic regression C=1; raw standardized feature anchor refit the same way.',
        'limits': ['Same physical class recordings across time blocks; no independent bearing generalization.',
                   'Single target noise draw and one development fold, so this is a small go/no-go probe.',
                   'Class contrastive and paired consistency are established objectives, not new methods.',
                   'No target query labels or clean target counterpart used in training.'],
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
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=2):
        y, a, b, source, target, query, qp, target_x, supports = prepare()
        zs = np.r_[a, b]
        sy = np.tile(y[source], 2)
        baseline, rows = {}, []
        for condition in CONDITIONS:
            xt = target_x[condition]
            for name, sp in supports.items():
                model, warns = fit_one('logistic_domain_balanced', np.r_[zs, xt[sp]],
                                        np.r_[sy, y[target[sp]]], len(zs))
                assert not warns
                pred = model.predict(xt[qp])
                baseline[(name, condition)] = pred
                rows.append({'seed': None, 'objective': 'raw_log_stft_anchor', 'support': name,
                             'condition': condition, 'support_class_counts': np.bincount(y[target[sp]], minlength=8).tolist(),
                             **score(y[query], pred)})
        # The raw-feature anchor must reproduce earlier independently saved predictions.
        previous = json.loads((REF / 'fold00.json').read_text(encoding='utf-8'))
        for condition in CONDITIONS:
            prior = [r['prediction'] for r in previous['predictions'] if r['offset'] == 6 and
                     r['support_per_class'] == 8 and r['condition'] == condition and
                     r['method'] == 'logistic_domain_balanced']
            np.testing.assert_array_equal(baseline[(SUPPORTS[0], condition)], prior)
        pilot = ROOT / 'results/railway_label_acquisition_pilot_20261203/fold00_private.json'
        if pilot.exists():
            prev = json.loads(pilot.read_text(encoding='utf-8'))
            for condition in CONDITIONS:
                prior = next(r['predictions'] for r in prev['records'] if r['condition'] == condition and
                             r['method'] == 'random0' and r['budget'] == 64)
                np.testing.assert_array_equal(baseline[(SUPPORTS[1], condition)], prior)
        for seed in SEEDS:
            for objective in OBJECTIVES:
                t0 = time.perf_counter()
                net, history = train_model(a, b, y[source], seed, objective)
                es = np.r_[embed(net, a), embed(net, b)]
                for condition in CONDITIONS:
                    et = embed(net, target_x[condition])
                    for name, sp in supports.items():
                        model, warns = fit_one('logistic_domain_balanced', np.r_[es, et[sp]],
                                                np.r_[sy, y[target[sp]]], len(es))
                        assert not warns
                        pred = model.predict(et[qp])
                        rows.append({'seed': seed, 'objective': objective, 'support': name,
                                     'condition': condition, 'support_class_counts': np.bincount(y[target[sp]], minlength=8).tolist(),
                                     **score(y[query], pred)})
                dump(OUT / f'train_{objective}_seed{seed}.json', {'loss_by_epoch': history,
                     'seconds': time.perf_counter() - t0})
                print(f'{seed} {objective}: final training loss={history[-1]:.4f}; seconds={time.perf_counter()-t0:.1f}', flush=True)
        dump(OUT / 'summary.json', {'protocol': protocol, 'metrics': rows,
                                   'raw_anchor_previous_groups': 6,
                                   'runtime_seconds': time.perf_counter() - start})
    print(f'COMPLETE groups={len(rows)} seconds={time.perf_counter()-start:.1f}', flush=True)


if __name__ == '__main__':
    main()
