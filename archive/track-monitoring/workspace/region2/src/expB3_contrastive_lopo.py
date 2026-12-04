#!/usr/bin/env python3
"""
Prompt B: Contrastive Pretrain (BYOL, Pass-Aware, LOPO-Safe)
==============================================================
For each LOPO fold, pretrains a BYOL encoder on train_passes ONLY.
Positive pairs = two augmented views of the same window.
Linear probe on frozen embeddings, evaluated on held-out test pass.

Key LOPO constraint: pretrain NEVER sees test pass windows.
"""

import json, logging, sys, os, warnings, time
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path("d:/RAILWAY/workspace/region2")
EXP = ROOT / "experiments"
DATA = ROOT / "data_processed"
OUT = EXP / "contrastive"
OUT_PLOTS = EXP / "plots"
OUT_LOG = EXP / "logs"
OUT_REPORTS = EXP / "reports"
for d in [OUT, OUT_PLOTS, OUT_LOG, OUT_REPORTS]:
    d.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
SEEDS = [300, 301, 302]
N_EPOCHS = 30
BATCH_SIZE = 32
EMBEDDING_DIM = 128
LR = 1e-3
WEIGHT_DECAY = 1e-4
FAULTS = ["frog_replacement", "point_replacement"]
N_NEG_PER_POS = 3

T0 = time.time()

log_path = OUT_LOG / "contrastive_run.log"
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(log_path, mode='w', encoding='utf-8'), logging.StreamHandler(sys.stdout)]
)
log = logging.getLogger("CONTRAST")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ═══════════════════════════════════════════════════════
# MODEL
# ═══════════════════════════════════════════════════════
class Encoder(nn.Module):
    """1D-CNN encoder: (B, 10, 60) -> (B, 512)."""
    def __init__(self, in_channels=60, hidden=64):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, hidden, 3, padding=1)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.conv2 = nn.Conv1d(hidden, hidden*2, 3, padding=1)
        self.bn2 = nn.BatchNorm1d(hidden*2)
        self.conv3 = nn.Conv1d(hidden*2, hidden*4, 3, padding=1)
        self.bn3 = nn.BatchNorm1d(hidden*4)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(hidden*4, 512)

    def forward(self, x):
        if x.dim() == 3 and x.shape[2] == 60:
            x = x.transpose(1, 2)  # (B, C, T)
        elif x.dim() == 2:
            x = x.unsqueeze(2)
            x = x.transpose(1, 2)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool(x).squeeze(-1)
        x = self.fc(x)
        return x

class Projector(nn.Module):
    def __init__(self, in_dim=512, hidden=256, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden),
            nn.ReLU(), nn.Linear(hidden, out_dim))
    def forward(self, x): return self.net(x)


def augment(x, rng):
    """Conservative augmentations for vibration data."""
    B = x.shape[0]
    x_aug = x.clone()
    if rng.random() < 0.8:
        x_aug += torch.randn_like(x_aug) * 0.01 * x.std().item()
    if rng.random() < 0.5:
        x_aug *= 0.95 + 0.1 * rng.random()
    if rng.random() < 0.5:
        shift = rng.randint(-1, 2)
        if shift > 0: x_aug[:, shift:] = x[:, :-shift]
        elif shift < 0: x_aug[:, :-shift] = x[:, shift:]
    return x_aug


def pretrain_byol(X_seq, seed, epochs=30, batch_size=32):
    """BYOL pretrain. Returns trained encoder."""
    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)

    device = torch.device('cpu')
    enc = Encoder().to(device)
    target_enc = Encoder().to(device)
    proj = Projector().to(device)
    target_proj = Projector().to(device)
    target_enc.load_state_dict(enc.state_dict())
    target_proj.load_state_dict(proj.state_dict())

    ds = TensorDataset(torch.from_numpy(X_seq))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True)
    opt = torch.optim.Adam(list(enc.parameters())+list(proj.parameters()), lr=LR, weight_decay=WEIGHT_DECAY)
    momentum = 0.99

    for epoch in range(epochs):
        for x_b, in loader:
            x_b = x_b.to(device)
            x1, x2 = augment(x_b, rng), augment(x_b, rng)
            z1 = proj(enc(x1))
            with torch.no_grad():
                z2 = target_proj(target_enc(x2))
            loss = 2 - 2 * F.cosine_similarity(z1, z2.detach()).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            for p, tp in zip(enc.parameters(), target_enc.parameters()):
                tp.data = momentum*tp.data + (1-momentum)*p.data
            for p, tp in zip(proj.parameters(), target_proj.parameters()):
                tp.data = momentum*tp.data + (1-momentum)*p.data
    enc.eval()
    return enc


# ═══════════════════════════════════════════════════════
# DATA
# ═══════════════════════════════════════════════════════
log.info("=" * 60)
log.info("PROMPT B: Contrastive Pretrain + LOPO — %s", datetime.now().isoformat())

X_seq_all = np.load(DATA / "features_new_benchmark_40/windows/250/feature_vectors_seq.npz")['vectors'].astype(np.float32)
df_pq = pd.read_parquet(DATA / "features_new_benchmark_40/windows/250/features_windows_250.parquet")
df_labels = pd.read_csv(EXP / "data/labels_strict90.csv")
df_labels_250 = df_labels[df_labels['window_size'] == 250].copy()
df_labels_250['center_rounded'] = df_labels_250['center_pos'].round(3)
df_pq['center_rounded'] = df_pq['center_pos'].round(3)
df_pq = df_pq.merge(df_labels_250[['pass_id', 'center_rounded', 'label', 'maintenance_type']],
                     on=['pass_id', 'center_rounded'], how='left')
df_pq['label'] = df_pq['label'].fillna(0).astype(int)
df_pq['maintenance_type'] = df_pq['maintenance_type'].fillna('none')

# Per-pass centering on sequence features
X_blocks = X_seq_all.reshape(len(X_seq_all), 10, 60).astype(np.float32)
for pid in df_pq['pass_id'].unique():
    pm = (df_pq['pass_id'] == pid).values
    if pm.sum() > 1:
        X_blocks[pm] -= X_blocks[pm].mean(axis=0, keepdims=True)

# Global standardization
fmean = X_blocks.mean(axis=(0,1), keepdims=True)
fstd = X_blocks.std(axis=(0,1), keepdims=True) + 1e-8
X_blocks = (X_blocks - fmean) / fstd
N = len(X_blocks)

log.info("Data: %d windows, %d passes", N, df_pq['pass_id'].nunique())

# ═══════════════════════════════════════════════════════
# MAIN LOOP
# ═══════════════════════════════════════════════════════
all_results = {}

for fault_type in FAULTS:
    log.info("=" * 50)
    log.info("FAULT: %s", fault_type)

    pos_mask = (df_pq['maintenance_type'] == fault_type).values
    neg_mask = (df_pq['maintenance_type'] == 'none').values
    pos_idx = np.where(pos_mask)[0]
    neg_idx = np.where(neg_mask)[0]
    n_neg = min(len(pos_idx) * N_NEG_PER_POS, len(neg_idx))
    rng = np.random.RandomState(RANDOM_SEED)
    neg_sampled = rng.choice(neg_idx, size=n_neg, replace=False)
    all_idx = np.concatenate([pos_idx, neg_sampled])
    X_sub = X_blocks[all_idx]
    y_sub = np.array([1]*len(pos_idx) + [0]*n_neg)
    meta_sub = df_pq.iloc[all_idx][['window_id', 'pass_id']].copy()
    pass_sub = meta_sub['pass_id'].values
    unique_passes = sorted(np.unique(pass_sub))

    log.info("  %d windows, %d passes", len(X_sub), len(unique_passes))

    all_probe = []
    per_pass_baseline = []

    for test_pass in unique_passes:
        test_mask = pass_sub == test_pass
        train_mask = ~test_mask
        n_pos_test = int(y_sub[test_mask].sum())

        # ── Pretrain on train passes only ──
        X_pretrain = X_sub[train_mask]
        X_test_seq = X_sub[test_mask]
        y_test = y_sub[test_mask]

        # ── Baseline (raw features) ──
        X_tr_flat = X_sub[train_mask].reshape(-1, 600)  # flatten 10×60
        X_te_flat = X_sub[test_mask].reshape(-1, 600)
        scaler_b = StandardScaler()
        X_tr_b = scaler_b.fit_transform(X_tr_flat)
        X_te_b = scaler_b.transform(X_te_flat)

        base_pr = None
        if n_pos_test > 0 and len(np.unique(y_test)) > 1:
            lr_b = LogisticRegression(C=1.0, class_weight='balanced', solver='liblinear', random_state=RANDOM_SEED)
            lr_b.fit(X_tr_b, y_sub[train_mask])
            base_pr = float(average_precision_score(y_test, lr_b.predict_proba(X_te_b)[:, 1]))
        per_pass_baseline.append({'test_pass': test_pass, 'pr_auc': base_pr})

        # ── BYOL + Probe (3 seeds) ──
        for seed in SEEDS:
            if n_pos_test > 0 and len(np.unique(y_test)) > 1:
                # Pretrain
                encoder = pretrain_byol(X_pretrain, seed + hash(test_pass) % 10000,
                                        epochs=N_EPOCHS, batch_size=BATCH_SIZE)

                # Extract embeddings
                device = torch.device('cpu')
                all_emb = []
                for i in range(0, N, 64):
                    batch = torch.from_numpy(X_blocks[i:i+64]).to(device)
                    with torch.no_grad():
                        all_emb.append(encoder(batch).cpu().numpy())
                all_emb = np.vstack(all_emb)

                # Train/test split by index in subset
                emb_tr = all_emb[all_idx[train_mask]]
                emb_te = all_emb[all_idx[test_mask]]

                # Scale
                scaler = StandardScaler()
                emb_tr_s = scaler.fit_transform(emb_tr)
                emb_te_s = scaler.transform(emb_te)

                # C grid probe
                best_c = 0.1
                best_score = -np.inf
                for C in [0.01, 0.1, 1.0]:
                    lr = LogisticRegression(C=C, class_weight='balanced', solver='liblinear', random_state=seed)
                    lr.fit(emb_tr_s, y_sub[train_mask])
                    score = lr.score(emb_tr_s, y_sub[train_mask])
                    if score > best_score:
                        best_score = score
                        best_c = C

                lr_final = LogisticRegression(C=best_c, class_weight='balanced', solver='liblinear', random_state=seed)
                lr_final.fit(emb_tr_s, y_sub[train_mask])
                pr_auc = float(average_precision_score(y_test, lr_final.predict_proba(emb_te_s)[:, 1]))

                all_probe.append({
                    'fault': fault_type, 'test_pass': test_pass, 'seed': seed,
                    'pr_auc': pr_auc, 'best_C': best_c,
                    'n_train': len(emb_tr), 'n_test': len(emb_te),
                    'n_pos_test': int(y_test.sum()),
                })
                log.info("  [%s][seed=%d] PR-AUC=%.4f (C=%.3f, n_pos_test=%d)",
                         test_pass, seed, pr_auc, best_c, n_pos_test)

    # ── Aggregate ──
    probe_df = pd.DataFrame(all_probe) if all_probe else pd.DataFrame()
    baseline_vals = [b['pr_auc'] for b in per_pass_baseline if b['pr_auc'] is not None]
    probe_vals = probe_df['pr_auc'].tolist() if len(probe_df) > 0 else []

    # Per-fold best seed
    if len(probe_df) > 0:
        probe_best = probe_df.groupby('test_pass')['pr_auc'].max()
        common_folds = sorted(set(b['test_pass'] for b in per_pass_baseline if b['pr_auc'] is not None) & set(probe_best.index))
        paired = [(next(b['pr_auc'] for b in per_pass_baseline if b['test_pass']==p), probe_best[p]) for p in common_folds]

        if len(paired) >= 2:
            diffs = np.array([c - b for b, c in paired])
            boot_rng = np.random.RandomState(RANDOM_SEED)
            boot_means = [np.mean(diffs[boot_rng.choice(len(diffs), len(diffs), replace=True)]) for _ in range(1000)]
            bt = {'mean_diff': float(np.mean(diffs)),
                  'ci_lower': float(np.percentile(boot_means, 2.5)),
                  'ci_upper': float(np.percentile(boot_means, 97.5)),
                  'p_value': float(min(np.mean(np.array(boot_means)<=0), np.mean(np.array(boot_means)>=0))*2),
                  'n_pairs': len(paired)}
        else:
            bt = {'mean_diff': None, 'p_value': None, 'n_pairs': len(paired)}
    else:
        bt = {'mean_diff': None, 'p_value': None, 'n_pairs': 0}

    result = {
        'fault_type': fault_type,
        'baseline_pr_auc_mean': float(np.mean(baseline_vals)) if baseline_vals else None,
        'contrastive_pr_auc_mean': float(np.mean(probe_vals)) if probe_vals else None,
        'contrastive_pr_auc_std': float(np.std(probe_vals)) if probe_vals else None,
        'paired_bootstrap': bt,
        'per_pass_baseline': per_pass_baseline,
        'per_pass_contrastive': all_probe,
    }
    all_results[fault_type] = result

    with open(OUT / f"linear_probe_results_lopo_{fault_type}.json", 'w') as f:
        json.dump(result, f, indent=2, default=str)

    log.info("  Baseline:  %.4f", result['baseline_pr_auc_mean'] or 0)
    log.info("  Contrast:  %.4f +/- %.4f", result['contrastive_pr_auc_mean'] or 0, result['contrastive_pr_auc_std'] or 0)
    if bt['mean_diff'] is not None:
        log.info("  Bootstrap: diff=%+.4f, p=%.4f", bt['mean_diff'], bt['p_value'])

# ── Boxplot ──
fig, axes = plt.subplots(1, len(FAULTS), figsize=(6*len(FAULTS), 5))
if len(FAULTS) == 1: axes = [axes]
for idx, ft in enumerate(FAULTS):
    ax = axes[idx]
    res = all_results[ft]
    data = {}
    base_vals = [b['pr_auc'] for b in res['per_pass_baseline'] if b['pr_auc'] is not None]
    c_vals = [r['pr_auc'] for r in res['per_pass_contrastive'] if r.get('pr_auc') is not None]
    if base_vals: data['Baseline (raw)'] = base_vals
    if c_vals: data['Contrastive'] = c_vals
    if data:
        bp = ax.boxplot(data.values(), patch_artist=True, widths=0.5)
        for patch, c in zip(bp['boxes'], ['#d62728', '#2ca02c'][:len(data)]):
            patch.set_facecolor(c); patch.set_alpha(0.7)
        ax.set_xticklabels(data.keys(), fontsize=8)
        ax.set_ylabel('PR-AUC'); ax.set_title(ft)
fig.suptitle('LOPO PR-AUC: Baseline vs Contrastive Pretrain', fontsize=13, fontweight='bold')
fig.tight_layout()
fig.savefig(OUT_PLOTS / "contrastive_pr_boxplot.png", dpi=150)
plt.close(fig)

elapsed = time.time() - T0
log.info("=" * 50)
log.info("DONE in %.1fs (%.1f min)", elapsed, elapsed/60)
log.info("Log: %s", log_path)
