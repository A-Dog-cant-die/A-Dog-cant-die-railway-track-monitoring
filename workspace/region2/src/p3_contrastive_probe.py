#!/usr/bin/env python3
"""
P3: Contrastive Quick Probe (CPU mode)
──────────────────────────────────────
Minimal BYOL-style pretraining on sequence features (600d),
followed by linear probe for frog_replacement and point_replacement.

CPU mode adaptations:
- Tiny encoder (64→128 dims)
- Batch size 32, epochs 15
- Single global pretrain (not per-repeat)
- Linear probe using stratified CV
"""

import json, logging, sys, os, warnings, time, copy
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path("d:/RAILWAY/workspace/region2")
EXP = ROOT / "experiments"
DATA = ROOT / "data_processed"

OUT_CONTRASTIVE = EXP / "contrastive"
OUT_LOG = EXP / "logs"
for d in [OUT_CONTRASTIVE, OUT_LOG]:
    d.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 32
N_EPOCHS = 15
EMBEDDING_DIM = 128
RANDOM_SEED = 300
N_REPEATS = 5

log_path = OUT_LOG / "contrastive_quick_probe.log"
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.FileHandler(log_path, mode='w'), logging.StreamHandler(sys.stdout)])
log = logging.getLogger("P3")
log.info("="*60)
log.info("P3: Contrastive Quick Probe (CPU) — %s", datetime.now().isoformat())

# ═══════════════════════════════════════════════════
# 1. Load data
# ═══════════════════════════════════════════════════
log.info("Loading data...")
X_seq = np.load(DATA / "features_new_benchmark_40/windows/250/feature_vectors_seq.npz")['vectors'].astype(np.float32)
df = pd.read_parquet(DATA / "features_new_benchmark_40/windows/250/features_windows_250.parquet")
s90 = pd.read_csv(EXP / "data/labels_strict90.csv")
s90_250 = s90[s90['window_size'] == 250].copy()
s90_250['center_rounded'] = s90_250['center_pos'].round(3)
df['center_rounded'] = df['center_pos'].round(3)
df = df.merge(s90_250[['pass_id', 'center_rounded', 'label', 'maintenance_type']],
              on=['pass_id', 'center_rounded'], how='left')
df['label'] = df['label'].fillna(0).astype(int)
df['maintenance_type'] = df['maintenance_type'].fillna('none')

log.info(f"Sequence features: {X_seq.shape}, df: {len(df)}")

# Reshape to N × 10 × 60
N = X_seq.shape[0]
X_blocks = X_seq.reshape(N, 10, 60).astype(np.float32)

# Per-pass centering
for pid in df['pass_id'].unique():
    pmask = df['pass_id'] == pid
    if pmask.sum() > 1:
        pidx = np.where(pmask)[0]
        pass_mean = X_blocks[pidx].mean(axis=0, keepdims=True)
        X_blocks[pidx] -= pass_mean

# Standardize per feature across all windows
fmean = X_blocks.mean(axis=(0, 1), keepdims=True)
fstd = X_blocks.std(axis=(0, 1), keepdims=True) + 1e-8
X_blocks = (X_blocks - fmean) / fstd

log.info(f"Preprocessed: {X_blocks.shape}, mean={X_blocks.mean():.4f}, std={X_blocks.std():.4f}")

# ═══════════════════════════════════════════════════
# 2. Simple 1D-CNN Encoder
# ═══════════════════════════════════════════════════
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

device = torch.device('cpu')
log.info(f"Using device: {device}")

class TinyEncoder(nn.Module):
    """Minimal 1D-CNN encoder for 10×60 sequence blocks."""
    def __init__(self, in_channels=60, hidden=64, out_dim=128):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, hidden, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.conv2 = nn.Conv1d(hidden, hidden*2, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(hidden*2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(hidden*2, out_dim)

    def forward(self, x):
        # x: B × 10 × 60 → B × 60 × 10
        x = x.transpose(1, 2)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x).squeeze(-1)  # B × hidden*2
        x = self.fc(x)
        return F.normalize(x, dim=-1)

class Projector(nn.Module):
    """Simple MLP projector."""
    def __init__(self, in_dim=128, hidden=64, out_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)

# ═══════════════════════════════════════════════════
# 3. BYOL-style training (simplified)
# ═══════════════════════════════════════════════════
log.info("Building BYOL training loop...")

def augment(x, rng):
    """Light augmentations for 10×60 blocks."""
    B = x.shape[0]
    x_aug = x.clone()

    # Gaussian noise
    if rng.random() < 0.8:
        noise_std = 0.01 * x.std().item()
        x_aug += torch.randn_like(x_aug) * noise_std

    # Amplitude scaling
    if rng.random() < 0.5:
        scale = 0.95 + 0.1 * rng.random()
        x_aug *= scale

    # Block shift
    if rng.random() < 0.5:
        shift = rng.randint(-1, 2)
        if shift > 0:
            x_aug[:, :-shift] = x[:, shift:]
        elif shift < 0:
            x_aug[:, -shift:] = x[:, :shift]

    return x_aug

encoder = TinyEncoder(in_channels=60, hidden=64, out_dim=EMBEDDING_DIM).to(device)
target_encoder = TinyEncoder(in_channels=60, hidden=64, out_dim=EMBEDDING_DIM).to(device)
projector = Projector(in_dim=EMBEDDING_DIM, hidden=64, out_dim=64).to(device)
target_projector = Projector(in_dim=EMBEDDING_DIM, hidden=64, out_dim=64).to(device)

# Copy params
target_encoder.load_state_dict(encoder.state_dict())
target_projector.load_state_dict(projector.state_dict())

# Only train on unlabeled data (label=0) to avoid memorizing positives
unlabeled_mask = df['label'] == 0
X_unlabeled = X_blocks[unlabeled_mask.values]
log.info(f"Pretrain on {len(X_unlabeled)} unlabeled windows")

dataset = TensorDataset(torch.from_numpy(X_unlabeled))
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

optimizer = torch.optim.Adam(list(encoder.parameters()) + list(projector.parameters()),
                              lr=1e-3, weight_decay=1e-4)
momentum = 0.99

log.info(f"Training {N_EPOCHS} epochs, {len(loader)} batches/epoch...")
t0 = time.time()
rng = np.random.RandomState(RANDOM_SEED)

for epoch in range(N_EPOCHS):
    epoch_loss = 0.0
    for batch_idx, (x_batch,) in enumerate(loader):
        x_batch = x_batch.to(device)

        # Two augmented views
        x1 = augment(x_batch, rng)
        x2 = augment(x_batch, rng)

        # Online network
        z1 = projector(encoder(x1))
        # Target network
        with torch.no_grad():
            z2 = target_projector(target_encoder(x2))

        # Cosine similarity loss
        loss = 2 - 2 * F.cosine_similarity(z1, z2.detach()).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # EMA update target
        with torch.no_grad():
            for p, tp in zip(encoder.parameters(), target_encoder.parameters()):
                tp.data = momentum * tp.data + (1 - momentum) * p.data
            for p, tp in zip(projector.parameters(), target_projector.parameters()):
                tp.data = momentum * tp.data + (1 - momentum) * p.data

        epoch_loss += loss.item()

    if (epoch + 1) % 5 == 0:
        log.info(f"  Epoch {epoch+1}/{N_EPOCHS}, loss={epoch_loss/len(loader):.4f}")

train_time = time.time() - t0
log.info(f"Pretrain done in {train_time:.1f}s ({N_EPOCHS} epochs)")

# Save encoder
torch.save(encoder.state_dict(), str(OUT_CONTRASTIVE / "enc_quick_probe.pth"))
log.info(f"Saved: {OUT_CONTRASTIVE / 'enc_quick_probe.pth'}")

# ═══════════════════════════════════════════════════
# 4. Extract embeddings for all windows
# ═══════════════════════════════════════════════════
log.info("Extracting embeddings...")
encoder.eval()
all_embeddings = []
batch_size = 64
for i in range(0, N, batch_size):
    batch = torch.from_numpy(X_blocks[i:i+batch_size]).to(device)
    with torch.no_grad():
        emb = encoder(batch).cpu().numpy()
    all_embeddings.append(emb)
all_emb = np.vstack(all_embeddings)
log.info(f"Embeddings: {all_emb.shape}")

np.savez_compressed(OUT_CONTRASTIVE / "embeddings_quick_probe.npz", embeddings=all_emb)

# ═══════════════════════════════════════════════════
# 5. Linear probe on per-fault subsets
# ═══════════════════════════════════════════════════
log.info("─" * 50)
log.info("Linear probe evaluation...")

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score

probe_results = {}

for fault_type in ["frog_replacement", "point_replacement"]:
    log.info(f"Probing: {fault_type}")
    ft_data = EXP / "data/selected_faults" / fault_type.replace(' ', '_')
    pos_df = pd.read_parquet(ft_data / "positives_strict90.parquet")
    neg_df = pd.read_parquet(ft_data / "negatives_strict90.parquet")
    pos_X = np.load(ft_data / "positives_features_strict90.npz")['vectors']
    neg_X = np.load(ft_data / "negatives_features_strict90.npz")['vectors']

    # Find embeddings for these windows
    pos_mask = df['window_id'].isin(pos_df['window_id']).values
    neg_mask = df['window_id'].isin(neg_df['window_id']).values
    pos_emb = all_emb[pos_mask]
    neg_emb = all_emb[neg_mask]

    # Baseline: summary features
    pos_sum = pos_X.astype(np.float64)
    neg_sum = neg_X.astype(np.float64)

    per_repeat_emb = []
    per_repeat_baseline = []
    rng = np.random.RandomState(RANDOM_SEED)

    for repeat in range(N_REPEATS):
        # Stratified split
        pos_idx = np.arange(len(pos_emb))
        neg_idx = np.arange(len(neg_emb))
        rng.shuffle(pos_idx); rng.shuffle(neg_idx)

        n_test_pos = max(1, len(pos_idx) // 3)
        n_test_neg = max(1, len(neg_idx) // 3)

        train_idx = np.concatenate([
            np.arange(len(pos_emb))[n_test_pos:],
            np.arange(len(neg_emb))[n_test_neg:] + len(pos_emb),
        ])

        # Embedding probe
        X_emb_all = np.vstack([pos_emb, neg_emb])
        y_all = np.array([1]*len(pos_emb) + [0]*len(neg_emb))
        scaler_emb = StandardScaler()
        X_emb_s = scaler_emb.fit_transform(X_emb_all)
        clf_emb = LogisticRegression(C=1.0, class_weight='balanced', solver='liblinear', random_state=repeat)
        clf_emb.fit(X_emb_s[train_idx], y_all[train_idx])

        test_idx = np.array([i for i in range(len(y_all)) if i not in train_idx])
        if len(np.unique(y_all[test_idx])) >= 2:
            ap_emb = average_precision_score(y_all[test_idx], clf_emb.predict_proba(X_emb_s[test_idx])[:, 1])
            per_repeat_emb.append(float(ap_emb))

        # Baseline probe (summary)
        X_sum_all = np.vstack([pos_sum, neg_sum])
        scaler_sum = StandardScaler()
        X_sum_s = scaler_sum.fit_transform(X_sum_all)
        clf_sum = LogisticRegression(C=1.0, class_weight='balanced', solver='liblinear', random_state=repeat)
        clf_sum.fit(X_sum_s[train_idx], y_all[train_idx])
        if len(np.unique(y_all[test_idx])) >= 2:
            ap_sum = average_precision_score(y_all[test_idx], clf_sum.predict_proba(X_sum_s[test_idx])[:, 1])
            per_repeat_baseline.append(float(ap_sum))

    probe_results[fault_type] = {
        'contrastive_embedding': {
            'pr_auc_mean': float(np.mean(per_repeat_emb)) if per_repeat_emb else None,
            'pr_auc_std': float(np.std(per_repeat_emb)) if per_repeat_emb else None,
            'values': per_repeat_emb,
        },
        'baseline_summary': {
            'pr_auc_mean': float(np.mean(per_repeat_baseline)) if per_repeat_baseline else None,
            'pr_auc_std': float(np.std(per_repeat_baseline)) if per_repeat_baseline else None,
            'values': per_repeat_baseline,
        },
    }

    if per_repeat_emb and per_repeat_baseline:
        delta = np.mean(per_repeat_emb) - np.mean(per_repeat_baseline)
        log.info(f"  {fault_type}: Embedding={np.mean(per_repeat_emb):.4f} ± {np.std(per_repeat_emb):.4f}, "
                 f"Baseline={np.mean(per_repeat_baseline):.4f} ± {np.std(per_repeat_baseline):.4f}, Δ={delta:+.4f}")

# ═══════════════════════════════════════════════════
# 6. Save results
# ═══════════════════════════════════════════════════
results = {
    'generated': datetime.now().isoformat(),
    'parameters': {
        'n_epochs': N_EPOCHS, 'batch_size': BATCH_SIZE, 'embedding_dim': EMBEDDING_DIM,
        'n_repeats': N_REPEATS, 'random_seed': RANDOM_SEED, 'device': str(device),
        'n_unlabeled_pretrain': int(unlabeled_mask.sum()),
        'pretrain_time_s': float(train_time),
    },
    'probe_results': probe_results,
}
with open(OUT_CONTRASTIVE / "linear_probe_results.json", 'w') as f:
    json.dump(results, f, indent=2, default=str)

log.info("─" * 50)
log.info("Probe results saved: %s", OUT_CONTRASTIVE / "linear_probe_results.json")
log.info("DONE")

# Final comparison
for ft in probe_results:
    emb = probe_results[ft]['contrastive_embedding']['pr_auc_mean']
    bl = probe_results[ft]['baseline_summary']['pr_auc_mean']
    if emb and bl:
        log.info(f"  {ft}: Embedding={emb:.4f} | Baseline={bl:.4f} | Δ={emb-bl:+.4f}")
