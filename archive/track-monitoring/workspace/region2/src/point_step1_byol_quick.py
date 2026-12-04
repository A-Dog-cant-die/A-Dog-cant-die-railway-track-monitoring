#!/usr/bin/env python3
"""
Step 1 — Quick BYOL Diagnostic (Non-LOPO, Full Pretrain Pool)
===============================================================
Fast diagnostic: pretrain BYOL on ALL 5,704 windows to check:
  1. UMAP by pass — is pass clustering reduced compared to raw features?
  2. Linear probe — does BYOL embedding improve over raw 600d?
  3. Embedding quality metrics (silhouette, variance explained)

⚠ NOT LOPO-SAFE: encoder sees all passes. For diagnostic/tuning only.
"""
import json, sys, time, gc, warnings
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── Paths ──
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
DATA = ROOT / "data_processed"
PRETRAIN_NPZ = DATA / "pretrain_features/feature_vectors_pretrain.npz"
PRETRAIN_PQ = DATA / "pretrain_features/features_pretrain.parquet"
SEQ_NPZ = DATA / "features_new_benchmark_40/windows/250/feature_vectors_seq.npz"
SEQ_PQ = DATA / "features_new_benchmark_40/windows/250/features_windows_250.parquet"
LABELS_CSV = DATA / "labels_strict90.csv"

OUT_ROOT = Path("c:/Users/lenovo/Desktop/railway_papar/ara/experiments/outputs/region2/point_replacement/byol_quick_diag")
OUT_ROOT.mkdir(parents=True, exist_ok=True)

# ── Config ──
EPOCHS = 10  # Reduced for CPU; use 30+ for publication-grade
BATCH_SIZE = 128
EMB_DIM = 128
LR = 1e-3
SEED = 300

print("=" * 70)
print("STEP 1: Quick BYOL Diagnostic (Non-LOPO)")
print(f"Epochs={EPOCHS} | Batch={BATCH_SIZE} | EmbDim={EMB_DIM} | Seed={SEED}")
print(f"Output: {OUT_ROOT}")
print("=" * 70)

# ═══════════════════════════════════════════════════════════════
# LOAD DATA
# ═══════════════════════════════════════════════════════════════
print("\nLoading pretrain pool...")
X_pt = np.load(PRETRAIN_NPZ)['vectors'].astype(np.float32)
df_pt = pd.read_parquet(PRETRAIN_PQ)
print(f"  Pretrain: {len(X_pt)} windows from {df_pt['pass_id'].nunique()} passes")

print("Loading benchmark data...")
X_seq = np.load(SEQ_NPZ)['vectors'].astype(np.float32)
df_pq = pd.read_parquet(SEQ_PQ)
df_labels = pd.read_csv(LABELS_CSV)
print(f"  Benchmark: {len(X_seq)} windows from {df_pq['pass_id'].nunique()} passes")

# ── Per-pass center (global standardization for BYOL) ──
N_BLOCKS, FEAT_PER_BLOCK = 10, 60
X_blocks = X_pt.reshape(len(X_pt), N_BLOCKS, FEAT_PER_BLOCK)
pass_ids_pt = df_pt['pass_id'].values
for pid in np.unique(pass_ids_pt):
    pm = (pass_ids_pt == pid)
    if pm.sum() > 1:
        X_blocks[pm] -= X_blocks[pm].mean(axis=0, keepdims=True)

fmean = X_blocks.mean(axis=(0, 1), keepdims=True)
fstd = X_blocks.std(axis=(0, 1), keepdims=True) + 1e-8
X_blocks_std = (X_blocks - fmean) / fstd

# ═══════════════════════════════════════════════════════════════
# BYOL MODEL (same architecture as expB5)
# ═══════════════════════════════════════════════════════════════
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\nDevice: {DEVICE}")

class Encoder(nn.Module):
    def __init__(self, in_channels=60, hidden=64, emb_dim=128):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, hidden, 3, padding=1)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.conv2 = nn.Conv1d(hidden, hidden*2, 3, padding=1)
        self.bn2 = nn.BatchNorm1d(hidden*2)
        self.conv3 = nn.Conv1d(hidden*2, hidden*4, 3, padding=1)
        self.bn3 = nn.BatchNorm1d(hidden*4)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Linear(hidden*4, 512)
        self.fc2 = nn.Linear(512, emb_dim)

    def forward(self, x):
        if x.dim() == 3 and x.shape[1] == N_BLOCKS and x.shape[2] == FEAT_PER_BLOCK:
            x = x.transpose(1, 2)  # (B, 10, 60) -> (B, 60, 10)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool(x).squeeze(-1)
        x = F.relu(self.fc1(x))
        x = F.normalize(self.fc2(x), dim=1)
        return x

class Projector(nn.Module):
    def __init__(self, in_dim=128, hidden=256, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim))
    def forward(self, x): return self.net(x)

class Predictor(nn.Module):
    def __init__(self, in_dim=128, hidden=128, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim))
    def forward(self, x): return self.net(x)

def augment(x, rng):
    """Conservative vibration augmentations."""
    B = x.shape[0]
    x_aug = x.clone()
    if rng.random() < 0.8:
        x_aug += torch.randn_like(x_aug) * 0.01 * x.std().item()
    if rng.random() < 0.5:
        x_aug *= 0.95 + 0.1 * rng.random()
    if rng.random() < 0.5:
        shift = rng.randint(-1, 2)
        if shift > 0:
            x_aug[:, shift:] = x[:, :N_BLOCKS-shift]
        elif shift < 0:
            shift = -shift
            x_aug[:, :N_BLOCKS-shift] = x[:, shift:]
    if rng.random() < 0.15:
        axis = rng.randint(0, 3)
        start, end = axis * 20, (axis+1) * 20
        x_aug[:, :, start:end] *= 0.2
    return x_aug

# ═══════════════════════════════════════════════════════════════
# BYOL PRETRAINING (Full Pool, Non-LOPO)
# ═══════════════════════════════════════════════════════════════
print("\nPretraining BYOL on full pool...")
t0 = time.time()

X_tensor = torch.from_numpy(X_blocks_std).float()
dataset = torch.utils.data.TensorDataset(X_tensor)
loader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

encoder_online = Encoder(emb_dim=EMB_DIM).to(DEVICE)
encoder_target = Encoder(emb_dim=EMB_DIM).to(DEVICE)
projector = Projector(in_dim=EMB_DIM).to(DEVICE)
predictor = Predictor(in_dim=EMB_DIM).to(DEVICE)

# Initialize target with online weights
encoder_target.load_state_dict(encoder_online.state_dict())
for p in encoder_target.parameters():
    p.requires_grad = False

optimizer = torch.optim.Adam(
    list(encoder_online.parameters()) + list(projector.parameters()) + list(predictor.parameters()),
    lr=LR, weight_decay=1e-4)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

rng = np.random.RandomState(SEED)
torch.manual_seed(SEED)
if DEVICE.type == 'cuda':
    torch.cuda.manual_seed(SEED)

losses = []
for epoch in range(EPOCHS):
    epoch_loss = 0.0
    n_batches = 0
    for (batch,) in loader:
        x = batch.to(DEVICE)
        x_aug = augment(x, rng)

        # Online forward
        z1 = predictor(projector(encoder_online(x_aug)))

        # Target forward (no grad)
        with torch.no_grad():
            z2 = projector(encoder_target(x))

        # BYOL loss: 2 − 2 × cosine_similarity (implicitly normalizes)
        loss = 2 - 2 * F.cosine_similarity(z1, z2.detach()).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # EMA update target
        with torch.no_grad():
            for p_o, p_t in zip(encoder_online.parameters(), encoder_target.parameters()):
                p_t.data = 0.99 * p_t.data + 0.01 * p_o.data

        epoch_loss += loss.item()
        n_batches += 1

    scheduler.step()
    losses.append(epoch_loss / n_batches)
    if (epoch + 1) % 5 == 0:
        print(f"  Epoch {epoch+1}/{EPOCHS}: loss={losses[-1]:.4f}")

pretrain_time = time.time() - t0
print(f"  Pretraining done in {pretrain_time/60:.1f} min")

# ═══════════════════════════════════════════════════════════════
# EXTRACT EMBEDDINGS
# ═══════════════════════════════════════════════════════════════
print("\nExtracting embeddings...")
encoder_online.eval()

# On pretrain pool
emb_pt_list = []
with torch.no_grad():
    for i in range(0, len(X_blocks_std), BATCH_SIZE * 2):
        batch = torch.from_numpy(X_blocks_std[i:i+BATCH_SIZE*2]).float().to(DEVICE)
        emb_pt_list.append(encoder_online(batch).cpu().numpy())
emb_pt = np.concatenate(emb_pt_list, axis=0)
print(f"  Pretrain embeddings: {emb_pt.shape}")

# On benchmark data
X_seq_blocks = X_seq.reshape(len(X_seq), N_BLOCKS, FEAT_PER_BLOCK).astype(np.float32)
pass_ids_seq = df_pq['pass_id'].values
for pid in np.unique(pass_ids_seq):
    pm = (pass_ids_seq == pid)
    if pm.sum() > 1:
        X_seq_blocks[pm] -= X_seq_blocks[pm].mean(axis=0, keepdims=True)
X_seq_std = (X_seq_blocks - fmean) / fstd

emb_seq_list = []
with torch.no_grad():
    for i in range(0, len(X_seq_std), BATCH_SIZE * 2):
        batch = torch.from_numpy(X_seq_std[i:i+BATCH_SIZE*2]).float().to(DEVICE)
        emb_seq_list.append(encoder_online(batch).cpu().numpy())
emb_seq = np.concatenate(emb_seq_list, axis=0)
print(f"  Benchmark embeddings: {emb_seq.shape}")

# ═══════════════════════════════════════════════════════════════
# UMAP PROJECTION
# ═══════════════════════════════════════════════════════════════
print("\nComputing UMAP...")
try:
    import umap
    reducer = umap.UMAP(n_components=2, random_state=SEED, n_neighbors=30, min_dist=0.1)
    umap_pt = reducer.fit_transform(emb_pt)
    print(f"  UMAP shape: {umap_pt.shape}")
    HAS_UMAP = True
except ImportError:
    print("  WARNING: umap-learn not installed, using PCA instead")
    from sklearn.decomposition import PCA
    reducer = PCA(n_components=2, random_state=SEED)
    umap_pt = reducer.fit_transform(emb_pt)
    HAS_UMAP = False

# Also UMAP on raw 600d for comparison
from sklearn.decomposition import PCA
pca_raw = PCA(n_components=2, random_state=SEED)
umap_raw = pca_raw.fit_transform(X_blocks_std.reshape(len(X_blocks_std), -1))

# ═══════════════════════════════════════════════════════════════
# LINEAR PROBE on BENCHMARK DATA
# ═══════════════════════════════════════════════════════════════
print("\nLinear Probe Evaluation...")
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.metrics import average_precision_score
# Build point_replacement dataset on benchmark
df_lbl_ws = df_labels[df_labels['window_size'] == 250].copy()
df_lbl_ws['center_rounded'] = df_lbl_ws['center_pos'].round(3)
df_pq['center_rounded'] = df_pq['center_pos'].round(3)
df_pq_m = df_pq.merge(
    df_lbl_ws[['pass_id', 'center_rounded', 'label', 'maintenance_type']],
    on=['pass_id', 'center_rounded'], how='left')
df_pq_m['label'] = df_pq_m['label'].fillna(0).astype(int)
df_pq_m['maintenance_type'] = df_pq_m['maintenance_type'].fillna('none')

pos_mask = (df_pq_m['maintenance_type'] == 'point_replacement').values
neg_mask = (df_pq_m['maintenance_type'] == 'none').values
pos_idx = np.where(pos_mask)[0]
neg_idx = np.where(neg_mask)[0]
n_pos = len(pos_idx)
n_neg = min(n_pos * 3, len(neg_idx))
rng_np = np.random.RandomState(42)
neg_sampled = rng_np.choice(neg_idx, size=n_neg, replace=False)
all_idx = np.concatenate([pos_idx, neg_sampled])
y = np.array([1]*n_pos + [0]*n_neg, dtype=int)
passes = df_pq_m.iloc[all_idx]['pass_id'].values

print(f"  Point replacement benchmark: {n_pos} pos, {n_neg} neg, {len(np.unique(passes))} passes")

# Compare 3 feature sets
probe_results = {}

for feat_name, X_feat in [
    ('raw_600d', X_seq_std.reshape(len(X_seq_std), -1)[all_idx]),
    ('byol_128d', emb_seq[all_idx]),
    ('byol_128d_concat_raw30', np.concatenate([
        emb_seq[all_idx],
        X_seq_std.reshape(len(X_seq_std), -1)[all_idx][:, [2,18,12,22,38,32,42,58,52,62,82,98,92,102,122,118,128,142,138,148,162,158,168,182,178,188,202,198,208]]
    ], axis=1)),
]:
    X_s = StandardScaler().fit_transform(X_feat)
    gkf = GroupKFold(n_splits=min(3, len(np.unique(passes))))
    rf_scores = []
    lr_scores = []
    for tr, te in gkf.split(X_s, y, passes):
        rf = RandomForestClassifier(n_estimators=100, class_weight='balanced_subsample', n_jobs=-1, random_state=42)
        rf.fit(X_s[tr], y[tr])
        rf_scores.append(average_precision_score(y[te], rf.predict_proba(X_s[te])[:, 1]))
        lr = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
        lr.fit(X_s[tr], y[tr])
        lr_scores.append(average_precision_score(y[te], lr.predict_proba(X_s[te])[:, 1]))

    probe_results[feat_name] = {
        'rf_mean_auc': float(np.mean(rf_scores)),
        'rf_std_auc': float(np.std(rf_scores)),
        'lr_mean_auc': float(np.mean(lr_scores)),
        'lr_std_auc': float(np.std(lr_scores)),
        'per_fold_rf': [float(s) for s in rf_scores],
        'per_fold_lr': [float(s) for s in lr_scores],
    }
    print(f"  {feat_name}: RF={np.mean(rf_scores):.4f}±{np.std(rf_scores):.4f}, LR={np.mean(lr_scores):.4f}±{np.std(lr_scores):.4f}")

# ═══════════════════════════════════════════════════════════════
# CLUSTERING METRICS
# ═══════════════════════════════════════════════════════════════
print("\nClustering metrics...")
from sklearn.metrics import silhouette_score

# Silhouette: want LOW pass clustering (pass labels should NOT be clusterable)
# and HIGH fault label separability
passes_pt = df_pt['pass_id'].values
unique_pt_passes = np.unique(passes_pt)
if len(unique_pt_passes) > 50:
    # Subsample to top 50 passes for silhouette computation
    pass_counts = pd.Series(passes_pt).value_counts()
    top_passes = pass_counts.head(50).index
    mask = pd.Series(passes_pt).isin(top_passes).values
else:
    mask = slice(None)

sil_raw_pass = silhouette_score(
    X_blocks_std.reshape(len(X_blocks_std), -1)[mask],
    passes_pt[mask]) if len(np.unique(passes_pt[mask])) > 1 else 0
sil_byol_pass = silhouette_score(
    emb_pt[mask], passes_pt[mask]) if len(np.unique(passes_pt[mask])) > 1 else 0

# Variance explained by pass (eta²-like)
from sklearn.feature_selection import f_classif
f_raw, _ = f_classif(X_blocks_std.reshape(len(X_blocks_std), -1), passes_pt)
f_byol, _ = f_classif(emb_pt, passes_pt)
mean_f_raw = float(np.mean(f_raw))
mean_f_byol = float(np.mean(f_byol))

print(f"  Silhouette (pass): raw={sil_raw_pass:.4f} -> byol={sil_byol_pass:.4f} (lower=better)")
print(f"  Mean F-stat (pass): raw={mean_f_raw:.1f} -> byol={mean_f_byol:.1f} (lower=better)")

# ═══════════════════════════════════════════════════════════════
# SAVE OUTPUTS
# ═══════════════════════════════════════════════════════════════
print("\nSaving outputs...")

# Encoder
torch.save(encoder_online.state_dict(), OUT_ROOT / "encoder_quick_diag.pth")

# Embeddings
np.savez_compressed(OUT_ROOT / "embeddings_pretrain.npz",
    emb=emb_pt, umap_x=umap_pt[:, 0], umap_y=umap_pt[:, 1],
    pass_ids=passes_pt)
np.savez_compressed(OUT_ROOT / "embeddings_benchmark.npz",
    emb=emb_seq, pass_ids=df_pq['pass_id'].values)

# UMAP coordinates
np.savez(OUT_ROOT / "umap_coords.npz",
    byol_x=umap_pt[:, 0], byol_y=umap_pt[:, 1],
    raw_x=umap_raw[:, 0], raw_y=umap_raw[:, 1],
    pass_ids=passes_pt)

# Report
report = {
    'step': '1_byol_quick_diag',
    'generated': datetime.now().isoformat(),
    'pretrain': {
        'n_windows': int(len(X_pt)),
        'n_passes': int(df_pt['pass_id'].nunique()),
        'epochs': EPOCHS,
        'batch_size': BATCH_SIZE,
        'emb_dim': EMB_DIM,
        'lr': LR,
        'seed': SEED,
        'device': str(DEVICE),
        'pretrain_time_min': float(pretrain_time / 60),
        'final_loss': float(losses[-1]),
    },
    'linear_probe': probe_results,
    'clustering': {
        'silhouette_raw_pass': float(sil_raw_pass),
        'silhouette_byol_pass': float(sil_byol_pass),
        'mean_f_stat_raw': mean_f_raw,
        'mean_f_stat_byol': mean_f_byol,
        'has_umap': HAS_UMAP,
    },
    'benchmark_point': {
        'n_pos': int(n_pos),
        'n_neg': int(n_neg),
        'pos_passes': sorted(df_pq_m.iloc[pos_idx]['pass_id'].unique().tolist()),
    },
}

with open(OUT_ROOT / "linear_probe_quick_report.json", 'w') as f:
    json.dump(report, f, indent=2, default=str)

# Generate a quick summary plot
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Raw UMAP colored by pass (top 15 passes)
    top15 = pd.Series(passes_pt).value_counts().head(15).index
    cmap = plt.cm.tab20
    ax = axes[0]
    for i, pid in enumerate(top15):
        m = passes_pt == pid
        ax.scatter(umap_raw[m, 0], umap_raw[m, 1], c=[cmap(i % 20)], label=pid[:10],
                   s=2, alpha=0.6)
    ax.set_title(f'Raw 600d (PCA) — Sil={sil_raw_pass:.3f}')
    ax.legend(markerscale=5, fontsize=6, loc='upper right')

    # BYOL UMAP
    ax = axes[1]
    for i, pid in enumerate(top15):
        m = passes_pt == pid
        ax.scatter(umap_pt[m, 0], umap_pt[m, 1], c=[cmap(i % 20)], label=pid[:10],
                   s=2, alpha=0.6)
    method_name = 'UMAP' if HAS_UMAP else 'PCA'
    ax.set_title(f'BYOL 128d ({method_name}) — Sil={sil_byol_pass:.3f}')
    ax.legend(markerscale=5, fontsize=6, loc='upper right')

    # Training loss
    ax = axes[2]
    ax.plot(losses)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('BYOL Loss')
    ax.set_title(f'Training Loss (final={losses[-1]:.4f})')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT_ROOT / "UMAP_by_pass.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: UMAP_by_pass.png")
except Exception as e:
    print(f"  Plot error (non-fatal): {e}")

print(f"\nOutput: {OUT_ROOT}")
print("Done!")
