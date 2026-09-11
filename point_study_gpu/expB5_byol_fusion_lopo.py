#!/usr/bin/env python3
"""
BYOL Embedding Fusion + LOPO — Strict Pass-Isolated Pretraining
================================================================
For each LOPO fold:
  1. Pretrain BYOL encoder on train_passes ONLY (all unlabeled windows)
  2. Extract 128d embeddings for all windows
  3. Fuse with selected energy features (RMS, band energy, envelope)
  4. Train RF/LR classifier with GroupKFold inner CV
  5. Evaluate on held-out test pass

Key constraints:
  - LOPO-safe: encoder NEVER sees test pass during pretraining
  - Fusion preserves RMS diagnostic signal (critical for point_replacement)
  - GPU auto-detect with CPU fallback

Usage:
  python expB5_byol_fusion_lopo.py --fault frog_replacement --quick
  python expB5_byol_fusion_lopo.py --fault all --full --gpu
"""

import json, logging, sys, os, warnings, time, gc
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════
# CONFIG — auto-detect paths (GPU package layout vs local dev layout)
# ═══════════════════════════════════════════════════════════════
SCRIPT_DIR = Path(__file__).resolve().parent

# GPU package layouts: data/ next to script OR data/ in parent dir
PKG_DATA_A = SCRIPT_DIR / "data"
PKG_DATA_B = SCRIPT_DIR.parent / "data"
if PKG_DATA_A.exists():
    PKG_DATA = PKG_DATA_A
    PKG_PRETRAIN = SCRIPT_DIR / "pretrain"
elif PKG_DATA_B.exists():
    PKG_DATA = PKG_DATA_B
    PKG_PRETRAIN = SCRIPT_DIR.parent / "pretrain"
else:
    PKG_DATA = None
    PKG_PRETRAIN = None

# Local dev layout
DEV_ROOT = Path("d:/RAILWAY/workspace/region2")
DEV_DATA = DEV_ROOT / "data_processed"
DEV_EXP_DATA = DEV_ROOT / "experiments" / "data"

# Auto-detect: if package data dir exists, use package layout
if PKG_DATA is not None:
    DATA = PKG_DATA
    PRETRAIN_DIR = PKG_PRETRAIN
    EXP_DATA = PKG_DATA  # labels shipped alongside benchmark data
    OUT_ROOT = SCRIPT_DIR / "outputs"
else:
    DATA = DEV_DATA
    PRETRAIN_DIR = DEV_DATA / "pretrain_features"
    EXP_DATA = DEV_EXP_DATA
    OUT_ROOT = Path("c:/Users/lenovo/Desktop/railway_papar/ara/experiments/outputs/batch_effect")

OUT_BYOL = OUT_ROOT / "results" / "byol_fusion"
OUT_PLOTS = OUT_ROOT / "plots" / "byol"
OUT_LOGS = OUT_ROOT / "logs"
OUT_REPORTS = OUT_ROOT / "reports"
for d in [OUT_BYOL, OUT_PLOTS, OUT_LOGS, OUT_REPORTS]:
    d.mkdir(parents=True, exist_ok=True)

# Feature data paths (differ between layouts)
if PKG_DATA is not None:
    SEQ_NPZ = PKG_DATA / "feature_vectors_seq.npz"
    SEQ_PQ = PKG_DATA / "features_windows_250.parquet"
    LABELS_CSV = EXP_DATA / "labels_strict90.csv"
    PRETRAIN_NPZ = PRETRAIN_DIR / "feature_vectors_pretrain.npz"
    PRETRAIN_PQ = PRETRAIN_DIR / "features_pretrain.parquet"
else:
    SEQ_NPZ = DATA / "features_new_benchmark_40/windows/250/feature_vectors_seq.npz"
    SEQ_PQ = DATA / "features_new_benchmark_40/windows/250/features_windows_250.parquet"
    LABELS_CSV = EXP_DATA / "labels_strict90.csv"
    PRETRAIN_NPZ = PRETRAIN_DIR / "feature_vectors_pretrain.npz"
    PRETRAIN_PQ = PRETRAIN_DIR / "features_pretrain.parquet"

RANDOM_SEED = 42
FAULTS = ["frog_replacement", "point_replacement", "expansion_joint_replacement"]
N_NEG_PER_POS = 3

# BYOL hyperparams
EMBEDDING_DIM = 128
ENCODER_HIDDEN = 64
BYOL_LR = 1e-3
BYOL_WEIGHT_DECAY = 1e-4
BYOL_MOMENTUM = 0.99

# Energy features for fusion
# Per-axis (20 features): mean(0), std(1), rms(2), peak(3), p2p(4), energy(5),
#   skew(6), kurt(7), zcr(8), crest(9), psd0-50(10), psd50-200(11), psd200-1k(12),
#   psd_total(13), dwt_l1(14), dwt_l2(15), dwt_l3(16), dwt_approx(17),
#   env_rms(18), env_peak(19)
ENERGY_FEAT_PER_AXIS = {
    'rms': 2, 'peak': 3, 'p2p': 4, 'energy': 5,
    'psd_0_50': 10, 'psd_50_200': 11, 'psd_200_1k': 12, 'psd_total': 13,
    'dwt_l1': 14, 'dwt_l2': 15, 'dwt_l3': 16, 'dwt_approx': 17,
    'env_rms': 18, 'env_peak': 19,
}
FEAT_PER_AXIS = 20
N_AXES = 3
FEAT_PER_BLOCK = 60
N_BLOCKS = 10

def get_energy_feature_indices(axes=['z'], feat_names=['rms', 'env_rms', 'psd_200_1k']):
    """Get global indices (in 600d flat vector) for selected energy features."""
    axis_map = {'x': 0, 'y': 1, 'z': 2}
    indices = []
    for block in range(N_BLOCKS):
        offset = block * FEAT_PER_BLOCK
        for axis_name in axes:
            ax = axis_map[axis_name]
            ax_offset = offset + ax * FEAT_PER_AXIS
            for fname in feat_names:
                if fname in ENERGY_FEAT_PER_AXIS:
                    indices.append(ax_offset + ENERGY_FEAT_PER_AXIS[fname])
    return sorted(set(indices))

# Default: z-axis RMS + envelope_rms + psd_200-1000Hz per block = 3×10 = 30 features
FUSION_ENERGY_IDX = get_energy_feature_indices()

# ═══════════════════════════════════════════════════════════════
# LOGGING
# ═══════════════════════════════════════════════════════════════
log_path = OUT_LOGS / "byol_fusion.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(log_path, mode='w', encoding='utf-8'),
              logging.StreamHandler(sys.stdout)]
)
log = logging.getLogger("BYOL_FUSION")

# ═══════════════════════════════════════════════════════════════
# GPU DETECTION
# ═══════════════════════════════════════════════════════════════
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
log.info("Device: %s (%s)", DEVICE, torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'CPU')

# ═══════════════════════════════════════════════════════════════
# BYOL MODEL
# ═══════════════════════════════════════════════════════════════

class Encoder(nn.Module):
    """1D-CNN: (B, 10, 60) -> (B, 512) -> (B, 128)."""
    def __init__(self, in_channels=FEAT_PER_BLOCK, hidden=ENCODER_HIDDEN, emb_dim=EMBEDDING_DIM):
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
        # Input: (B, 10, 60) → transpose to (B, 60, 10) for Conv1d over blocks
        if x.dim() == 3 and x.shape[1] == N_BLOCKS and x.shape[2] == FEAT_PER_BLOCK:
            x = x.transpose(1, 2)  # (B, 60, 10)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool(x).squeeze(-1)  # (B, hidden*4)
        x = F.relu(self.fc1(x))
        x = F.normalize(self.fc2(x), dim=1)  # L2-normalized embedding
        return x


class Projector(nn.Module):
    """BYOL projector: 128 -> 256 -> 128."""
    def __init__(self, in_dim=EMBEDDING_DIM, hidden=256, out_dim=EMBEDDING_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim))
    def forward(self, x): return self.net(x)


class Predictor(nn.Module):
    """BYOL predictor: 128 -> 128."""
    def __init__(self, in_dim=EMBEDDING_DIM, hidden=EMBEDDING_DIM, out_dim=EMBEDDING_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim))
    def forward(self, x): return self.net(x)


# ═══════════════════════════════════════════════════════════════
# AUGMENTATIONS (conservative, physically meaningful)
# ═══════════════════════════════════════════════════════════════

def augment(x, rng):
    """Apply conservative augmentations to (B, 10, 60) tensor."""
    B = x.shape[0]
    x_aug = x.clone()

    # Gaussian noise (σ = 0.01 × feature_std)
    if rng.random() < 0.8:
        x_aug += torch.randn_like(x_aug) * 0.01 * x.std().item()

    # Amplitude scaling U(0.95, 1.05)
    if rng.random() < 0.5:
        scale = 0.95 + 0.1 * rng.random()
        x_aug *= scale

    # Block shift ±1
    if rng.random() < 0.5:
        shift = rng.randint(-1, 2)
        if shift > 0:
            x_aug[:, shift:] = x[:, :N_BLOCKS-shift]
            x_aug[:, :shift] = x[:, :shift]  # pad with original
        elif shift < 0:
            shift = -shift
            x_aug[:, :N_BLOCKS-shift] = x[:, shift:]
            x_aug[:, N_BLOCKS-shift:] = x[:, N_BLOCKS-shift:]

    # Channel dropout (p=0.05 — zero one axis)
    if rng.random() < 0.15:
        axis = rng.randint(0, N_AXES)
        start = axis * FEAT_PER_AXIS
        end = start + FEAT_PER_AXIS
        x_aug[:, :, start:end] *= 0.2  # attenuate, not fully zero

    return x_aug


# ═══════════════════════════════════════════════════════════════
# BYOL PRETRAINING (LOPO-SAFE)
# ═══════════════════════════════════════════════════════════════

def pretrain_byol(X_pretrain, seed, epochs=30, batch_size=64):
    """Pretrain BYOL encoder on unlabeled windows. Returns trained encoder."""
    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)
    if DEVICE.type == 'cuda':
        torch.cuda.manual_seed(seed)

    enc = Encoder().to(DEVICE)
    target_enc = Encoder().to(DEVICE)
    proj = Projector().to(DEVICE)
    target_proj = Projector().to(DEVICE)
    pred = Predictor().to(DEVICE)

    # Initialize target networks
    target_enc.load_state_dict(enc.state_dict())
    target_proj.load_state_dict(proj.state_dict())
    for p in target_enc.parameters(): p.requires_grad = False
    for p in target_proj.parameters(): p.requires_grad = False

    ds = TensorDataset(torch.from_numpy(X_pretrain.astype(np.float32)))
    loader = DataLoader(ds, batch_size=min(batch_size, len(ds)//2), shuffle=True, drop_last=True)

    opt = torch.optim.Adam(
        list(enc.parameters()) + list(proj.parameters()) + list(pred.parameters()),
        lr=BYOL_LR, weight_decay=BYOL_WEIGHT_DECAY)

    enc.train(); proj.train(); pred.train()
    for epoch in range(epochs):
        total_loss = 0.0; n_batches = 0
        for (x_b,) in loader:
            x_b = x_b.to(DEVICE)
            x1, x2 = augment(x_b, rng), augment(x_b, rng)

            z1_online = pred(proj(enc(x1)))
            with torch.no_grad():
                z2_target = target_proj(target_enc(x2))

            loss = 2 - 2 * F.cosine_similarity(z1_online, z2_target.detach()).mean()
            opt.zero_grad(); loss.backward(); opt.step()

            # EMA update
            for p, tp in zip(enc.parameters(), target_enc.parameters()):
                tp.data = BYOL_MOMENTUM * tp.data + (1 - BYOL_MOMENTUM) * p.data
            for p, tp in zip(proj.parameters(), target_proj.parameters()):
                tp.data = BYOL_MOMENTUM * tp.data + (1 - BYOL_MOMENTUM) * p.data

            total_loss += loss.item(); n_batches += 1

        if (epoch + 1) % 10 == 0:
            log.debug("    BYOL epoch %d/%d loss=%.4f", epoch+1, epochs, total_loss/max(n_batches,1))

    enc.eval()
    return enc


# ═══════════════════════════════════════════════════════════════
# EMBEDDING EXTRACTION + FUSION
# ═══════════════════════════════════════════════════════════════

def extract_embeddings(encoder, X_blocks, batch_size=128):
    """Extract 128d embeddings for all windows."""
    encoder.eval()
    all_emb = []
    for i in range(0, len(X_blocks), batch_size):
        batch = torch.from_numpy(X_blocks[i:i+batch_size].astype(np.float32)).to(DEVICE)
        with torch.no_grad():
            all_emb.append(encoder(batch).cpu().numpy())
    return np.vstack(all_emb)


def fuse_features(embeddings, X_flat, energy_idx):
    """Concatenate embeddings with selected energy features.

    Args:
        embeddings: (N, 128) array
        X_flat: (N, 600) original flat features (per-pass centered)
        energy_idx: list of indices for energy features to keep
    Returns:
        fused: (N, 128 + len(energy_idx)) array
    """
    energy_feats = X_flat[:, energy_idx]
    # Standardize energy features (within this call — will be re-scaled in pipeline)
    return np.column_stack([embeddings, energy_feats])


# ═══════════════════════════════════════════════════════════════
# MAIN LOPO EXPERIMENT
# ═══════════════════════════════════════════════════════════════

def run_byol_fusion_lopo(fault_type, epochs=30, batch_size=64, use_fusion=True, quick=True):
    """Run full BYOL+Fusion LOPO experiment for one fault type."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, ParameterSampler
    from sklearn.metrics import average_precision_score

    config_label = f"BYOL{'+Fusion' if use_fusion else ''}"
    log.info("=" * 60)
    log.info("BYOL FUSION LOPO: %s | %s | epochs=%d | device=%s",
             fault_type, config_label, epochs, DEVICE)

    # ── Load data ──
    # Pretraining pool: ALL 195 passes from L0 (5,704 windows, domain-diverse)
    if PRETRAIN_NPZ.exists():
        X_pretrain_all = np.load(PRETRAIN_NPZ)['vectors'].astype(np.float32)
        df_pt = pd.read_parquet(PRETRAIN_PQ)
        log.info("  Pretrain pool: %d windows from %d passes", len(X_pretrain_all), df_pt['pass_id'].nunique())
    else:
        X_pretrain_all = None
        log.info("  Pretrain pool: NOT FOUND — will use benchmark data only")

    # Downstream benchmark data (labels + evaluation)
    X_seq_all = np.load(SEQ_NPZ)['vectors'].astype(np.float32)
    df_pq = pd.read_parquet(SEQ_PQ)
    df_labels = pd.read_csv(LABELS_CSV)
    df_lbl_ws = df_labels[df_labels['window_size'] == 250].copy()
    df_lbl_ws['center_rounded'] = df_lbl_ws['center_pos'].round(3)
    df_pq['center_rounded'] = df_pq['center_pos'].round(3)
    df_pq = df_pq.merge(
        df_lbl_ws[['pass_id', 'center_rounded', 'label', 'maintenance_type']],
        on=['pass_id', 'center_rounded'], how='left')
    df_pq['label'] = df_pq['label'].fillna(0).astype(int)
    df_pq['maintenance_type'] = df_pq['maintenance_type'].fillna('none')

    # ── Per-pass centering + global standardization (for BYOL pretraining) ──
    X_blocks = X_seq_all.reshape(len(X_seq_all), N_BLOCKS, FEAT_PER_BLOCK).astype(np.float32)
    for pid in df_pq['pass_id'].unique():
        pm = (df_pq['pass_id'] == pid).values
        if pm.sum() > 1:
            X_blocks[pm] -= X_blocks[pm].mean(axis=0, keepdims=True)

    # Global standardization (fit on all data for pretraining only)
    fmean = X_blocks.mean(axis=(0, 1), keepdims=True)
    fstd = X_blocks.std(axis=(0, 1), keepdims=True) + 1e-8
    X_blocks_std = (X_blocks - fmean) / fstd
    X_flat_raw = X_blocks.reshape(len(X_blocks), -1)  # (N, 600) per-pass centered, NOT globally standardized

    # ── Build fault dataset ──
    pos_mask = (df_pq['maintenance_type'] == fault_type).values
    neg_mask = (df_pq['maintenance_type'] == 'none').values
    pos_idx = np.where(pos_mask)[0]
    neg_idx = np.where(neg_mask)[0]
    n_pos = len(pos_idx)
    n_neg = min(n_pos * N_NEG_PER_POS, len(neg_idx))
    rng = np.random.RandomState(RANDOM_SEED)
    neg_sampled = rng.choice(neg_idx, size=n_neg, replace=False)
    all_idx = np.concatenate([pos_idx, neg_sampled])

    if n_pos == 0:
        log.warning("0 positives for %s", fault_type)
        return None

    y_all = np.array([1]*n_pos + [0]*n_neg, dtype=int)
    meta_all = df_pq.iloc[all_idx][['window_id', 'pass_id', 'center_pos']].copy()
    pass_all = meta_all['pass_id'].values

    pos_passes = set(meta_all[y_all == 1]['pass_id'].unique())
    unique_passes = sorted(np.unique(pass_all))
    log.info("  Pos=%d Neg=%d | Pos passes=%s", n_pos, n_neg, sorted(pos_passes))

    # ── RF params ──
    rf_n_est_cv = 100 if quick else 200
    rf_n_est_final = 500
    rf_n_iter = 6 if quick else 12

    folds_output = []
    fold_embeddings = {}  # Save per-fold for diagnostics

    for fold_idx, test_pass in enumerate(unique_passes):
        fold_seed = 1000 + fold_idx
        test_mask = pass_all == test_pass
        train_mask = ~test_mask

        n_pos_test = int(y_all[test_mask].sum())
        if n_pos_test == 0 or len(np.unique(y_all[test_mask])) < 2:
            folds_output.append({'test_pass': test_pass, 'status': 'inconclusive', 'n_pos_test': n_pos_test})
            log.info("  [%s] INCONCLUSIVE (pos_test=%d)", test_pass, n_pos_test)
            continue

        # ── A) BYOL Pretrain on train_passes ONLY ──
        train_pass_ids = set(np.unique(pass_all[train_mask]))

        if X_pretrain_all is not None:
            # Use the expanded pretraining pool
            pt_mask = df_pt['pass_id'].isin(train_pass_ids).values
            X_pretrain = X_pretrain_all[pt_mask]
            # Per-pass center + global standardize
            X_pt_blocks = X_pretrain.reshape(len(X_pretrain), N_BLOCKS, FEAT_PER_BLOCK)
            pt_pass_ids = df_pt[pt_mask]['pass_id'].values
            for p in np.unique(pt_pass_ids):
                pm = pt_pass_ids == p
                if pm.sum() > 1:
                    X_pt_blocks[pm] -= X_pt_blocks[pm].mean(axis=0, keepdims=True)
            pt_mean = X_pt_blocks.mean(axis=(0,1), keepdims=True)
            pt_std = X_pt_blocks.std(axis=(0,1), keepdims=True) + 1e-8
            X_pretrain = ((X_pt_blocks - pt_mean) / pt_std).reshape(len(X_pt_blocks), N_BLOCKS, FEAT_PER_BLOCK)
            log.info("  [%s] Pretrain pool: %d windows from %d passes",
                     test_pass, len(X_pretrain), len(train_pass_ids))
        else:
            # Fallback: use benchmark windows from train passes
            pretrain_mask = df_pq['pass_id'].isin(train_pass_ids).values
            X_pretrain = X_blocks_std[pretrain_mask]
            log.info("  [%s] Pretrain (benchmark fallback): %d windows from %d passes",
                     test_pass, len(X_pretrain), len(train_pass_ids))
        t0_pt = time.time()
        encoder = pretrain_byol(X_pretrain, fold_seed, epochs=epochs, batch_size=batch_size)
        pt_time = time.time() - t0_pt
        log.info("  [%s] Pretrain done in %.1fs", test_pass, pt_time)

        # ── B) Extract embeddings ──
        X_sub_blocks_std = X_blocks_std[all_idx]  # subset to fault windows
        X_tr_blocks = X_sub_blocks_std[train_mask]
        X_te_blocks = X_sub_blocks_std[test_mask]
        y_tr = y_all[train_mask]
        y_te = y_all[test_mask]
        pass_tr = pass_all[train_mask]

        emb_tr = extract_embeddings(encoder, X_tr_blocks)
        emb_te = extract_embeddings(encoder, X_te_blocks)

        # ── C) Fusion with energy features ──
        X_tr_raw = X_flat_raw[all_idx][train_mask]
        X_te_raw = X_flat_raw[all_idx][test_mask]

        if use_fusion:
            X_tr_feat = fuse_features(emb_tr, X_tr_raw, FUSION_ENERGY_IDX)
            X_te_feat = fuse_features(emb_te, X_te_raw, FUSION_ENERGY_IDX)
        else:
            X_tr_feat = emb_tr
            X_te_feat = emb_te

        # Save for diagnostics
        fold_embeddings[test_pass] = {
            'emb_tr': emb_tr, 'emb_te': emb_te,
            'y_tr': y_tr, 'y_te': y_te,
            'pass_tr': pass_tr,
        }

        # ── D) StandardScaler (fit on train only) ──
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr_feat)
        X_te_s = scaler.transform(X_te_feat)

        # ── E) Inner CV + Final Classifier ──
        n_splits = min(3, len(np.unique(pass_tr)))
        best_params = {'max_depth': 12, 'min_samples_leaf': 2}
        best_score = -np.inf

        if n_splits >= 2:
            param_grid = {'max_depth': [12, 20, None], 'min_samples_leaf': [1, 2, 4]}
            gkf = GroupKFold(n_splits=n_splits)
            for params in ParameterSampler(param_grid, n_iter=rf_n_iter, random_state=fold_seed):
                scores = []
                for ti, vi in gkf.split(X_tr_s, y_tr, groups=pass_tr):
                    if len(np.unique(y_tr[ti])) < 2 or len(np.unique(y_tr[vi])) < 2:
                        continue
                    rf = RandomForestClassifier(
                        n_estimators=rf_n_est_cv, class_weight='balanced_subsample',
                        random_state=fold_seed, n_jobs=-1, **params)
                    rf.fit(X_tr_s[ti], y_tr[ti])
                    if len(rf.classes_) < 2: continue
                    scores.append(average_precision_score(
                        y_tr[vi], rf.predict_proba(X_tr_s[vi])[:, 1]))
                if scores and np.mean(scores) > best_score:
                    best_score = np.mean(scores)
                    best_params = params

        # ── F) Evaluate ──
        rf_final = RandomForestClassifier(
            n_estimators=rf_n_est_final, class_weight='balanced_subsample',
            random_state=fold_seed, n_jobs=-1, **best_params)
        rf_final.fit(X_tr_s, y_tr)
        y_prob = rf_final.predict_proba(X_te_s)[:, 1]
        pr_auc = float(average_precision_score(y_te, y_prob))

        folds_output.append({
            'test_pass': test_pass, 'status': 'evaluated',
            'pr_auc': pr_auc, 'n_pos_test': n_pos_test,
            'n_train': len(X_tr_s), 'feature_dim': X_tr_s.shape[1],
            'pretrain_time_s': float(pt_time),
            'best_params': {k: (str(v) if v is None else v) for k, v in best_params.items()},
        })
        log.info("  [%s] PR-AUC=%.4f | pos_test=%d | dim=%d | pt=%.1fs",
                 test_pass, pr_auc, n_pos_test, X_tr_s.shape[1], pt_time)

        # Save per-fold predictions
        pred_df = pd.DataFrame({
            'window_id': meta_all.iloc[test_mask]['window_id'].values,
            'true_label': y_te.astype(int),
            'pred_prob': y_prob,
        })
        pred_df.to_csv(OUT_BYOL / f"pred_{fault_type}_{config_label}_{test_pass}.csv", index=False)

        # Save per-fold encoder weights
        torch.save(encoder.state_dict(), OUT_BYOL / f"enc_fold_{test_pass}.pth")

        # Save per-fold embeddings
        np.savez_compressed(
            OUT_BYOL / f"embeddings_fold_{test_pass}.npz",
            emb_tr=emb_tr, emb_te=emb_te,
            y_tr=y_tr, y_te=y_te, pass_tr=pass_tr,
        )

        gc.collect()
        if DEVICE.type == 'cuda': torch.cuda.empty_cache()

    # ── Aggregate ──
    evaluated = [f for f in folds_output if f.get('status') == 'evaluated']
    if evaluated:
        pr_vals = [f['pr_auc'] for f in evaluated]
        aggregate = {
            'pr_auc_mean': float(np.mean(pr_vals)), 'pr_auc_std': float(np.std(pr_vals)),
            'pr_auc_min': float(np.min(pr_vals)), 'pr_auc_max': float(np.max(pr_vals)),
            'pr_auc_values': pr_vals, 'n_evaluated': len(evaluated),
        }
    else:
        aggregate = {'n_evaluated': 0}

    result = {
        'fault_type': fault_type, 'config': {
            'method': config_label, 'epochs': epochs, 'batch_size': batch_size,
            'use_fusion': use_fusion, 'n_fusion_features': len(FUSION_ENERGY_IDX) if use_fusion else 0,
            'device': str(DEVICE),
        },
        'aggregate': aggregate, 'folds': folds_output, 'evaluated': evaluated,
    }

    # Save result
    with open(OUT_BYOL / f"result_{fault_type}_{config_label}.json", 'w') as f:
        json.dump(result, f, indent=2, default=str)

    # Save fold embeddings for UMAP (first 2 folds to save space)
    umap_data = {}
    for tp in list(fold_embeddings.keys())[:2]:
        fd = fold_embeddings[tp]
        umap_data[tp] = {
            'emb_tr': fd['emb_tr'].tolist()[:500],
            'emb_te': fd['emb_te'].tolist()[:500],
            'y_tr': fd['y_tr'].tolist()[:500],
            'y_te': fd['y_te'].tolist()[:500],
        }
    with open(OUT_BYOL / f"embeddings_sample_{fault_type}_{config_label}.json", 'w') as f:
        json.dump(umap_data, f, indent=2)

    return result


# ═══════════════════════════════════════════════════════════════
# PAIRED BOOTSTRAP HELPER
# ═══════════════════════════════════════════════════════════════

def paired_bootstrap_results(result_a, result_b, n_boot=1000, seed=RANDOM_SEED):
    """Compare two BYOL result dicts with paired bootstrap."""
    a_map = {f['test_pass']: f['pr_auc'] for f in result_a.get('evaluated', [])}
    b_map = {f['test_pass']: f['pr_auc'] for f in result_b.get('evaluated', [])}
    common = sorted(set(a_map) & set(b_map))
    if len(common) < 2:
        return {'n_pairs': len(common), 'error': 'insufficient pairs'}

    diffs = np.array([b_map[p] - a_map[p] for p in common])
    boot_rng = np.random.RandomState(seed)
    boot_means = np.array([
        np.mean(diffs[boot_rng.choice(len(diffs), len(diffs), replace=True)])
        for _ in range(n_boot)
    ])
    p_value = float(min(np.mean(boot_means <= 0), np.mean(boot_means >= 0)) * 2)
    return {
        'mean_diff': float(np.mean(diffs)),
        'ci_lower': float(np.percentile(boot_means, 2.5)),
        'ci_upper': float(np.percentile(boot_means, 97.5)),
        'p_value': p_value, 'n_pairs': len(common),
        'per_fold_diffs': {p: float(b_map[p] - a_map[p]) for p in common},
        'effective': float(np.mean(diffs)) >= 0.05 and p_value < 0.05,
    }


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--fault', default='frog_replacement',
                    choices=['frog_replacement', 'point_replacement', 'expansion_joint_replacement', 'all'])
    ap.add_argument('--quick', action='store_true', default=True, help='Quick mode (30 epochs, 200 bootstrap)')
    ap.add_argument('--full', action='store_true', help='Full mode (100 epochs, 1000 bootstrap)')
    ap.add_argument('--epochs', type=int, default=None, help='Override epochs')
    ap.add_argument('--batch_size', type=int, default=64, help='Batch size for BYOL pretraining')
    ap.add_argument('--no-fusion', action='store_true', help='Disable energy feature fusion')
    ap.add_argument('--gpu', action='store_true', help='Prefer GPU')
    args = ap.parse_args()

    epochs = args.epochs or (100 if args.full else 30)
    quick = not args.full
    faults = FAULTS if args.fault == 'all' else [args.fault]

    log.info("=" * 70)
    log.info("BYOL EMBEDDING FUSION + LOPO")
    log.info("Faults: %s | Epochs: %d | Batch: %d | Fusion: %s | Quick: %s",
             faults, epochs, args.batch_size, not args.no_fusion, quick)
    log.info("Device: %s", DEVICE)
    log.info("Fusion features: %d energy features (%s)",
             len(FUSION_ENERGY_IDX), 'z-axis RMS+env_rms+psd_200-1k per block')
    log.info("Started: %s", datetime.now().isoformat())
    T0 = time.time()

    all_results = {}
    for fault_type in faults:
        log.info("")
        log.info("#" * 60)
        log.info("FAULT: %s", fault_type)

        # Run both variants: embedding-only + fusion
        for use_fusion in ([True, False] if not args.no_fusion else [False]):
            r = run_byol_fusion_lopo(fault_type, epochs=epochs, batch_size=args.batch_size,
                                     use_fusion=use_fusion, quick=quick)
            if r:
                cfg = r['config']['method']
                all_results[f"{fault_type}/{cfg}"] = r

        # Compare fusion vs embedding-only
        r_emb = all_results.get(f"{fault_type}/BYOL")
        r_fus = all_results.get(f"{fault_type}/BYOL+Fusion")
        if r_emb and r_fus:
            bt = paired_bootstrap_results(r_emb, r_fus, n_boot=200 if quick else 1000)
            log.info("  Fusion vs Embedding-only: Δ=%+.4f, p=%.4f, eff=%s",
                     bt.get('mean_diff', 0), bt.get('p_value', 1), bt.get('effective', False))
            with open(OUT_BYOL / f"comparison_{fault_type}_fusion_vs_emb.json", 'w') as f:
                json.dump(bt, f, indent=2)

    # ── Final summary ──
    elapsed = time.time() - T0
    log.info("")
    log.info("=" * 70)
    log.info("BYOL FUSION RESULTS SUMMARY (%.1f min)", elapsed / 60)
    for key, r in sorted(all_results.items()):
        agg = r['aggregate']
        if agg.get('n_evaluated', 0) > 0:
            log.info("  %-40s: mean=%.4f ± %.4f | worst=%.4f | n=%d",
                     key, agg['pr_auc_mean'], agg['pr_auc_std'],
                     agg['pr_auc_min'], agg['n_evaluated'])

    # Save manifest
    manifest = {
        'experiment': 'BYOL_Embedding_Fusion_LOPO',
        'generated': datetime.now().isoformat(),
        'parameters': {
            'epochs': epochs, 'batch_size': args.batch_size,
            'embedding_dim': EMBEDDING_DIM, 'device': str(DEVICE),
            'fusion_features': len(FUSION_ENERGY_IDX),
        },
        'results': {k: r['aggregate'] for k, r in all_results.items()},
        'runtime_minutes': float(elapsed / 60),
    }
    with open(OUT_REPORTS / "byol_fusion_manifest.json", 'w') as f:
        json.dump(manifest, f, indent=2, default=str)

    log.info("Manifest: %s", OUT_REPORTS / "byol_fusion_manifest.json")
    log.info("Output: %s", OUT_BYOL)


if __name__ == "__main__":
    main()
