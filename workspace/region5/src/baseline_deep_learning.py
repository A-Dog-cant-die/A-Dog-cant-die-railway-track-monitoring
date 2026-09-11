"""
Phase 1c: Deep Learning Baselines — Adapted from Region 2 Encoders.
Tests whether end-to-end learned representations beat handcrafted features.

Architectures (from Region 2 expB5):
  - 1D-CNN: 3 conv layers → GlobalAvgPool → FC → 128d embedding
  - CNN-2x: Wider variant, 2× channels
  - Transformer: Position-embedded self-attention over pseudo-sequence → pooling → 128d
  - MLP: Simple 3-layer MLP baseline

Input modes:
  - cochlear: Reshape 846d cochlear features into (3 configs × 282d) pseudo-sequence
  - raw_resampled: Downsampled raw signal (future work, placeholder)

Training: Per-fold LOPO, BCE loss, Adam, early stopping on train loss plateau.
Evaluation: Same LOPO folds + metrics as Phase 1a for fair comparison.
"""
import sys, os, time, warnings, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings('ignore')
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")

WS = Path("d:/RAILWAY/workspace/region5")
RESULTS_DIR = WS / "experiments/results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


# ═══════════════════════════════════════════════════════════════════
# Encoder Architectures (adapted from Region 2)
# ═══════════════════════════════════════════════════════════════════

class Encoder1DCNN(nn.Module):
    """1D-CNN over feature dimensions → embedding.
    Input: (B, seq_len, n_features) → treated as (B, n_features, seq_len) for Conv1d.
    For 846d cochlear features, we reshape as pseudo-sequence of 6 extractors × 3 configs.
    """
    def __init__(self, in_channels, seq_len=18, hidden=64, emb_dim=128, dropout=0.2):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, hidden, 3, padding=1)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.conv2 = nn.Conv1d(hidden, hidden * 2, 3, padding=1)
        self.bn2 = nn.BatchNorm1d(hidden * 2)
        self.conv3 = nn.Conv1d(hidden * 2, hidden * 4, 3, padding=1)
        self.bn3 = nn.BatchNorm1d(hidden * 4)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden * 4, 256)
        self.fc2 = nn.Linear(256, emb_dim)

    def forward(self, x):
        # x: (B, seq_len, features) → (B, features, seq_len)
        if x.dim() == 3:
            x = x.transpose(1, 2)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool(x).squeeze(-1)
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class EncoderCNN2x(nn.Module):
    """Wider CNN: 2× channel width vs Encoder1DCNN."""
    def __init__(self, in_channels, seq_len=18, emb_dim=128, dropout=0.2):
        super().__init__()
        h = 128
        self.conv1 = nn.Conv1d(in_channels, h, 3, padding=1)
        self.bn1 = nn.BatchNorm1d(h)
        self.conv2 = nn.Conv1d(h, h * 2, 3, padding=1)
        self.bn2 = nn.BatchNorm1d(h * 2)
        self.conv3 = nn.Conv1d(h * 2, h * 4, 3, padding=1)
        self.bn3 = nn.BatchNorm1d(h * 4)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(h * 4, 256)
        self.fc2 = nn.Linear(256, emb_dim)

    def forward(self, x):
        if x.dim() == 3:
            x = x.transpose(1, 2)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool(x).squeeze(-1)
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class EncoderTransformer(nn.Module):
    """Transformer over feature pseudo-sequence.
    Input: (B, seq_len, d_model) after linear projection.
    """
    def __init__(self, in_features, d_model=256, nhead=8, n_layers=4, emb_dim=128, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(in_features, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, 50, d_model) * 0.02)  # up to 50 seq len
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=512,
            dropout=dropout, activation='gelu', batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.pool_proj = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.Linear(d_model, emb_dim))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        # x: (B, seq_len, in_features)
        x = self.input_proj(x)
        seq_len = x.shape[1]
        x = x + self.pos_embed[:, :seq_len, :]
        x = self.transformer(x)
        x = x.mean(dim=1)
        x = self.norm(x)
        x = self.pool_proj(x)
        return x


class MLP(nn.Module):
    """Simple MLP baseline: flat features → 2 hidden layers → embedding."""
    def __init__(self, in_features, hidden=256, emb_dim=128, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.BatchNorm1d(hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, emb_dim),
        )

    def forward(self, x):
        if x.dim() == 3:
            x = x.reshape(x.shape[0], -1)
        return self.net(x)


# ═══════════════════════════════════════════════════════════════════
# Feature → Sequence Reshaping
# ═══════════════════════════════════════════════════════════════════

def reshape_cochlear_to_sequence(X_flat, feature_names):
    """
    Reshape flat cochlear features into a pseudo-sequence for CNN/Transformer input.

    Strategy: Group features by (config, extractor, axis) → treat each group as a "channel",
    and the flattened config×extractor groups as the "sequence" dimension.

    Returns:
      X_seq: (n_samples, seq_len, n_channels) — 3D tensor for sequence models
      X_flat: (n_samples, n_features) — for MLP
    """
    CONFIGS = ['coch_low', 'coch_mid', 'coch_wide']
    EXTRACTORS = ['ch_energy', 'ch_envelope', 'spectral_shape', 'band_energy', 'modulation', 'inter_ch_corr']
    AXES = ['x', 'y', 'z']

    # Count features per (config, extractor, axis) group
    groups = {}
    for cfg in CONFIGS:
        for ext in EXTRACTORS:
            for ax in AXES:
                prefix = f'{cfg}_{ext}_{ax}_'
                cols = [c for c in feature_names if c.startswith(prefix)]
                if cols:
                    groups[(cfg, ext, ax)] = cols

    if not groups:
        # Fallback: equal split into seq_len segments
        return X_flat.reshape(X_flat.shape[0], -1, 1), X_flat

    # Determine max group size (pad shorter groups)
    max_group_size = max(len(v) for v in groups.values())
    n_groups = len(groups)
    n_samples = X_flat.shape[0]

    # Build sequence tensor
    X_seq = np.zeros((n_samples, n_groups, max_group_size), dtype=np.float32)

    all_feature_names = list(feature_names)
    for gi, ((cfg, ext, ax), cols) in enumerate(sorted(groups.items())):
        col_indices = [all_feature_names.index(c) for c in cols if c in all_feature_names]
        if col_indices:
            X_seq[:, gi, :len(col_indices)] = X_flat[:, col_indices]

    return X_seq, X_flat


# ═══════════════════════════════════════════════════════════════════
# Training
# ═══════════════════════════════════════════════════════════════════

class BinaryClassifier(nn.Module):
    """Encoder → classifier head."""
    def __init__(self, encoder, emb_dim=128):
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Sequential(
            nn.Linear(emb_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        emb = self.encoder(x)
        return self.classifier(emb).squeeze(-1)


def train_one_fold(model, train_loader, n_epochs=100, lr=1e-3, weight_decay=1e-4,
                   pos_weight=10.0, patience=15, verbose=False):
    """Train binary classifier with BCE loss, early stopping."""
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=patience//3, factor=0.5)

    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=DEVICE))

    best_loss = float('inf')
    best_state = None
    no_improve = 0

    for epoch in range(n_epochs):
        total_loss = 0.0
        n_batches = 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        scheduler.step(avg_loss)

        if avg_loss < best_loss - 1e-6:
            best_loss = avg_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def evaluate_model(model, X_test_tensor, batch_size=512):
    """Return predicted probabilities for test set."""
    model.eval()
    dataset = TensorDataset(X_test_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_probs = []
    with torch.no_grad():
        for (batch_x,) in loader:
            batch_x = batch_x.to(DEVICE)
            logits = model(batch_x)
            probs = torch.sigmoid(logits)
            all_probs.append(probs.cpu().numpy())

    return np.concatenate(all_probs)


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

def make_encoder(enc_type, in_features, seq_len, **kwargs):
    """Factory for encoder creation."""
    if enc_type == 'mlp':
        return MLP(in_features, emb_dim=128)
    elif enc_type == 'cnn':
        return Encoder1DCNN(in_channels=seq_len, seq_len=in_features, emb_dim=128)
    elif enc_type == 'cnn2x':
        return EncoderCNN2x(in_channels=seq_len, seq_len=in_features, emb_dim=128)
    elif enc_type == 'transformer':
        d_model = min(256, in_features)
        return EncoderTransformer(in_features, d_model=d_model, emb_dim=128)
    else:
        raise ValueError(f"Unknown encoder: {enc_type}")


def run_dl_evaluation(feature_sets, fold_passes, X_dict, y_all, pass_arr, label='DL'):
    """Run LOPO evaluation for all encoder types × feature sets."""
    results = {}

    encoder_types = ['mlp', 'cnn', 'cnn2x', 'transformer']

    for fs_name, (X_seq, X_flat) in X_dict.items():
        print(f"\n  [{fs_name}]")
        results[fs_name] = {}

        for enc_type in encoder_types:
            t0 = time.time()
            fold_scores = []
            n_params = 0

            for fi, tp in enumerate(fold_passes):
                te = pass_arr == tp
                tr = ~te

                if te.sum() < 2 or y_all[tr].sum() < 1:
                    continue

                # Select input format based on encoder type
                if enc_type == 'mlp':
                    X = X_flat
                else:
                    X = X_seq

                X_train_raw = X[tr]
                y_train = y_all[tr]
                X_test_raw = X[te]
                y_test = y_all[te]

                # Scale
                scaler = StandardScaler()
                if X_train_raw.ndim == 3:
                    orig_shape = X_train_raw.shape
                    X_train_s = scaler.fit_transform(
                        X_train_raw.reshape(-1, orig_shape[-1])).reshape(orig_shape)
                    X_test_s = scaler.transform(
                        X_test_raw.reshape(-1, orig_shape[-1])).reshape(X_test_raw.shape)
                else:
                    X_train_s = scaler.fit_transform(X_train_raw)
                    X_test_s = scaler.transform(X_test_raw)

                # Class weight for imbalance
                n_pos = y_train.sum()
                n_neg = len(y_train) - n_pos
                pos_weight = n_neg / max(n_pos, 1)

                # Build model
                if enc_type == 'mlp':
                    in_features = X_train_s.shape[1]
                    seq_len = 1
                elif X_train_s.ndim == 3:
                    seq_len = X_train_s.shape[1]
                    in_features = X_train_s.shape[2]
                else:
                    in_features = X_train_s.shape[1]
                    seq_len = 1

                encoder = make_encoder(enc_type, in_features, seq_len)
                if fi == 0:
                    n_params = sum(p.numel() for p in encoder.parameters())

                model = BinaryClassifier(encoder).to(DEVICE)

                # Create DataLoader
                X_train_t = torch.FloatTensor(X_train_s)
                y_train_t = torch.FloatTensor(y_train)
                train_ds = TensorDataset(X_train_t, y_train_t)
                train_loader = DataLoader(train_ds, batch_size=min(256, len(y_train)),
                                          shuffle=True, drop_last=False)

                X_test_t = torch.FloatTensor(X_test_s)

                # Train
                try:
                    model = train_one_fold(model, train_loader, pos_weight=pos_weight, verbose=False)
                    probs = evaluate_model(model, X_test_t)
                    pr = average_precision_score(y_test, probs)
                    roc = roc_auc_score(y_test, probs) if len(np.unique(y_test)) > 1 else np.nan
                    fold_scores.append({'pr': pr, 'roc': roc})
                except Exception as e:
                    fold_scores.append({'pr': np.nan, 'roc': np.nan})

                # Clean up GPU memory
                del model, X_train_t, y_train_t, X_test_t
                if DEVICE.type == 'cuda':
                    torch.cuda.empty_cache()

            elapsed = time.time() - t0
            pr_vals = [s['pr'] for s in fold_scores if not np.isnan(s['pr'])]
            pr_mean = np.mean(pr_vals) if pr_vals else np.nan
            pr_std = np.std(pr_vals) if pr_vals else np.nan
            roc_vals = [s['roc'] for s in fold_scores if not np.isnan(s['roc'])]
            roc_mean = np.mean(roc_vals) if roc_vals else np.nan

            results[fs_name][enc_type] = {
                'pr_mean': float(pr_mean), 'pr_std': float(pr_std),
                'roc_mean': float(roc_mean), 'time_s': float(elapsed),
                'n_folds': len(pr_vals), 'n_params': n_params,
            }
            print(f"    {enc_type:>12s}: PR={pr_mean:.4f}±{pr_std:.4f}  "
                  f"ROC={roc_mean:.4f}  params={n_params:,}  [{elapsed:.0f}s]")

    return results


if __name__ == '__main__':
    print("=" * 70)
    print("PHASE 1c: DEEP LEARNING BASELINES")
    print(f"Device: {DEVICE}")
    print("=" * 70)

    # Load data
    print("\n[1] Loading data...")
    features_df = pd.read_parquet(WS / "data_processed/features_region5_cochlear_v3.parquet")
    labels_df = pd.read_csv(WS / "data_processed/labels_strict60_region5.csv")
    print(f"  Features: {features_df.shape}")

    # Feature set definitions
    CONFIGS = ['coch_low', 'coch_mid', 'coch_wide']
    EXTRACTORS = ['ch_energy', 'ch_envelope', 'spectral_shape', 'band_energy', 'modulation', 'inter_ch_corr']
    AXES = ['x', 'y', 'z']

    # Cochlear columns
    coch_cols = sorted([c for c in features_df.columns
                        if any(c.startswith(cfg + '_') for cfg in CONFIGS)])

    # Energy + Statistical
    energy_cols = sorted([c for c in features_df.columns if c.startswith('b')])
    stat_keywords = ['rms', 'std', 'mean', 'skew', 'peak', 'crest_factor', 'clearance_factor', 'impulse_factor']
    stat_cols = sorted([c for c in features_df.columns
                        if c.split('_')[0] in AXES
                        and any(c.endswith(kw) for kw in stat_keywords)
                        and not c.startswith('b')])

    # Feature sets for DL evaluation
    FEATURE_SETS = {
        'Cochlear-846d': coch_cols,
        'Energy+Stat-54d': energy_cols + stat_cols,
        'AllCombined': coch_cols + energy_cols + stat_cols,
    }

    # Prepare sequence/MLP inputs
    print("\n[2] Preparing sequence inputs...")
    X_dict = {}
    all_idx_global = None

    for fs_name, fcols in FEATURE_SETS.items():
        X_flat = features_df[fcols].values.astype(np.float32)
        X_seq, _ = reshape_cochlear_to_sequence(X_flat, fcols)
        X_dict[fs_name] = (X_seq, X_flat)
        print(f"  {fs_name}: seq={list(X_seq.shape)}, flat={list(X_flat.shape)}")

    # Label setup (same as Phase 1a)
    print("\n[3] Setting up labels and folds...")
    features_df['_key'] = (features_df['pass_id'] + '_' +
                            features_df['center_pos'].round(1).astype(str))
    key2idx = {k: i for i, k in enumerate(features_df['_key'].values)}

    tgt = labels_df[labels_df['maintenance_type'].str.contains('tamping', na=False)]
    tgt['_key'] = tgt['pass_id'] + '_' + tgt['center_pos'].round(1).astype(str)
    pos_set = set(tgt['_key']) & set(key2idx.keys())
    pos_idx = np.array([key2idx[k] for k in pos_set], dtype=int)

    all_keys = list(features_df['_key'])
    neg_pool = [k for k in all_keys if k not in pos_set]
    neg_idx = np.array([key2idx[k] for k in neg_pool], dtype=int)

    all_idx = np.concatenate([pos_idx, neg_idx])
    y_all = np.array([1] * len(pos_idx) + [0] * len(neg_idx))
    pass_arr = features_df['pass_id'].values[all_idx]

    # Subsample negatives for DL training speed (~10-15 min per fold on GPU)
    rng = np.random.RandomState(42)
    neg_sub_idx = rng.choice(len(neg_idx), min(30000, len(neg_idx)), replace=False)
    use_idx = np.concatenate([np.arange(len(pos_idx)), len(pos_idx) + neg_sub_idx])
    y_all_sub = y_all[use_idx]
    pass_arr_sub = pass_arr[use_idx]
    all_idx_sub = all_idx[use_idx]

    pos_per_pass = {p: int(y_all_sub[pass_arr_sub == p].sum()) for p in np.unique(pass_arr_sub)}
    N_FOLDS = 30  # Fewer folds for DL (training is expensive)
    fold_passes = sorted([p for p, c in pos_per_pass.items() if c >= 5],
                         key=lambda p: -pos_per_pass[p])[:N_FOLDS]

    true_baseline_pr = len(pos_idx) / len(neg_sub_idx)
    print(f"  Positives: {len(pos_idx)}, Negatives: {len(neg_sub_idx)} (subsampled for DL)")
    print(f"  True baseline PR: {true_baseline_pr:.4f}, Folds: {len(fold_passes)}")

    # Filter X_dict to match all_idx_sub
    X_dict_sub = {}
    for fs_name, (X_seq, X_flat) in X_dict.items():
        X_seq_sub = X_seq[all_idx_sub]
        X_flat_sub = X_flat[all_idx_sub]
        X_dict_sub[fs_name] = (X_seq_sub, X_flat_sub)

    # Run evaluation
    print(f"\n{'=' * 70}")
    print(f"LOPO: {len(FEATURE_SETS)} feature sets × 4 encoders × {len(fold_passes)} folds")
    print(f"{'=' * 70}")

    dl_results = run_dl_evaluation(FEATURE_SETS, fold_passes, X_dict_sub, y_all_sub, pass_arr_sub)

    # Summary
    print(f"\n{'=' * 70}")
    print("DL BASELINES — Summary (PR-AUC)")
    print(f"{'=' * 70}")

    for fs_name in FEATURE_SETS:
        print(f"\n{fs_name}:")
        for enc_type in ['mlp', 'cnn', 'cnn2x', 'transformer']:
            r = dl_results[fs_name].get(enc_type, {})
            print(f"  {enc_type:>12s}: PR={r.get('pr_mean', np.nan):.4f}±{r.get('pr_std', np.nan):.4f}  "
                  f"params={r.get('n_params', 0):,}")

    # Save
    out_json = RESULTS_DIR / "phase1c_dl_baselines.json"
    with open(out_json, 'w') as f:
        json.dump({
            'device': str(DEVICE),
            'n_positives': len(pos_idx), 'n_negatives': int(len(neg_sub_idx)),
            'true_baseline_pr': true_baseline_pr,
            'n_folds': len(fold_passes),
            'encoders': ['mlp', 'cnn', 'cnn2x', 'transformer'],
            'feature_sets': list(FEATURE_SETS.keys()),
            'results': dl_results,
        }, f, indent=2, default=str)
    print(f"\nResults saved: {out_json}")
    print("DONE.")
