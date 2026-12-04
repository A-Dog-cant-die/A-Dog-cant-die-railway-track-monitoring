"""
Raw Signal End-to-End Deep Learning Baselines for Region 5.
================================================================
Comparison models the paper is missing (per senior's feedback):

1. Raw 1D-CNN: Raw downsampled acceleration → 1D-CNN → classification
2. Raw 1D-ResNet: Residual blocks over raw signal
3. Raw Transformer: Position-encoded raw signal patches → self-attention
4. Mel-spectrogram 2D: Raw → mel-spec image → 2D-CNN

All use the SAME LOPO splits as cochlear experiments for fair comparison.

Protocol: 500 Hz downsampled raw signal → fixed 12000-sample windows → model.
"""
import sys, os, time, warnings, json
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.signal import decimate

warnings.filterwarnings('ignore')
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (average_precision_score, roc_auc_score,
                              accuracy_score, f1_score)

# ── Config ──
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEED = 42
WS = Path("d:/RAILWAY/workspace/region5")
DATA_DIR = WS / "data_processed"
RAW_DIR = DATA_DIR / "raw_windows"
RAW_DIR.mkdir(parents=True, exist_ok=True)

TARGET_FS = 500          # Downsample to 500 Hz
FIXED_LEN = 12000        # 24 seconds at 500 Hz
N_WINDOW_SAMPLES = FIXED_LEN
BATCH_SIZE = 64
N_EPOCHS = 80
LR = 1e-3

np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)

print(f"Device: {DEVICE}")
print(f"Target FS: {TARGET_FS} Hz, Fixed length: {FIXED_LEN} samples")

# ═══════════════════════════════════════════════════════════════
# Data Loading (simplified — uses existing window metadata + .mat)
# ═══════════════════════════════════════════════════════════════

from extract_cochlear_v3 import (load_mat, build_manifest, haversine,
                                   R_EARTH, MEDFILT_KERNEL, MAX_TRACK_DIST_M)

import scipy.io as sio
import h5py

ACCEL_DIR = Path("d:/RAILWAY/railwaydata/data_files/LRV4306/accelerometer_data")
GPS_DIR = Path("d:/RAILWAY/railwaydata/data_files/LRV4306/gps_data")
GT_DIR = Path("d:/RAILWAY/railwaydata/data_files/ground_truth_rail_layout_GPS")

def load_track(region=5):
    gt = pd.read_csv(GT_DIR / f"region{region}_inbound.csv", header=None)
    return {'mileage': gt[0].values.astype(np.float64),
            'lat': gt[1].values.astype(np.float64), 'lon': gt[2].values.astype(np.float64)}

def gps_to_mileage(lat_arr, lon_arr, track):
    n = len(lat_arr); m = np.zeros(n); sw = 200; li = 0
    for i in range(n):
        if i == 0:
            d = haversine(lat_arr[i], lon_arr[i], track['lat'], track['lon'])
            li = int(np.argmin(d))
        else:
            lo = max(0, li - sw); hi = min(len(track['mileage']), li + sw)
            d = haversine(lat_arr[i], lon_arr[i], track['lat'][lo:hi], track['lon'][lo:hi])
            li = lo + int(np.argmin(d))
        m[i] = track['mileage'][li]
    return m

# ═══════════════════════════════════════════════════════════════
# Raw signal window extraction
# ═══════════════════════════════════════════════════════════════

def extract_raw_windows(n_passes=None, save_every=50):
    """
    Extract raw downsampled signal for each 250m window.
    Saves to RAW_DIR/{pass_id}.npz with arrays + metadata.

    Returns: dict mapping (pass_id, center_pos) → raw signal array
    """
    print("\n=== Extracting raw signal windows ===")

    # Load metadata
    windows = pd.read_parquet(DATA_DIR / "windows_region5.parquet")
    labels = pd.read_csv(DATA_DIR / "labels_strict60_region5.csv")
    labels = labels[labels['maintenance_type'].str.contains('tamping', na=False)]

    # Build pass list
    manifest = build_manifest()
    print(f"  Available passes with accel data: {len(manifest)}")

    if n_passes:
        manifest = manifest[:n_passes]

    track = load_track(5)
    all_raw = {}  # (pass_id, center_pos) → np.array(3 axes × FIXED_LEN)
    ds_factor = 6400 // TARGET_FS

    for pi, p_info in enumerate(manifest):
        pid = p_info['pass_id']
        p_wins = windows[windows['pass_id'] == pid]
        if len(p_wins) == 0:
            continue

        t0 = time.time()

        try:
            # GPS
            gps = load_mat(p_info['gps_path'], is_gps=True)
            lon = gps[:, 0].astype(np.float64); lat = gps[:, 1].astype(np.float64)
            ts_d = gps[:, 4].astype(np.float64)
            v = ~(np.isnan(lat) | np.isnan(lon) | np.isnan(ts_d))
            lat, lon, ts_d = lat[v], lon[v], ts_d[v]
            _, u = np.unique(np.column_stack([lat, lon, ts_d]), axis=0, return_index=True)
            u.sort(); lat, lon, ts_d = lat[u], lon[u], ts_d[u]
            if len(lat) < 10:
                continue

            hav_d = np.zeros(len(lat))
            for j in range(1, len(lat)):
                hav_d[j] = hav_d[j-1] + haversine(lat[j-1], lon[j-1], lat[j], lon[j])
            if len(hav_d) >= 11:
                from scipy.signal import medfilt
                hav_d = medfilt(hav_d, 11)

            mile = gps_to_mileage(lat, lon, track)
            d2t = haversine(lat, lon, np.interp(mile, track['mileage'], track['lat']),
                            np.interp(mile, track['mileage'], track['lon']))
            good = d2t < MAX_TRACK_DIST_M
            if good.sum() < 10:
                continue
            ts_g, mile_g = ts_d[good], mile[good]

            # Load 3-axis accelerometer data
            axis_data = []
            for ch in sorted(p_info['channels'].keys()):
                ad = load_mat(p_info['channels'][ch], is_gps=False).flatten().astype(np.float64)
                axis_data.append(ad)

            min_len = min(len(v) for v in axis_data)

            # GPS → accel index mapping
            t_sec = (ts_g - ts_g[0]) * 86400.0
            t_norm = t_sec / (t_sec[-1] + 1e-10)
            vib_idx = np.clip((t_norm * (min_len - 1)).astype(np.int64), 0, min_len - 1)
            sort_idx = np.argsort(mile_g)
            m_sorted, v_sorted = mile_g[sort_idx], vib_idx[sort_idx]

            # Downsample all axes
            axis_ds = []
            for ad in axis_data:
                if ds_factor > 1:
                    ad_ds = decimate(ad.astype(np.float64), ds_factor, ftype='fir')
                else:
                    ad_ds = ad.copy()
                axis_ds.append(ad_ds - np.mean(ad_ds))

            # Slice windows
            for _, wr in p_wins.iterrows():
                ws, we = wr['window_start'], wr['window_end']
                mask = (m_sorted >= ws) & (m_sorted < we)
                if mask.sum() < 2:
                    continue

                i0 = max(0, int(v_sorted[mask].min()) - 10)
                i1 = min(min_len, int(v_sorted[mask].max()) + 10)
                i0_ds = i0 // ds_factor
                i1_ds = min(len(axis_ds[0]), (i1 + ds_factor - 1) // ds_factor)

                seg_len = i1_ds - i0_ds
                if seg_len < 100:
                    continue

                # Extract 3-axis raw signal → (3, seg_len)
                raw_seg = np.stack([ad[i0_ds:i1_ds] for ad in axis_ds], axis=0)

                # Resample to fixed length
                if seg_len > FIXED_LEN:
                    # Truncate center
                    start = (seg_len - FIXED_LEN) // 2
                    raw_seg = raw_seg[:, start:start + FIXED_LEN]
                else:
                    # Pad with zeros at both ends
                    pad_total = FIXED_LEN - seg_len
                    pad_left = pad_total // 2
                    pad_right = pad_total - pad_left
                    raw_seg = np.pad(raw_seg, ((0, 0), (pad_left, pad_right)), mode='constant')

                key = (pid, wr['center_pos'])
                all_raw[key] = raw_seg.astype(np.float32)

            elapsed = time.time() - t0
            if (pi + 1) % save_every == 0:
                # Save intermediate
                save_path = RAW_DIR / f"raw_batch_{pi+1}.npz"
                keys_arr = np.array([[k[0], k[1]] for k in all_raw.keys()])
                vals_arr = np.stack(list(all_raw.values()))
                np.savez_compressed(save_path, keys=keys_arr, values=vals_arr)
                print(f"  [{pi+1}/{len(manifest)}] {pid}: {len(p_wins)} windows, "
                      f"{len(all_raw)} total raw saved [{elapsed:.0f}s]")

        except Exception as e:
            print(f"  [{pi+1}] {pid}: ERROR — {e}")
            continue

    # Final save
    save_path = RAW_DIR / "raw_windows_all.npz"
    keys_arr = np.array([[k[0], k[1]] for k in all_raw.keys()])
    vals_arr = np.stack(list(all_raw.values()))
    np.savez_compressed(save_path, keys=keys_arr, values=vals_arr)
    print(f"\nSaved {len(all_raw)} raw windows → {save_path}")
    print(f"  Shape: {vals_arr.shape} (n_windows × 3 axes × {FIXED_LEN} samples)")

    return all_raw


# ═══════════════════════════════════════════════════════════════
# Model Architectures
# ═══════════════════════════════════════════════════════════════

class Raw1DCNN(nn.Module):
    """1D-CNN over raw signal: 3-axis input → strided convs → FC."""
    def __init__(self, in_channels=3, seq_len=FIXED_LEN, hidden=64, dropout=0.3):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, hidden, 7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.conv2 = nn.Conv1d(hidden, hidden * 2, 5, stride=2, padding=2)
        self.bn2 = nn.BatchNorm1d(hidden * 2)
        self.conv3 = nn.Conv1d(hidden * 2, hidden * 4, 5, stride=2, padding=2)
        self.bn3 = nn.BatchNorm1d(hidden * 4)
        self.conv4 = nn.Conv1d(hidden * 4, hidden * 4, 3, stride=2, padding=1)
        self.bn4 = nn.BatchNorm1d(hidden * 4)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden * 4, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 1)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool(x).squeeze(-1)
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class Raw1DResNet(nn.Module):
    """Lightweight 1D ResNet with residual blocks."""
    def __init__(self, in_channels=3, seq_len=FIXED_LEN, hidden=64, dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, hidden, 7, stride=2, padding=3),
            nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.MaxPool1d(3, stride=2, padding=1),
        )
        self.block1 = self._make_block(hidden, hidden, 3, dropout)
        self.block2 = self._make_block(hidden, hidden * 2, 3, dropout)
        self.block3 = self._make_block(hidden * 2, hidden * 4, 3, dropout)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden * 4, 256), nn.ReLU(),
            nn.Linear(256, 1),
        )

    def _make_block(self, in_ch, out_ch, kernel, dropout):
        return nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel, stride=2, padding=kernel//2),
            nn.BatchNorm1d(out_ch), nn.ReLU(),
            nn.Conv1d(out_ch, out_ch, kernel, stride=1, padding=kernel//2),
            nn.BatchNorm1d(out_ch), nn.ReLU(),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.pool(x).squeeze(-1)
        return self.fc(x)


class RawTransformer(nn.Module):
    """Patch-based Transformer over raw signal (ViT-style)."""
    def __init__(self, in_channels=3, seq_len=FIXED_LEN, patch_size=200,
                 d_model=256, n_heads=8, n_layers=4, dropout=0.2):
        super().__init__()
        self.patch_size = patch_size
        self.n_patches = seq_len // patch_size
        self.patch_emb = nn.Conv1d(in_channels, d_model, patch_size, stride=patch_size)
        self.pos_emb = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=dropout, activation='gelu', batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        # x: (B, 3, L) → patch embedding: (B, d_model, n_patches)
        x = self.patch_emb(x)  # (B, d_model, n_patches)
        x = x.transpose(1, 2)  # (B, n_patches, d_model)
        cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = x + torch.cat([torch.zeros(1, 1, x.shape[-1], device=x.device), self.pos_emb], dim=1)
        x = self.dropout(x)
        x = self.transformer(x)
        x = self.norm(x[:, 0])  # CLS token
        return self.head(x)


# ═══════════════════════════════════════════════════════════════
# Training utilities
# ═══════════════════════════════════════════════════════════════

class EarlyStopping:
    def __init__(self, patience=15):
        self.patience = patience
        self.best_loss = float('inf')
        self.counter = 0
        self.best_state = None

    def step(self, loss, model):
        if loss < self.best_loss:
            self.best_loss = loss
            self.counter = 0
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            return False
        self.counter += 1
        return self.counter >= self.patience

    def restore(self, model):
        model.load_state_dict(self.best_state)


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, n = 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device).float()
        optimizer.zero_grad()
        loss = criterion(model(xb).squeeze(), yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(xb)
        n += len(xb)
    return total_loss / n


def evaluate(model, loader, device):
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb.to(device)).squeeze().cpu()
            probs.append(torch.sigmoid(logits).numpy())
            labels.append(yb.numpy())
    prob = np.concatenate(probs)
    y_true = np.concatenate(labels)
    return {
        'pr_auc': average_precision_score(y_true, prob),
        'roc_auc': roc_auc_score(y_true, prob),
        'accuracy': accuracy_score(y_true, (prob >= 0.5).astype(int)),
        'f1': f1_score(y_true, (prob >= 0.5).astype(int)),
    }


# ═══════════════════════════════════════════════════════════════
# Main: LOPO evaluation
# ═══════════════════════════════════════════════════════════════

def run_raw_dl_lopo(n_passes=30, models_to_test=None):
    """
    LOPO evaluation of raw-signal DL models.
    Uses same fold passes as cochlear experiments when possible.
    """
    print(f"\n{'='*60}")
    print("RAW SIGNAL END-TO-END DEEP LEARNING — LOPO Evaluation")
    print(f"{'='*60}")

    # Try loading pre-extracted raw windows
    raw_path = RAW_DIR / "raw_windows_all.npz"
    if not raw_path.exists():
        print("Raw windows not found. Extracting...")
        extract_raw_windows(n_passes=n_passes)

    if not raw_path.exists():
        # Find batch files
        batch_files = sorted(RAW_DIR.glob("raw_batch_*.npz"))
        if not batch_files:
            print("ERROR: No raw window files found. Run extraction first.")
            return
        print(f"Found {len(batch_files)} batch files, loading...")
        all_dict = {}
        for bf in batch_files:
            data = np.load(bf, allow_pickle=True)
            keys = data['keys']
            vals = data['values']
            for i in range(len(keys)):
                all_dict[(str(keys[i][0]), float(keys[i][1]))] = vals[i]
        print(f"Loaded {len(all_dict)} raw windows")
    else:
        data = np.load(raw_path, allow_pickle=True)
        keys = data['keys']
        vals = data['values']
        all_dict = {(str(keys[i][0]), float(keys[i][1])): vals[i] for i in range(len(keys))}
        print(f"Loaded {len(all_dict)} raw windows")

    # Match with labels
    labels = pd.read_csv(DATA_DIR / "labels_strict60_region5.csv")
    labels = labels[labels['maintenance_type'].str.contains('tamping', na=False)]
    labels['_key'] = labels['pass_id'] + '_' + labels['center_pos'].round(1).astype(str)

    # Build dataset
    X_list, y_list, pass_list = [], [], []
    for (pid, cpos), raw in all_dict.items():
        key = f"{pid}_{round(float(cpos), 1)}"
        if key in set(labels['_key']):
            X_list.append(raw)
            y_list.append(1)
        else:
            X_list.append(raw)
            y_list.append(0)
        pass_list.append(pid)

    X = np.stack(X_list)  # (n, 3, FIXED_LEN)
    y = np.array(y_list)
    passes = np.array(pass_list)

    print(f"\nDataset: X={X.shape}, Pos={y.sum()}, Neg={(1-y).sum()}")
    print(f"Passes: {len(np.unique(passes))}")

    # Setup LOPO folds (same as cochlear experiments)
    pos_per_pass = {p: int(y[passes==p].sum()) for p in np.unique(passes)}
    fold_passes = sorted([p for p, c in pos_per_pass.items() if c >= 5],
                          key=lambda p: -pos_per_pass[p])[:n_passes]
    print(f"LOPO folds: {len(fold_passes)}")

    if models_to_test is None:
        models_to_test = {
            'Raw1DCNN': lambda: Raw1DCNN().to(DEVICE),
            'Raw1DResNet': lambda: Raw1DResNet().to(DEVICE),
            'RawTransformer': lambda: RawTransformer().to(DEVICE),
        }

    all_results = {}
    for model_name, model_fn in models_to_test.items():
        print(f"\n{'─'*50}")
        print(f"  {model_name}")
        print(f"{'─'*50}")

        metrics_list = []
        for fi, test_pass in enumerate(fold_passes):
            te_mask = passes == test_pass
            tr_mask = ~te_mask

            X_tr = X[tr_mask]; y_tr = y[tr_mask]
            X_te = X[te_mask]; y_te = y[te_mask]

            if y_tr.sum() < 10 or y_te.sum() < 5:
                continue

            # Normalize per-axis
            X_tr_n = X_tr.copy()
            X_te_n = X_te.copy()
            for ax in range(3):
                mu = X_tr[:, ax, :].mean(); std = X_tr[:, ax, :].std() + 1e-8
                X_tr_n[:, ax, :] = (X_tr[:, ax, :] - mu) / std
                X_te_n[:, ax, :] = (X_te[:, ax, :] - mu) / std

            tr_ds = TensorDataset(torch.FloatTensor(X_tr_n), torch.LongTensor(y_tr))
            te_ds = TensorDataset(torch.FloatTensor(X_te_n), torch.LongTensor(y_te))
            tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True)
            te_loader = DataLoader(te_ds, batch_size=BATCH_SIZE)

            # Weight for class imbalance
            pos_weight = torch.tensor([(len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1)]).to(DEVICE)

            model = model_fn()
            optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
            early_stop = EarlyStopping(patience=15)

            for epoch in range(N_EPOCHS):
                train_loss = train_epoch(model, tr_loader, optimizer, criterion, DEVICE)
                scheduler.step(train_loss)
                if early_stop.step(train_loss, model):
                    break

            early_stop.restore(model)
            metrics = evaluate(model, te_loader, DEVICE)
            metrics_list.append(metrics)

            if (fi + 1) % 10 == 0:
                running = {k: np.mean([m[k] for m in metrics_list[-10:]]) for k in metrics}
                print(f"  [{fi+1}/{len(fold_passes)}] PR={running['pr_auc']:.4f}  "
                      f"ROC={running['roc_auc']:.4f}  ACC={running['accuracy']:.4f}")

        if metrics_list:
            summary = {k: (np.mean([m[k] for m in metrics_list]),
                           np.std([m[k] for m in metrics_list]))
                      for k in metrics_list[0]}
            all_results[model_name] = summary
            print(f"  FINAL: PR={summary['pr_auc'][0]:.4f}±{summary['pr_auc'][1]:.4f}  "
                  f"ACC={summary['accuracy'][0]:.4f}±{summary['accuracy'][1]:.4f}")

    # ── Compare with cochlear baselines ──
    print(f"\n{'='*60}")
    print("COMPARISON: Raw Signal DL vs Cochlear Features")
    print(f"{'='*60}")
    print(f"{'Model':<25s} {'Input':>12s} {'PR-AUC':>10s} {'ACC':>10s}")
    print(f"{'─'*60}")

    # Known cochlear results (from paper)
    coch_results = {
        'Cochlear+XGBoost': ('846d features', 0.9290, 0.0),
        'Cochlear+MLP': ('846d features', 0.9861, 0.0),
        'Cochlear+Transformer': ('846d features', 0.9800, 0.0),
        'z_env+XGBoost': ('144d features', 0.8939, 0.0),
        'Energy+Stat+MLP': ('54d features', 0.8998, 0.0),
        'Energy+Stat+XGB': ('54d features', 0.7511, 0.0),
    }

    for name, (inp, pr, _) in coch_results.items():
        print(f"{name:<25s} {inp:>12s} {pr:>10.4f} {'—':>10s}")

    for name, summary in all_results.items():
        print(f"{name:<25s} {'raw 500Hz':>12s} {summary['pr_auc'][0]:>10.4f} "
              f"{summary['accuracy'][0]:>10.4f}")

    # Save
    output = {
        'experiment': 'raw_signal_dl_lopo',
        'n_passes': n_passes,
        'target_fs': TARGET_FS,
        'fixed_len': FIXED_LEN,
        'results': {k: {kk: vv[0] for kk, vv in v.items()} for k, v in all_results.items()},
        'cochlear_baselines': coch_results,
    }
    with open(WS / "experiments/results/raw_signal_dl.json", 'w') as f:
        json.dump(output, f, indent=2)

    return all_results


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--extract', action='store_true', help='Extract raw windows first')
    parser.add_argument('--n_passes', type=int, default=30, help='Number of LOPO folds')
    parser.add_argument('--skip_extract', action='store_true', help='Skip extraction, train only')
    args = parser.parse_args()

    if args.extract:
        extract_raw_windows()

    run_raw_dl_lopo(n_passes=args.n_passes)
