"""
CPU-friendly DL baselines on handcrafted features (reduced scope).
Purpose: complete the ablation table with MLP/CNN classifiers on
cochlear vs traditional features, proving the cochlear feature gap
is not closable by stronger nonlinear classifiers alone.

Scope (CPU-optimized):
  - Encoders: MLP (flat features), CNN (pseudo-sequence)
  - Feature sets: Cochlear-846d, Energy+Stat-54d
  - 15 LOPO folds, negative subsample 30000
"""
import sys, os, time, warnings, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings('ignore')
os.environ['PYTHONIOENCODING'] = 'utf-8'
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_num_threads(8)
SEED = 42
np.random.seed(SEED); torch.manual_seed(SEED)

WS = Path("d:/RAILWAY/workspace/region5")
RESULTS_DIR = WS / "experiments/results"

print(f"Device: {DEVICE}")

# ── Architectures ──
class MLP(nn.Module):
    def __init__(self, in_features, hidden=256, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.BatchNorm1d(hidden // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)

class CNN(nn.Module):
    """1D CNN over feature pseudo-sequence (groups = seq dim, group size = channels)."""
    def __init__(self, seq_len, n_channels, hidden=64, dropout=0.3):
        super().__init__()
        self.conv1 = nn.Conv1d(n_channels, hidden, 3, padding=1)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.conv2 = nn.Conv1d(hidden, hidden * 2, 3, padding=1)
        self.bn2 = nn.BatchNorm1d(hidden * 2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden * 2, 1))
    def forward(self, x):
        # x: (B, seq_len, channels) -> (B, channels, seq_len)
        x = x.transpose(1, 2)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x).squeeze(-1)
        return self.fc(x).squeeze(-1)

def reshape_sequence(X_flat, feature_names, max_group_size=None):
    """Reshape flat features into (B, seq_len, channels) pseudo-sequence by grouping."""
    CONFIGS = ['coch_low', 'coch_mid', 'coch_wide']
    EXTRACTORS = ['ch_energy', 'ch_envelope', 'spectral_shape', 'band_energy', 'modulation', 'inter_ch_corr']
    AXES = ['x', 'y', 'z']
    groups = {}
    for cfg in CONFIGS:
        for ext in EXTRACTORS:
            for ax in AXES:
                prefix = f'{cfg}_{ext}_{ax}_'
                cols = [c for c in feature_names if c.startswith(prefix)]
                if cols:
                    groups[(cfg, ext, ax)] = cols
    if not groups:
        return X_flat.reshape(X_flat.shape[0], X_flat.shape[1], 1)
    max_size = max(len(v) for v in groups.values())
    n_groups = len(groups)
    X_seq = np.zeros((X_flat.shape[0], n_groups, max_size), dtype=np.float32)
    all_names = list(feature_names)
    for gi, ((cfg, ext, ax), cols) in enumerate(sorted(groups.items())):
        idx = [all_names.index(c) for c in cols if c in all_names]
        if idx:
            X_seq[:, gi, :len(idx)] = X_flat[:, idx]
    return X_seq

def train_and_eval(model_fn, X_train, y_train, X_test, y_test, pos_weight, n_epochs=100, patience=12):
    model = model_fn().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=DEVICE))
    X_tr_t = torch.FloatTensor(X_train); y_tr_t = torch.FloatTensor(y_train)
    ds = TensorDataset(X_tr_t, y_tr_t)
    dl = DataLoader(ds, batch_size=256, shuffle=True)
    best_loss, best_state, no_imp = float('inf'), None, 0
    for ep in range(n_epochs):
        model.train(); tot, nb = 0.0, 0
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward(); opt.step()
            tot += loss.item() * len(xb); nb += len(xb)
        avg = tot / max(nb, 1)
        if avg < best_loss - 1e-6:
            best_loss, best_state, no_imp = avg, {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            no_imp += 1
            if no_imp >= patience: break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.FloatTensor(X_test).to(DEVICE))).cpu().numpy()
    return probs

# ── Load data ──
print("Loading data...")
features_df = pd.read_parquet(WS / "data_processed/features_region5_cochlear_v3.parquet")
labels_df = pd.read_csv(WS / "data_processed/labels_strict60_region5.csv")

CONFIGS = ['coch_low', 'coch_mid', 'coch_wide']
coch_cols = sorted([c for c in features_df.columns if any(c.startswith(cfg + '_') for cfg in CONFIGS)])
energy_cols = sorted([c for c in features_df.columns if c.startswith('b')])
stat_keywords = ['rms', 'std', 'mean', 'skew', 'peak', 'crest_factor', 'clearance_factor', 'impulse_factor']
stat_cols = sorted([c for c in features_df.columns
                    if c.split('_')[0] in ['x', 'y', 'z'] and any(c.endswith(kw) for kw in stat_keywords)
                    and not c.startswith('b')])
es_cols = energy_cols + stat_cols
print(f"Cochlear: {len(coch_cols)}d, Energy+Stat: {len(es_cols)}d")

# Labels
features_df['_key'] = features_df['pass_id'] + '_' + features_df['center_pos'].round(1).astype(str)
key2idx = {k: i for i, k in enumerate(features_df['_key'].values)}
tgt = labels_df[labels_df['maintenance_type'].str.contains('tamping', na=False)]
tgt['_key'] = tgt['pass_id'] + '_' + tgt['center_pos'].round(1).astype(str)
pos_set = set(tgt['_key']) & set(key2idx.keys())
pos_idx = np.array([key2idx[k] for k in pos_set], dtype=int)
all_keys = list(features_df['_key'])
neg_idx = np.array([key2idx[k] for k in all_keys if k not in pos_set], dtype=int)

rng = np.random.RandomState(42)
neg_sub = rng.choice(len(neg_idx), min(30000, len(neg_idx)), replace=False)
all_idx = np.concatenate([pos_idx, neg_idx[neg_sub]])
y = np.array([1]*len(pos_idx) + [0]*len(neg_sub))
pass_arr = features_df['pass_id'].values[all_idx]

ppp = {p: int(y[pass_arr == p].sum()) for p in np.unique(pass_arr)}
fold_passes = sorted([p for p, c in ppp.items() if c >= 5], key=lambda p: -ppp[p])[:15]
print(f"Pos={len(pos_idx)}, Neg={len(neg_sub)}, Folds={len(fold_passes)}")

# Feature sets
feature_sets = {'Cochlear-846d': coch_cols, 'Energy+Stat': es_cols}

results = {}
for fs_name, fcols in feature_sets.items():
    X_flat = features_df[fcols].values.astype(np.float32)[all_idx]
    X_seq = reshape_sequence(X_flat, fcols)
    print(f"\n[{fs_name}] flat={X_flat.shape}, seq={X_seq.shape}")
    results[fs_name] = {}

    for enc_name, enc_fn, use_seq in [
        ('MLP', lambda: MLP(X_flat.shape[1]), False),
        ('CNN', lambda: CNN(X_seq.shape[1], X_seq.shape[2]), True),
    ]:
        t0 = time.time()
        fold_pr, fold_roc = [], []
        X_all = X_seq if use_seq else X_flat
        for fi, tp in enumerate(fold_passes):
            te = pass_arr == tp; tr = ~te
            if y[tr].sum() < 10 or y[te].sum() < 3:
                continue
            # Scale (handle 3D)
            if X_all.ndim == 3:
                orig = X_all.shape
                sc = StandardScaler()
                X_tr = sc.fit_transform(X_all[tr].reshape(-1, orig[-1])).reshape(-1, orig[1], orig[-1])
                X_te = sc.transform(X_all[te].reshape(-1, orig[-1])).reshape(-1, orig[1], orig[-1])
            else:
                sc = StandardScaler()
                X_tr = sc.fit_transform(X_all[tr]); X_te = sc.transform(X_all[te])
            pw = (len(y[tr]) - y[tr].sum()) / max(y[tr].sum(), 1)
            probs = train_and_eval(enc_fn, X_tr, y[tr], X_te, y[te], pw)
            fold_pr.append(average_precision_score(y[te], probs))
            fold_roc.append(roc_auc_score(y[te], probs))
            if (fi+1) % 5 == 0:
                print(f"  {enc_name} [{fi+1}/{len(fold_passes)}] PR={np.mean(fold_pr[-5:]):.4f}", flush=True)
        results[fs_name][enc_name] = {
            'pr_mean': round(float(np.mean(fold_pr)), 4),
            'pr_std': round(float(np.std(fold_pr)), 4),
            'roc_mean': round(float(np.mean(fold_roc)), 4),
            'n_folds': len(fold_pr), 'time_s': round(time.time()-t0, 1),
        }
        print(f"  {enc_name}: PR={np.mean(fold_pr):.4f}±{np.std(fold_pr):.4f} [{time.time()-t0:.0f}s]")

# Summary
print("\n" + "="*70)
print("DL BASELINES (CPU) — Summary")
print("="*70)
for fs in feature_sets:
    for enc in ['MLP', 'CNN']:
        r = results[fs][enc]
        print(f"  {fs:<16s} + {enc:<4s}: PR={r['pr_mean']:.4f}±{r['pr_std']:.4f}")

with open(RESULTS_DIR / "dl_baselines_cpu.json", 'w') as f:
    json.dump({'device': str(DEVICE), 'n_folds': len(fold_passes),
               'n_pos': int(len(pos_idx)), 'n_neg': int(len(neg_sub)), 'results': results}, f, indent=2)
print(f"\nSaved: dl_baselines_cpu.json")
