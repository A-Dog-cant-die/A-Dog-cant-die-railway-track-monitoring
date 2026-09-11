"""
DL baselines (MLP/CNN) on the SAME protocol as eval_cwt_compare.py.

Protocol (identical to complete_tf_cwt_comparison.json):
  - merge cochlear ∩ tf ∩ cwt by _key (inner)
  - tamping labels (strict60)
  - 3:1 neg subsample (no-op -> full neg, prevalence 27%)
  - 25-fold LOPO (top-25 passes with >=5 positives, sorted desc)
  - StandardScaler per fold
  - no PCA

For each feature set (Cochlear-846d, Energy+Stat-54d):
  - XGBoost (ML reference, same hyperparams as CWT script)
  - MLP (flat features)
  - CNN (pseudo-sequence)

Saves incrementally so partial results survive a crash.
"""
import sys, os, time, warnings, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score
import xgboost as xgb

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
OUT_JSON = RESULTS_DIR / "dl_baselines_same_protocol.json"

N_EPOCHS = 50
PATIENCE = 10
BATCH = 256
LR = 1e-3

print(f"Device: {DEVICE}", flush=True)

# ── Architectures (same as before) ──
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
    def __init__(self, seq_len, n_channels, hidden=64, dropout=0.3):
        super().__init__()
        self.conv1 = nn.Conv1d(n_channels, hidden, 3, padding=1)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.conv2 = nn.Conv1d(hidden, hidden * 2, 3, padding=1)
        self.bn2 = nn.BatchNorm1d(hidden * 2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden * 2, 1))
    def forward(self, x):
        x = x.transpose(1, 2)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x).squeeze(-1)
        return self.fc(x).squeeze(-1)

def reshape_sequence(X_flat, feature_names):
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

def train_and_eval(model_fn, X_train, y_train, X_test, y_test, pos_weight):
    model = model_fn().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=DEVICE))
    X_tr_t = torch.FloatTensor(X_train); y_tr_t = torch.FloatTensor(y_train)
    ds = TensorDataset(X_tr_t, y_tr_t)
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True)
    best_loss, best_state, no_imp = float('inf'), None, 0
    for ep in range(N_EPOCHS):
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
            if no_imp >= PATIENCE: break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.FloatTensor(X_test).to(DEVICE))).cpu().numpy()
    return probs

# ════════════════════════════════════════
# 1. Load data + build EXACT same folds as eval_cwt_compare.py
# ════════════════════════════════════════
print("[1] Loading data...", flush=True)
coch_df = pd.read_parquet(WS / "data_processed/features_region5_cochlear_v3.parquet")
tf_df = pd.read_parquet(WS / "data_processed/features_tf_fast.parquet")
cwt_df = pd.read_parquet(WS / "data_processed/features_cwt.parquet")
labels = pd.read_csv(WS / "data_processed/labels_strict60_region5.csv")

tf_feat = [c for c in tf_df.columns if c not in ('pass_id', 'center_pos')]
cwt_feat = [c for c in cwt_df.columns if c not in ('pass_id', 'center_pos')]

for d in (coch_df, tf_df, cwt_df):
    d['_key'] = d['pass_id'] + '_' + d['center_pos'].round(1).astype(str)

merged = coch_df.merge(tf_df[['_key'] + tf_feat], on='_key', how='inner')
merged = merged.merge(cwt_df[['_key'] + cwt_feat], on='_key', how='inner')
print(f"  Merged: {len(merged)} windows", flush=True)

pos_df = labels[labels['maintenance_type'].str.contains('tamping', na=False)].copy()
pos_df['_key'] = pos_df['pass_id'] + '_' + pos_df['center_pos'].round(1).astype(str)
pos_set = set(pos_df['_key']) & set(merged['_key'])
neg_set = set(merged['_key']) - pos_set

k2i = {k: i for i, k in enumerate(merged['_key'].values)}
all_keys = sorted(pos_set | neg_set)
pos_idx = np.array([k2i[k] for k in all_keys if k in pos_set], dtype=np.intp)
neg_idx = np.array([k2i[k] for k in all_keys if k in neg_set], dtype=np.intp)

rng = np.random.RandomState(42)
max_neg = len(pos_idx) * 3
if len(neg_idx) > max_neg:
    neg_idx = neg_idx[rng.choice(len(neg_idx), max_neg, replace=False)]

all_idx = np.concatenate([pos_idx, neg_idx])
y = np.array([1] * len(pos_idx) + [0] * len(neg_idx))
pass_arr = merged['pass_id'].values[all_idx]

ppp = {p: int(y[pass_arr == p].sum()) for p in np.unique(pass_arr)}
fold_passes = sorted([p for p, c in ppp.items() if c >= 5], key=lambda p: -ppp[p])[:25]
print(f"  Pos={len(pos_idx)} Neg={len(neg_idx)} Passes={len(np.unique(pass_arr))} Folds={len(fold_passes)}", flush=True)

# ── Feature sets (columns selected from coch_df, NOT merged, to avoid
#    polluting Energy+Stat with TF/CWT per-axis columns) ──
CONFIGS = ['coch_low', 'coch_mid', 'coch_wide']
coch_cols = sorted([c for c in coch_df.columns if any(c.startswith(cfg + '_') for cfg in CONFIGS)])
energy_cols = sorted([c for c in coch_df.columns if c.startswith('b')])
stat_keywords = ['rms', 'std', 'mean', 'skew', 'peak', 'crest_factor', 'clearance_factor', 'impulse_factor']
stat_cols = sorted([c for c in coch_df.columns
                    if c.split('_')[0] in ['x', 'y', 'z'] and any(c.endswith(kw) for kw in stat_keywords)
                    and not c.startswith('b')])
es_cols = energy_cols + stat_cols
print(f"  Cochlear: {len(coch_cols)}d, Energy+Stat: {len(es_cols)}d", flush=True)

feature_sets = {'Cochlear-846d': coch_cols, 'Energy+Stat-54d': es_cols}

# ── Load / init results ──
results = {}
if OUT_JSON.exists():
    results = json.loads(OUT_JSON.read_text(encoding='utf-8')).get('results', {})

def save():
    out = {
        'experiment': 'dl_baselines_same_protocol',
        'n_samples': int(len(y)),
        'n_folds': len(fold_passes),
        'n_pos': int(len(pos_idx)), 'n_neg': int(len(neg_idx)),
        'validation': 'LOPO 25-fold (same folds as complete_tf_cwt_comparison)',
        'classifier': 'XGBoost + MLP + CNN',
        'results': results,
    }
    with open(OUT_JSON, 'w') as f:
        json.dump(out, f, indent=2)

# ════════════════════════════════════════
# 2. XGBoost (ML reference) + MLP + CNN per feature set
# ════════════════════════════════════════
for fs_name, fcols in feature_sets.items():
    print(f"\n[{fs_name}] {len(fcols)}d", flush=True)
    X_flat = np.nan_to_num(merged[fcols].values.astype(np.float32)[all_idx], nan=0.0, posinf=0.0, neginf=0.0)
    X_flat = np.clip(X_flat, -1e8, 1e8)
    X_seq = reshape_sequence(X_flat, fcols)
    print(f"  flat={X_flat.shape}, seq={X_seq.shape}", flush=True)
    results.setdefault(fs_name, {})

    # ---- XGBoost (ML reference, exact CWT hyperparams) ----
    if 'XGBoost' not in results[fs_name]:
        t0 = time.time()
        prs, rocs = [], []
        for fi, tp in enumerate(fold_passes):
            te = pass_arr == tp; tr = ~te
            if te.sum() < 2 or y[tr].sum() < 1:
                continue
            sc = StandardScaler()
            X_tr = sc.fit_transform(X_flat[tr]); X_te = sc.transform(X_flat[te])
            pw = (len(y[tr]) - y[tr].sum()) / max(y[tr].sum(), 1)
            m = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                                  scale_pos_weight=pw, random_state=42, verbosity=0, n_jobs=-1)
            m.fit(X_tr, y[tr])
            prob = m.predict_proba(X_te)[:, 1]
            prs.append(average_precision_score(y[te], prob))
            if len(np.unique(y[te])) > 1:
                rocs.append(roc_auc_score(y[te], prob))
            if (fi + 1) % 5 == 0:
                print(f"    XGBoost [{fi+1}/{len(fold_passes)}]", flush=True)
        results[fs_name]['XGBoost'] = {
            'pr_mean': round(float(np.mean(prs)), 5), 'pr_std': round(float(np.std(prs)), 5),
            'roc_mean': round(float(np.mean(rocs)), 5) if rocs else None,
            'n_folds': len(prs), 'time_s': round(time.time() - t0, 1),
        }
        print(f"    XGBoost: PR={np.mean(prs):.4f}±{np.std(prs):.4f} [{time.time()-t0:.0f}s]", flush=True)
        save()

    # ---- MLP + CNN ----
    for enc_name, enc_fn, use_seq in [
        ('MLP', lambda: MLP(X_flat.shape[1]), False),
        ('CNN', lambda: CNN(X_seq.shape[1], X_seq.shape[2]), True),
    ]:
        if enc_name in results[fs_name]:
            print(f"    {enc_name}: already done, skip", flush=True)
            continue
        t0 = time.time()
        fold_pr, fold_roc = [], []
        X_all = X_seq if use_seq else X_flat
        for fi, tp in enumerate(fold_passes):
            te = pass_arr == tp; tr = ~te
            if y[tr].sum() < 10 or y[te].sum() < 3:
                continue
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
            if len(np.unique(y[te])) > 1:
                fold_roc.append(roc_auc_score(y[te], probs))
            if (fi + 1) % 5 == 0:
                print(f"    {enc_name} [{fi+1}/{len(fold_passes)}] PR={np.mean(fold_pr[-5:]):.4f}", flush=True)
        results[fs_name][enc_name] = {
            'pr_mean': round(float(np.mean(fold_pr)), 5), 'pr_std': round(float(np.std(fold_pr)), 5),
            'roc_mean': round(float(np.mean(fold_roc)), 5) if fold_roc else None,
            'n_folds': len(fold_pr), 'time_s': round(time.time() - t0, 1),
        }
        print(f"    {enc_name}: PR={np.mean(fold_pr):.4f}±{np.std(fold_pr):.4f} [{time.time()-t0:.0f}s]", flush=True)
        save()

print("\n" + "=" * 70, flush=True)
print("DL BASELINES (SAME PROTOCOL) — Summary", flush=True)
print("=" * 70, flush=True)
for fs in feature_sets:
    for enc in ['XGBoost', 'MLP', 'CNN']:
        r = results.get(fs, {}).get(enc)
        if r:
            print(f"  {fs:<16s} + {enc:<8s}: PR={r['pr_mean']:.4f}±{r['pr_std']:.4f}  ROC={r.get('roc_mean', 0) or 0:.4f}", flush=True)
save()
print(f"\nSaved: {OUT_JSON.name}", flush=True)
print("DONE.", flush=True)
