"""
Random-Split Evaluation — SOTA Comparison Protocol
====================================================
Matches the evaluation protocol used by Ghiasi 2025 (95% accuracy) and
Alisjahbana 2024 (76% accuracy): STRATIFIED RANDOM SPLIT, not LOPO.

Key differences from our LOPO experiments:
  - 5×5-fold stratified CV (25 evaluations) — windows from same pass CAN
    appear in both train and test (matching prior work's protocol)
  - PRIMARY metric: Accuracy (to compare directly with SOTA)
  - Secondary: PR-AUC, ROC-AUC, F1, Precision, Recall

Feature sets:
  - Cochlear-846d (our main model)
  - z_ch_envelope-144d (compact variant)
  - Energy+Stat-54d (traditional baseline — matches Alisjahbana 2024)
  - STFT+MFCC+DWT-420d (matches Ghiasi 2025 feature space)

Classifiers:
  - XGBoost (n=300, depth=6) — primary
  - MLP 256→128→64→1 — deep learning comparison

Target: Beat Ghiasi 2025 (95% accuracy) and Alisjahbana 2024 (76% accuracy)
"""
import sys, time, warnings, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.metrics import (accuracy_score, average_precision_score,
                              roc_auc_score, f1_score, precision_score,
                              recall_score, classification_report)
import xgboost as xgb

warnings.filterwarnings('ignore')
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

WS = Path("d:/RAILWAY/workspace/region5")
RESULTS_DIR = WS / "experiments/results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# ═══════════════════════════════════════════════════════════════════
# MLP (same architecture as paper)
# ═══════════════════════════════════════════════════════════════════

class MLP(nn.Module):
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
        return self.net(x)


class BinaryClassifier(nn.Module):
    def __init__(self, encoder, emb_dim=128):
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Sequential(
            nn.Linear(emb_dim, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.classifier(self.encoder(x)).squeeze(-1)


def train_mlp(X_train, y_train, X_val, y_val, n_epochs=100, lr=1e-3,
              patience=15, batch_size=512):
    """Train MLP with early stopping on validation PR-AUC."""
    n_pos = y_train.sum()
    n_neg = len(y_train) - n_pos
    pos_weight = n_neg / max(n_pos, 1)

    in_features = X_train.shape[1]
    encoder = MLP(in_features, hidden=256, emb_dim=128, dropout=0.3)
    model = BinaryClassifier(encoder).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=max(3, patience // 4), factor=0.5)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], device=DEVICE))

    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.FloatTensor(y_train)
    train_ds = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_ds, batch_size=min(batch_size, len(y_train)),
                              shuffle=True, drop_last=False)

    X_val_t = torch.FloatTensor(X_val).to(DEVICE)
    y_val_t = torch.FloatTensor(y_val).to(DEVICE)

    best_pr = 0.0
    best_state = None
    no_improve = 0

    for epoch in range(n_epochs):
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(X_val_t)).cpu().numpy()
        val_pr = average_precision_score(y_val, val_probs)
        scheduler.step(-val_pr)

        if val_pr > best_pr + 1e-5:
            best_pr = val_pr
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def predict_mlp(model, X, batch_size=512):
    """Return probabilities."""
    X_t = torch.FloatTensor(X).to(DEVICE)
    dataset = TensorDataset(X_t)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    probs = []
    with torch.no_grad():
        for (batch_x,) in loader:
            probs.append(torch.sigmoid(model(batch_x)).cpu().numpy())
    return np.concatenate(probs)


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("=" * 70)
    print("RANDOM-SPLIT EVALUATION — SOTA COMPARISON")
    print(f"Device: {DEVICE}")
    print("Protocol: 5×5-fold stratified CV (matches prior work)")
    print("Primary metric: ACCURACY")
    print("=" * 70)

    # ── Load data ──
    print("\n[1/5] Loading data...", flush=True)
    features_df = pd.read_parquet(WS / "data_processed/features_region5_cochlear_v3.parquet")
    labels_df = pd.read_csv(WS / "data_processed/labels_strict60_region5.csv")
    print(f"  Features: {features_df.shape}")

    CONFIGS = ['coch_low', 'coch_mid', 'coch_wide']
    AXES = ['x', 'y', 'z']

    # Feature sets
    coch_cols = sorted([c for c in features_df.columns
                        if any(c.startswith(cfg + '_') for cfg in CONFIGS)])

    # z_ch_envelope
    z_env_cols = sorted([c for c in coch_cols
                         if 'ch_envelope' in c and '_z_' in c])

    # Energy + Statistical
    energy_cols = sorted([c for c in features_df.columns if c.startswith('b')])
    stat_keywords = ['rms', 'std', 'mean', 'skew', 'peak', 'crest_factor',
                     'clearance_factor', 'impulse_factor']
    stat_cols = sorted([c for c in features_df.columns
                        if c.split('_')[0] in AXES
                        and any(c.endswith(kw) for kw in stat_keywords)
                        and not c.startswith('b')])
    energy_stat_cols = energy_cols + stat_cols

    FEATURE_SETS = {
        'Cochlear-846d': coch_cols,
        'z_ch_envelope-144d': z_env_cols,
        'Energy+Stat-54d': energy_stat_cols,
    }

    # ── Label setup ──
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

    print(f"  Pos={len(pos_idx)}  Neg={len(neg_idx)}  "
          f"Ratio=1:{len(neg_idx)/len(pos_idx):.1f}  "
          f"Baseline acc (all-neg)={(len(neg_idx)/len(y_all))*100:.1f}%")

    # ── Prepare feature matrices ──
    print("\n[2/5] Preparing feature matrices...", flush=True)
    X_matrices = {}
    for fs_name, fcols in FEATURE_SETS.items():
        X_matrices[fs_name] = features_df[fcols].values.astype(np.float32)[all_idx]
        print(f"  {fs_name}: {X_matrices[fs_name].shape}")

    # ── CV setup ──
    N_REPEATS = 5
    N_FOLDS = 5
    cv = RepeatedStratifiedKFold(n_splits=N_FOLDS, n_repeats=N_REPEATS,
                                  random_state=RANDOM_SEED)
    total_splits = N_REPEATS * N_FOLDS
    print(f"\n[3/5] CV: {N_REPEATS}×{N_FOLDS}-fold = {total_splits} evaluations")

    # ── Evaluate ──
    CLASSIFIERS = ['XGBoost', 'MLP']
    all_results = {}

    for fs_name, X in X_matrices.items():
        print(f"\n{'=' * 70}")
        print(f"  [{fs_name}] dim={X.shape[1]}")
        print(f"{'=' * 70}")

        fs_results = {}

        for clf_name in CLASSIFIERS:
            print(f"\n  --- {clf_name} ---", flush=True)
            t0_total = time.time()

            metrics = {'accuracy': [], 'pr_auc': [], 'roc_auc': [], 'f1': [],
                       'precision': [], 'recall': []}

            for si, (tr_idx, te_idx) in enumerate(cv.split(X, y_all)):
                X_tr, X_te = X[tr_idx], X[te_idx]
                y_tr, y_te = y_all[tr_idx], y_all[te_idx]

                # Scale
                scaler = StandardScaler()
                X_tr_s = scaler.fit_transform(X_tr)
                X_te_s = scaler.transform(X_te)

                if clf_name == 'XGBoost':
                    pos_weight = (len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1)
                    m = xgb.XGBClassifier(
                        n_estimators=300, max_depth=6, learning_rate=0.1,
                        scale_pos_weight=pos_weight,
                        random_state=RANDOM_SEED, verbosity=0, n_jobs=-1)
                    m.fit(X_tr_s, y_tr)
                    prob = m.predict_proba(X_te_s)[:, 1]
                else:  # MLP
                    # Split train into train/val for early stopping (80/20)
                    val_size = max(1, int(len(y_tr) * 0.2))
                    val_idx = np.random.RandomState(si).choice(
                        len(y_tr), val_size, replace=False)
                    tr_mask = np.ones(len(y_tr), dtype=bool)
                    tr_mask[val_idx] = False

                    model = train_mlp(X_tr_s[tr_mask], y_tr[tr_mask],
                                      X_tr_s[val_idx], y_tr[val_idx])
                    prob = predict_mlp(model, X_te_s)
                    del model

                # Metrics at default threshold 0.5
                pred = (prob >= 0.5).astype(int)
                acc = accuracy_score(y_te, pred)
                pr = average_precision_score(y_te, prob)
                roc = roc_auc_score(y_te, prob) if len(np.unique(y_te)) > 1 else np.nan
                f1 = f1_score(y_te, pred)
                prec = precision_score(y_te, pred)
                rec = recall_score(y_te, pred)

                metrics['accuracy'].append(acc)
                metrics['pr_auc'].append(pr)
                metrics['roc_auc'].append(roc)
                metrics['f1'].append(f1)
                metrics['precision'].append(prec)
                metrics['recall'].append(rec)

                if (si + 1) % 5 == 0 or si == total_splits - 1:
                    acc_so_far = np.mean(metrics['accuracy'][-5:])
                    print(f"    [{si+1:>2}/{total_splits}] "
                          f"acc={acc:.4f}  (running mean={acc_so_far:.4f})",
                          flush=True)

            # Aggregate
            agg = {}
            for k, vals in metrics.items():
                agg[k] = {
                    'mean': float(np.mean(vals)),
                    'std': float(np.std(vals)),
                    'min': float(np.min(vals)),
                    'max': float(np.max(vals)),
                }

            fs_results[clf_name] = agg
            elapsed = time.time() - t0_total
            print(f"    DONE in {elapsed:.0f}s")
            print(f"    ACCURACY: {agg['accuracy']['mean']*100:.2f}% ± {agg['accuracy']['std']*100:.2f}%")
            print(f"    PR-AUC:   {agg['pr_auc']['mean']:.4f} ± {agg['pr_auc']['std']:.4f}")
            print(f"    ROC-AUC:  {agg['roc_auc']['mean']:.4f} ± {agg['roc_auc']['std']:.4f}")
            print(f"    F1:       {agg['f1']['mean']:.4f} ± {agg['f1']['std']:.4f}")
            print(f"    Precision:{agg['precision']['mean']:.4f}  Recall:{agg['recall']['mean']:.4f}")
            print(f"    Range:    acc=[{agg['accuracy']['min']*100:.1f}%–{agg['accuracy']['max']*100:.1f}%]")

        all_results[fs_name] = fs_results

    # ── Save ──
    print(f"\n[4/5] Saving results...", flush=True)
    output = {
        'experiment': 'random_split_sota_comparison',
        'protocol': f'{N_REPEATS}×{N_FOLDS}-fold stratified CV',
        'primary_metric': 'accuracy',
        'n_samples': int(len(y_all)),
        'n_pos': int(len(pos_idx)),
        'n_neg': int(len(neg_idx)),
        'baseline_accuracy_all_neg': float(len(neg_idx) / len(y_all)),
        'sota_references': {
            'ghiasi_2025': {'accuracy': 0.95, 'method': 'CFNN on 3-domain features'},
            'alisjahbana_2024': {'accuracy': 0.76, 'method': 'kNN on energy features'},
        },
        'results': all_results,
    }
    with open(RESULTS_DIR / 'random_split_sota.json', 'w') as f:
        json.dump(output, f, indent=2)

    # ── SOTA Comparison Table ──
    print(f"\n[5/5] ╔{'═'*64}╗")
    print(f"       ║  SOTA COMPARISON — Accuracy (Random Split Protocol)  ║")
    print(f"       ╚{'═'*64}╝")
    print(f"\n{'Method':<35s} {'Classifier':<12s} {'Accuracy':>10s}  {'Δ vs SOTA':>10s}")
    print(f"{'─'*70}")
    print(f"{'Alisjahbana 2024 (baseline)':<35s} {'kNN':<12s} {'76.00%':>10s}  {'(baseline)':>10s}")
    print(f"{'Ghiasi 2025 (SOTA)':<35s} {'CFNN':<12s} {'95.00%':>10s}  {'(target)':>10s}")
    print(f"{'─'*70}")

    best_acc = 0.0
    best_name = ""
    for fs_name in FEATURE_SETS:
        for clf_name in CLASSIFIERS:
            agg = all_results[fs_name][clf_name]
            acc_pct = agg['accuracy']['mean'] * 100
            delta = acc_pct - 95.0
            tag = " <<< BEATS SOTA" if delta > 0 else ""
            name = f"Ours: {fs_name}"
            print(f"{name:<35s} {clf_name:<12s} {acc_pct:>9.2f}%  {delta:>+9.2f}%{tag}")
            if acc_pct > best_acc:
                best_acc = acc_pct
                best_name = f"{fs_name}+{clf_name}"

    print(f"{'─'*70}")
    print(f"\n  BEST: {best_name} @ {best_acc:.2f}% accuracy")
    if best_acc >= 95.0:
        print(f"  >> BEATS Ghiasi 2025 by {best_acc - 95.0:.2f} percentage points")
    else:
        print(f"  >> Below Ghiasi 2025 by {95.0 - best_acc:.2f} percentage points")

    print(f"\nSaved: {RESULTS_DIR / 'random_split_sota.json'}")
    print("DONE.")
