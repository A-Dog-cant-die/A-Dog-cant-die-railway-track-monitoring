"""
Full-Fold Deep Learning Baseline — FAIR comparison with XGBoost
================================================================
Uses IDENTICAL folds as the XGBoost experiments:
  - ALL passes with >=5 positive samples (50+ folds)
  - ALL negatives (no subsample)
  - Same Cochlear-846d and Energy+Stat-54d feature sets

This produces numbers directly comparable to:
  - XGBoost Cochlear-846d: PR-AUC=0.8870 (full folds)
  - XGBoost Energy+Stat:   PR-AUC=0.6805 (full folds)

Architecture: MLP 256→128→64→1 (same as baseline_deep_learning.py)
Training: BCEWithLogitsLoss, Adam, early stopping
Checkpoint: saves after every fold to survive crashes
"""
import sys, os, time, warnings, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (average_precision_score, roc_auc_score,
                              accuracy_score, f1_score, precision_score, recall_score)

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

OUTPUT_FILE = RESULTS_DIR / "phase1c_dl_full_folds.json"
CHECKPOINT_FILE = RESULTS_DIR / "phase1c_dl_full_folds_checkpoint.pt"

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# ═══════════════════════════════════════════════════════════════════
# MLP (same as baseline_deep_learning.py)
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
            nn.Linear(emb_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        emb = self.encoder(x)
        return self.classifier(emb).squeeze(-1)


def train_one_fold(model, train_loader, n_epochs=80, lr=1e-3, weight_decay=1e-4,
                   pos_weight=10.0, patience=12, verbose=False):
    """Train binary classifier, early stopping on train loss."""
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=max(3, patience // 4), factor=0.5)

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
            if verbose:
                print(f"    Early stop @ epoch {epoch+1}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, epoch + 1


def evaluate_model(model, X_test_tensor, batch_size=512):
    """Return predicted probabilities."""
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

if __name__ == '__main__':
    print("=" * 70)
    print("FULL-FOLD DL BASELINE: MLP on Cochlear-846d vs Energy+Stat")
    print(f"Device: {DEVICE}")
    print("=" * 70)

    # ── Load data ──
    print("\n[1/5] Loading data...", flush=True)
    features_df = pd.read_parquet(WS / "data_processed/features_region5_cochlear_v3.parquet")
    labels_df = pd.read_csv(WS / "data_processed/labels_strict60_region5.csv")
    print(f"  Features: {features_df.shape}")

    CONFIGS = ['coch_low', 'coch_mid', 'coch_wide']
    EXTRACTORS = ['ch_energy', 'ch_envelope', 'spectral_shape', 'band_energy', 'modulation', 'inter_ch_corr']
    AXES = ['x', 'y', 'z']

    # Cochlear columns
    coch_cols = sorted([c for c in features_df.columns
                        if any(c.startswith(cfg + '_') for cfg in CONFIGS)])
    print(f"  Cochlear cols: {len(coch_cols)}")

    # Energy + Statistical columns (matching Phase 1a exactly)
    energy_cols = sorted([c for c in features_df.columns if c.startswith('b')])
    stat_keywords = ['rms', 'std', 'mean', 'skew', 'peak', 'crest_factor',
                     'clearance_factor', 'impulse_factor']
    stat_cols = sorted([c for c in features_df.columns
                        if c.split('_')[0] in AXES
                        and any(c.endswith(kw) for kw in stat_keywords)
                        and not c.startswith('b')])
    energy_stat_cols = energy_cols + stat_cols
    print(f"  Energy+Stat cols: {len(energy_stat_cols)}")

    # Feature sets to evaluate
    FEATURE_SETS = {
        'Cochlear-846d': coch_cols,
        'Energy+Stat-54d': energy_stat_cols,
    }

    # ── Label setup (IDENTICAL to XGBoost experiments) ──
    print("\n[2/5] Setting up labels (matching XGBoost folds)...", flush=True)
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

    # ALL data — NO subsample
    all_idx = np.concatenate([pos_idx, neg_idx])
    y_all = np.array([1] * len(pos_idx) + [0] * len(neg_idx))
    pass_arr = features_df['pass_id'].values[all_idx]

    true_baseline_pr = len(pos_idx) / len(y_all)
    print(f"  Pos={len(pos_idx)}  Neg={len(neg_idx)}  Total={len(y_all)}")
    print(f"  True baseline PR: {true_baseline_pr:.4f}")

    # ── Build folds (IDENTICAL to Phase 1a XGBoost) ──
    # ALL passes with >= 5 positive samples → LOPO test folds
    pos_per_pass = {}
    for p in np.unique(pass_arr):
        c = int(y_all[pass_arr == p].sum())
        if c >= 5:
            pos_per_pass[p] = c

    fold_passes = sorted(pos_per_pass.keys(), key=lambda p: -pos_per_pass[p])
    print(f"  Folds: {len(fold_passes)} passes with c>=5")

    # ── Checkpoint resume ──
    completed_folds = {}
    if CHECKPOINT_FILE.exists():
        try:
            completed_folds = torch.load(CHECKPOINT_FILE, weights_only=False)
            print(f"\n  Resuming: {len(completed_folds)} folds already complete")
        except Exception as e:
            print(f"  Checkpoint unreadable: {e}, starting fresh")

    # ── Prepare feature matrices ──
    print("\n[3/5] Preparing feature matrices...", flush=True)
    X_matrices = {}
    for fs_name, fcols in FEATURE_SETS.items():
        X = features_df[fcols].values.astype(np.float32)[all_idx]
        X_matrices[fs_name] = X
        print(f"  {fs_name}: {X.shape}")

    # ── Run LOPO evaluation ──
    print(f"\n[4/5] Running LOPO: {len(FEATURE_SETS)} feature sets x {len(fold_passes)} folds")
    print("=" * 70)

    all_results = {}
    total_folds = len(fold_passes) * len(FEATURE_SETS)
    fold_counter = 0
    start_time = time.time()

    for fs_name, X in X_matrices.items():
        print(f"\n{'─' * 60}")
        print(f"  [{fs_name}]  dim={X.shape[1]}")
        print(f"{'─' * 60}")

        fs_results = {}
        fold_times = []

        for fi, tp in enumerate(fold_passes):
            fold_counter += 1
            fold_key = f"{fs_name}__{tp}"

            if fold_key in completed_folds:
                fs_results[tp] = completed_folds[fold_key]
                print(f"  [{fi+1}/{len(fold_passes)}] {tp}: SKIP (cached)  "
                      f"PR={fs_results[tp]['pr']:.4f}")
                continue

            t0 = time.time()
            te = pass_arr == tp
            tr = ~te

            X_train_raw = X[tr]
            y_train = y_all[tr]
            X_test_raw = X[te]
            y_test = y_all[te]

            if y_test.sum() < 1 or y_train.sum() < 1:
                fs_results[tp] = {'pr': np.nan, 'roc': np.nan,
                                  'accuracy': np.nan, 'f1': np.nan,
                                  'precision': np.nan, 'recall': np.nan,
                                  'n_test': int(te.sum()), 'n_pos_test': int(y_test.sum()),
                                  'epochs': 0, 'time_s': 0.0}
                continue

            # Scale
            scaler = StandardScaler()
            X_train_s = scaler.fit_transform(X_train_raw)
            X_test_s = scaler.transform(X_test_raw)

            # Class weight
            n_pos = y_train.sum()
            n_neg = len(y_train) - n_pos
            pos_weight = n_neg / max(n_pos, 1)

            # Build model
            in_features = X_train_s.shape[1]
            encoder = MLP(in_features, hidden=256, emb_dim=128, dropout=0.3)
            model = BinaryClassifier(encoder).to(DEVICE)
            n_params = sum(p.numel() for p in model.parameters())

            # DataLoader (larger batch for CPU speed)
            X_train_t = torch.FloatTensor(X_train_s)
            y_train_t = torch.FloatTensor(y_train)
            train_ds = TensorDataset(X_train_t, y_train_t)
            batch_size = min(512, len(y_train))
            train_loader = DataLoader(train_ds, batch_size=batch_size,
                                      shuffle=True, drop_last=False)

            X_test_t = torch.FloatTensor(X_test_s)

            # Train
            try:
                model, epochs_used = train_one_fold(
                    model, train_loader, pos_weight=pos_weight, verbose=False)
                probs = evaluate_model(model, X_test_t)
                preds = (probs >= 0.5).astype(int)

                pr = average_precision_score(y_test, probs)
                roc = roc_auc_score(y_test, probs) if len(np.unique(y_test)) > 1 else np.nan
                acc = accuracy_score(y_test, preds)
                f1 = f1_score(y_test, preds)
                prec = precision_score(y_test, preds)
                rec = recall_score(y_test, preds)
            except Exception as e:
                print(f"    ERROR: {e}")
                pr, roc, acc, f1, prec, rec = np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
                epochs_used = 0

            elapsed = time.time() - t0
            fold_times.append(elapsed)

            fs_results[tp] = {
                'pr': float(pr), 'roc': float(roc),
                'accuracy': float(acc), 'f1': float(f1),
                'precision': float(prec), 'recall': float(rec),
                'n_test': int(te.sum()), 'n_pos_test': int(y_test.sum()),
                'epochs': epochs_used, 'time_s': float(elapsed),
                'n_params': n_params,
            }

            # Progress
            avg_time = np.mean(fold_times)
            remaining = (total_folds - fold_counter) * avg_time
            print(f"  [{fi+1}/{len(fold_passes)}] {tp}: PR={pr:.4f}  ROC={roc:.4f}  "
                  f"Acc={acc:.4f}  F1={f1:.4f}  "
                  f"ep={epochs_used}  [{elapsed:.0f}s]  "
                  f"est_remain={remaining/60:.0f}min",
                  flush=True)

            # Save checkpoint every 5 folds
            if (fi + 1) % 5 == 0 or (fi + 1) == len(fold_passes):
                completed_folds[fold_key] = fs_results[tp]
                all_checkpoint = {**completed_folds}
                # Also save for other fs
                for k, v in fs_results.items():
                    all_checkpoint[f"{fs_name}__{k}"] = v
                torch.save(all_checkpoint, CHECKPOINT_FILE)
                # Save JSON partial
                partial = {
                    'experiment': 'dl_full_folds_vs_xgboost',
                    'status': 'partial',
                    'device': str(DEVICE),
                    'n_positives': len(pos_idx), 'n_negatives': len(neg_idx),
                    'true_baseline_pr': true_baseline_pr,
                    'n_folds_total': len(fold_passes),
                    'n_folds_complete': len(fs_results),
                    'feature_set': fs_name,
                    'results': {fs_name: fs_results},
                }
                with open(OUTPUT_FILE, 'w') as f:
                    json.dump(partial, f, indent=2)
                print(f"    [checkpoint saved]", flush=True)

            # Cleanup
            del model, X_train_t, y_train_t, X_test_t

        # Aggregate
        pr_vals = [v['pr'] for v in fs_results.values() if not np.isnan(v['pr'])]
        roc_vals = [v['roc'] for v in fs_results.values() if not np.isnan(v['roc'])]
        acc_vals = [v['accuracy'] for v in fs_results.values() if not np.isnan(v['accuracy'])]
        f1_vals = [v['f1'] for v in fs_results.values() if not np.isnan(v['f1'])]

        all_results[fs_name] = {
            'pr_mean': float(np.mean(pr_vals)), 'pr_std': float(np.std(pr_vals)),
            'roc_mean': float(np.mean(roc_vals)), 'roc_std': float(np.std(roc_vals)),
            'accuracy_mean': float(np.mean(acc_vals)), 'accuracy_std': float(np.std(acc_vals)),
            'f1_mean': float(np.mean(f1_vals)), 'f1_std': float(np.std(f1_vals)),
            'n_folds_valid': len(pr_vals),
            'fold_details': fs_results,
        }

        print(f"\n  >> {fs_name} AGGREGATE:")
        print(f"     PR-AUC:   {all_results[fs_name]['pr_mean']:.4f} ± {all_results[fs_name]['pr_std']:.4f}")
        print(f"     ROC-AUC:  {all_results[fs_name]['roc_mean']:.4f} ± {all_results[fs_name]['roc_std']:.4f}")
        print(f"     Accuracy: {all_results[fs_name]['accuracy_mean']:.4f} ± {all_results[fs_name]['accuracy_std']:.4f}")
        print(f"     F1:       {all_results[fs_name]['f1_mean']:.4f} ± {all_results[fs_name]['f1_std']:.4f}")

    # ── Save final ──
    total_time = time.time() - start_time
    print(f"\n[5/5] Saving final results... (total time: {total_time/60:.0f} min)")

    output = {
        'experiment': 'dl_full_folds_vs_xgboost',
        'status': 'complete',
        'device': str(DEVICE),
        'n_positives': len(pos_idx), 'n_negatives': len(neg_idx),
        'true_baseline_pr': true_baseline_pr,
        'n_folds_total': len(fold_passes),
        'total_time_s': float(total_time),
        'results': all_results,
    }

    with open(OUTPUT_FILE, 'w') as f:
        json.dump(output, f, indent=2)

    # ── Comparison with XGBoost ──
    print("\n" + "=" * 70)
    print("COMPARISON: MLP vs XGBoost on SAME folds")
    print("=" * 70)
    print(f"{'Feature Set':<25s} {'Classifier':<12s} {'PR-AUC':>8s}  {'ROC-AUC':>8s}  {'Accuracy':>8s}")
    print("-" * 70)
    for fs_name in FEATURE_SETS:
        r = all_results[fs_name]
        print(f"{fs_name:<25s} {'MLP (full)':<12s} {r['pr_mean']:>8.4f}  {r['roc_mean']:>8.4f}  {r['accuracy_mean']:>8.4f}")

    print(f"\n  XGBoost Cochlear-846d (full folds): PR=0.8870, ROC=0.86xx")
    print(f"  XGBoost Energy+Stat (full folds):   PR=0.6805, ROC=0.6191")
    print(f"\n  Cochlear Δ(MLP-XGB): {all_results['Cochlear-846d']['pr_mean'] - 0.8870:+.4f}")
    print(f"  Energy Δ(MLP-XGB):   {all_results['Energy+Stat-54d']['pr_mean'] - 0.6805:+.4f}")

    # Clean checkpoint on success
    if CHECKPOINT_FILE.exists():
        CHECKPOINT_FILE.unlink()

    print(f"\nSaved: {OUTPUT_FILE}")
    print("DONE.")
