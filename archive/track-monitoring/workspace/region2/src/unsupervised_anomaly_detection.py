"""
Unsupervised Anomaly Detection for ALL Fault Types
===================================================
Train on NORMAL windows only, detect fault windows as anomalies.
LOPO-safe: each pass is scored by a model trained on normals from other passes.

Methods:
  1. Isolation Forest — tree-based, fast, no tuning needed
  2. Mahalanobis Distance — fit Gaussian on normals, distance = anomaly score
  3. Autoencoder — reconstruction error as anomaly score

Output: per-fault-type PR-AUC and detection summary.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import json, warnings, time
from sklearn.ensemble import IsolationForest
from sklearn.covariance import MinCovDet
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")
plt.rcParams.update({'font.size': 9, 'figure.dpi': 150})

WORKSPACE = Path("d:/RAILWAY/workspace/region2")
DATA = WORKSPACE / "data_processed/features_new_benchmark_40/windows/250"
OUT = WORKSPACE / "experiments/results/unsupervised_anomaly"
OUT.mkdir(parents=True, exist_ok=True)

# ── Load data ──────────────────────────────────────────────────
print("Loading data...")
X_all = np.load(DATA / "feature_vectors_seq.npz")['vectors'].astype(np.float32)
meta = pd.read_parquet(DATA / "features_windows_250.parquet")
meta['_key'] = meta['pass_id'] + '_' + meta['center_pos'].round(1).astype(str)

labels = pd.read_csv(WORKSPACE / "experiments/data/labels_strict90.csv")
labels = labels[labels['window_size'] == 250].copy()
labels['_key'] = labels['pass_id'] + '_' + labels['center_pos'].round(1).astype(str)

# Separate fault and normal
fault_labels = labels[labels['maintenance_type'].notna()]
pos_keys_all = set(fault_labels['_key'])
all_keys = set(meta['_key'])
meta_idx = {k: i for i, k in enumerate(meta['_key'].values)}

print(f"Feature matrix: {X_all.shape}")
print(f"Total windows: {len(meta)}, Fault windows: {len(pos_keys_all & all_keys)}, "
      f"Normal windows: {len(all_keys - pos_keys_all)}")

# ── Per-pass info ──────────────────────────────────────────────
all_passes = sorted(meta['pass_id'].unique())
print(f"Total passes: {len(all_passes)}")

# ── Autoencoder model ──────────────────────────────────────────
class Autoencoder(nn.Module):
    def __init__(self, input_dim=600, hidden_dims=[256, 128, 64]):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU()])
            prev = h
        self.encoder = nn.Sequential(*layers)

        dec_layers = []
        prev = hidden_dims[-1]
        for h in reversed(hidden_dims[:-1]):
            dec_layers.extend([nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU()])
            prev = h
        dec_layers.append(nn.Linear(prev, input_dim))
        self.decoder = nn.Sequential(*dec_layers)

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat, z


def train_autoencoder(X_train, X_val, epochs=100, batch_size=128, lr=1e-3, device='cpu'):
    """Train autoencoder on normal data. Returns trained model."""
    model = Autoencoder(input_dim=X_train.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    criterion = nn.MSELoss()

    X_t = torch.FloatTensor(X_train)
    dataset = torch.utils.data.TensorDataset(X_t)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for (batch,) in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            x_hat, _ = model(batch)
            loss = criterion(x_hat, batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        scheduler.step()
        if (epoch + 1) % 30 == 0:
            # Validation loss
            model.eval()
            with torch.no_grad():
                val_t = torch.FloatTensor(X_val).to(device)
                val_hat, _ = model(val_t)
                val_loss = criterion(val_hat, val_t).item()
            model.train()
            print(f"    AE epoch {epoch+1}/{epochs}: train_loss={total_loss/len(X_train):.4f}, val_loss={val_loss:.4f}")

    model.eval()
    return model


def anomaly_score_ae(model, X, device='cpu'):
    """Reconstruction error as anomaly score."""
    model.eval()
    with torch.no_grad():
        X_t = torch.FloatTensor(X).to(device)
        X_hat, _ = model(X_t)
        scores = ((X_t - X_hat) ** 2).mean(dim=1).cpu().numpy()
    return scores


# ── LOPO Unsupervised Evaluation ───────────────────────────────
def run_lopo_unsupervised(method='iforest', device='cpu'):
    """
    For each pass:
      - Train on all normal windows from OTHER passes
      - Score all windows in this pass
    Returns: dict mapping _key → anomaly_score
    """
    all_scores = {}
    all_train_n = []

    for test_pass in all_passes:
        # Split
        test_mask = meta['pass_id'] == test_pass
        train_mask = ~test_mask

        test_keys = set(meta[test_mask]['_key'])
        train_normal_keys = set(meta[train_mask]['_key']) - pos_keys_all

        test_idx = np.array([meta_idx[k] for k in test_keys if k in meta_idx], dtype=int)
        train_idx = np.array([meta_idx[k] for k in train_normal_keys if k in meta_idx], dtype=int)

        if len(train_idx) < 50 or len(test_idx) < 1:
            continue

        X_train = X_all[train_idx]
        X_test = X_all[test_idx]
        n_fault = len(set(test_keys) & pos_keys_all)
        all_train_n.append(len(train_idx))

        # Scale
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        if method == 'iforest':
            model = IsolationForest(
                n_estimators=200, contamination=0.05, max_samples=min(256, len(X_train_s)),
                random_state=42, n_jobs=-1
            )
            model.fit(X_train_s)
            # Lower score = more anomalous. Invert so higher = more anomalous.
            raw = model.decision_function(X_test_s)
            scores = -raw  # higher = more anomalous

        elif method == 'mahalanobis':
            # Fit robust covariance on normals
            try:
                mcd = MinCovDet(assume_centered=False, support_fraction=0.9).fit(X_train_s)
                scores = mcd.mahalanobis(X_test_s)
            except Exception:
                # Fallback to empirical covariance
                mean = X_train_s.mean(axis=0)
                cov = np.cov(X_train_s, rowvar=False)
                cov_inv = np.linalg.pinv(cov)
                diff = X_test_s - mean
                scores = np.sum(diff @ cov_inv * diff, axis=1)

        elif method == 'autoencoder':
            # Use 20% of train for validation
            n_val = max(int(len(X_train_s) * 0.2), 10)
            X_tr, X_val = X_train_s[:-n_val], X_train_s[-n_val:]
            model = train_autoencoder(X_tr, X_val, epochs=100, device=device)
            scores = anomaly_score_ae(model, X_test_s, device=device)
            # Clean up
            del model
            torch.cuda.empty_cache() if device == 'cuda' else None

        else:
            raise ValueError(f"Unknown method: {method}")

        test_key_list = [k for k in test_keys if k in meta_idx]
        for k, s in zip(test_key_list, scores):
            all_scores[k] = float(s)

        n_fault_test = len(set(test_key_list) & pos_keys_all)
        if n_fault_test > 0:
            print(f"  {test_pass}: {len(train_idx)} train normals, {n_fault_test} fault windows in test")

    print(f"  Total scored: {len(all_scores)}, avg train normals/pass: {np.mean(all_train_n):.0f}")
    return all_scores


# ── Evaluate per fault type ────────────────────────────────────
def evaluate_fault_types(scores_dict):
    """Compute PR-AUC for each fault type using anomaly scores as predictions."""
    results = {}
    fault_types = sorted(fault_labels['maintenance_type'].unique())

    for ft in fault_types:
        ft_labels = fault_labels[fault_labels['maintenance_type'] == ft]
        ft_keys = set(ft_labels['_key']) & set(scores_dict.keys())

        if len(ft_keys) < 2:
            continue

        # Build y_true: 1 for this fault type, 0 for normal (exclude other fault types)
        ft_normal_keys = set(scores_dict.keys()) - pos_keys_all

        y_true = []
        y_score = []
        for k in ft_keys:
            y_true.append(1)
            y_score.append(scores_dict[k])
        for k in ft_normal_keys:
            y_true.append(0)
            y_score.append(scores_dict[k])

        y_true = np.array(y_true)
        y_score = np.array(y_score)

        pr_auc = average_precision_score(y_true, y_score)
        roc_auc = roc_auc_score(y_true, y_score)

        results[ft] = {
            'n_pos': len(ft_keys),
            'n_neg': len(ft_normal_keys),
            'pr_auc': float(pr_auc),
            'roc_auc': float(roc_auc),
            'prevalence': len(ft_keys) / (len(ft_keys) + len(ft_normal_keys)),
        }

    return results


# ── Per-event evaluation ───────────────────────────────────────
def evaluate_events(scores_dict):
    """Compute per-event detection metrics."""
    results = {}
    for ft in fault_labels['maintenance_type'].unique():
        ft_data = fault_labels[fault_labels['maintenance_type'] == ft]
        for evt in sorted(ft_data['matched_event_id'].unique()):
            evt_keys = set(ft_data[ft_data['matched_event_id'] == evt]['_key']) & set(scores_dict.keys())
            if len(evt_keys) < 2:
                continue

            normal_keys = set(scores_dict.keys()) - pos_keys_all
            evt_scores = np.array([scores_dict[k] for k in evt_keys])
            normal_scores = np.array([scores_dict[k] for k in normal_keys])

            # Cohen's d between event scores and normal scores
            d = (evt_scores.mean() - normal_scores.mean()) / (
                np.sqrt((evt_scores.var() + normal_scores.var()) / 2) + 1e-8
            )

            y_true = np.array([1]*len(evt_scores) + [0]*len(normal_scores))
            y_score = np.concatenate([evt_scores, normal_scores])
            pr_auc = average_precision_score(y_true, y_score)

            results[f"{ft}/{evt}"] = {
                'fault_type': ft, 'event': evt,
                'n_pos': len(evt_keys),
                'mean_score': float(evt_scores.mean()),
                'mean_normal': float(normal_scores.mean()),
                'cohens_d': float(d),
                'pr_auc': float(pr_auc),
            }

    return results


# ── Main ───────────────────────────────────────────────────────
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', default='all', choices=['iforest', 'mahalanobis', 'autoencoder', 'all'])
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()

    device = 'cuda' if (args.gpu and torch.cuda.is_available()) else 'cpu'
    print(f"Device: {device}")

    methods = ['iforest', 'mahalanobis']
    if args.method == 'all':
        pass  # keep both + optionally AE
    elif args.method == 'autoencoder':
        methods = ['autoencoder']
    else:
        methods = [args.method]

    all_results = {}

    for method in methods:
        print(f"\n{'='*60}")
        print(f"METHOD: {method}")
        print(f"{'='*60}")

        t0 = time.time()
        scores = run_lopo_unsupervised(method=method, device=device)
        elapsed = time.time() - t0
        print(f"  Time: {elapsed:.0f}s")

        # Save scores
        with open(OUT / f"scores_{method}.json", 'w') as f:
            json.dump(scores, f)
        # Save as simple list aligned with meta order (for external use)
        score_arr = np.full(len(meta), np.nan)
        for k, s in scores.items():
            if k in meta_idx:
                score_arr[meta_idx[k]] = s
        np.savez(OUT / f"scores_{method}.npz", scores=score_arr, pass_ids=meta['pass_id'].values)

        # Fault-type evaluation
        ft_results = evaluate_fault_types(scores)
        print(f"\n  Per fault type:")
        print(f"  {'Fault Type':<35} {'N':>4} {'PR-AUC':>8} {'ROC-AUC':>8}")
        print(f"  {'-'*55}")
        for ft, r in sorted(ft_results.items(), key=lambda x: -x[1]['pr_auc']):
            print(f"  {ft:<35} {r['n_pos']:>4} {r['pr_auc']:>8.4f} {r['roc_auc']:>8.4f}")

        # Event evaluation
        evt_results = evaluate_events(scores)
        print(f"\n  Per event:")
        print(f"  {'Event':<45} {'N':>4} {'MeanScore':>10} {'CohensD':>8} {'PR-AUC':>8}")
        print(f"  {'-'*75}")
        for k, r in sorted(evt_results.items(), key=lambda x: -x[1]['cohens_d']):
            print(f"  {k:<45} {r['n_pos']:>4} {r['mean_score']:>10.4f} {r['cohens_d']:>8.2f} {r['pr_auc']:>8.4f}")

        all_results[method] = {'fault_types': ft_results, 'events': evt_results}

        # ── Plot: score distribution per fault type ──
        n_fts = len(ft_results)
        fig, axes = plt.subplots(1, n_fts, figsize=(4*n_fts, 4))
        if n_fts == 1:
            axes = [axes]

        normal_scores = np.array([scores[k] for k in set(scores.keys()) - pos_keys_all if k in scores])

        for ax, (ft, r) in zip(axes, sorted(ft_results.items(), key=lambda x: -x[1]['pr_auc'])):
            ft_keys = set(fault_labels[fault_labels['maintenance_type'] == ft]['_key']) & set(scores.keys())
            ft_scores = np.array([scores[k] for k in ft_keys])

            ax.hist(normal_scores, bins=50, alpha=0.5, color='blue', density=True, label=f'Normal (n={len(normal_scores)})')
            ax.hist(ft_scores, bins=max(5, len(ft_scores)//2), alpha=0.7, color='red', density=True,
                    label=f'{ft[:25]}\nPR-AUC={r["pr_auc"]:.3f}')
            ax.set_xlabel('Anomaly Score'); ax.set_ylabel('Density')
            ax.set_title(f'{ft[:30]}'); ax.legend(fontsize=7)

        plt.suptitle(f'{method} — Anomaly Score Distribution by Fault Type', fontsize=12)
        plt.tight_layout()
        figpath = OUT / f"score_dist_{method}.png"
        plt.savefig(figpath, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {figpath}")

    # ── Save full results ──
    with open(OUT / "all_results.json", 'w') as f:
        json.dump(all_results, f, indent=2, default=str)

    # ── Summary comparison ──
    if len(all_results) > 1:
        print(f"\n{'='*60}")
        print("METHOD COMPARISON (PR-AUC)")
        print(f"{'='*60}")
        ft_list = sorted(set().union(*[set(r['fault_types'].keys()) for r in all_results.values()]))
        print(f"  {'Fault Type':<35}", end='')
        for m in all_results:
            print(f" {m:>12}", end='')
        print()
        for ft in ft_list:
            print(f"  {ft:<35}", end='')
            for m in all_results:
                val = all_results[m]['fault_types'].get(ft, {}).get('pr_auc', None)
                if val is not None:
                    print(f" {val:>12.4f}", end='')
                else:
                    print(f" {'N/A':>12}", end='')
            print()

    print(f"\nDone. Results in {OUT}")
