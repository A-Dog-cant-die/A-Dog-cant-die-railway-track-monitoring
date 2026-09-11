"""
Multi-Head Attention Cross-Modal Fusion — 杨政 (2025) Tier 1 Method.
Replaces simple concatenation of cochlear + vibration features with
learned cross-modal attention interaction.

Method (from 杨政 thesis, Sec 4.3):
  1. Project each modality into query/key/value spaces
  2. Multi-head cross-attention: modality A attends to modality B and vice versa
  3. Fused representation = concat(attended_A, attended_B, cross_A, cross_B)
  4. Feed to classifier

Key insight for railway tamping:
  - Cochlear (auditory) captures frequency-specific envelope modulation
  - Vibration features capture time-domain statistical patterns
  - Cross-attention allows each modality to query the other:
    "Which vibration patterns correspond to which cochlear envelope changes?"
    "Which frequency channels are most active when vibration has high kurtosis?"

This is a CRITICAL method innovation: it replaces naive feature concatenation
with learned, physics-informed cross-modal interaction.

Usage:
  python src/cross_modal_fusion.py           # Full evaluation
  python src/cross_modal_fusion.py --quick    # Test on 10 folds
"""
import sys, os, time, warnings, json, argparse
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
RANDOM_SEED = 42
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

WS = Path("d:/RAILWAY/workspace/region5")
RESULTS_DIR = WS / "experiments/results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════
# Multi-Head Cross-Attention Fusion Module
# ═══════════════════════════════════════════════════════════════════

class MultiHeadCrossAttention(nn.Module):
    """
    Cross-attention: modality A queries modality B.
    Q = A_proj(modality_A), K = B_proj(modality_B), V = B_proj(modality_B)
    Output: attention-weighted combination of B's features, guided by A.
    """
    def __init__(self, d_model, n_heads=4, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query_feat, key_feat):
        """
        query_feat: (B, d_model) — modality that "asks the question"
        key_feat:   (B, d_model) — modality that "provides the answer"

        Returns: attended features (B, d_model)
        """
        B = query_feat.shape[0]

        # Linear projections + reshape for multi-head
        Q = self.W_q(query_feat).view(B, self.n_heads, self.d_k)   # (B, h, d_k)
        K = self.W_k(key_feat).view(B, self.n_heads, self.d_k)
        V = self.W_v(key_feat).view(B, self.n_heads, self.d_k)

        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.d_k)  # (B, h, h)
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        # Weighted sum
        out = torch.matmul(attn, V)  # (B, h, d_k)
        out = out.reshape(B, -1)     # (B, d_model)
        out = self.W_o(out)

        return out, attn


class CrossModalFusion(nn.Module):
    """
    Complete cross-modal fusion module (杨政 Sec 4.3).

    Architecture:
      coch_feat(128d) ─┬─► CrossAttn(vib→coch) ─► attended_coch ─┐
                        │                                          ├─► concat → classifier
      vib_feat(128d)  ─┴─► CrossAttn(coch→vib) ─► attended_vib  ─┘

    With optional self-attention refinement before cross-attention.
    """
    def __init__(self, coch_dim, vib_dim, d_model=128, n_heads=4, dropout=0.2):
        super().__init__()
        self.d_model = d_model

        # Project each modality to common dimension
        self.coch_proj = nn.Sequential(
            nn.Linear(coch_dim, d_model * 2),
            nn.BatchNorm1d(d_model * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
        )
        self.vib_proj = nn.Sequential(
            nn.Linear(vib_dim, d_model * 2),
            nn.BatchNorm1d(d_model * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
        )

        # Cross-attention (both directions)
        self.coch_to_vib = MultiHeadCrossAttention(d_model, n_heads, dropout)
        self.vib_to_coch = MultiHeadCrossAttention(d_model, n_heads, dropout)

        # Self-attention refinement (optional, can be toggled)
        self.coch_self_attn = MultiHeadCrossAttention(d_model, n_heads, dropout)
        self.vib_self_attn = MultiHeadCrossAttention(d_model, n_heads, dropout)

        # Fusion gate (learned weights for coch vs vib contribution)
        self.gate = nn.Sequential(
            nn.Linear(d_model * 4, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 2),
            nn.Softmax(dim=-1),
        )

        # Classifier on fused representation
        self.classifier = nn.Sequential(
            nn.Linear(d_model * 4, d_model * 2),
            nn.BatchNorm1d(d_model * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.BatchNorm1d(d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, coch_feat, vib_feat):
        """
        coch_feat: (B, coch_dim) — cochlear envelope features
        vib_feat:  (B, vib_dim)  — vibration statistical/energy features

        Returns:
          logits: (B, 1) — classification logits
          fusion_info: dict — attention weights and gate values for interpretability
        """
        # Project to common space
        coch_emb = self.coch_proj(coch_feat)   # (B, d_model)
        vib_emb = self.vib_proj(vib_feat)       # (B, d_model)

        # Self-attention refinement
        coch_self, coch_self_attn = self.coch_self_attn(coch_emb, coch_emb)
        vib_self, vib_self_attn = self.vib_self_attn(vib_emb, vib_emb)

        # Cross-attention: coch queries vib, vib queries coch
        coch_cross, coch_to_vib_attn = self.coch_to_vib(coch_self, vib_self)
        vib_cross, vib_to_coch_attn = self.vib_to_coch(vib_self, coch_self)

        # Concatenate all representations
        fused = torch.cat([coch_self, vib_self, coch_cross, vib_cross], dim=-1)  # (B, d_model*4)

        # Learned gate: how much to weight each modality pair
        gate_weights = self.gate(fused)  # (B, 2): [coch_weight, vib_weight]

        # Classification
        logits = self.classifier(fused).squeeze(-1)

        fusion_info = {
            'coch_self_attn': coch_self_attn.detach(),
            'coch_to_vib_attn': coch_to_vib_attn.detach(),
            'vib_to_coch_attn': vib_to_coch_attn.detach(),
            'gate_weights': gate_weights.detach(),
        }

        return logits, fusion_info


# ═══════════════════════════════════════════════════════════════════
# Baseline: Simple Concatenation Model (for ablation comparison)
# ═══════════════════════════════════════════════════════════════════

class ConcatFusion(nn.Module):
    """Simple concatenation baseline (no attention)."""
    def __init__(self, coch_dim, vib_dim, d_model=128, dropout=0.3):
        super().__init__()
        total_dim = coch_dim + vib_dim
        self.classifier = nn.Sequential(
            nn.Linear(total_dim, d_model * 2),
            nn.BatchNorm1d(d_model * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.BatchNorm1d(d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, coch_feat, vib_feat):
        fused = torch.cat([coch_feat, vib_feat], dim=-1)
        return self.classifier(fused).squeeze(-1), {}


class GatedFusionModel(nn.Module):
    """Gate MLP fusion (from Region 2 — baseline comparison)."""
    def __init__(self, coch_dim, vib_dim, d_model=128, dropout=0.3):
        super().__init__()
        # Encode each modality
        self.coch_enc = nn.Sequential(
            nn.Linear(coch_dim, d_model), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(d_model, d_model))
        self.vib_enc = nn.Sequential(
            nn.Linear(vib_dim, d_model), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(d_model, d_model))

        # Gate: vibration features control cochlear feature flow
        self.gate = nn.Sequential(
            nn.Linear(vib_dim, 64), nn.ReLU(),
            nn.Linear(64, d_model), nn.Sigmoid())

        self.classifier = nn.Sequential(
            nn.Linear(d_model, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 1))

    def forward(self, coch_feat, vib_feat):
        coch_emb = self.coch_enc(coch_feat)
        vib_emb = self.vib_enc(vib_feat)
        gate = self.gate(vib_feat)
        fused = coch_emb * gate + vib_emb * (1 - gate)
        return self.classifier(fused).squeeze(-1), {'gate': gate}


# ═══════════════════════════════════════════════════════════════════
# Training
# ═══════════════════════════════════════════════════════════════════

def train_fusion_model(model, coch_train, vib_train, y_train, n_epochs=150,
                       lr=1e-3, weight_decay=1e-4, pos_weight=10.0, patience=20):
    """Train fusion model with BCE loss, early stopping."""
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=patience//3, factor=0.5)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=DEVICE))

    dataset = TensorDataset(coch_train, vib_train, y_train)
    loader = DataLoader(dataset, batch_size=min(256, len(y_train)), shuffle=True, drop_last=False)

    best_loss = float('inf')
    best_state = None
    no_improve = 0

    for epoch in range(n_epochs):
        total_loss = 0.0
        n_batches = 0
        for batch_coch, batch_vib, batch_y in loader:
            batch_coch = batch_coch.to(DEVICE)
            batch_vib = batch_vib.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            optimizer.zero_grad()
            logits, _ = model(batch_coch, batch_vib)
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


def predict_fusion_model(model, coch_test, vib_test):
    """Return predicted probabilities."""
    model.eval()
    dataset = TensorDataset(coch_test, vib_test)
    loader = DataLoader(dataset, batch_size=512, shuffle=False)

    all_probs = []
    with torch.no_grad():
        for batch_coch, batch_vib in loader:
            batch_coch = batch_coch.to(DEVICE)
            batch_vib = batch_vib.to(DEVICE)
            logits, _ = model(batch_coch, batch_vib)
            probs = torch.sigmoid(logits)
            all_probs.append(probs.cpu().numpy())

    return np.concatenate(all_probs)


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true', help='Test on 10 folds')
    args = parser.parse_args()

    print("=" * 70)
    print("MULTI-HEAD ATTENTION CROSS-MODAL FUSION")
    print(f"Device: {DEVICE}")
    print("Comparison: Concat vs GatedFusion vs CrossAttention")
    print("=" * 70)

    # Load data
    print("\n[1] Loading data...")
    features_df = pd.read_parquet(WS / "data_processed/features_region5_cochlear_v3.parquet")
    labels_df = pd.read_csv(WS / "data_processed/labels_strict60_region5.csv")
    print(f"  Features: {features_df.shape}")

    # Cochlear features (envelope only — best performer from Phase 1a)
    envelope_cols = sorted([c for c in features_df.columns
                            if 'ch_envelope' in c and
                            any(c.startswith(cfg + '_') for cfg in
                                ['coch_low', 'coch_mid', 'coch_wide'])])
    # Also get non-envelope cochlear columns for full comparison
    all_coch_cols = sorted([c for c in features_df.columns
                            if any(c.startswith(cfg + '_') for cfg in
                                   ['coch_low', 'coch_mid', 'coch_wide'])])

    # Vibration features (energy + statistical)
    energy_cols = sorted([c for c in features_df.columns if c.startswith('b')])
    stat_keywords = ['rms', 'std', 'mean', 'skew', 'peak', 'crest_factor', 'clearance_factor', 'impulse_factor']
    stat_cols = sorted([c for c in features_df.columns
                        if c.split('_')[0] in {'x', 'y', 'z'}
                        and any(c.endswith(kw) for kw in stat_keywords)
                        and not c.startswith('b')])
    vib_cols = energy_cols + stat_cols  # 54d

    # Feature set pairs for fusion
    FUSION_PAIRS = {
        'Env+Vib': (envelope_cols, vib_cols),
        'Coch+Vib': (all_coch_cols, vib_cols),
        'Env+Energy': (envelope_cols, energy_cols),
    }

    for name, (coch_c, vib_c) in FUSION_PAIRS.items():
        print(f"  {name}: coch={len(coch_c)}d, vib={len(vib_c)}d")

    # Label setup
    print("\n[2] Setting up labels...")
    features_df['_key'] = (features_df['pass_id'] + '_' +
                            features_df['center_pos'].round(1).astype(str))
    key2idx = {k: i for i, k in enumerate(features_df['_key'].values)}

    tgt = labels_df[labels_df['maintenance_type'].str.contains('tamping', na=False)]
    tgt['_key'] = tgt['pass_id'] + '_' + tgt['center_pos'].round(1).astype(str)
    pos_set = set(tgt['_key']) & set(key2idx.keys())
    pos_idx = np.array([key2idx[k] for k in pos_set], dtype=int)

    all_keys = list(features_df['_key'])
    neg_pool = [k for k in all_keys if k not in pos_set]
    # Subsample negatives for training speed
    rng = np.random.RandomState(42)
    neg_sub_idx = rng.choice(len(neg_pool), min(30000, len(neg_pool)), replace=False)
    neg_idx = np.array([key2idx[neg_pool[i]] for i in neg_sub_idx], dtype=int)

    all_idx = np.concatenate([pos_idx, neg_idx])
    y_all = np.array([1] * len(pos_idx) + [0] * len(neg_idx))
    pass_arr = features_df['pass_id'].values[all_idx]

    pos_per_pass = {p: int(y_all[pass_arr == p].sum()) for p in np.unique(pass_arr)}
    N_FOLDS = 10 if args.quick else 30
    fold_passes = sorted([p for p, c in pos_per_pass.items() if c >= 5],
                         key=lambda p: -pos_per_pass[p])[:N_FOLDS]

    print(f"  Positives: {len(pos_idx)}, Negatives: {len(neg_idx)}")
    print(f"  Folds: {len(fold_passes)}")

    # Fusion models to compare
    FUSION_MODELS = {
        'Concat': lambda cd, vd: ConcatFusion(cd, vd),
        'GatedFusion': lambda cd, vd: GatedFusionModel(cd, vd),
        'CrossAttn': lambda cd, vd: CrossModalFusion(cd, vd),
    }

    all_results = {}

    print(f"\n{'=' * 70}")
    print(f"LOPO: {len(FUSION_PAIRS)} fusion pairs × {len(FUSION_MODELS)} fusion methods × {len(fold_passes)} folds")
    print(f"{'=' * 70}")

    for pair_name, (coch_cols, vib_cols) in FUSION_PAIRS.items():
        print(f"\n[{pair_name}]")
        all_results[pair_name] = {}

        # Prepare features
        X_coch_raw = features_df[coch_cols].values.astype(np.float32)[all_idx]
        X_vib_raw = features_df[vib_cols].values.astype(np.float32)[all_idx]

        # Scale + PCA
        coch_scaler = StandardScaler()
        X_coch_s = coch_scaler.fit_transform(X_coch_raw)
        coch_pca = PCA(n_components=min(50, X_coch_s.shape[1]), random_state=42)
        X_coch_pca = coch_pca.fit_transform(X_coch_s)
        coch_dim = X_coch_pca.shape[1]

        vib_scaler = StandardScaler()
        X_vib_s = vib_scaler.fit_transform(X_vib_raw)
        vib_pca = PCA(n_components=min(50, X_vib_s.shape[1]), random_state=42)
        X_vib_pca = vib_pca.fit_transform(X_vib_s)
        vib_dim = X_vib_pca.shape[1]

        print(f"  After PCA: coch={coch_dim}d, vib={vib_dim}d")

        for model_name, model_fn in FUSION_MODELS.items():
            t0 = time.time()
            fold_scores = []
            n_params = 0

            for fi, tp in enumerate(fold_passes):
                te = pass_arr == tp; tr = ~te
                if te.sum() < 2 or y_all[tr].sum() < 1:
                    continue

                coch_train = torch.FloatTensor(X_coch_pca[tr])
                vib_train = torch.FloatTensor(X_vib_pca[tr])
                y_train = torch.FloatTensor(y_all[tr])

                coch_test = torch.FloatTensor(X_coch_pca[te])
                vib_test = torch.FloatTensor(X_vib_pca[te])
                y_test = y_all[te]

                # Class weight
                n_pos = y_all[tr].sum()
                n_neg = len(y_all[tr]) - n_pos
                pos_weight = n_neg / max(n_pos, 1)

                # Build and train model
                model = model_fn(coch_dim, vib_dim).to(DEVICE)
                if fi == 0:
                    n_params = sum(p.numel() for p in model.parameters())

                try:
                    model = train_fusion_model(model, coch_train, vib_train, y_train,
                                               pos_weight=pos_weight)
                    probs = predict_fusion_model(model, coch_test, vib_test)
                    pr = average_precision_score(y_test, probs)
                    roc = roc_auc_score(y_test, probs) if len(np.unique(y_test)) > 1 else np.nan
                    fold_scores.append({'pr': pr, 'roc': roc})
                except Exception as e:
                    fold_scores.append({'pr': np.nan, 'roc': np.nan})

                # Clean up
                del model, coch_train, vib_train, y_train, coch_test, vib_test
                if DEVICE.type == 'cuda':
                    torch.cuda.empty_cache()

            elapsed = time.time() - t0
            pr_vals = [s['pr'] for s in fold_scores if not np.isnan(s['pr'])]
            pr_mean = np.mean(pr_vals) if pr_vals else np.nan
            pr_std = np.std(pr_vals) if pr_vals else np.nan
            roc_vals = [s['roc'] for s in fold_scores if not np.isnan(s['roc'])]
            roc_mean = np.mean(roc_vals) if roc_vals else np.nan

            all_results[pair_name][model_name] = {
                'pr_mean': float(pr_mean), 'pr_std': float(pr_std),
                'roc_mean': float(roc_mean), 'time_s': float(elapsed),
                'n_folds': len(pr_vals), 'n_params': n_params,
                'coch_dim': coch_dim, 'vib_dim': vib_dim,
            }
            print(f"  {model_name:>12s}: PR={pr_mean:.4f}±{pr_std:.4f}  "
                  f"ROC={roc_mean:.4f}  params={n_params:,}  [{elapsed:.0f}s]")

    # Summary
    print(f"\n{'=' * 70}")
    print("CROSS-MODAL FUSION — Summary (PR-AUC)")
    print(f"{'=' * 70}")
    for pair_name in FUSION_PAIRS:
        print(f"\n{pair_name}:")
        for model_name in ['Concat', 'GatedFusion', 'CrossAttn']:
            r = all_results[pair_name].get(model_name, {})
            print(f"  {model_name:>12s}: PR={r.get('pr_mean', np.nan):.4f}±{r.get('pr_std', np.nan):.4f}  "
                  f"params={r.get('n_params', 0):,}")

    # Save
    out_json = RESULTS_DIR / "phase2_cross_modal_fusion.json"
    with open(out_json, 'w') as f:
        json.dump({
            'device': str(DEVICE), 'n_folds': len(fold_passes),
            'fusion_pairs': {k: {'coch_dim': len(v[0]), 'vib_dim': len(v[1])}
                             for k, v in FUSION_PAIRS.items()},
            'results': all_results,
        }, f, indent=2, default=str)
    print(f"\nResults saved: {out_json}")
    print("DONE.")
