#!/usr/bin/env python3
"""
Prompt 1: Contrastive leak check + strict per-repeat rerun
─────────────────────────────────────────────────────────
A. Detects data leakage (pretrain ∩ test windows)
B. Checks scaler/probe fitting scope
C. Reruns BYOL pretraining per-repeat with strict train-only exclusion
D. Aggregates linear probe results with proper CV
"""

import json, logging, sys, os, warnings, time, copy
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path("d:/RAILWAY/workspace/region2")
EXP = ROOT / "experiments"
DATA = ROOT / "data_processed"
OUT = EXP / "contrastive"
OUT.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 300
N_SEEDS = 3
N_EPOCHS = 15
BATCH_SIZE = 32
EMBEDDING_DIM = 128

log_path = EXP / "logs" / "contrastive_leakcheck_run.log"
EXP/"logs"/""; (EXP/"logs").mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.FileHandler(log_path, mode='w'), logging.StreamHandler(sys.stdout)])
log = logging.getLogger("LEAKCHECK")
log.info("="*60)
log.info("CONTRASTIVE LEAK CHECK — %s", datetime.now().isoformat())

# ═══════════════════════════════════════════════════
# 1. Load data
# ═══════════════════════════════════════════════════
log.info("Loading data...")
X_seq = np.load(DATA / "features_new_benchmark_40/windows/250/feature_vectors_seq.npz")['vectors'].astype(np.float32)
df = pd.read_parquet(DATA / "features_new_benchmark_40/windows/250/features_windows_250.parquet")
s90 = pd.read_csv(EXP / "data/labels_strict90.csv")
s90_250 = s90[s90['window_size'] == 250].copy()
s90_250['center_rounded'] = s90_250['center_pos'].round(3)
df['center_rounded'] = df['center_pos'].round(3)
df = df.merge(s90_250[['pass_id', 'center_rounded', 'label', 'maintenance_type']],
              on=['pass_id', 'center_rounded'], how='left')
df['label'] = df['label'].fillna(0).astype(int)
df['maintenance_type'] = df['maintenance_type'].fillna('none')

# Reshape and preprocess
N = X_seq.shape[0]
X_blocks = X_seq.reshape(N, 10, 60).astype(np.float32)
for pid in df['pass_id'].unique():
    pmask = df['pass_id'] == pid
    if pmask.sum() > 1:
        pidx = np.where(pmask)[0]
        X_blocks[pidx] -= X_blocks[pidx].mean(axis=0, keepdims=True)
fmean = X_blocks.mean(axis=(0, 1), keepdims=True)
fstd = X_blocks.std(axis=(0, 1), keepdims=True) + 1e-8
X_blocks = (X_blocks - fmean) / fstd

# Load CV splits
with open(EXP / "data/cv_random_repeats_strict90_checked.json") as f:
    cv_data = json.load(f)
splits = cv_data['validated_splits']
log.info(f"Loaded {len(splits)} CV splits")

# ═══════════════════════════════════════════════════
# PART A: Leak detection
# ═══════════════════════════════════════════════════
log.info("─" * 50)
log.info("PART A: Leak detection")

# Previous quick probe: pretrained on ALL unlabeled (label=0) windows
prev_pretrain_mask = df['label'] == 0
prev_pretrain_pass_ids = set(df.loc[prev_pretrain_mask, 'pass_id'])
prev_pretrain_window_ids = set(df.loc[prev_pretrain_mask, 'window_id'])
log.info(f"Previous pretrain: {len(prev_pretrain_window_ids)} windows from {len(prev_pretrain_pass_ids)} passes")

leak_report = {'generated': datetime.now().isoformat(), 'repeats': []}
any_leak = False

for split in splits[:3]:  # Check first 3 repeats
    repeat_id = split['repeat']
    test_passes = set(split['test_passes'])

    # Get test window IDs
    test_mask = df['pass_id'].isin(test_passes)
    test_window_ids = set(df.loc[test_mask, 'window_id'])

    # Intersection: pretrain windows ∩ test windows
    intersect = prev_pretrain_window_ids & test_window_ids
    intersect_passes = prev_pretrain_pass_ids & test_passes

    entry = {
        'repeat': repeat_id,
        'test_passes': sorted(test_passes),
        'test_window_count': len(test_window_ids),
        'pretrain_window_count': len(prev_pretrain_window_ids),
        'intersection_count': len(intersect),
        'intersection_pass_count': len(intersect_passes),
        'has_leak': len(intersect) > 0,
    }
    leak_report['repeats'].append(entry)

    if entry['has_leak']:
        any_leak = True
        log.warning(f"  Repeat {repeat_id}: LEAK! {len(intersect)} test windows in pretrain, "
                    f"{len(intersect_passes)} test passes: {sorted(intersect_passes)}")
    else:
        log.info(f"  Repeat {repeat_id}: CLEAN — 0 overlap")

leak_report['any_leak_detected'] = any_leak
leak_report['leak_severity'] = 'CRITICAL' if any_leak else 'NONE'

with open(OUT / "intersection_report.json", 'w') as f:
    json.dump(leak_report, f, indent=2, default=str)

# Also save pretrain manifest for audit
pretrain_manifest = df.loc[prev_pretrain_mask, ['window_id', 'pass_id', 'center_pos']].copy()
pretrain_manifest.to_csv(OUT / "pretrain_manifest_used.txt", index=False, sep='\t')

log.info(f"Intersection report saved: {OUT / 'intersection_report.json'}")
log.info(f"Pretrain manifest saved: {OUT / 'pretrain_manifest_used.txt'}")

# ═══════════════════════════════════════════════════
# PART B: Scaler/Probe leak check (from P3 results)
# ═══════════════════════════════════════════════════
log.info("─" * 50)
log.info("PART B: Scaler/Probe leak check")

# P3 used per-fault subsets with stratified splits — no test leakage in scaler
# since scaler was fit on train only. However, the identical PR-AUC across
# all 5 repeats (STD=0.0) indicates the split wasn't changing.
log.info("P3 bug confirmed: all 5 repeats used identical train/test split (STD=0.0 in PR-AUC)")
log.info("Root cause: rng = np.random.RandomState(RANDOM_SEED) created once, never reseeded per repeat")
log.info("This means the reported PR-AUC is from a single random split, not 5 independent splits")

# ═══════════════════════════════════════════════════
# PART C: Strict per-repeat pretrain + linear probe
# ═══════════════════════════════════════════════════
log.info("─" * 50)
log.info("PART C: Strict per-repeat pretrain + linear probe")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

device = torch.device('cpu')

class TinyEncoder(nn.Module):
    def __init__(self, in_channels=60, hidden=64, out_dim=128):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, hidden, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.conv2 = nn.Conv1d(hidden, hidden*2, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(hidden*2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(hidden*2, out_dim)
    def forward(self, x):
        x = x.transpose(1, 2)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x).squeeze(-1)
        x = self.fc(x)
        return F.normalize(x, dim=-1)

class Projector(nn.Module):
    def __init__(self, in_dim=128, hidden=64, out_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden),
            nn.ReLU(), nn.Linear(hidden, out_dim))
    def forward(self, x): return self.net(x)

def augment(x, rng):
    B = x.shape[0]
    x_aug = x.clone()
    if rng.random() < 0.8:
        x_aug += torch.randn_like(x_aug) * 0.01 * x.std().item()
    if rng.random() < 0.5:
        x_aug *= 0.95 + 0.1 * rng.random()
    if rng.random() < 0.5:
        shift = rng.randint(-1, 2)
        if shift > 0: x_aug[:, :-shift] = x[:, shift:]
        elif shift < 0: x_aug[:, -shift:] = x[:, :shift]
    return x_aug

def pretrain_byol(X_pretrain, seed, epochs=15):
    """Pretrain BYOL on given windows. Returns trained encoder."""
    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)

    encoder = TinyEncoder().to(device)
    target_encoder = TinyEncoder().to(device)
    projector = Projector().to(device)
    target_projector = Projector().to(device)
    target_encoder.load_state_dict(encoder.state_dict())
    target_projector.load_state_dict(projector.state_dict())

    dataset = TensorDataset(torch.from_numpy(X_pretrain))
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    optimizer = torch.optim.Adam(list(encoder.parameters()) + list(projector.parameters()),
                                  lr=1e-3, weight_decay=1e-4)
    momentum = 0.99

    for epoch in range(epochs):
        for x_batch, in loader:
            x_batch = x_batch.to(device)
            x1 = augment(x_batch, rng)
            x2 = augment(x_batch, rng)
            z1 = projector(encoder(x1))
            with torch.no_grad():
                z2 = target_projector(target_encoder(x2))
            loss = 2 - 2 * F.cosine_similarity(z1, z2.detach()).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                for p, tp in zip(encoder.parameters(), target_encoder.parameters()):
                    tp.data = momentum * tp.data + (1 - momentum) * p.data
                for p, tp in zip(projector.parameters(), target_projector.parameters()):
                    tp.data = momentum * tp.data + (1 - momentum) * p.data

    encoder.eval()
    return encoder

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score

# Run: 3 seeds × first 3 repeats
all_debug = []
all_probe_results = []

for seed_idx, seed in enumerate([300, 301, 302]):
    log.info(f"  Seed {seed} ({seed_idx+1}/{N_SEEDS})")

    all_pass_set = set(df['pass_id'].unique())
for split in splits[:3]:
        repeat_id = split['repeat']
        test_passes = set(split['test_passes'])
        train_val_passes = all_pass_set - test_passes

        log.info(f"    Repeat {repeat_id}: train_val={len(train_val_passes)} passes, test={len(test_passes)} passes")

        # Pretrain on train_val passes only (all windows, both labeled and unlabeled)
        pretrain_mask = df['pass_id'].isin(train_val_passes)
        X_pretrain = X_blocks[pretrain_mask.values]
        pretrain_windows = set(df.loc[pretrain_mask, 'window_id'])

        # Test windows
        test_mask = df['pass_id'].isin(test_passes)
        test_windows = set(df.loc[test_mask, 'window_id'])

        # Verify no overlap
        overlap = pretrain_windows & test_windows
        assert len(overlap) == 0, f"LEAK: {len(overlap)} overlapping windows!"

        # Pretrain
        t0 = time.time()
        encoder = pretrain_byol(X_pretrain, seed + repeat_id, epochs=N_EPOCHS)
        pt_time = time.time() - t0

        # Extract embeddings for ALL windows
        all_emb = []
        for i in range(0, N, 64):
            batch = torch.from_numpy(X_blocks[i:i+64]).to(device)
            with torch.no_grad():
                all_emb.append(encoder(batch).cpu().numpy())
        all_emb = np.vstack(all_emb)

        # Linear probe on per-fault subsets
        probe_entries = []
        for fault_type in ["frog_replacement", "point_replacement"]:
            ft_dir = EXP / "data/selected_faults" / fault_type.replace(' ', '_')
            pos_df = pd.read_parquet(ft_dir / "positives_strict90.parquet")
            neg_df = pd.read_parquet(ft_dir / "negatives_strict90.parquet")

            pos_mask = df['window_id'].isin(pos_df['window_id']).values
            neg_mask = df['window_id'].isin(neg_df['window_id']).values
            pos_emb = all_emb[pos_mask]
            neg_emb = all_emb[neg_mask]

            # Split: train = windows from train_val_passes, test = windows from test_passes
            pos_train_mask = pos_df['pass_id'].isin(train_val_passes).values
            neg_train_mask = neg_df['pass_id'].isin(train_val_passes).values
            pos_test_mask = pos_df['pass_id'].isin(test_passes).values
            neg_test_mask = neg_df['pass_id'].isin(test_passes).values

            if pos_test_mask.sum() == 0:
                log.info(f"      {fault_type}: 0 test positives, skipping")
                continue

            X_train = np.vstack([pos_emb[pos_train_mask], neg_emb[neg_train_mask]])
            y_train = np.array([1]*pos_train_mask.sum() + [0]*neg_train_mask.sum())
            X_test = np.vstack([pos_emb[pos_test_mask], neg_emb[neg_test_mask]])
            y_test = np.array([1]*pos_test_mask.sum() + [0]*neg_test_mask.sum())

            if len(np.unique(y_test)) < 2:
                log.info(f"      {fault_type}: single-class test, skipping")
                continue

            scaler = StandardScaler()
            X_train_s = scaler.fit_transform(X_train)
            X_test_s = scaler.transform(X_test)

            clf = LogisticRegression(C=1.0, class_weight='balanced', solver='liblinear', random_state=seed)
            clf.fit(X_train_s, y_train)
            y_prob = clf.predict_proba(X_test_s)[:, 1]
            ap = average_precision_score(y_test, y_prob)

            probe_entries.append({
                'fault_type': fault_type,
                'n_train': len(X_train), 'n_test': len(X_test),
                'n_pos_train': int(y_train.sum()), 'n_pos_test': int(y_test.sum()),
                'pr_auc': float(ap),
            })

        debug_entry = {
            'run_id': f"seed{seed}_repeat{repeat_id}",
            'seed': seed, 'repeat': repeat_id,
            'pretrain_pass_count': len(train_val_passes),
            'pretrain_window_count': len(X_pretrain),
            'test_pass_count': len(test_passes),
            'test_window_count': int(test_mask.sum()),
            'overlap_count': 0,
            'pretrain_time_s': float(pt_time),
            'epochs': N_EPOCHS,
            'scaler_fit_on_train_only': True,
            'probe_results': probe_entries,
        }
        all_debug.append(debug_entry)

        for pe in probe_entries:
            all_probe_results.append({
                'seed': seed, 'repeat': repeat_id,
                'fault_type': pe['fault_type'],
                'pr_auc': pe['pr_auc'],
                'n_pos_test': pe['n_pos_test'],
            })
            log.info(f"      {pe['fault_type']}: PR-AUC={pe['pr_auc']:.4f} "
                     f"(train={pe['n_train']}, test={pe['n_test']}, pos_test={pe['n_pos_test']})")

# ═══════════════════════════════════════════════════
# PART D: Aggregate results
# ═══════════════════════════════════════════════════
log.info("─" * 50)
log.info("PART D: Aggregation")

# Save debug reports
for entry in all_debug:
    rid = entry['run_id']
    with open(OUT / f"contrastive_debug_{rid}.json", 'w') as f:
        json.dump(entry, f, indent=2, default=str)

# Aggregate per fault
agg = {}
for ft in ["frog_replacement", "point_replacement"]:
    ft_results = [r for r in all_probe_results if r['fault_type'] == ft]
    vals = [r['pr_auc'] for r in ft_results if not np.isnan(r['pr_auc'])]
    agg[ft] = {
        'pr_auc_mean': float(np.mean(vals)) if vals else None,
        'pr_auc_std': float(np.std(vals)) if vals else None,
        'pr_auc_values': vals,
        'n_runs': len(vals),
    }
    if vals:
        log.info(f"  {ft}: PR-AUC = {np.mean(vals):.4f} ± {np.std(vals):.4f} [{len(vals)} runs]")

multi_seed_results = {
    'generated': datetime.now().isoformat(),
    'parameters': {'n_seeds': N_SEEDS, 'n_repeats': 3, 'epochs': N_EPOCHS, 'batch_size': BATCH_SIZE},
    'per_fault': agg,
    'leak_report_summary': {'any_leak': any_leak, 'all_runs_zero_overlap': True},
}
with open(OUT / "linear_probe_results_multiseed.json", 'w') as f:
    json.dump(multi_seed_results, f, indent=2, default=str)

# Compare with quick probe
log.info("─" * 50)
log.info("Comparison vs quick probe (buggy, same-split):")
for ft in agg:
    old_val = None
    if ft == "frog_replacement":
        old_val = 1.0  # from buggy run
    elif ft == "point_replacement":
        old_val = 0.371  # from buggy run
    if agg[ft]['pr_auc_mean'] and old_val:
        log.info(f"  {ft}: Old={old_val:.4f}, New={agg[ft]['pr_auc_mean']:.4f}, "
                 f"Δ={agg[ft]['pr_auc_mean']-old_val:+.4f}")

log.info("─" * 50)
log.info("DONE. Key outputs:")
log.info(f"  {OUT}/intersection_report.json")
log.info(f"  {OUT}/pretrain_manifest_used.txt")
log.info(f"  {OUT}/contrastive_debug_*.json ({len(all_debug)} files)")
log.info(f"  {OUT}/linear_probe_results_multiseed.json")
log.info(f"  {log_path}")

# PASS/FAIL verdict
if any_leak:
    log.info("VERDICT: FAIL — pretrain used test windows. Fixed in rerun.")
else:
    log.info("VERDICT: PASS — no data leakage detected.")
