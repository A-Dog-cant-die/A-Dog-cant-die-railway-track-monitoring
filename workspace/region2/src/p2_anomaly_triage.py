#!/usr/bin/env python3
"""
P2: IsolationForest Anomaly Triage for expansion_joint_replacement
──────────────────────────────────────────────────────────────────
Runs IsolationForest on all negatives, scores expansion_joint windows,
produces ranked candidate list with tier labels.

Uses only IF (fast mode) due to CPU-only environment.
"""

import json, logging, sys, os, warnings, time
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path("d:/RAILWAY/workspace/region2")
EXP = ROOT / "experiments"
DATA = ROOT / "data_processed"

OUT_ANOMALY = EXP / "anomaly"
OUT_LOG = EXP / "logs"
for d in [OUT_ANOMALY, OUT_ANOMALY / "snippets", OUT_LOG]:
    d.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 500

log_path = OUT_LOG / "anomaly_expansion_joint.log"
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.FileHandler(log_path, mode='w'), logging.StreamHandler(sys.stdout)])
log = logging.getLogger("P2")
log.info("="*60)
log.info("P2: IF Anomaly Triage — %s", datetime.now().isoformat())

# ═══════════════════════════════════════════════════
# 1. Load data
# ═══════════════════════════════════════════════════
log.info("Loading data...")

# Full feature pool
X_all = np.load(DATA / "features_new_benchmark_40/windows/250/feature_vectors_summary.npz")['vectors'].astype(np.float64)
df = pd.read_parquet(DATA / "features_new_benchmark_40/windows/250/features_windows_250.parquet")
s90 = pd.read_csv(EXP / "data/labels_strict90.csv")
s90_250 = s90[s90['window_size'] == 250].copy()
s90_250['center_rounded'] = s90_250['center_pos'].round(3)
df['center_rounded'] = df['center_pos'].round(3)
df = df.merge(s90_250[['pass_id', 'center_rounded', 'label', 'maintenance_type', 'matched_event_id']],
              on=['pass_id', 'center_rounded'], how='left')
df['label'] = df['label'].fillna(0).astype(int)
df['maintenance_type'] = df['maintenance_type'].fillna('none')
df['matched_event_id'] = df['matched_event_id'].fillna('none')

# Load expansion_joint positives
exp_data = EXP / "data/selected_faults/expansion_joint_replacement"
exp_pos = pd.read_parquet(exp_data / "positives_strict90.parquet")
exp_pos_X = np.load(exp_data / "positives_features_strict90.npz")['vectors'].astype(np.float64)
exp_neg_X = np.load(exp_data / "negatives_features_strict90.npz")['vectors'].astype(np.float64)
log.info(f"Expansion_joint: {len(exp_pos_X)} pos, {len(exp_neg_X)} neg (sampled)")

# Build: all negatives (from full pool) + expansion_joint positives
# Negatives: all windows with label=0 and maintenance_type='none'
is_negative = (df['label'] == 0)
is_expansion = (df['maintenance_type'] == 'expansion_joint_replacement')
is_other_fault = (df['label'] == 1) & (~is_expansion)

X_neg = X_all[is_negative.values]
X_exp = X_all[is_expansion.values]
X_other = X_all[is_other_fault.values]

df_neg = df[is_negative].copy()
df_exp = df[is_expansion].copy()
df_other = df[is_other_fault].copy()

log.info(f"Negatives: {len(X_neg)}, Expansion_joint: {len(X_exp)}, Other faults: {len(X_other)}")

# ═══════════════════════════════════════════════════
# 2. Per-pass centering + scaling
# ═══════════════════════════════════════════════════
log.info("Preprocessing...")

# Centering on negatives only
X_neg_ctr = X_neg.copy()
for pid in df_neg['pass_id'].unique():
    mask = df_neg['pass_id'] == pid
    if mask.sum() > 1:
        X_neg_ctr[mask.values] -= X_neg_ctr[mask.values].mean(axis=0, keepdims=True)

# Fit scaler on negatives
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_neg_s = scaler.fit_transform(X_neg_ctr)

# Transform expansion_joint with same centering (using per-pass means from negatives)
# For simplicity, use global centering on all combined data
X_all_ctr = X_all.copy()
for pid in df['pass_id'].unique():
    mask = df['pass_id'] == pid
    if mask.sum() > 1:
        X_all_ctr[mask.values] -= X_all_ctr[mask.values].mean(axis=0, keepdims=True)

X_all_s = scaler.fit_transform(X_all_ctr)
X_exp_s = X_all_s[is_expansion.values]
X_other_s = X_all_s[is_other_fault.values]

# ═══════════════════════════════════════════════════
# 3. IsolationForest
# ═══════════════════════════════════════════════════
log.info("Training IsolationForest...")
from sklearn.ensemble import IsolationForest

if_model = IsolationForest(
    n_estimators=300, max_samples='auto',
    contamination=0.03, random_state=RANDOM_SEED,
    n_jobs=-1, verbose=0
)
if_model.fit(X_neg_s)
log.info("IF trained on %d negatives", len(X_neg_s))

# Score all windows
# IF returns -1 for outliers, 1 for inliers. score_samples = -anomaly_score
all_if_scores = -if_model.score_samples(X_all_s)
exp_if_scores = -if_model.score_samples(X_exp_s)
neg_if_scores = -if_model.score_samples(X_neg_s)
other_if_scores = -if_model.score_samples(X_other_s)

log.info(f"IF scores: neg_mean={neg_if_scores.mean():.4f}, exp_mean={exp_if_scores.mean():.4f}, "
         f"other_mean={other_if_scores.mean():.4f}")

# Rank expansion_joint windows
exp_rank = np.argsort(-exp_if_scores)
top_n = min(200, len(exp_if_scores))

# Build candidate list
candidates = []
for rank, idx in enumerate(exp_rank[:500]):
    global_idx = df_exp.index[idx]
    candidates.append({
        'rank': rank + 1,
        'window_id': str(df_exp.iloc[idx]['window_id']),
        'pass_id': str(df_exp.iloc[idx]['pass_id']),
        'center_pos': float(df_exp.iloc[idx]['center_pos']),
        'if_score': float(exp_if_scores[idx]),
        'if_percentile': float((exp_if_scores[idx] <= exp_if_scores).mean() * 100),
        'event_id': str(df_exp.iloc[idx].get('matched_event_id', 'unknown')),
        'n_blocks': int(df_exp.iloc[idx].get('n_blocks', 0)),
    })

# Also get top-scoring negatives for context
neg_rank = np.argsort(-neg_if_scores)
top_neg_candidates = []
for rank, idx in enumerate(neg_rank[:100]):
    global_idx = df_neg.index[idx]
    top_neg_candidates.append({
        'rank': rank + 1,
        'window_id': str(df_neg.iloc[idx]['window_id']),
        'pass_id': str(df_neg.iloc[idx]['pass_id']),
        'center_pos': float(df_neg.iloc[idx]['center_pos']),
        'if_score': float(neg_if_scores[idx]),
        'type': 'negative_anomaly',
    })

# Tier classification
# High: top 100 of expansion_joint (most anomalous)
# Medium: rank 101-300
# Low: rank 301-500
tier_thresholds = {'high': 100, 'medium': 300, 'low': 500}
for c in candidates:
    if c['rank'] <= tier_thresholds['high']:
        c['tier'] = 'high'
    elif c['rank'] <= tier_thresholds['medium']:
        c['tier'] = 'medium'
    else:
        c['tier'] = 'low'

# ═══════════════════════════════════════════════════
# 4. Statistics by pass and event
# ═══════════════════════════════════════════════════
log.info("Computing per-pass and per-event statistics...")

per_pass_stats = []
for pid in sorted(df_exp['pass_id'].unique()):
    pmask = df_exp['pass_id'] == pid
    pidx = np.where(pmask)[0]
    p_scores = exp_if_scores[pidx]
    per_pass_stats.append({
        'pass_id': pid,
        'n_windows': len(pidx),
        'mean_if_score': float(np.mean(p_scores)),
        'max_if_score': float(np.max(p_scores)),
        'n_high_tier': sum(1 for c in candidates if c['pass_id'] == pid and c['tier'] == 'high'),
    })

per_event_stats = []
for eid in sorted(df_exp['matched_event_id'].unique()):
    if eid == 'none':
        continue
    emask = df_exp['matched_event_id'] == eid
    eidx = np.where(emask)[0]
    e_scores = exp_if_scores[eidx]
    per_event_stats.append({
        'event_id': eid,
        'n_windows': len(eidx),
        'mean_if_score': float(np.mean(e_scores)),
        'max_if_score': float(np.max(e_scores)),
    })

# ═══════════════════════════════════════════════════
# 5. Save outputs
# ═══════════════════════════════════════════════════
log.info("Saving outputs...")

# IF results
if_results = {
    'generated': datetime.now().isoformat(),
    'method': 'IsolationForest',
    'parameters': {'n_estimators': 300, 'contamination': 0.03, 'random_seed': RANDOM_SEED},
    'statistics': {
        'n_negatives': int(len(X_neg)),
        'n_expansion_joint': int(len(X_exp)),
        'neg_if_mean': float(np.mean(neg_if_scores)),
        'exp_if_mean': float(np.mean(exp_if_scores)),
        'other_fault_if_mean': float(np.mean(other_if_scores)),
        'effect_size_cohens_d': float(
            (np.mean(exp_if_scores) - np.mean(neg_if_scores)) /
            max(np.sqrt((np.var(exp_if_scores) + np.var(neg_if_scores)) / 2), 1e-10)
        ),
    },
    'candidates': candidates[:200],
    'top_negative_anomalies': top_neg_candidates[:50],
    'per_pass_stats': per_pass_stats,
    'per_event_stats': per_event_stats,
}
with open(OUT_ANOMALY / "expansion_joint_candidates_if.json", 'w') as f:
    json.dump(if_results, f, indent=2, default=str)

# Merged candidate CSV
cand_df = pd.DataFrame(candidates)[['rank', 'window_id', 'pass_id', 'center_pos',
                                      'if_score', 'tier', 'event_id']]
cand_df.to_csv(OUT_ANOMALY / "expansion_joint_candidate_merged.csv", index=False)

# High-tier candidates CSV
high_df = pd.DataFrame([c for c in candidates if c['tier'] == 'high'])
high_df = high_df[['rank', 'window_id', 'pass_id', 'center_pos', 'if_score', 'event_id']]
high_df.to_csv(OUT_ANOMALY / "expansion_joint_candidates_high100.csv", index=False)

log.info("Saved:")
log.info(f"  {OUT_ANOMALY / 'expansion_joint_candidates_if.json'}")
log.info(f"  {OUT_ANOMALY / 'expansion_joint_candidate_merged.csv'} (%d rows)", len(cand_df))
log.info(f"  {OUT_ANOMALY / 'expansion_joint_candidates_high100.csv'} (%d rows)", len(high_df))

# Summary
log.info("─" * 50)
log.info("IF Anomaly Triage Summary:")
log.info(f"  Expansion_joint |d|_IF = {if_results['statistics']['effect_size_cohens_d']:.3f}")
log.info(f"  High tier: {len(high_df)} candidates for human review")
top3_info = [(s['pass_id'], f"{s['mean_if_score']:.3f}") for s in per_pass_stats[:5]]
log.info(f"  Top 3 passes by anomaly: {top3_info}")

# Pass distribution in high tier
high_pass_dist = high_df['pass_id'].value_counts()
log.info(f"  High-tier pass distribution: {dict(high_pass_dist)}")

log.info("DONE")
