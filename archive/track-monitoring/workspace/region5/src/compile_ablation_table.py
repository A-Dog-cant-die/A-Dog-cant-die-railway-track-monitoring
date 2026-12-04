"""
Compile the complete ablation/comparison table for the paper.

Reads all result JSONs and produces a single publication-ready table:
  - Traditional features (Energy, Statistical, Energy+Stat)
  - Time-frequency (STFT, MFCC, DWT, STFT+MFCC+DWT)
  - CWT (Morlet)
  - Deep learning (MLP, CNN on handcrafted features)
  - Cochlear (846d + key variants)

All with XGBoost LOPO where possible; DL reported separately (different protocol).
"""
import sys, os, json, warnings
from pathlib import Path

warnings.filterwarnings('ignore')
os.environ['PYTHONIOENCODING'] = 'utf-8'
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

R = Path("d:/RAILWAY/workspace/region5/experiments/results")

def load(name):
    p = R / name
    if p.exists():
        return json.loads(p.read_text(encoding='utf-8'))
    return None

# ── Load result files ──
tf = load("tf_vs_cochlear.json")                      # 25-fold XGBoost, full negatives
cwt = load("complete_tf_cwt_comparison.json")         # 25-fold XGBoost, full negatives
full = load("phase1a_full_negatives.json")            # 50-fold, all classifiers
dl = load("dl_baselines_cpu.json")                    # 15-fold, neg sub 30000

print("=" * 80)
print("REGION 5 — COMPLETE METHOD COMPARISON (tamping detection)")
print("=" * 80)

# ── Table 1: Fair 25-fold XGBoost comparison ──
print("\n[TABLE 1] 25-fold LOPO, XGBoost, full negative set")
print("-" * 80)
print(f"{'Method':<28} {'Dim':>5} {'PR-AUC':>10} {'ROC-AUC':>10}")
print("-" * 80)

rows = []

def add_row(method, dim, pr, roc, source):
    rows.append((method, dim, pr, roc, source))

# From tf_vs_cochlear.json (25-fold XGBoost)
if tf:
    r = tf['results']
    for name in ['Cochlear-846d', 'z_ch_envelope-144d', 'STFT-mel-192d', 'MFCC-165d',
                 'DWT-63d', 'STFT+MFCC+DWT-420d', 'Energy+Stat-54d']:
        if name in r:
            add_row(name, r[name]['dim'], r[name]['pr_mean'], r[name]['roc_mean'], 'tf')

# From cwt comparison (25-fold XGBoost, same protocol)
if cwt:
    r = cwt['results']
    for name in ['CWT-Morlet', 'STFT+MFCC+DWT+CWT', 'Cochlear+TF', 'Cochlear+TF+CWT']:
        if name in r and r[name].get('pr_mean'):
            add_row(name, r[name]['dim'], r[name]['pr_mean'], r[name]['roc_mean'], 'cwt')

# Sort by PR descending
rows.sort(key=lambda x: -(x[2] or 0))

for method, dim, pr, roc, src in rows:
    tag = {'tf': '', 'cwt': ' [CWT]'}.get(src, '')
    print(f"  {method:<26s} {dim:>5d} {pr:>10.4f} {roc:>10.4f}{tag}")

# ── Table 2: 50-fold full negatives (traditional + cochlear) ──
print("\n[TABLE 2] 50-fold LOPO, full negative set, XGBoost")
print("-" * 80)
if full:
    r = full['results']
    print(f"{'Method':<28} {'Dim':>5} {'PR-AUC':>10} {'ROC-AUC':>10}")
    print("-" * 80)
    full_rows = []
    for name in ['Energy-30d', 'Statistical-24d', 'Energy+Stat-54d', 'AllCochlear-846d',
                 'ch_envelope-432d', 'ch_energy-144d', 'coch_wide-390d']:
        if name in r:
            xgb = r[name]['classifiers'].get('XGBoost', {})
            full_rows.append((name, r[name]['n_features'], xgb.get('pr_mean'), xgb.get('roc_mean')))
    full_rows.sort(key=lambda x: -(x[2] or 0))
    for name, dim, pr, roc in full_rows:
        print(f"  {name:<26s} {dim:>5d} {pr:>10.4f} {roc:>10.4f}")

# ── Table 3: DL baselines (separate protocol) ──
print("\n[TABLE 3] DL classifiers on handcrafted features (15-fold, neg-sub 30000)")
print("-" * 80)
if dl:
    r = dl['results']
    print(f"{'Method':<28} {'PR-AUC':>10} {'ROC-AUC':>10} {'Folds':>6}")
    print("-" * 80)
    for fs in r:
        for enc in r[fs]:
            m = r[fs][enc]
            print(f"  {fs+' + '+enc:<26s} {m['pr_mean']:>10.4f} {m['roc_mean']:>10.4f} {m['n_folds']:>6d}")
else:
    print("  (not yet available)")

# ── Key takeaways ──
print("\n" + "=" * 80)
print("KEY COMPARISONS")
print("=" * 80)

if tf:
    r = tf['results']
    coch_pr = r['Cochlear-846d']['pr_mean']
    print(f"\nCochlear-846d vs baselines (25-fold XGBoost):")
    for name in ['Energy+Stat-54d', 'STFT-mel-192d', 'MFCC-165d', 'DWT-63d', 'STFT+MFCC+DWT-420d']:
        if name in r:
            d = coch_pr - r[name]['pr_mean']
            print(f"  vs {name:<24s}: Δ = {d:+.4f} ({d/coch_pr*100:+.1f}%)")

if cwt:
    r = cwt['results']
    if 'CWT-Morlet' in r and r['CWT-Morlet'].get('pr_mean'):
        cwt_pr = r['CWT-Morlet']['pr_mean']
        if tf:
            coch_pr = tf['results']['Cochlear-846d']['pr_mean']
            print(f"  vs CWT-Morlet: Δ = {coch_pr - cwt_pr:+.4f} ({(coch_pr-cwt_pr)/coch_pr*100:+.1f}%)")
