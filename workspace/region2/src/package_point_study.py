#!/usr/bin/env python3
"""Package point_replacement study for GPU deployment."""
import zipfile, os, shutil
from pathlib import Path

PKG = Path('d:/RAILWAY/point_study_gpu')
if PKG.exists():
    shutil.rmtree(PKG)
PKG.mkdir(parents=True)
for sub in ['data', 'pretrain', 'scripts', 'outputs']:
    (PKG / sub).mkdir(exist_ok=True)

ROOT = Path('d:/RAILWAY/workspace/region2')

copies = [
    # Core scripts
    ('src/expB5_byol_fusion_lopo.py', 'expB5_byol_fusion_lopo.py'),
    ('src/point_step2_byol_lopo.py', 'point_step2_byol_lopo.py'),
    ('src/method_evaluator.py', 'method_evaluator.py'),
    # Data
    ('data_processed/features_new_benchmark_40/windows/250/feature_vectors_seq.npz', 'data/feature_vectors_seq.npz'),
    ('data_processed/features_new_benchmark_40/windows/250/feature_vectors_summary.npz', 'data/feature_vectors_summary.npz'),
    ('data_processed/features_new_benchmark_40/windows/250/features_windows_250.parquet', 'data/features_windows_250.parquet'),
    ('data_processed/labels_strict90.csv', 'data/labels_strict90.csv'),
    # Pretrain pool
    ('data_processed/pretrain_features/feature_vectors_pretrain.npz', 'pretrain/feature_vectors_pretrain.npz'),
    ('data_processed/pretrain_features/features_pretrain.parquet', 'pretrain/features_pretrain.parquet'),
]

total_mb = 0
for src, dst in copies:
    dst_path = PKG / dst
    shutil.copy2(ROOT / src, dst_path)
    sz = dst_path.stat().st_size / 1024 / 1024
    total_mb += sz
    print(f'  {src} -> {dst} ({sz:.1f} MB)')

print(f'\nTotal: {total_mb:.1f} MB')

# Run script
with open(PKG / 'run_point_study.sh', 'w') as f:
    f.write('''#!/bin/bash
set -e
cd "$(dirname "$0")"
mkdir -p outputs/logs

echo "=== Point Replacement Study — GPU Execution ==="
echo "Date: $(date)"
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"

# Install deps if needed
pip install pandas numpy scikit-learn matplotlib pyarrow -q 2>/dev/null || true

echo ""
echo "=== STEP 2: BYOL+Fusion LOPO (point_replacement) ==="
echo "Quick mode: 30 epochs, 3 evaluable folds, ~20-40 min on GPU"
python point_step2_byol_lopo.py --quick --gpu --epochs 30 --batch_size 128 2>&1 | tee outputs/logs/step2_quick.log

echo ""
echo "=== Alternative: Run expB5 directly ==="
echo "python expB5_byol_fusion_lopo.py --fault point_replacement --quick --epochs 30 --batch_size 128"

echo ""
echo "=== Done ==="
echo "Outputs: outputs/"
ls -la outputs/ 2>/dev/null || echo "(output directory)"
''')

# README
with open(PKG / 'README.md', 'w') as f:
    f.write(f'''# Point Replacement Study — GPU Package

## Quick Run (30 epochs, ~20-40 min)
```bash
bash run_point_study.sh
```

## Manual Run
```bash
# Step 2 only (BYOL+Fusion LOPO)
python point_step2_byol_lopo.py --quick --gpu --epochs 30 --batch_size 128

# Or use expB5 directly
python expB5_byol_fusion_lopo.py --fault point_replacement --quick --epochs 30 --batch_size 128

# Full mode (100 epochs, ~2 hours)
python point_step2_byol_lopo.py --full --gpu --epochs 100 --batch_size 128

# Step 3 only (diagnostics, no GPU needed)
python point_step2_byol_lopo.py --step3-only
```

## Expected Results
- 3 evaluable LOPO folds: 20150507_1, 20150522_1, 20150611_1
- Baseline BL600d-RF: mean PR-AUC=0.9833, worst=0.9500 (20150611_1)
- Success criterion: BYOL+Fusion worst-fold ≥ 1.0000 OR mean diff ≥ +0.05 (p<0.05)

## Package Contents
- scripts/: expB5 BYOL + point_step2 driver + method_evaluator
- data/: Benchmark features (1,365 windows) + labels (strict90)
- pretrain/: 5,704 windows from 195 passes
- Total: {total_mb:.0f} MB

## Key Architecture
- Encoder: 1D-CNN (60->64->128->256) -> Dense(512)->Dense(128) -> L2-norm
- BYOL: online + target encoder/projector (EMA 0.99), predictor
- Fusion: 128d embedding + 30 z-axis energy features
- Downstream: RF(500) with GroupKFold inner CV
- LOPO-safe: per-fold pretrain on train_passes ONLY
''')

# Zip
zip_path = Path('d:/RAILWAY/point_study_gpu.zip')
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
    for root, dirs, files in os.walk(PKG):
        for fn in files:
            fp = Path(root) / fn
            zf.write(fp, fp.relative_to(PKG))

print(f'\nPackage: {zip_path} ({zip_path.stat().st_size/1024/1024:.1f} MB)')
