#!/usr/bin/env python3
"""Package full BYOL experiment for GPU deployment — with 200-pass pretrain pool."""
import zipfile, os, shutil
from pathlib import Path

PKG = Path('d:/RAILWAY/byol_gpu_package')
if PKG.exists():
    shutil.rmtree(PKG)
PKG.mkdir(parents=True, exist_ok=True)
for sub in ['data', 'pretrain', 'src']:
    (PKG / sub).mkdir(exist_ok=True)

ROOT = Path('d:/RAILWAY/workspace/region2')

copies = [
    # Main script
    ('src/expB5_byol_fusion_lopo.py', 'expB5_byol_fusion_lopo.py'),
    ('src/generate_pretrain_features.py', 'generate_pretrain_features.py'),
    # Benchmark data (for downstream evaluation)
    ('data_processed/features_new_benchmark_40/windows/250/feature_vectors_seq.npz', 'data/feature_vectors_seq.npz'),
    ('data_processed/features_new_benchmark_40/windows/250/features_windows_250.parquet', 'data/features_windows_250.parquet'),
    # Pretrain pool (200 passes, 5,704 windows)
    ('data_processed/pretrain_features/feature_vectors_pretrain.npz', 'pretrain/feature_vectors_pretrain.npz'),
    ('data_processed/pretrain_features/features_pretrain.parquet', 'pretrain/features_pretrain.parquet'),
    # Labels
    ('experiments/data/labels_strict90.csv', 'data/labels_strict90.csv'),
]

sizes = []
for src, dst in copies:
    dst_path = PKG / dst
    shutil.copy2(ROOT / src, dst_path)
    sz = dst_path.stat().st_size / 1024 / 1024
    sizes.append((dst, sz))
    print(f'  {src} -> {dst} ({sz:.1f} MB)')

total = sum(s[1] for s in sizes)
print(f'\nTotal: {total:.1f} MB')

# Run script
with open(PKG / 'run.sh', 'w') as f:
    f.write('''#!/bin/bash
set -e
echo "=== BYOL Fusion LOPO (200-pass pretrain pool) ==="
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
pip install torch numpy pandas scikit-learn matplotlib pyarrow -q

echo "=== Quick mode (all faults, 30 epochs) ==="
python expB5_byol_fusion_lopo.py --fault all --quick --epochs 30 --batch_size 256 2>&1 | tee logs/quick.log

echo "=== Full mode (expansion_joint, 100 epochs, 5 folds) ==="
python expB5_byol_fusion_lopo.py --fault expansion_joint_replacement --full --epochs 100 --batch_size 256 2>&1 | tee logs/full.log

echo "=== Done ==="
''')

with open(PKG / 'README.md', 'w') as f:
    f.write(f'''# BYOL Embedding Fusion — GPU Package (Full Data)

## Data Scale
- Pretrain pool: 5,704 windows from 195 passes (13 MB)
- Downstream benchmark: 1,365 windows from 38 passes
- Labels: strict90, 3 fault types

## Quick Start
```bash
mkdir -p logs
# Quick test (1 fault, 30 epochs, ~5 min on GPU)
python expB5_byol_fusion_lopo.py --fault frog_replacement --quick --epochs 30 --batch_size 256

# Full run (all 3 faults, 30 epochs, ~20 min on GPU)
python expB5_byol_fusion_lopo.py --fault all --quick --epochs 30 --batch_size 256

# Production run (expansion_joint, 100 epochs, 5 evaluable folds, ~40 min)
python expB5_byol_fusion_lopo.py --fault expansion_joint_replacement --full --epochs 100 --batch_size 256
```

## Architecture
- Encoder: 1D-CNN (60→64→128→256) → Dense(512)→Dense(128)
- BYOL pretraining on 195-pass pool (LOPO-safe per-fold)
- Fusion: 128d embedding + 30 z-axis energy features
- Downstream: RF(500) with GroupKFold inner CV

## Package Size
- Total: {total:.0f} MB
- Pretrain pool: {sum(s[1] for s in sizes if 'pretrain' in s[0]):.1f} MB
- Benchmark data: {sum(s[1] for s in sizes if 'feature_vectors_seq' in s[0] or 'features_windows' in s[0]):.1f} MB
''')

# Zip
zip_path = Path('d:/RAILWAY/byol_gpu_package.zip')
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
    for root, dirs, files in os.walk(PKG):
        for fn in files:
            fp = Path(root) / fn
            zf.write(fp, fp.relative_to(PKG))

print(f'\nPackage: {zip_path} ({zip_path.stat().st_size/1024/1024:.1f} MB)')
