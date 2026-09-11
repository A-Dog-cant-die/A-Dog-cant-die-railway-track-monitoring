#!/bin/bash
set -e
cd "$(dirname "$0")"
mkdir -p outputs/logs

echo "=== Point Replacement Study ¡ª GPU Execution ==="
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
