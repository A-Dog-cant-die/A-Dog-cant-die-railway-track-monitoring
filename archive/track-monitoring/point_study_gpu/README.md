# Point Replacement Study ¡ª GPU Package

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
- Success criterion: BYOL+Fusion worst-fold ¡Ý 1.0000 OR mean diff ¡Ý +0.05 (p<0.05)

## Package Contents
- scripts/: expB5 BYOL + point_step2 driver + method_evaluator
- data/: Benchmark features (1,365 windows) + labels (strict90)
- pretrain/: 5,704 windows from 195 passes
- Total: 3 MB

## Key Architecture
- Encoder: 1D-CNN (60->64->128->256) -> Dense(512)->Dense(128) -> L2-norm
- BYOL: online + target encoder/projector (EMA 0.99), predictor
- Fusion: 128d embedding + 30 z-axis energy features
- Downstream: RF(500) with GroupKFold inner CV
- LOPO-safe: per-fold pretrain on train_passes ONLY
