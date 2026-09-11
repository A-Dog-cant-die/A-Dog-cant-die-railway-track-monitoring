"""
关键实验（EOV 鲁棒性证明）：除噪后，消融排名是否稳定？

问题（RIGOR_REVIEW F2）：原始耳蜗特征 97.5% 方差是 pass/位置增益（速度/载荷），
所以"ch_envelope 主导""modulation 最弱""z 轴 > x > y"这些排名，可能是不同特征/轴
对速度-载荷敏感度的差异，而非对捣固信号的敏感度——即"发现"可能是增益伪影。

除噪实验（E8）已证明"删掉 97.5% 增益 → 检测 PR 几乎不变"，但这还不够：必须直接
证明**相对排名**在除噪后仍成立。本脚本对同一批特征子集，分别用 raw 与
noise_normalize 后的特征跑冻结协议 LOPO，比较排名是否翻转。

协议（冻结，与 eval_noise_module.py 完全一致）：
  25-fold LOPO + 全负样本 + XGBoost(n=300/depth=6/lr=0.1) + 逐折 StandardScaler，无 PCA。

实验：
  - 6 个提取器 solo（ch_energy/ch_envelope/spectral_shape/band_energy/modulation/inter_ch_corr）
  - 3 个单轴（x/y/z）
  - All-846 引用（读 noise_module_eval.json，不重算，省 ~35 min）

输出：results/noise_ablation.json（含 raw/norm 两套 PR + 排名 + 是否翻转）
"""
import sys, os, time, warnings, json
warnings.filterwarnings('ignore')
os.environ['PYTHONIOENCODING'] = 'utf-8'
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path('d:/RAILWAY/workspace/region5/src')))
from noise_module import noise_normalize, cochlear_cols
from eval_noise_module import build_labels, lopo_eval

WS = Path('d:/RAILWAY/workspace/region5')
RES = WS / 'experiments/results'
CONFIGS = ['coch_low', 'coch_mid', 'coch_wide']
EXTRACTORS = ['ch_energy', 'ch_envelope', 'spectral_shape', 'band_energy', 'modulation', 'inter_ch_corr']

def extractor_cols(cols, ext):
    return [c for c in cols if any(c.startswith(cfg + '_' + ext) for cfg in CONFIGS)]

def axis_cols(cols, axis):
    out = []
    for c in cols:
        for cfg in CONFIGS:
            if c.startswith(cfg + '_'):
                rem = c[len(cfg) + 1:]
                for ext in EXTRACTORS:
                    pfx = ext + '_'
                    if rem.startswith(pfx):
                        if rem[len(pfx):].split('_')[0] == axis:
                            out.append(c)
                break
    return out

if __name__ == '__main__':
    RES.mkdir(parents=True, exist_ok=True)
    feat_df = pd.read_parquet(WS / 'data_processed/features_region5_cochlear_v3.parquet')
    labels_df = pd.read_csv(WS / 'data_processed/labels_strict60_region5.csv')
    cols = cochlear_cols(feat_df)
    all_idx, y = build_labels(feat_df, labels_df)
    pass_arr = feat_df['pass_id'].values[all_idx]
    print(f"特征 {len(cols)}d | 正 {int(y.sum())} 负 {int((y==0).sum())}", flush=True)

    # 一次除噪，后续所有子集都从这个 norm_df 取
    t0 = time.time()
    norm_df = noise_normalize(feat_df, cols, verbose=True)
    print(f"[除噪完成 {time.time()-t0:.0f}s]", flush=True)

    experiments = {}
    for ext in EXTRACTORS:
        experiments[f'solo_{ext}'] = extractor_cols(cols, ext)
    for ax in ['x', 'y', 'z']:
        experiments[f'axis_{ax}'] = axis_cols(cols, ax)

    out_path = RES / 'noise_ablation.json'
    results = {}
    if out_path.exists():
        results = json.loads(out_path.read_text(encoding='utf-8'))

    for name, ecols in experiments.items():
        if name in results:
            print(f"[跳过] {name} 已有", flush=True)
            continue
        t0 = time.time()
        raw = lopo_eval(feat_df, ecols, all_idx, y, pass_arr)
        norm = lopo_eval(norm_df, ecols, all_idx, y, pass_arr)
        results[name] = {
            'dim': len(ecols),
            'raw_pr': raw['pr_mean'], 'norm_pr': norm['pr_mean'],
            'raw_folds': raw['pr_folds'], 'norm_folds': norm['pr_folds'],
        }
        print(f"[{name:<16s}] {len(ecols):>3d}d  raw={raw['pr_mean']:.4f}  norm={norm['pr_mean']:.4f}  "
              f"Δ={norm['pr_mean']-raw['pr_mean']:+.4f}  [{time.time()-t0:.0f}s]", flush=True)
        with open(out_path, 'w') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    # 引用 All-846（不重算）
    ne = json.loads((RES / 'noise_module_eval.json').read_text(encoding='utf-8'))
    results['AllCochlear-846d'] = {
        'dim': 846,
        'raw_pr': ne['5']['raw']['pr_mean'], 'norm_pr': ne['5']['norm']['pr_mean'],
        'raw_folds': ne['5']['raw']['pr_folds'], 'norm_folds': ne['5']['norm']['pr_folds'],
        'note': '引自 noise_module_eval.json R5',
    }

    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # ── 排名比较（核心输出）──
    print(f"\n{'='*70}\n排名稳定性（raw vs 除噪）\n{'='*70}")
    def rank(scores, key, reverse=True):
        return sorted(scores.items(), key=lambda kv: kv[1][key], reverse=reverse)
    solo = {k: v for k, v in results.items() if k.startswith('solo_')}
    axis = {k: v for k, v in results.items() if k.startswith('axis_')}
    print("\n--- 提取器 solo 排名 ---")
    print(f"{'提取器':<16s} {'raw':>8s} {'norm':>8s}  raw名次→norm名次")
    raw_rank = {k: i for i, (k, v) in enumerate(rank(solo, 'raw_pr'))}
    norm_rank = {k: i for i, (k, v) in enumerate(rank(solo, 'norm_pr'))}
    for k in sorted(solo, key=lambda k: raw_rank[k]):
        flip = ' ⚠️' if abs(raw_rank[k] - norm_rank[k]) > 1 else ''
        print(f"  {k[5:]:<14s} {solo[k]['raw_pr']:>8.4f} {solo[k]['norm_pr']:>8.4f}  #{raw_rank[k]+1}→#{norm_rank[k]+1}{flip}")
    print("\n--- 单轴排名 ---")
    raw_rank = {k: i for i, (k, v) in enumerate(rank(axis, 'raw_pr'))}
    norm_rank = {k: i for i, (k, v) in enumerate(rank(axis, 'norm_pr'))}
    for k in sorted(axis, key=lambda k: raw_rank[k]):
        flip = ' ⚠️' if abs(raw_rank[k] - norm_rank[k]) > 1 else ''
        print(f"  {k[5:]:<14s} {axis[k]['raw_pr']:>8.4f} {axis[k]['norm_pr']:>8.4f}  #{raw_rank[k]+1}→#{norm_rank[k]+1}{flip}")
    print(f"\n保存: {out_path.name}", flush=True)
