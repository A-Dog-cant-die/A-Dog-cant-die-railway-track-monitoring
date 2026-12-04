"""
关键实验：时间泛化（事件级）下的提取器/轴消融 —— 谁把 LOPO 的优势带到了全新事件？

背景（把 E8b 和 E8c 串成因果链）：
  E8b 已证明：ch_energy 的 raw 第一是增益伪影（除噪后 #1→#4），spectral_shape 才是对增益
  不敏感、专门刻画轨道状态的提取器；z 轴稳健、x 轴是纵向速度/载荷增益污染。
  E8c 已证明：LOPO 0.9290 大幅受益于"同一物理捣固位置跨趟车复现"（位置记忆），
  事件级时间泛化（2014 训→2015 测，2 个全新事件）掉到 PR≈0.49。

  本脚本检验的核心假设：**对增益不敏感的提取器（spectral_shape / z 轴）在事件级泛化上
  掉得更少，因为它们不靠位置/增益记忆，靠的是真正的轨道状态信号**。若成立，则
  "稳健提取器 → 事件级泛化"这条因果链闭合，是全文最强的机制证据。

  同时检验噪音模块的**终极价值**：noise_normalize 在 LOPO 上不涨（E8），但它是否
  在跨年/跨事件迁移（EOV 变化最大的场景）上真正起效？这才是自校准模块应该发力的地方。

协议：与 eval_temporal_generalization.py 完全一致（train=2014→test=2015，XGBoost 同参，
  StandardScaler 拟合训练趟车，seed=42）。

实验（每个子集跑 raw 和 norm 两版）：
  - 6 个提取器 solo + 3 个单轴 + All-846d = 9 个子集 × 2 = 18 次 temporal eval（~25 min）

输出：results/temporal_ablation.json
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
from eval_temporal_generalization import temporal_eval, build_labels
from eval_noise_ablation import extractor_cols, axis_cols

WS = Path('d:/RAILWAY/workspace/region5')
RES = WS / 'experiments/results'
EXTRACTORS = ['ch_energy', 'ch_envelope', 'spectral_shape', 'band_energy', 'modulation', 'inter_ch_corr']

if __name__ == '__main__':
    RES.mkdir(parents=True, exist_ok=True)
    feat_df = pd.read_parquet(WS / 'data_processed/features_region5_cochlear_v3.parquet')
    labels_df = pd.read_csv(WS / 'data_processed/labels_strict60_region5.csv')
    cols = cochlear_cols(feat_df)
    all_idx, y = build_labels(feat_df, labels_df)
    pass_arr = feat_df['pass_id'].values[all_idx]
    print(f"特征 {len(cols)}d | 正 {int(y.sum())} 负 {int((y==0).sum())}", flush=True)

    # 子集
    subsets = {}
    for ext in EXTRACTORS:
        subsets[f'solo_{ext}'] = extractor_cols(cols, ext)
    for ax in ['x', 'y', 'z']:
        subsets[f'axis_{ax}'] = axis_cols(cols, ax)
    subsets['All-846d'] = cols

    # LOPO raw 参考（不重算）
    # noise_ablation.json 的 note 字段含中文，可能被写成 GBK（Windows 默认），用 replace 兜底
    raw_bytes = (RES / 'noise_ablation.json').read_bytes()
    try:
        na = json.loads(raw_bytes.decode('utf-8'))
    except UnicodeDecodeError:
        na = json.loads(raw_bytes.decode('gbk', errors='replace'))
    ref_raw = {k: na[k]['raw_pr'] for k in na if k in subsets}

    # 一次除噪，后续子集都从 norm_df 取
    t0 = time.time()
    norm_df = noise_normalize(feat_df, cols, verbose=False)
    print(f"[除噪完成 {time.time()-t0:.0f}s]", flush=True)

    out_path = RES / 'temporal_ablation.json'
    results = {}
    if out_path.exists():
        results = json.loads(out_path.read_text(encoding='utf-8'))

    for name, ecols in subsets.items():
        if name in results:
            print(f"[跳过] {name} 已有", flush=True)
            continue
        t0 = time.time()
        a_raw = temporal_eval(feat_df, ecols, all_idx, y, pass_arr, 2014, 2015)
        a_norm = temporal_eval(norm_df, ecols, all_idx, y, pass_arr, 2014, 2015)
        lopo = ref_raw.get(name)
        results[name] = {
            'dim': len(ecols),
            'lopo_raw_pr': lopo,
            'temporal_raw_pr': round(a_raw['PR_AUC'], 4),
            'temporal_norm_pr': round(a_norm['PR_AUC'], 4),
            'norm_delta': round(a_norm['PR_AUC'] - a_raw['PR_AUC'], 4),
            'retention_raw': round(a_raw['PR_AUC'] / lopo, 3) if lopo else None,
            'retention_norm': round(a_norm['PR_AUC'] / lopo, 3) if lopo else None,
        }
        print(f"[{name:<16s}] {len(ecols):>3d}d  LOPO={lopo}  "
              f"temp_raw={a_raw['PR_AUC']:.4f}  temp_norm={a_norm['PR_AUC']:.4f}  "
              f"normΔ={a_norm['PR_AUC']-a_raw['PR_AUC']:+.4f}  [{time.time()-t0:.0f}s]", flush=True)
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    # ── 排名（核心输出）──
    print(f"\n{'='*72}\n时间泛化消融（train 2014 → test 2015，事件级）\n{'='*72}")
    print(f"{'子集':<16s} {'LOPO':>7s} {'temp_raw':>9s} {'temp_norm':>9s} {'normΔ':>7s} {'留存raw':>7s}")
    order = sorted(results, key=lambda k: results[k].get('lopo_raw_pr') or 0, reverse=True)
    for k in order:
        v = results[k]
        print(f"  {k:<14s} {v['lopo_raw_pr']:>7.4f} {v['temporal_raw_pr']:>9.4f} "
              f"{v['temporal_norm_pr']:>9.4f} {v['norm_delta']:>+7.4f} {v['retention_raw']:>7.3f}")

    # 关键对比：spectral_shape vs ch_energy；z vs x
    print("\n--- 关键对比 ---")
    for a, b in [('solo_spectral_shape', 'solo_ch_energy'), ('axis_z', 'axis_x')]:
        if a in results and b in results:
            ra, rb = results[a], results[b]
            print(f"  {a} vs {b}: temp_raw {ra['temporal_raw_pr']} vs {rb['temporal_raw_pr']} "
                  f"→ {'✅ spectral_shape/z 更稳健' if ra['temporal_raw_pr'] > rb['temporal_raw_pr'] else '❌ 反直觉'}")
    print(f"\n保存: {out_path.name}", flush=True)
