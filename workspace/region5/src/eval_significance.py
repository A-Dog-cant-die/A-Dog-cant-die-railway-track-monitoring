"""
配对显著性检验（步骤 3）：判定"反直觉小 Δ"是否统计显著。

背景：论文里有一堆 Δ 在 0.01 量级、而折叠 PR 的 std 达 0.07-0.10 的结论
（例："去掉 ch_energy 反而 +0.0086"、"除噪后 PR 提升"），必须做配对检验才能写进论文。

方法（三种，都基于"同一折叠、同一随机种子的配对 PR 列表"）：
  1. 配对 bootstrap：对每折差值 d_i = b_i - a_i 有放回重采样，得到均值差分布 → 95% CI + p 值
  2. 置换检验（sign-flip）：H0 下每折差值的符号随机 → 空分布 → p 值
  3. Wilcoxon 符号秩检验（scipy，非参数）

输入：两个同长、同折叠顺序的 PR-AUC 列表（例如 raw 的 pr_folds vs norm 的 pr_folds）。
用法：`python eval_significance.py` 会读 noise_module_eval.json 自动比较 raw vs 除噪；
      也可作为库 import paired_bootstrap / wilcoxon_test 供其它脚本调用。
"""
import sys, os, json, warnings
warnings.filterwarnings('ignore')
os.environ['PYTHONIOENCODING'] = 'utf-8'
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

RES = Path('d:/RAILWAY/workspace/region5/experiments/results')

# ── 核心函数（可复用）─────────────────────────────────────────────

def paired_bootstrap(a, b, n_boot=10000, seed=42):
    """配对 bootstrap：比较两组同长、同折叠顺序的指标列表。
    a=基准, b=待检验。返回 mean_diff(b-a), 95% CI, 单侧 p(b>a)。"""
    a = np.asarray(a, float); b = np.asarray(b, float)
    assert a.shape == b.shape and a.ndim == 1 and len(a) > 0, "a/b 必须同长非空一维数组"
    d = b - a                          # 每折差值
    n = len(d)
    rng = np.random.RandomState(seed)
    boot = rng.choice(d, size=(n_boot, n), replace=True).mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p_one = float((boot <= 0).mean())          # 单侧：mean_diff <= 0 的比例
    p_two = float(min((boot <= 0).mean(), (boot >= 0).mean()) * 2)  # 双侧
    return {
        'mean_diff': float(d.mean()),
        'se': float(d.std(ddof=1) / np.sqrt(n)),
        'ci95': [float(lo), float(hi)],
        'p_boot_one': p_one,
        'p_boot_two': p_two,
        'n_folds': n,
    }

def permutation_test(a, b, n_perm=10000, seed=42):
    """配对符号置换检验：H0 下每折差值符号随机。返回双侧 p 值。"""
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = b - a
    obs = d.mean()
    rng = np.random.RandomState(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = (signs * d).mean(axis=1)
    p = float((np.abs(null) >= np.abs(obs)).mean())
    return {'obs_diff': float(obs), 'p_perm': p}

def wilcoxon_test(a, b):
    """Wilcoxon 符号秩检验（非参数，不假设正态）。"""
    a = np.asarray(a, float); b = np.asarray(b, float)
    if np.allclose(a, b):
        return {'p_wilcoxon': 1.0, 'stat': 0.0}
    stat, p = wilcoxon(b, a, zero_method='wilcox')
    return {'p_wilcoxon': float(p), 'stat': float(stat)}

def run_comparison(name, a, b, alpha=0.05):
    """对一个配对比较跑三种检验并打印结论。"""
    boot = paired_bootstrap(a, b)
    perm = permutation_test(a, b)
    wil = wilcoxon_test(a, b)
    sig = boot['p_boot_one'] < alpha and perm['p_perm'] < alpha
    print(f"\n{'='*66}\n【{name}】 n={boot['n_folds']} 折")
    print(f"  mean Δ = {boot['mean_diff']:+.5f}  (SE={boot['se']:.5f})  95% CI=[{boot['ci95'][0]:+.5f}, {boot['ci95'][1]:+.5f}]")
    print(f"  配对bootstrap: p(单侧)={boot['p_boot_one']:.4f}  p(双侧)={boot['p_boot_two']:.4f}")
    print(f"  符号置换:      p={perm['p_perm']:.4f}")
    print(f"  Wilcoxon:      p={wil['p_wilcoxon']:.4f}")
    verdict = '✅ 显著' if sig else '❌ 不显著（Δ 在噪声范围内）'
    print(f"  → 结论: {verdict}  (α={alpha})", flush=True)
    return {'name': name, **boot, **perm, **wil, 'significant': sig}

# ── 主流程：读 noise_module_eval.json 比较 raw vs 除噪 ──────────────

def main():
    path = RES / 'noise_module_eval.json'
    if not path.exists():
        print(f"[等待] {path.name} 还不存在——除噪实验还在跑。跑完后再运行本脚本。", flush=True)
        return
    data = json.loads(path.read_text(encoding='utf-8'))
    print(f"加载 {path.name}：region 集合 = {list(data.keys())}", flush=True)
    out = {}
    for r, m in data.items():
        if 'raw' not in m or 'norm' not in m:
            print(f"[跳过] R{r}: 缺少 raw/norm", flush=True)
            continue
        a = m['raw'].get('pr_folds'); b = m['norm'].get('pr_folds')
        if a is None or b is None:
            print(f"[跳过] R{r}: 缺少 pr_folds（旧格式）", flush=True)
            continue
        out[r] = run_comparison(f"R{r} 除噪 vs 原特征 (PR-AUC)", a, b)
    # 保存
    out_path = RES / 'significance_noise_module.json'
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\n保存: {out_path.name}", flush=True)

if __name__ == '__main__':
    main()
