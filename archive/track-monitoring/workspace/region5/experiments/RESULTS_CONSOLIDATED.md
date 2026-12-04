# Region 5 捣固检测 — 结果汇总（整理存档）

> 整理日期 2026-08-13。协议一律为 LOPO + XGBoost(n=300, depth=6, lr=0.1, scale_pos_weight)，除特别注明外。
> 数据集：112888 窗口，pos=30449，neg=82439（真实阴性占比 27%，基线 PR 约 0.27）。

---

## 1. 主对比：耳蜗 vs 时频方法（同一协议，25-fold）

来源 `complete_tf_cwt_comparison.json`。这是核心结论表。

| 特征集 | 维度 | PR-AUC | ROC-AUC |
|---|---|---|---|
| CWT-Morlet | 252 | 0.8818 | 0.8597 |
| STFT-mel | 192 | 0.9115 | 0.9028 |
| MFCC | 165 | 0.8837 | 0.8664 |
| DWT | 63 | 0.8683 | 0.8489 |
| STFT+MFCC+DWT | 420 | 0.9130 | 0.9019 |
| STFT+MFCC+DWT+CWT | 672 | 0.9268 | 0.9218 |
| **Cochlear-846d** | 846 | **0.9290** | 0.9195 |
| Cochlear+TF | 1266 | 0.9364 | 0.9272 |
| Cochlear+TF+CWT | 1518 | 0.9361 | 0.9356 |
| CWT-x-only | 84 | 0.7800 | 0.7556 |
| CWT-y-only | 84 | 0.7384 | 0.7029 |
| CWT-z-only | 84 | 0.8652 | 0.8499 |

**结论**：耳蜗单独(0.9290) > 所有单一时频方法，≈ 全时频堆叠(0.9268)；叠加时频只 +0.7%。z 轴(垂向)信号最强，y 轴最弱。

---

## 2. 全负样本基线（50-fold，XGBoost 为主）

来源 `phase1a_full_negatives.json`（true_baseline_pr=0.2697）。

| 特征集 | 维度 | kNN | LR | SVM | XGBoost | RF |
|---|---|---|---|---|---|---|
| Energy-30d | 30 | 0.659 | 0.576 | 0.580 | 0.681 | 0.699 |
| Statistical-24d | 24 | 0.693 | 0.575 | 0.578 | 0.745 | 0.729 |
| Energy+Stat-54d | 54 | 0.694 | 0.567 | 0.578 | 0.743 | 0.710 |
| ch_energy-144d | 144 | 0.868 | 0.809 | 0.827 | 0.913 | 0.900 |
| ch_envelope-432d | 432 | 0.884 | 0.764 | 0.449 | **0.928** | 0.916 |
| coch_wide-390d | 390 | 0.874 | 0.749 | 0.441 | — | — |
| **AllCochlear-846d** | 846 | 0.885 | 0.761 | 0.431 | **0.926** | 0.918 |

**结论**：耳蜗相比传统能量/统计特征有 **+18~24 个 PR 点**的绝对提升；SVM 在耳蜗高维上崩了(0.43)，说明是 XGBoost/RF 的树结构在起作用。

---

## 3. 特征组件消融

来源 `ablation_features.json`（注意：此协议 AllCochlear-846d=0.9075，略低于主表 0.9290，属旧协议，只看相对排序）。

**单组件（solo）**：

| 组件 | 维度 | PR |
|---|---|---|
| ch_envelope | 432 | **0.9158** |
| band_energy | 108 | 0.9081 |
| spectral_shape | 63 | 0.9040 |
| ch_energy | 144 | 0.8902 |
| inter_ch_corr | 72 | 0.8398 |
| modulation | 27 | 0.7843 |

**删除单个组件（remove，越低说明该组件越重要）**：

| 删除 | 剩余 PR |
|---|---|
| remove ch_envelope | **0.8917**（下降最多 → 最重要）|
| remove ch_energy | 0.9151 |
| remove spectral_shape | 0.9075 |
| remove band_energy | 0.9044 |
| remove modulation | 0.9130 |
| remove inter_ch_corr | 0.9097 |

**结论**：ch_envelope（包络）是绝对主导组件；modulation（调制，27d）最弱，几乎可删。

---

## 4. 通道/频段配置

来源 `ablation_features.json`。

| 配置 | 维度 | PR |
|---|---|---|
| coch_low (8ch/5-150Hz) | 174 | 0.8624 |
| coch_mid (16ch/10-300Hz) | 282 | 0.8759 |
| coch_wide (24ch/20-800Hz) | 390 | **0.9115** |

通道数扫掠（coch_wide + ch_envelope）：4ch 0.8446 → 8ch 0.8620 → 12ch 0.8896 → 16ch 0.9058。带宽越宽越好，未见拐点。

---

## 5. DL 基线（同一协议，⚠️ 部分完成）

来源 `dl_baselines_same_protocol.json`。**XGBoost 完成，MLP/CNN 未跑完被终止。**

| 特征集 | 编码器 | PR-AUC | 状态 |
|---|---|---|---|
| Cochlear-846d | XGBoost | **0.9253±0.1126** | ✅ 完成 |
| Cochlear-846d | MLP | — | ❌ 被杀 |
| Cochlear-846d | CNN | — | ❌ 被杀 |
| Energy+Stat-54d | 全部 | — | ❌ 被杀 |

（XGBoost 0.9253 与主表 0.9290 一致，属采样随机差异，协议对齐确认无误。）

---

## 6. 噪音模块诊断（第一性原理）⚠️ 核心新发现

来源 `noise_module_diagnostic.json`（诊断完成；PR 对比未跑完被终止）。

乘法噪音模型：E_band = |粗糙度|² × |速度传递|² × |传感器增益|² = 信号 × pass增益 × 位置增益。

| 方差解释 | 归一化前 | 归一化后 |
|---|---|---|
| pass 增益 | **97.5%** | 48.4% |
| 位置增益 | **83.6%** | 43.7% |

特征类型拆分：675 能量类(log+双向中位数抛光) / 162 尺度不变类(双向居中) / 9 other。

**结论（用户第一性原理判断被数据证实）**：原始耳蜗特征 **97.5% 方差是 pass 增益（速度/载荷/轮对），83.6% 是位置增益（传感器/道床）**，轨道状态信号几乎被淹没。标量双向中位数抛光把 pass 增益压到 48.4%。**残余 48.4% 说明 pass 增益不是标量**，而是频率相关（速度改变整个频谱形状），且可能含 pass×位置交互（速度沿线路变化）——这是下一步要做的"逐频段 pass 归一化"。

**未完成**：raw vs 除噪 的 XGBoost PR-AUC 对比（`noise_module_eval.py`），及 `analyze_noise_profile.py` 的 SNR 特征排名（"识别每个区域噪音"的具体刻画）。

---

## 7. 跨模态融合（不同协议，仅供参考）

来源 `fusion_local.json`（10-fold + PCA 32d，数值整体偏低不可与主表直接比较）。

| 融合对 | Concat | Gated | CrossAttn |
|---|---|---|---|
| Env+Vib | 0.7373 | 0.7456 | 0.7316 |
| Coch+Vib | 0.7293 | 0.7417 | **0.7558** |
| Env+Energy | 0.7371 | 0.7360 | 0.7133 |

---

## 8. 待办 / 中断清单

- [ ] 噪音模块 raw vs 除噪 PR 对比（只差最后一步，`noise_module_eval.py`）
- [ ] `analyze_noise_profile.py` — 逐区域 SNR 排名，刻画 R5/R8 各自噪音
- [ ] 噪音模块升级：标量 pass 中位数 → 逐频段 pass 谱归一化（针对残余 48.4%）
- [ ] DL 基线 MLP/CNN 补跑（需 GPU/AutoDL）
- [ ] Raw signal DL（Raw1DCNN/ResNet/Transformer，需 GPU/AutoDL）
