# Region 5 实验日志（权威版）

> 本文件是**唯一权威**的实验记录。每个实验：脚本 / 协议 / 输入输出 / 结果 / 状态 / 复现命令。
> 目的：防止重复劳动（无用功）。**跑之前先查这里，看是否已经跑过。**
> 最后更新：2026-08-16

---

## 0. 冻结协议（所有"同协议"实验共用）

```
数据合并: cochlear ∩ tf ∩ cwt 按 _key=(pass_id, center_pos.round(1)) 内连接
标签:     strict60 = 维护日期 ±60 天 + 空间走廊重叠(±75m 容差)，maintenance_type 含 "tamping"（⚠️ "60" 是**天**不是米，源 `repro_pipeline_region5.py` TIME_WINDOW_DAYS=60）
负样本:   3:1 子采样 = 不触发（82439 < 91347）→ 全负，患病率 27%
折叠:     25-fold LOPO，取正例最多的 25 趟车（每趟 ≥5 正），每折 holdout 一趟
预处理:   逐折 StandardScaler，无 PCA
模型:     XGBoost(n_estimators=300, max_depth=6, lr=0.1, scale_pos_weight=平衡)
指标:     PR-AUC（主）+ ROC-AUC
随机:     seed=42
```

**基准脚本**：`src/eval_cwt_compare.py`。任何新对比实验必须复用此协议。

---

## 1. 数据准备（已固化，勿重跑）

| # | 实验 | 脚本 | 输出 | 状态 |
|---|---|---|---|---|
| D1 | 耳蜗特征提取 v3 | `src/extract_cochlear_v3.py` | `data_processed/features_region5_cochlear_v3.parquet` (856MB, 846d) | ✅ 完成 |
| D2 | 时频特征(STFT/MFCC/DWT) | `src/baseline_timefreq_fast.py` | `data_processed/features_tf_fast.parquet` (379MB) | ✅ 完成 |
| D3 | CWT 特征(Morlet) | `src/extract_cwt_fast.py` | `data_processed/features_cwt.parquet` | ✅ 完成 |
| D4 | ICEEMDAN 分解 | `src/iceemdan_features.py` | `data_processed/features_iceemdan.parquet` (440MB, 443d) | ✅ 完成（**结论=死胡同，见 §6**）|

> 原始 `.npy` 信号路径硬编码在 extract 脚本内，特征 parquet 是最终产物，**直接读 parquet 即可，不需要重提取**。

---

## 2. 主对比实验（核心结果，已冻结）

### E1 — 耳蜗 vs 时频 12 特征集对比

- **脚本**：`src/eval_cwt_compare.py`
- **结果文件**：`results/complete_tf_cwt_comparison.json`
- **状态**：✅ 完成（25-fold，全负样本）

| 特征集 | 维 | PR-AUC | ROC-AUC |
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
| CWT-x-only | 84 | 0.7800 | — |
| CWT-y-only | 84 | 0.7384 | — |
| CWT-z-only | 84 | 0.8652 | — |

**结论**：耳蜗单独 > 所有单一时频方法，≈ 全时频堆叠；叠加时频只 +0.7%。z 轴最强，y 最弱。

### E2 — 全负样本基线（5 分类器）

- **脚本**：`src/eval_full_negatives.py` → `results/phase1a_full_negatives.json`
- **状态**：✅ 完成（50-fold）

| 特征集 | kNN | LR | SVM | XGBoost | RF |
|---|---|---|---|---|---|
| Energy-30d | 0.659 | 0.576 | 0.580 | 0.681 | 0.699 |
| Statistical-24d | 0.693 | 0.575 | 0.578 | 0.745 | 0.729 |
| Energy+Stat-54d | 0.694 | 0.567 | 0.578 | 0.743 | 0.710 |
| ch_energy-144d | 0.868 | 0.809 | 0.827 | 0.913 | 0.900 |
| ch_envelope-432d | 0.884 | 0.764 | 0.449 | **0.928** | 0.916 |
| AllCochlear-846d | 0.885 | 0.761 | 0.431 | **0.926** | 0.918 |

**结论**：耳蜗比传统特征 +18~24 个 PR 点。SVM 在耳蜗高维崩（0.43）→ 树模型在起作用。

---

## 3. 消融实验

### E3 — 特征组件消融（solo + remove-one）

- **脚本**：`src/ablation_features.py` → `results/ablation_features.json`
- **状态**：✅ 完成（⚠️ 旧协议 AllCochlear=0.9075，只看**相对排序**）

| 组件 | solo PR | remove 后 PR（越低越重要）|
|---|---|---|
| ch_envelope | **0.9158** | 0.8917（降最多 → 最重要）|
| band_energy | 0.9081 | 0.9044 |
| spectral_shape | 0.9040 | 0.9075 |
| ch_energy | 0.8902 | 0.9151（去掉反而**升**）|
| inter_ch_corr | 0.8398 | 0.9097 |
| modulation | 0.7843 | 0.9130（最弱）|

**结论**：ch_envelope 主导，modulation 可删。"去掉 ch_energy 升 0.0086"是**小 Δ，未做检验**（见 §7 待办第 2 步）。
> ⚠️ **已被 E8b 推翻**：此排序来自旧协议（PCA+泄漏），不可信。冻结协议下 raw 第一是 **ch_energy**，且 ch_energy 是增益伪影（除噪后 #1→#4）；真正稳健的是 **spectral_shape**（除噪后 #4→#1）。结论以 E8b 为准。

### E4 — 滤波器组配置 + 通道数

- **脚本**：`src/ablation_and_robustness.py` + `src/ablation_channels_freq.py`
- **状态**：配置 ✅ 完成；通道数 ⏳ 只到 16ch（未到 24/32/48）

| 配置 | PR | 通道数扫掠(coch_wide+env) | PR |
|---|---|---|---|
| coch_low (8ch/5-150Hz) | 0.8624 | 4ch | 0.8446 |
| coch_mid (16ch/10-300Hz) | 0.8759 | 8ch | 0.8620 |
| coch_wide (24ch/20-800Hz) | **0.9115** | 12ch | 0.8896 |
| | | 16ch | 0.9058 |

### E5 — 单轴贡献

- **脚本**：`src/ablation_and_robustness.py`（Exp C）
- **状态**：✅ 完成
- **结果**：z 轴（垂向）主导，x 次之，y 最弱。z_ch_envelope-144d 曾报道 0.8926 > 846d 0.8870（**旧协议，未在全负样本协议复核**）。

### E6 — 故障类型特异性

- **状态**：✅ 完成（tamping 0.8893 vs surfacing 0.3726，2.39×）— **旧协议**
- **缺口**：turnout_switch 未测。

---

## 4. 噪音模块（当前主线）

### E7 — 噪音诊断（方差解释）

- **脚本**：`src/eval_noise_module.py`（诊断部分）
- **结果文件**：`results/noise_module_diagnostic.json`
- **状态**：✅ 完成
- **结果**：pass 增益 97.5%→48.4%，位置增益 83.6%→43.7%。特征拆分 675 能量类 + 162 尺度不变 + 9 other。

### E8 — 除噪 vs 原特征 PR 对比（决定性，已出结果）

- **脚本**：`src/eval_noise_module.py`；显著性 `src/eval_significance.py` → `results/significance_noise_module.json`
- **结果文件**：`results/noise_module_eval.json`
- **状态**：✅ 完成（25-fold LOPO，全负样本）
- **复现命令**：`D:/anaconda/envs/myenv/python.exe src/eval_noise_module.py`

| 区域 | Raw PR | 除噪 PR | Δ | p(boot/perm/Wilcoxon) | 判定 |
|---|---|---|---|---|---|
| R5 | 0.9252 | 0.9217 | **−0.0035** | 0.61 / 0.78 / 0.87 | ❌ 不显著 |
| R8 | 0.9225 | 0.9287 | **+0.0062** | 0.27 / 0.57 / 0.51 | ❌ 不显著 |

- **方差诊断（真实）**：R5 pass 增益 97.5%→48.4%、位置 83.6%→43.7%；R8 pass 97.2%→43.7%、位置 85.8%→37.4%。降幅巨大但**未转化为精度**。
- **结论（生死线判负）**：噪音模块**不能**显著提升区内检测。pass/位置增益虽占 97.5% 方差，但与捣固信号正交——XGBoost+逐折 StandardScaler 已能处理；捣固信号在**残差**里。
- **论文含义**：噪音模块定位从"提升精度"改为"**EOV 鲁棒性证明 + 诊断**"（见 RIGOR_REVIEW F2 的洗清）；下一步关键实验 = **在除噪特征上重跑 E1 排名 + E3 消融**，验证"耳蜗>时频/包络主导"是否稳健。

### E8b — 除噪消融排名（EOV 伪影分离，已出结果）

- **脚本**：`src/eval_noise_ablation.py` → `results/noise_ablation.json`
- **状态**：✅ 完成（raw vs noise_normalize，同冻结协议 25-fold LOPO + 全负）
- **目的**：直接验证"消融排名是否在删掉 97.5% 增益后仍成立"，把 F2 的指控精确到"哪些结论是伪影"。

| 提取器 | raw PR | 除噪 PR | Δ | 名次 |
|---|---|---|---|---|
| ch_energy | 0.9203 | 0.8678 | **−0.0525** | #1→#4 ⚠️ 增益伪影 |
| spectral_shape | 0.8796 | 0.8982 | **+0.0186** | #4→#1 ⚠️ 真稳健 |
| ch_envelope | 0.9121 | 0.8976 | −0.0145 | #2→#2 |
| band_energy | 0.9098 | 0.8860 | −0.0238 | #3→#3 |
| inter_ch_corr | 0.8571 | 0.7964 | −0.0607 | #5→#5 |
| modulation | 0.7908 | 0.7520 | −0.0388 | #6→#6 |

| 轴 | raw | 除噪 | Δ | 名次 |
|---|---|---|---|---|
| z（垂向） | 0.9117 | 0.9097 | **−0.0020** | #1→#1 ✅ 稳健 |
| x（纵向） | 0.9002 | 0.8629 | **−0.0373** | #2→#3 ⚠️ 增益污染 |
| y（横向） | 0.8790 | 0.8721 | −0.0069 | #3→#2 |

- **结论**：
  1. **z 轴主导稳健**（除噪后 #1 不变，−0.0020）；x 轴掉最多（−0.0373）= 纵向速度/载荷增益污染。
  2. **ch_energy raw 第一是增益伪影**（#1→#4）——推翻旧 E3"ch_envelope 主导"（旧 ablation 用 PCA+泄漏，排序不可信）。
  3. **spectral_shape 唯一越除噪越强**（+0.0186 登顶）= 真正对增益不敏感、刻画轨道状态的提取器。
- **论文落点**：EOV 证明的核心证据——"不是全部稳健，而是精确分离出哪些能信、哪些被速度骗了"。

### E8c — 时间泛化（train 2014 → test 2015，事件级泛化上界）

- **脚本**：`src/eval_temporal_generalization.py` → `results/temporal_generalization.json`
- **状态**：✅ 完成（1 train/test split + 2000 bootstrap CI；特征/模型/预处理同冻结协议，StandardScaler 拟合于训练趟车）
- **背景**：捣固正例只在 2014（8 事件 E017-E081）+ 2015（2 事件 E104/E143）；2016 无正例。故"2014 训→2015 测"检验的是**训练时从未见过的全新捣固事件**，而非 LOPO 的同趟车位置泛化。

| 方向 | PR-AUC | 95% CI | ROC-AUC | 测试正例 |
|---|---|---|---|---|
| A 正向 2014→2015 | **0.4943** | [0.486, 0.503] | 0.6809 | 14339（2 新事件）|
| B 反向 2015→2014 | **0.5718** | [0.564, 0.580] | 0.7075 | 16110（8 新事件）|
| C 引用 LOPO 25-fold | 0.9290 | — | — | 同趟车位置泛化 |

- **结论（重要、诚实）**：事件级时间泛化 **PR≈0.49–0.57**，远低于 LOPO 0.9290（≈ 0.30 基线之上 1.6–1.9×，vs LOPO 3.4×）。说明：
  1. **LOPO 0.9290 大幅受益于"同一物理捣固位置跨趟车复现"**（位置/事件记忆），不是纯缺陷检测能力。
  2. **真实部署上限 = 检测全新捣固事件 ≈ 0.5**（比 LOPO 诚实得多）。论文必须同时报告两者，并明确各自测的是什么：LOPO=已知缺陷位置的监测，temporal=全新维护事件的早期预警。
  3. 反向 B > 正向 A（0.57 > 0.49）：2 事件训练→8 事件测试反而更高，提示 2014 的 8 个事件信号更强/2015 的 2 个事件更难，事件数小（2 vs 8），结论需谨慎。
- **与噪音模块的呼应**：这直接印证了"位置增益 83.6%"的物理含义——模型在 LOPO 里学到的一部分是**位置本身**，删掉位置增益后 PR 不降（E8）正是因为 XGBoost 已经把位置当成了特征。真正的增益无关信号（E8b 的 spectral_shape）才是通向事件级泛化的钥匙。

### E9 — 逐区域噪音 profile（SNR 排名）— 未跑

- **脚本**：`src/analyze_noise_profile.py`（已写好，未运行）
- **目的**：noise(f)=健康位置跨趟车 std，signal(f)=捣固-健康均值差，SNR=signal/noise，输出逐区域特征排名。

---

## 5. 深度学习基线（⚠️ 大部分未完成）

### E10 — DL 同协议基线

- **脚本**：`src/baseline_dl_same_protocol.py` → `results/dl_baselines_same_protocol.json`
- **状态**：⚠️ 部分完成（被杀）。仅 Cochlear-846d XGBoost=0.9253 完成；MLP/CNN/Energy+Stat 未跑。
- **结论**：论文当前**不能引用**任何 DL claims（MLP/CNN 没跑出来）。

---

## 6. 死胡同（已证伪，别再碰）

| 方向 | 结果 | 依据 |
|---|---|---|
| ICEEMDAN 分解融合 | solo 0.58，融合**退化**耳蜗(0.88→0.83) | `results/phase2_iceemdan.json` |
| 跨区域直接迁移(R5→R8) | 失败 | memory + region8 根因分析 |
| 更大编码器(CNN-2x/Transformer) | Region 2 反而更差 | memory `region2-route-a-encoder-capacity` |
| 重构预训练(MAE) | 弱于对比学习(BYOL) | memory `region2-route-b-mae-pretrain` |
| 堆特征维度(1518d) | 只 +0.7% | `results/complete_tf_cwt_comparison.json` |
| Meddis 突触模型 | 未胜出 | `src/meddis_synapse_model.py` |

---

## 7. 待办（按依赖顺序，标注脚本是否已就绪）

| # | 实验 | 脚本 | 状态 |
|---|---|---|---|
| 1 | 除噪 vs 原特征 PR 对比 | `eval_noise_module.py` | 🔄 运行中 |
| 2 | 小 Δ 配对 bootstrap 检验 | **需新写** | 未开始 |
| 3 | 通道级 SHAP ↔ 共振频段对齐 | `analysis_importance.py`（已有） | 未跑 |
| 4 | MLP/CNN 同协议 | `baseline_dl_same_protocol.py`（已有） | 需 GPU/补跑 |
| 5 | Region 2 失败写成贡献 | 写作任务 | 未开始 |
| 6 | cochleogram/t-SNE/SHAP 图 | `viz_cochleogram_pub.py`（已有）+ 新写 | 未开始 |
| 7 | 标签窗口鲁棒性 + 时间泛化 | **需新写** | 未开始 |

---

## 8. 结果文件索引（results/ 目录）

| 文件 | 对应实验 | 协议 | 可信度 |
|---|---|---|---|
| `complete_tf_cwt_comparison.json` | E1 | 冻结协议 | ✅ 权威 |
| `phase1a_full_negatives.json` | E2 | 50-fold 全负 | ✅ 权威 |
| `ablation_features.json` | E3 | 旧协议 | ⚠️ 只信相对排序 |
| `noise_module_diagnostic.json` | E7 | 描述性 | ✅ 权威 |
| `noise_module_eval.json` | E8 | 冻结协议 | 🔄 生成中 |
| `dl_baselines_same_protocol.json` | E10 | 冻结协议 | ⚠️ 只有 XGBoost |
| `tf_vs_cochlear.json` / `phase1d_tf_fast.json` | E1/E2 早期版 | 混合 | ⚠️ 被 E1 取代 |
| `cross_modal_fusion.json` / `fusion_local.json` | 融合 | 10-fold+PCA | ⚠️ 备用，非主表 |
| `phase2_iceemdan.json` | 死胡同 | — | 证伪用 |
| `random_split_sota.json` | 随机划分 | 非 LOPO | ⚠️ 泄漏风险，别引 |
| `importance_analysis.json` | SHAP(旧) | — | 待重做通道级 |
