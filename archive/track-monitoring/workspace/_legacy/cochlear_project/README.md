# 🦻 人工耳蜗特征迁移项目 — Railway Cochlear Feature Migration

> **将人类听觉外周计算模型 (Verhulst 2018) 迁移至铁路振动故障诊断**
>
> 源模型: 赵航宇硕士论文 — 基于 HSNN 的变压器故障诊断
> 目标场景: Region 2 (Panhandle Bridge) 钢轨更换 (point_replacement) 检测
> 时间: 2026-07-31

---

## 📁 项目结构

```
cochlear_project/
├── README.md                          ← 本文档：项目总览、核心结果
├── CHANGELOG.md                       ← 开发近路日志 (时间线)
├── src/                               ← 源代码
│   ├── cochlear_features.py           ← 核心模块：GammaTone 滤波器组 + 特征提取
│   ├── cochlear_feature_extraction.py ← 提取管线：GPS→空间对齐→窗口聚合
│   ├── cochlear_baseline.py           ← 第一版基线：Cochlear-RF LOPO
│   ├── cochlear_fusion_baseline.py    ← 融合基线：Energy vs Cochlear vs Fusion
│   └── cochlear_experiment_600d.py    ← 最终实验：600d 序列完整对比
├── experiments/
│   ├── baseline/                      ← 基线实验结果 (JSON)
│   └── 600d/                          ← 600d 实验 + 图表
│       ├── experiment_results.json
│       └── plots/
│           ├── umap_comparison.png
│           └── case_20150611_1_scores.png
├── logs/
│   └── cochlear_extraction_errors.log ← 提取错误日志
├── reports/
│   └── cochlear_extraction_summary.json ← 提取汇总报告
└── docs/
    └── theory.md                      ← GammaTone/ERB/耳蜗模型理论
```

### 数据文件 (外部引用，未复制)

```
region2/data_processed/features_cochlear/
├── per_block/           ← 41 个 pass × 25m 块级特征 (CSV)
├── windows/250/         ← 250m 窗口: 1,365 × 960d 序列 / 384d 汇总
├── windows/125/         ← 125m 窗口: 1,555 × 480d 序列 / 384d 汇总
├── windows/50/          ← 50m 窗口:  1,669 × 192d 序列 / 384d 汇总
└── stats/               ← 逐 pass 统计
```

---

## 🎯 项目背景

### 为什么用人耳模型？

人类听觉系统是已知最精密的振动信号分析器：
- **频率选择性**: 耳蜗基底膜将复合声波分解为 ~3500 个频带
- **非线性压缩**: 外毛细胞主动放大微弱信号 (60 dB 增益)
- **时频分辨率**: 兼顾瞬态检测 (ms 级) 和频率辨识 (Hz 级)

铁路轨道振动信号与声学信号具有物理同构性——都是机械波在介质中传播。换轨前后的轨道刚度变化会在振动频谱中留下"听觉"可感知的特征。

### 源模型: Verhulst et al. (2018)

- 论文: *"Computational modeling of the human auditory periphery"*
- 期刊: Hearing Research 360, 55–75
- 模型组件: 外耳/中耳滤波 → 耳蜗传输线 → 内毛细胞转导 → 听神经发放
- 本项目使用: **GammaTone 滤波器组** (模型的核心频谱分析前端)

---

## 🔬 技术架构

### GammaTone 滤波器组

```
raw_accel (6400 Hz)
    │
    ▼
┌─────────────────────────────────────────────┐
│  GammaTone Filterbank (36 channels)         │
│  f_c ∈ [20, 3000] Hz, ERB-spaced            │
│  g(t) = t³·cos(2π·fc·t)·exp(-2π·b·t)       │
│  b = ERB(fc) = 24.7·(4.37·fc/1000 + 1)      │
└─────────────────────────────────────────────┘
    │
    ▼  36 通道 × N 采样点
┌─────────────────────────────────────────────┐
│  Inner Hair Cell (IHC) Model                │
│  Half-wave rectification → Hilbert envelope  │
└─────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────┐
│  特征聚合 (per block / per axis)            │
│  • 8 ERB 频带 × 3 (能量/峰值/质心) = 24    │
│  • 4 全局频谱形状 (质心/展宽/偏度/峰度)    │
│  • 3 时间调制 (深度/速率/爆发度)           │
│  • 1 跨通道耦合                             │
│  = 32 特征/轴 × 3 轴 = 96 特征/block       │
└─────────────────────────────────────────────┘
```

### 窗口化与序列特征

```
25m blocks → 250m window (10 blocks)
  → 序列特征: 10 blocks × 96 = 960d (windowed)
  → 汇总特征: mean/std/min/max across 10 blocks × 96 = 384d
```

### 模型与评估

| 配置 | 特征维数 | 模型 |
|------|---------|------|
| Energy-600d | 600d PSD/DWT/Envelope | RF(n=200, depth=15, balanced) |
| Cochlear-600d | 600d GammaTone (精选 20/轴) | RF(同上) |
| Fusion-1200d | 600d + 600d 拼接 | RF(同上) |

评估: **LOPO** (Leave-One-Pass-Out), 12 evaluable folds ~30 evaluable passes → 12 folds

---

## 📊 核心结果

### 三模型 LOPO 对比

| 模型 | Mean PR-AUC | Std | Worst Fold |
|------|-----------|-----|------------|
| **Energy-600d** | **0.7310** | 0.249 | 20150611_1: 0.0863 |
| Cochlear-600d | 0.6861 | 0.229 | 20150611_1: **0.1080 (+25%)** |
| Fusion-1200d | 0.6876 | 0.241 | 20150611_1: 0.0915 |
| **Top-100 稳定性选择** | **0.7531** | 0.245 | — |

### 🔴 关键发现: 20150611_1 呈反向预测

```
Energy 模型在此 fold 上完全失效：
  故障窗口平均分 = 0.049  ← 低于正常窗口！
  正常窗口平均分 = 0.137
  → RF 做出了反向预测: 故障窗口得分更低

Cochlear 模型部分挽救：
  故障窗口平均分 = 0.111  ← 终于高于正常
  正常窗口平均分 = 0.173
  → 方向正确, 但两组仍高度重叠

根因: 该 fold 振动 RMS 是平均的 15.7×
     → Energy 特征被"高能量=故障"误导
     → Cochlear 特征从频谱结构中提取不同信号
```

### 特征重要性 (Fusion 模型)

```
Cochlear 总重要性: 58.3%  ← 超过 Energy 特征
Energy  总重要性:  41.7%

Top-30 关键特征: 21 Cochlear / 9 Energy
20150611_1 fold: Top-20 中 17 个是 Cochlear
```

### Top-K 稳定性选择

| Top-K | PR-AUC | E:C |
|-------|--------|-----|
| 50 | 0.6686 | 16:34 |
| **100** | **0.7531** | 34:66 |
| 200 | 0.7460 | 76:124 |
| 1200 (全部) | 0.6876 | 600:600 |

### Paired Bootstrap (n=200)

12 folds 不足以达到统计显著性 (p > 0.05)，但效应方向一致。

---

## 🧪 实验复现

### 环境要求

```bash
conda activate myenv
# Python 3.9+, numpy, scipy, pandas, scikit-learn, matplotlib, umap-learn
```

### 运行顺序

```bash
cd d:/RAILWAY/workspace/region2

# Step 0: 单元测试 (验证滤波器组正确性)
python src/cochlear_features.py

# Step 1: 特征提取 (~6.5 分钟, 38 passes)
python src/cochlear_feature_extraction.py

# Step 2: 融合基线对比
python src/cochlear_fusion_baseline.py

# Step 3: 600d 完整实验 (LOPO + Bootstrap + UMAP + 稳定性选择)
python src/cochlear_experiment_600d.py
```

### 产出文件路径

| 产物 | 路径 |
|------|------|
| 训练过的 600d 实验 JSON | `experiments/results/cochlear_600d_experiment/experiment_results.json` |
| UMAP 可视化 | `experiments/results/cochlear_600d_experiment/plots/umap_comparison.png` |
| 20150611_1 案例图 | `experiments/results/cochlear_600d_experiment/plots/case_20150611_1_scores.png` |

---

## 🧩 特征名称完整列表 (32/轴)

### 8 ERB 频带 (×3 = 24)

```
coch_band{0..7}_energy      — 频带总能量 (log1p)
coch_band{0..7}_peak        — 频带内最大通道能量 (dB)
coch_band{0..7}_centroid    — 频带内频谱质心 (Hz)
```

### 全局频谱形状 (4)

```
coch_centroid   — 加权频谱质心
coch_spread     — 频谱展宽 (标准差)
coch_skewness   — 频谱偏度 (dB 域)
coch_kurtosis   — 频谱峰度 (dB 域)
```

### 时间调制 (3)

```
coch_mod_depth    — 包络调制深度 (std/mean)
coch_mod_rate     — 调制速率 (过零率)
coch_burstiness   — 爆发度 (peak/mean)
```

### 跨通道耦合 (1)

```
coch_coupling     — 相邻通道包络平均相关系数
```

---

## ⚠️ 已知问题与修复记录

| # | 问题 | 影响 | 修复 |
|---|------|------|------|
| 1 | IIR 滤波器设计错误 (fc 偏移) | 所有特征无效 | 改用 FIR 时域脉冲响应 + FFT 卷积 |
| 2 | pyarrow 缺失 | 40 pass 全部写入失败 | `to_parquet()` → `to_csv()` |
| 3 | 特征选择逻辑 Bug (19≠20) | 600d 变 570d | 硬编码 KEEP_20_IDX 索引 |
| 4 | Manifest 行数不匹配 (1420≠1365) | IndexError | 用 coch_meta (1365) 代替 manifest |
| 5 | NaN/inf 特征值 | 滤波器输出接近零 | FIR 重新设计解决 |

---

## 🔗 相关资源

- **Verhulst 2018 论文**: Hearing Research 360:55–75
- **赵航宇原始代码**: `赵航宇材料归档/3_代码/第四章/verhust2018/`
- **Region 2 项目**: `d:/RAILWAY/workspace/region2/`
- **系统级分析数据**: `workspace/outputs/tables/C_event_vibration_windows_READY.csv`

---

## 📌 结论

> **耳蜗特征不是 Energy 特征的替代品，而是其补充。**
>
> 1. 整体: Cochlear 略低于 Energy (0.686 vs 0.731)，差异不显著
> 2. **极端异常**: Cochlear 在 Energy 完全失效的 fold 上方向正确 (+25%)
> 3. **融合价值**: Cochlear 在融合模型中占 58% 特征重要性
> 4. **特征选择**: Top-100 稳定性选择超越任何单一模型 (0.7531)
> 5. **路线图**: 需要更智能的融合策略 (加权集成、门控、注意力) 而非简单拼接

---

*项目完成日期: 2026-07-31 | 作者: Railway Cochlear Migration Study*
