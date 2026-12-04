# 两周研究进展总结：GammaTone Cochlear 捣固故障检测

**时间**：2026年7月28日 – 8月11日
**数据集**：DR-Train（Pittsburgh 轻轨，车辆 LRV4306）
**目标**：基于 GammaTone 耳蜗滤波器组前端的捣固作业故障检测，发表级实验

---

## 一、已完成工作

### 1.1 数据筛选：确定可用区域

检查了 DR-Train 全部 8 个区域的数据，通过 `three_type_location_campaigns.csv`、`maintenance_event_spatial_candidates_all.csv`、`location_spatial_mapping_candidates.csv` 三个文件筛选有捣固标签且 pass 数充足的区域：

| 区域 | 位置 | 里程范围 | Pass 数 (LRV4306) | 捣固事件 | 标签数 | 状态 |
|------|------|----------|-------------------|----------|--------|------|
| Region 2 | — | 1600-1700m | 216 | 0 | 0 | 放弃（无捣固） |
| **Region 5** | Denise-Glenbury | 802-2928m | 541 | 3 | 30,449 | **主实验区** |
| **Region 8** | Simmons-Mesta | 0-5588m | 322 | 11 | 20,900 | **跨区域泛化** |

**结论**：Region 8 是唯一另一个有捣固作业的区域，选为跨区域泛化目标。

### 1.2 Region 5：GammaTone Cochlear 前端实验

#### 特征体系
- **前端**：GammaTone Filterbank → Inner Hair Cell (IHC) 包络 → 6 种特征提取器
- **三种配置**：coch_low (8ch, 5-150Hz, 500Hz)、coch_mid (16ch, 10-300Hz, 1000Hz)、coch_wide (24ch, 20-800Hz, 2000Hz)
- **6 种提取器**：ch_energy (通道能量)、ch_envelope (包络统计)、spectral_shape (谱形状)、band_energy (频带能量)、modulation (调制)、inter_ch_corr (通道间相关)
- **总维度**：3 configs × (各提取器维度) × 3 axes = 846d
- **窗口**：250m @ 25m 间隔，112,888 个窗口
- **标签**：strict60（±60天时间窗 + 里程走廊匹配）

#### 与传统特征的对比（Full negatives, 50-fold LOPO, XGBoost）

| 特征集 | 维度 | PR-AUC | vs Cochlear |
|--------|------|--------|-------------|
| **AllCochlear-846d** | 846d | **0.9256** | — |
| ch_envelope-432d | 432d | 0.9277 | +0.002 |
| coch_wide-390d | 390d | 0.9288 | +0.003 |
| ch_energy-144d | 144d | 0.9126 | -0.013 |
| Energy-30d | 30d | 0.6805 | **-0.245** |
| Statistical-24d | 24d | 0.7451 | -0.181 |
| Energy+Stat-54d | 54d | 0.7430 | -0.183 |

**核心发现**：Cochlear 特征相较传统特征 CR=+0.18 PR-AUC，提升巨大且稳健。

#### 与时频方法的对比（Full negatives, 25-fold LOPO, XGBoost）

| 特征集 | 维度 | PR-AUC | vs Cochlear |
|--------|------|--------|-------------|
| **Cochlear-846d** | 846d | **0.9290** | — |
| STFT+MFCC+DWT | 420d | 0.9017 | -0.027 |
| STFT-mel | 192d | 0.8888 | -0.040 |
| CWT-Morlet | 252d | 0.8818 | -0.047 |
| MFCC | 165d | 0.8793 | -0.050 |
| DWT | 63d | 0.8790 | -0.050 |
| Energy+Stat | 42d | 0.7511 | -0.178 |

**核心发现**：Cochlear 优于 ALL 时频方法。CWT (Morlet 连续小波) 与 STFT/MFCC/DWT 处于同一水平（PR≈0.88），GammaTone 耳蜗滤波器组的生物物理频率分解特性对分布式轨道几何缺陷（捣固）具有独特优势。

#### 多分类器验证
Cochlear 特征的优越性在 kNN、LR、XGBoost、RF 四个分类器下均一致，p<0.001（paired bootstrap），非特定分类器偏好。

### 1.3 Region 8：数据管线构建

**完全复现 Region 5 管线**（用户要求格式完全一致）：
- 仅使用 inbound GPS track 做 mileage 映射（与 R5 一致）
- Direction 从文件名 `parts[5]` 读取（非 GPS 推断）
- 窗口：250m @ 25m，共 82,020 窗口（方向 1:1 均衡）
- 标签：strict60，20,900 个正样本（11 个捣固事件，115 个 pass）

### 1.4 CWT (Morlet) 特征提取（新增）

- **方法**：FFT 频域卷积 CWT（比 scipy 时域 cwt 快 200 倍）
- **参数**：40 尺度 (5-500Hz)，Morlet 小波，500Hz 降采样
- **结果**：112,888 records，252d，提取耗时 28.8 min
- **性能**：PR-AUC=0.8818（与 STFT/MFCC 持平，证明 CWT 不优于 GammaTone）

---

## 二、进行中工作

### 2.1 Region 8 耳蜗特征提取（后台运行中）
- 322 passes，预计 ~8 小时
- 每 100 pass checkpoint
- 预计今日完成

### 2.2 CWT 完整对比表（后台运行中）
- 12 个特征集 × 25-fold XGBoost LOPO
- 包含 CWT + Cochlear 融合实验
- 预计 2-3 小时

---

## 三、待完成工作

### 3.1 跨区域泛化：R5→R8, R8→R5
- **脚本已就绪**：`eval_cross_region.py`
- **阻塞**：等待 R8 特征提取完成
- **实验设计**：
  - R5 训练 → R8 测试
  - R8 训练 → R5 测试
  - Within-region LOPO 作为参考基线
  - 4 个分类器 (kNN, LR, XGBoost, RF)
  - 关键问题：不同线路的传感器安装/轨道状况差异是否影响耳蜗特征泛化

### 3.2 Raw Signal 深度学习基线
- **脚本已就绪**：`baseline_raw_dl.py`
- **模型**：1D-CNN、1D-ResNet、Transformer (ViT-style)
- **输入**：原始降采样振动信号 (500Hz, 3 轴)
- **需要先提取**：raw signal windows → .npz 文件
- **对比目标**：端到端 DL 是否优于手工特征 + 简单分类器

### 3.3 消融实验（论文必需）
- **通道数消融**：固定频率范围，变化 n_channels [4,8,12,16,24,32,48]
- **频率范围消融**：固定通道数，变化 f_max [100-1600Hz]
- **特征组件消融**：逐个移除提取器，量化贡献
- **Per-axis 贡献**：单轴 vs 三轴耳蜗

### 3.4 可解释性分析
- Cochleogram 可视化（正常 vs 捣固）
- SHAP 特征重要性（哪些频段最关键）
- t-SNE/UMAP 特征空间可视化

### 3.5 其他故障类型
- 测试 surfacing、turnout_switch 等非捣固故障
- 预期：耳蜗对分布式故障（捣固）效果最好，对点状故障效果较差

---

## 四、关键结论（至今）

1. **GammaTone Cochlear 滤波器组在捣固检测上显著优于所有对比方法**：
   - 比传统时域/统计特征高 +0.18 PR-AUC
   - 比最优时频方法 (STFT+MFCC+DWT) 高 +0.027 PR-AUC
   - 比 CWT (Morlet 连续小波) 高 +0.047 PR-AUC

2. **CWT 与其他 T-F 方法处于同一水平**（PR≈0.88），证明 GammaTone 的优势来自其特殊的非线性频率分解（对数间隔 + 耳蜗带宽），而非仅仅时频分解本身。

3. **轻量版依然有效**：z_ch_envelope-144d 达到 0.8939，ch_energy-144d 达到 0.9126，适合实际部署。

4. **跨区域泛化是关键瓶颈**：R8 传感器相同但线路不同，是检验方法鲁棒性的重要测试。

---

## 五、论文投稿计划

- **目标期刊**：Mechanical Systems and Signal Processing (MSSP) 或 IEEE Trans. Instrumentation and Measurement
- **暂定标题**："A Biologically-Inspired Cochlear Front-End for Railway Tamping Fault Detection from In-Service Train Vibration"
- **预计完成全部实验**：~1-2 周
- **写作-投稿**：~2-4 周
