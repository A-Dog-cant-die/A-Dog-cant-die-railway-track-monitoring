# 🪵 近路日志 — 人工耳蜗特征迁移项目

> 记录从立项到交付的完整开发时间线、关键决策、Bug 修复和经验教训。

---

## 2026-07-31 全天 — 从零到完整实验

### 09:00–10:00 | 调研阶段: 找到人耳模型

**任务**: 分析杨政和赵航宇的文件夹，找到医疗领域人耳模型迁移到前端应用的线索。

**发现**:
- 杨政使用 ICEEMDAN (改进的自适应噪声完备集合经验模态分解) — 传统信号处理方法
- **赵航宇使用了 Verhulst 2018 人类听觉外周计算模型** ← 这就是目标！
- 模型发布在 *Hearing Research* (听力学顶刊)，原用于听力研究/听力学
- 赵航宇将其迁移到变压器故障诊断 (声信号 → 振动信号)

**决策**: 将 Verhulst 2018 模型的 GammaTone 滤波器组前端迁移到铁路振动分析。

**参考路径**: `赵航宇材料归档/3_代码/第四章/verhust2018/`

---

### 10:00–10:30 | 可行性验证

**任务**: 确认 DR-Train 数据集有原始高采样率波形，且耳蜗模型可迁移。

**验证结果**:
| 参数 | 值 |
|------|-----|
| 采样率 | 6400 Hz (实际代码) / 1600 Hz (文档) |
| Nyquist | 3200 Hz |
| 传感器 | 加速度计 (三轴) |
| GPS | 1 Hz |
| 车辆 | LRV4306/LRV4313 轻轨 |

**结论**: 采样率完全足够。人耳听觉范围 20–20,000 Hz，我们的应用 20–3,000 Hz 覆盖钢轨振动的全部有效频段。模型可直接迁移，仅需重参数化。

---

### 10:30–10:50 | 区域确定

**任务**: 全量扫描 Region 2 GPS 边界，确定研究范围。

**结果**:
- 扫描 6,019 个 GPS 文件
- 找到 1,135 个 pass 在正确 lat/lon 范围内
- 确定研究 Region 2 (Panhandle Bridge) 的换轨事件
- 标签数据: `C_event_vibration_windows_READY.csv` (系统级分析已有)

---

### 10:50–11:10 | 核心模块: `cochlear_features.py` 编写与调试

**完成的子模块**:

1. **ERB 尺度** (`erb_scale`): Glasberg & Moore 1990 公式
   ```
   ERB(f) = 24.7 × (4.37 × f/1000 + 1)
   ```

2. **ERB 间距频率** (`erb_spaced_frequencies`): 在 ERB 域均匀分布，变换回 Hz

3. **GammaTone 脉冲响应** (`gammatone_impulse_response`):
   ```
   g(t) = a × t³ × cos(2π·fc·t) × exp(-2π·b·t)
   ```
   4 阶 (模仿人类耳蜗)，时域 FIR 设计

4. **滤波器组** (`design_filterbank`): 36 通道，fc ∈ [20, 3000] Hz

5. **滤波器组应用** (`apply_filterbank`): FFT 卷积 (`scipy.signal.fftconvolve`)

6. **内毛细胞模型**: 半波整流 + Hilbert 包络提取

7. **特征聚合** (`compute_cochlear_features`):
   - 8 ERB 频带 × (能量 + 峰值 + 质心) = 24
   - 4 全局频谱形状
   - 3 时间调制
   - 1 跨通道耦合
   - **= 32 特征/轴**

**🐛 Bug #1 — IIR 滤波器设计严重错误**

**症状**: 滤波器中心频率完全偏移 (200 Hz 目标 → 775 Hz 实际响应)

**根因**: 全极点 IIR 方法 (`scipy.signal.iirfilter`) 在此频段设计不稳定。每个滤波器的实际峰值频率与目标偏差高达 3–4×。

**修复**: 完全重写滤波器设计，改用**时域 FIR 脉冲响应方法**:
```python
g(t) = t³ × cos(2π·fc·t) × exp(-2π·b·t)
```
直接用 FFT 卷积实现滤波。这是 Patterson-Holdsworth 滤波器组的经典实现方式 (Apple Tech Report #35, 1993)。

**验证**: 用纯音扫描 (200/500/1000/2000 Hz) 验证，每个频率精确落在对应通道内。修复后无 NaN/inf。

---

### 11:10–11:30 | 特征提取管线: `cochlear_feature_extraction.py`

**任务**: 创建与 `feature_extraction.py` 同构的提取管线。

**管线结构**:
```
GPS 加载 → 里程投影 → ICP 空间对齐
  → 25m 块 → 窗口聚合 (250m/125m/50m)
  → 序列特征 (N_blocks × 96)
  → 汇总特征 (mean/std/min/max)
```

**配置**: FS=6400, BLOCK_SIZE_M=25, SCALES=[250, 125, 50], BENCHMARK_MANIFEST=40 个 pass

**🐛 Bug #2 — pyarrow 缺失导致所有 pass 写入失败**

**症状**: 40 个 pass 全部报 `ImportError: Unable to find a usable engine; tried using: 'pyarrow', 'fastparquet'`

**根因**: 环境未安装 pyarrow，而代码使用 `to_parquet()` 写块级特征。

**修复**:
```python
# 改前
block_df.to_parquet(path, index=False)
# 改后
block_df.to_csv(path, index=False)
```

**教训**: 项目环境依赖不完整。应在项目初期做 `pip list` 检查。

**🐛 Bug #3 — 部分 pass GPS 偏离轨道**

- `20131227_1`: GPS 坐标距轨道 > 阈值
- `20160519_2`: 同上

→ 2 个 pass 被跳过，38/40 成功。

**提取结果**:
```
Passes 处理: 38/40 成功, 2 失败
总耗时: 391.8 秒 (6.5 分钟)
平均: 10.3 秒/pass
窗口数: 250m: 1,365 | 125m: 1,555 | 50m: 1,669
总窗口: 4,589
```

---

### 11:30–11:45 | 第一版基线: `cochlear_baseline.py`

**任务**: 用 Cochlear-384d 跑 LOPO，对齐 20-pass 基准标签。

**🐛 Bug #4 — Label 匹配窗口数过少 (628 vs 预期 1365)**

**症状**: 仅匹配到 628 个窗口而非全量 1,365。

**根因**: 标签数据集 `labels_strict90.csv` 仅覆盖 20 个选定 pass，而非全部 38 个 pass。

**影响**: 仅用 628 个窗口在 17 个 pass 上训练，均值 0.542 (远低于全量 Energy 基准 0.983)。

**结论**: 这个基线是**开发调试用**的中间产物，不是最终对比。真正的公平对比在 600d 实验里完成。

---

### 11:45–12:00 | 融合基线: `cochlear_fusion_baseline.py`

**任务**: 在全量 1,365 窗口上做 Energy(240d) vs Cochlear(384d) vs Fusion(624d) 对比。

**🐛 Bug #5 — Manifest 行数不匹配**

**症状**: `IndexError: index 1365 out of bounds for axis 0 with size 1365`

**根因**: Manifest 有 1,420 行 (所有尺度) 但特征仅 1,365 行 (仅 250m)。对齐逻辑有 off-by-one。

**修复**:
```python
n_windows = min(len(exist_summ), len(coch_summ), len(manifest_250))
```

**结果**: 三模型在 12 evaluable folds 上运行成功。能量特征仍然明显占优。

---

### 12:00–12:30 | 600d 完整实验: `cochlear_experiment_600d.py`

**最终实验 — 5 部分交付**:

1. ✅ **600d 序列特征生成**: 从 960d 选择 20/32 特征 × 3 轴 × 10 块 = 600d
2. ✅ **三模型 LOPO** (12 folds): Energy-600d vs Cochlear-600d vs Fusion-1200d
3. ✅ **Bootstrap** (n=200): 配对跨 fold 显著性检验
4. ✅ **UMAP 可视化**: 2×2 网格 (Energy/Cochlear × Label/Pass 着色)
5. ✅ **稳定性选择**: Top-K = [50, 100, 200, 300, 500] 筛选后评估

**🐛 Bug #6 — 特征选择得到 19 个而非 20 个**

**症状**: 期望 20 个特征/轴但只有 19 个通过筛选。

**根因**: 过滤逻辑 `if '_centroid' in name: continue` 和手动排除列表之间有意外重叠。

**修复**: 放弃启发式过滤，直接硬编码准确的 20 个索引:
```python
KEEP_20_IDX = [0,1, 3,4, 6,7, 9,10, 12,13, 15,16, 18,19, 21,22, 24,25,26,27]
```

**实验完成**: 全部 5 部分成功，产出到 `experiments/results/cochlear_600d_experiment/`。

---

## Bug 汇总

| # | 时间 | 严重度 | 描述 | 修复方式 | 教训 |
|---|------|--------|------|---------|------|
| 1 | 10:50 | 🔴 致命 | IIR 滤波器 fc 完全偏移 | 改用 FIR 时域设计 | 测试驱动的滤波器验证 |
| 2 | 11:10 | 🟡 中等 | pyarrow 缺失 | to_csv 替代 to_parquet | 提前检查环境依赖 |
| 3 | 11:10 | 🟢 次要 | 2 个 pass GPS 偏离 | 跳过 (38/40 成功) | 预留 GPS tolerance |
| 4 | 11:30 | 🟡 中等 | 标签匹配 incomplete | 不影响最终实验 | 基线版本管理 |
| 5 | 11:45 | 🟡 中等 | Manifest 行数不匹配 | min() 对齐 | 数据验证环节 |
| 6 | 12:00 | 🟡 中等 | 特征选择 19≠20 | 硬编码索引 | 启发式过滤不可靠 |

---

## 关键经验教训

### 1. 滤波器设计必须验证
理论研究 → 纯音扫描验证 → 特征值合理性检查。三个环节缺一不可。IIR 在高 Q 值下极不稳定。

### 2. 耳蜗特征是对 Energy 的补充，不是替代
在所有 fold 的平均意义下 Cochlear 不及 Energy (0.686 vs 0.731)。但它的价值在**极端异常情况** (20150611_1) 中体现——当 Energy 模型因异常高 RMS 而反转预测方向时，Cochlear 仍然保持正确的预测方向。

### 3. 简单拼接融合会引入噪声
Fusion-1200d (0.688) 不如 Energy-600d (0.731)。RF 无法自动区分两个异构特征空间。特征选择 (Top-100: 0.753) > 全量融合 > 简单拼接。

### 4. 12 folds 不够做 Bootstrap
paired bootstrap (n=200) 在 12 个 fold 上达不到统计显著性。需要更多 folds 或窗口级评估。

### 5. 环境兼容性是实际工作的重要部分
pyarrow 缺失和 parquet 格式问题占用了大量调试时间。在项目启动脚本中应加入 `check_requirements()`。

---

## 时间线总结

```
09:00 ─┬─ 调研: 定位 Verhulst 2018 人耳模型
       │
10:00 ─┼─ 可行性: 6400 Hz → 20-3000 Hz GammaTone 可行
       │
10:30 ─┼─ 区域: Region 2, 1,135 passes, 换轨事件
       │
10:50 ─┼─ 编码: cochlear_features.py (核心模块)
       │  🐛 Bug #1: IIR → FIR 重写
       │
11:10 ─┼─ 编码: cochlear_feature_extraction.py (提取管线)
       │  🐛 Bug #2: pyarrow → CSV
       │  🐛 Bug #3: GPS 偏离 → skip 2
       │
11:30 ─┼─ 编码: cochlear_baseline.py (第一版基线)
       │  🐛 Bug #4: 标签匹配少 → 不影响
       │
11:45 ─┼─ 编码: cochlear_fusion_baseline.py (融合基线)
       │  🐛 Bug #5: manifest 不匹配 → min() 对齐
       │
12:00 ─┼─ 编码: cochlear_experiment_600d.py (最终实验)
       │  🐛 Bug #6: 特征选择 19≠20 → 硬编码索引
       │
12:30 ─┴─ ✅ 完成: 5/5 交付物, 全部结果产出
```

---

*最后更新: 2026-07-31 12:30*