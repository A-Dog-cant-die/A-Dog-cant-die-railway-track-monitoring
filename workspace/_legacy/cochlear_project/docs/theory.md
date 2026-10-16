# 📐 理论参考 — 人耳耳蜗计算模型

> GammaTone 滤波器组、ERB 尺度、内毛细胞模型的理论基础

---

## 1. 人耳听觉外周

### 1.1 信号通路

```
声波 → 外耳 (pinna + ear canal) → 中耳 (鼓膜 + 听小骨)
     → 内耳 (耳蜗) → 基底膜振动 → 内毛细胞转导
     → 听神经发放 → 脑干 → 听觉皮层
```

耳蜗是核心：它将复合声波按频率分解，类似一个**机械频谱分析仪**。

### 1.2 基底膜的频率-位置映射

基底膜的刚度从底部 (高频) 到顶部 (低频) 递减：
- 底部 (base): ~20,000 Hz
- 顶部 (apex): ~20 Hz

这种 tonotopic organization 是 GammaTone 滤波器组的生物学基础。

---

## 2. ERB 尺度 (Equivalent Rectangular Bandwidth)

### 2.1 定义

ERB 是听觉滤波器的"等效矩形带宽"——一个理想矩形滤波器与真实听觉滤波器具有相同功率输出的带宽。

### 2.2 Glasberg & Moore (1990) 公式

$$ERB(f) = 24.7 \times (4.37 \times f/1000 + 1)$$

其中 f 是中心频率 (Hz)，ERB 也是 Hz。

### 2.3 在工程中的应用

我们用来确定 GammaTone 滤波器组的通道间距：

```python
def erb_spaced_frequencies(f_min, f_max, n_channels):
    erb_min = erb_scale(f_min)     # 在 ERB 域
    erb_max = erb_scale(f_max)
    erb_centers = linspace(erb_min, erb_max, n_channels)   # 均匀分布
    f_centers = inverse_erb(erb_centers)                    # 变换回 Hz
    return f_centers
```

在我们的配置中 (20–3000 Hz, 36 通道):
| 通道 | 中心频率 |
|------|---------|
| 0 | ~20 Hz |
| 9 | ~200 Hz |
| 18 | ~500 Hz |
| 27 | ~1200 Hz |
| 35 | ~3000 Hz |

低频分辨率高于高频——模仿真实耳蜗。

---

## 3. GammaTone 滤波器

### 3.1 定义 (Patterson et al., 1988)

GammaTone 是听觉滤波器的线性近似。其时域脉冲响应为：

$$g(t) = a \cdot t^{n-1} \cdot \cos(2\pi f_c t) \cdot e^{-2\pi b t}$$

其中:
- $t^{n-1}$: Gamma 分布包络 (n = 4 为人类耳蜗阶数)
- $\cos(2\pi f_c t)$: 以中心频率调制的 carrier
- $e^{-2\pi b t}$: 指数衰减，$b = ERB(f_c)$ 控制带宽
- $a$: 归一化常数 (使滤波器在 fc 处单位增益)

### 3.2 n=4 的意义

- n=1: 简单共振 (太宽，无频率选择性)
- n=2: 二阶滤波器 (与 gammachirp 近似)
- n=3: 常见简化
- **n=4**: 人类心理声学数据的最佳拟合 ← 这是我们选择的阶数

### 3.3 频域特性

GammaTone 的幅度响应近似于**非对称带通滤波器**:
- 低频侧斜率: ~n × dB/oct
- 高频侧斜率: 更陡 (由于指数衰减)
- 带宽: 约等于 ERB(fc)

### 3.4 FIR 实现 vs IIR 实现

| 方法 | 优点 | 缺点 |
|------|------|------|
| **IIR (All-pole)** | 计算效率高 | Q 值高时不稳定，易偏移 |
| **FIR (时域卷积)** ✅ | 精确、稳定、线性相位 | 长脉冲响应 (低频需要 ~50ms) |

我们选用 FIR + FFT 卷积方法 (Slaney 1993, Apple Tech Report #35)。

### 3.5 我们的 Filterbank 参数

| 参数 | 值 | 理由 |
|------|-----|------|
| f_min | 20 Hz | 钢轨振动最低有效频段 |
| f_max | 3000 Hz | 加速度计有效响应上限 |
| n_channels | 36 | 平衡分辨率与计算成本 |
| fs | 6400 Hz | DR-Train 数据集采样率 |
| order | 4 | 人类耳蜗标准阶数 |
| IR duration | 30–80 ms | 自适应：低频需要更长 IR |

---

## 4. 内毛细胞 (Inner Hair Cell, IHC) 模型

### 4.1 生物学功能

内毛细胞将基底膜的机械振动转换为神经电信号：
1. 静纤毛 (stereocilia) 弯曲 → 离子通道打开
2. K⁺ 内流 → 细胞去极化
3. 电压门控 Ca²⁺ 通道打开 → 神经递质释放
4. 听神经纤维产生动作电位

### 4.2 工程简化

在我们的版本中，IHC 模型被简化为:
```python
coch_rectified = max(cochleogram, 0)        # 半波整流
envelope = abs(hilbert(coch_rectified))      # 包络提取
```

这捕捉了 IHC 的两个关键特性:
1. **半波整流**: IHC 只对基底膜的单向位移敏感
2. **包络提取**: IHC 是一个低通包络检测器 (~1 kHz 截止)

Verhulst 2018 的完整模型还包括：
- 外毛细胞 (OHC) 的非线性主动放大
- 适应效应 (adaptation)
- 突触模型 (synapse model)

我们省略了这些，因为它们对铁路频谱分析不是必需的。

---

## 5. 特征设计理由

### 5.1 8 ERB 频带

将 36 个 GammaTone 通道分为 8 个功能频带:

| 频带 | 通道范围 | 频率范围 | 铁轨对应 |
|------|---------|---------|---------|
| Band 0 | 0–4 | 20–50 Hz | 极低频结构振动 |
| Band 1 | 5–9 | 50–120 Hz | 轮对通过频率 |
| Band 2 | 10–14 | 120–250 Hz | 钢轨弯曲模式 |
| Band 3 | 15–19 | 250–500 Hz | 波磨特征频段 |
| Band 4 | 20–24 | 500–900 Hz | 扣件松动信号 |
| Band 5 | 25–29 | 900–1500 Hz | 表面损伤 |
| Band 6 | 30–33 | 1500–2200 Hz | 高频噪声 |
| Band 7 | 34–35 | 2200–3000 Hz | 最高可用频段 |

### 5.2 每个频带的 3 个统计量

- **能量** (log1p): 该频段的总体振动强度
- **峰值** (dB): 频段内最强的频率分量
- **质心** (Hz): 频段内能量分布的中心频率 → 捕捉频率偏移

### 5.3 全局频谱形状 (比 PSD 统计更细粒度)

- **频谱质心**: 整体"亮度" — 高能量在高频 → 高质心
- **频谱展宽**: 频率分布宽度 — 宽带 vs 窄带信号
- **偏度**: 能量偏高频还是低频
- **峰度**: 频谱中是否有窄带峰值

### 5.4 时间调制 (捕捉瞬态结构)

- **调制深度**: 振动包络的波动程度 → 周期性冲击检测
- **调制速率**: 包络过零率 → 调制频率
- **爆发度**: 峰值与平均的比值 → 突发冲击事件

### 5.5 跨通道耦合

相邻频带的包络相关系数 → 反映不同频率区域之间的协同振动。

在正常轨道中，相邻频带应高度耦合 (共模振动)。
换轨后，新轨道的频率响应改变 → 耦合模式破坏 → 可用于检测。

---

## 6. 与 Energy 特征的互补性

### Energy 特征 (PSD/DWT) 擅长:
- 总能量水平检测
- 宽带功率变化
- 稳定的统计模式

### Cochlear 特征 (GammaTone) 擅长:
- 精细频谱形状 (非总能量)
- 类听觉分辨的频带能量分配
- 时间调制模式 (包络动态)

### 互补机制:
```
正常工况: Energy 足矣 — 振动模式稳定
极端异常: Energy 被 RMS 淹没 → 需要 Cochlear 的频谱结构信息
```

20150611_1 就是极端异常的例子: RMS 是平均的 15.7×，Energy 模型被误导为"高能量=故障"，但钢轨更换的频谱特征 (频率重新分布) 只有 Cochlear 能捕捉。

---

## 7. 参考文献

1. **Patterson, R.D., et al. (1988)**. "Complex sounds and auditory images." *Auditory Physiology and Perception*, 429–446.

2. **Glasberg, B.R. & Moore, B.C.J. (1990)**. "Derivation of auditory filter shapes from notched-noise data." *Hearing Research*, 47(1–2), 103–138.

3. **Slaney, M. (1993)**. "An efficient implementation of the Patterson-Holdsworth auditory filter bank." *Apple Computer Technical Report #35*.

4. **Verhulst, S., Altoè, A., & Vasilkov, V. (2018)**. "Computational modeling of the human auditory periphery: Auditory-nerve responses, evoked potentials and hearing loss." *Hearing Research*, 360, 55–75. ← **本项目的主要参考**

5. **赵航宇 (2023)**. "基于 HSNN 和声信号的变压器故障诊断方法研究." 硕士论文, 第四章.

---

*最后更新: 2026-07-31*
