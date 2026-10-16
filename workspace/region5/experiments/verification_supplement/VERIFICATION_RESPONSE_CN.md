# 核验反馈答复 + 可复用产出整合说明

> 对象：另一台电脑上的核验方（协作/评审 agent）。
> 目的：① 对核验反馈的 5 点逐一答复；② 补齐缺失的"方向字典 / 逐趟 GPS 来源 / 正式划分"；③ 整合全部可复用产出。
> 生成日期：2026-10-11。配套机器可读证据：`direction_dictionary.csv`、`pass_gps_source.csv`、`track_geometry_summary.csv`、`lopo_folds.csv`（同目录）。

---

## 0. 一句话结论（先给答案）

| 核验问 | 结论 |
|---|---|
| 走廊级维修关联 vs 方向特定轨道状态？ | **走廊级**。标签只用「里程空间走廊 ±75m」+「维护日期 ±60 天」，**完全不使用方向字段**。 |
| 方向码 '1'/'2' 物理映射？ | **'1'=outbound（北→南）、'2'=inbound（南→北）**，且 inbound/outbound 是**同一条单轨**（中位横向距离 5.5m，最大 18.8m）。 |
| 跨方向关联是否合理？ | **合理**。双向 GPS 都投到同一条轨道里程上，因为本来就是同一物理轨道；且实测**无跨方向回退**（583/583 趟车全用同方向 GPS）。 |
| 正式划分？ | 冻结协议 = **LOPO 25 折，运行时按 pass_id 生成**，不需要预生成划分文件；**事件级嵌套划分结构上不可行**（10 个捣固事件位置固定，事件-趟车连通图坍缩为 2 个巨连通组）。 |

核验方那句"**忠实复现旧规则不等于验证其物理合理性**"完全正确——本答复正是在补上"物理合理性"这一环。

---

## 1. 核验反馈 5 点逐一答复

### 1.1 ✅ 完整关联已恢复（224,187 条 / 112,888 窗口 / 76,630 无候选）

这些数**与冻结产物一致**，是正确的：
- 112,888 = 全窗口数（= features parquet 行数，541 趟车 × 窗口）。
- 112,888 − 76,630 = **36,258** 个窗口有候选维护事件 → 与冻结 `labels_strict60_region5.csv` 行数 **36,258 完全一致**。
- 224,187 条关联 = 窗口×事件的多对多中间表（一个窗口可同时落在多个事件走廊里，标签生成时 `drop_duplicates(subset=['pass_id','center_pos'])` 取首个）。

### 1.2 ✅ 历史标签复现通过（四字段 + 二分类零差异，16,110/14,339）

**完全正确，这是预期的**。16,110（2014×8 事件）+ 14,339（2015×2 事件）= 30,449 正例，与冻结标签、与 `DATA_INFO.json` 逐年计数逐位吻合。四字段（pass_id / center_pos / work_family / maintenance_type）零差异说明标签重实现无 bug。这也是我们本地的自检（`eval_label_window_robustness.py` 的 `self_check`）在对方机器上独立复现成功。

### 1.3 ⚠️ 新划分尚未核验（划分文件只有表头）→ 见 §5

根因：**冻结协议根本不使用预生成的 train/val/test 文件**。LOPO 的折是在评估脚本运行时按 `pass_id` 现算的（`eval_noise_module.lopo_eval`）。所谓"只有表头的划分文件"是一个**空占位符，应当删除或按 §5 替换为 `lopo_folds.csv`**。

### 1.4 ✅ 方向规则：原代码不按维修方向筛选，E031 两组计数吻合

**这是设计使然，不是疏漏**。标签生成（`repro_pipeline_region5.py` Step 3）的条件只有两个：
1. 空间：`window_start <= evt_mile_max AND window_end >= evt_mile_min`（走廊 ±75m）；
2. 时间：`|窗口日期 − 维护日期| ≤ 60 天`。

**没有第三个"方向一致"条件** → 结论是**走廊级维修关联**。E031 两组计数吻合，正是这一逻辑在对方机器上被独立复现的证据。

### 1.5 继续所需的 4 项 → 全部在 §2–§5 给出

| 核验方要的 | 本答复位置 |
|---|---|
| 确认走廊级 vs 方向特定 | §0 + §1.4 |
| 方向字典 | §2（`direction_dictionary.csv`）|
| 逐趟 GPS 来源清单 | §3（`pass_gps_source.csv`）|
| 正式划分 | §5（`lopo_folds.csv` + 事件级不可行的证明）|

---

## 2. 方向字典（证据确凿）

原始文件名格式：`{序号}_{日期}_{daily_pass}_{group}_{region}_{方向码}_{通道}.mat`，region5 的 `region` 位 = `5`，方向码取 `parts[5]`。

| 方向码 | 物理方向 | 判定证据（GPS 纬度走向）| 样本文件 |
|---|---|---|---|
| **'1'** | **outbound（北→南）** | lat 40.40686 → 40.36568（降）| `10001_20140911_1_1_5_1gps.mat` |
| **'2'** | **inbound（南→北）** | lat 40.36564 → 40.40691（升）| `10006_20140911_1_1_5_2gps.mat` |

判定依据：`region5_inbound.csv` 里程 0→5670 对应纬度 40.3656（南）→ 40.4070（北），即 inbound=南→北；outbound 相反。方向码 '2' 的 GPS 南→北 = inbound，'1' 北→南 = outbound。

原始文件分布（LRV4306 region5）：accel 方向码 **'1'=1585 文件、'2'=1585 文件**；GPS **'1'=317、'2'=317**，完全平衡，符合"每趟车往返两个方向各一半"。

**关键点**：方向码**只存在于 pass_id 与 windows 的 `direction` 字段里，标签与特征提取从未使用它**。它只是一个行程方向标记，不是轨道状态维度的区分量。

---

## 3. 逐趟 GPS 来源清单（证据确凿）

匹配逻辑（`repro_pipeline_region5.py` Step 1）：先按 `(日期, daily_pass, 方向)` 精确匹配 GPS；匹配不到才回退"任意方向 GPS"。

实测结果（LRV4306 region5 全部 583 个 accel 趟车条目）：

| GPS 匹配类型 | 趟车数 |
|---|---|
| **同方向匹配** | **583** |
| 跨方向回退 | **0** |
| 无 GPS | **0** |

即：**跨方向回退的代码分支（repro 脚本 122-141 行）在 Region 5 上从未触发**——每个 `(日期, daily_pass, 方向)` 都有对应方向的 GPS。核验担心的"跨方向关联"在**数据匹配层**不存在；它只存在于**投影层**（见 §4），而那层是安全的。

完整 583 行清单见 `pass_gps_source.csv`（字段：pass_id / date / daily_pass / group / direction_code / n_accel_channels / gps_file / gps_match_type）。

---

## 4. 轨道几何：inbound ≈ outbound = 同一条单轨（跨方向投影安全）

`repro_pipeline_region5.py` 的 `load_track(5)` **只读 `region5_inbound.csv`**，把双向 GPS 都投到这一条参考轨道上。是否安全，取决于 inbound/outbound 是不是同一条物理轨道。实测（`track_geometry_summary.csv`）：

| 指标 | 值 |
|---|---|
| inbound ↔ outbound 横向距离 中位/均值/最大 | **5.5 m / 6.5 m / 18.8 m** |
| 投影容差阈值 `MAX_TRACK_DIST_M` | 30 m |
| inbound 里程范围 | 0 – 5670 m |
| outbound 里程范围 | 0 – 5670 m（方向相反）|

结论：**inbound 与 outbound 是同一条轨道沿相反方向采样的两条参考轨迹**（outbound 首尾坐标 ≈ inbound 尾首坐标），横向偏差中位仅 5.5m、最大 18.8m，**全部 < 30m 投影容差**。因此"把 outbound 的 GPS 投到 inbound 轨道上"只引入 **≤18.8m 的里程误差**，远小于标签的 ±75m 空间容差 → **跨方向投影物理上安全，不改变标签结果**。

---

## 5. 正式划分（LOPO 25 折 + 事件级不可行证明）

### 5.1 冻结协议的正式划分 = LOPO 25 折（运行时生成）

`eval_noise_module.lopo_eval` 的折选择（已原样复刻到 `lopo_folds.csv`）：

```
ppp = 每趟车正例数
fold_passes = [ppp ≥ 5 的趟车，按正例数降序，取前 25]
每折 holdout 一趟车，其余 24 趟训练
```

`lopo_folds.csv`（25 行）：fold 编号 / holdout_pass_id / positive_windows。合计正例窗口 2,918（即这 25 趟车覆盖的正例），最少一折 116 个正例。

> 说明：其余 30,449 − 2,918 = 27,531 个正例属于**未被选为 holdout** 的趟车，它们全程只出现在训练集——这正是 LOPO 的设计：用"正例最多的 25 趟车"做留一验证，衡量"同一物理缺陷位置在新一趟车上的检出"。

### 5.2 事件级嵌套划分为什么结构上不可行

核验方发现"164 个事件—趟车连通组中仅 2 个含候选事件"。原因：

1. R5 只有 **10 次捣固**（2014×8 + 2015×2），位置固定在轨道上的若干里程段；
2. 541 趟车**几乎都**经过这些位置（同一条 5.4km 轨道反复跑）；
3. 于是"事件 × 趟车"二部图里，10 个捣固事件与 ~541 趟车**近乎全连接**，连通性坍缩成 2 个巨连通组。

**推论**：无法把事件切分成互相独立的 train/val 组来做"分组嵌套交叉验证"——因为事件之间不独立（共享同一批趟车）。**唯一干净的事件级留出 = 时间切分**（train 2014 → test 2015，2 个全新事件 E104/E143），这已由 `eval_temporal_generalization.py` 完成（结果 PR=0.4943，见 EXPERIMENT_LOG E8c）。

**给核验方的明确结论**：
- 若核验"已知缺陷位置的监测" → 用 **LOPO 25 折**（`lopo_folds.csv`）。
- 若核验"全新事件的早期预警" → 用 **2014→2015 时间切分**，不要用分组嵌套。

---

## 6. 可复用产出整合清单

### 6.1 特征与标签（不可再提取，直接读）

| 产物 | 路径 | 说明 |
|---|---|---|
| 耳蜗特征 846d | `data_processed/features_region5_cochlear_v3.parquet` | 112,888×846，3 配置×6 提取器×3 轴 |
| 冻结标签 strict60 | `data_processed/labels_strict60_region5.csv` | 36,258 行，含 maintenance_type |
| 窗口表 | `data_processed/windows_region5.parquet` | window_start/end、direction |

### 6.2 可复用代码（直接 import 或跑）

| 模块 | 作用 |
|---|---|
| `cochlear_features.py` | GammaTone 前端核心库 |
| `noise_module.py` | 噪音自校准（`noise_normalize` + `cochlear_cols` + `classify_feat`）|
| `eval_noise_module.py` | `build_labels` + `lopo_eval`（冻结协议基准）|
| `eval_significance.py` | 配对 bootstrap / 置换 / Wilcoxon |
| `eval_noise_ablation.py` | 提取器/轴消融（raw vs norm）|
| `eval_temporal_generalization.py` | 2014→2015 时间泛化 |
| `eval_label_window_robustness.py` | strict30/60/90 标签鲁棒性 |
| `export_verification_supplement.py` | 本答复 4 个证据文件的一键生成器 |

### 6.3 已冻结结果（同协议，别再重跑）

| 结果 | 值 | 文件 |
|---|---|---|
| Cochlear-846d LOPO | PR 0.9290 | `results/complete_tf_cwt_comparison.json` |
| 除噪 vs 原特征 | R5 −0.0035（不显著）| `results/noise_module_eval.json` + `significance_noise_module.json` |
| 除噪消融排名 | ch_energy 伪影 / spectral_shape 稳健 / z 轴稳健 | `results/noise_ablation.json` |
| 时间泛化 | 2014→2015 PR 0.4943 | `results/temporal_generalization.json` |

### 6.4 文档

`EXPERIMENT_LOG.md`（权威日志）、`RIGOR_REVIEW.md`（严格性评审）、`PITFALLS.md`（踩坑记录）、`WORK_LOG.md`（工作记录）、本答复文档。

---

## 7. 给核验方的下一步建议

1. **删除空划分文件**，改用 `lopo_folds.csv`（LOPO 25 折）或 2014→2015 时间切分，二选一，取决于核验目标（§5.2）。
2. **方向维度无需加入标签**——任务已确定为走廊级；方向码仅作行程标记保留在 pass_id 中。
3. 若仍需逐趟 GPS 溯源，直接用 `pass_gps_source.csv`（583 行全量）。
4. 继续训练前，确认核验目标与 §5.2 的"已知位置监测 vs 全新事件预警"二选一，避免用错误的验证方式得出错误结论。

**一句话收尾**：复现已经通过（标签零差异），物理合理性也已补齐（单轨、走廊级、双向投影安全）——可以正式放行训练。
