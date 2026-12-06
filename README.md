> **最新复盘与路线（2026-12-06）**：请先阅读[实验反思报告](workspace/bearing_acoustic_followup/EXPERIMENT_RETROSPECTIVE_CN_20261206.md)、[新版实验路线](workspace/bearing_acoustic_followup/REVISED_ROUTE_20261206.md)和[实验证据摘要](workspace/bearing_acoustic_followup/RETROSPECTIVE_EVIDENCE_20261206.csv)。历史六分类使用过 60/80 个保护查询及 102/136 个早晚查询的原始父片段，不能将它们称为全项目未见过的确认集。尚无通过大算力门槛的新方法；以下历史正文的“下一步”以新版路线为准。仓库版本排除了私有波形和逐样本结果。

# 列车轮对轴承声学诊断研究

本仓库首页集中展示 **25.6 kHz 轴承声学八分类** 的复现、实验协议和后续研究。原 DR-Train 轨道监测项目完整保存在 [`archive/track-monitoring/`](archive/track-monitoring/)；整理前的分支状态另保存在 `archive/track-monitoring-main-20261204`。

## 当前结论

我们已经在私有轴承数据的**历史训练分区**完成八分类、时间分块、合成背景噪声及少量目标标注实验。分散在多个时间位置的标签明显改善干净条件下最困难时段的识别；在 −10/−15 dB 背景噪声下，健康与轻微故障仍是主要难点。简单调整训练噪声强度、置信度拒判和现有自动选样策略都没有稳定解决这一问题。

目前优先验证的研究问题是：**如何在合成背景噪声和录音条件变化下，保留健康与轻微故障的判别信息。** 私有数据上的配对表征、固定频段、时间聚合、源特征筛选与固定局部时频块均未稳定超过强简单基线；局部区域的位置也未通过跨时间段稳定性门槛。新增 AHU 公开声学数据的按故障类型和转速留出协议，证明同测试录音取少量标签会得到过于乐观的结果；改用跨录音支持与 −15 dB 噪声后，当前简单基线仍有明显健康误报。固定参数 PCEN 前端未改善该问题。UORED 公开数据的物理轴承留出五折基线取得记录级 Macro-F1 **0.570 ± 0.202**，但外圈故障召回仅 **10%**。拼接包络调制特征后，UORED F1 升至 **0.698**、外圈召回升至 **60%**，然而 AHU 跨录音 −15 dB F1 从 **0.625** 降至 **0.523**；转速阶次归一化仍未追平原基线。下一步只做无需查询标签的负迁移可靠性筛查，再决定是否投入训练。尚无通过大算力投入门槛的新方法，也没有真实车载噪声鲁棒性的证据。私有数据五个时间块来自已经多次检查的开发记录，不是五个独立轴承。

| 内容 | 已完成 | 下一步 |
|---|---|---|
| 数据与标签 | 八类映射、原始划分及训练区时间块协议已核对 | 继续核实物理轴承和采集批次身份 |
| 学长方法复现 | 既有代码与实验材料保存在私有工作区；这里汇总后续八分类研究 | 依照独立协议区分复现结果与新方法结果 |
| 同条件对照 | 简单分类器、冻结 CNN、标注位置、噪声强度、自动选样、频段与局部时间块诊断 | 以跨录音支持和健康误报为关键压力测试 |
| 论文方向 | 已核对近年近邻方法、作者代码；公开声学分组基线与噪声压力测试已跑通 | 设计并检验抗噪且抗录音变化的机制 |

## 从这里阅读或运行

1. [八类标签、数据分区与证据边界](workspace/bearing_acoustic_followup/DATA_PROTOCOL.md)
2. [研究方向、最新数字和文献近邻](workspace/bearing_acoustic_followup/DIRECTION_SCREEN_20261203.md)
3. [此前实验汇总](workspace/bearing_acoustic_followup/RESULTS_20261203.md)
4. [代码与本地输入说明](workspace/bearing_acoustic_followup/README.md)
5. [2026-12-04 配对表征实验及停止理由](workspace/bearing_acoustic_followup/REPRESENTATION_PILOT_20261204.md)
6. [2026-12-04 七组频段诊断与逐类结果](workspace/bearing_acoustic_followup/FREQUENCY_GROUPS_20261204.md)
7. [2026-12-04 时间聚合诊断与停止理由](workspace/bearing_acoustic_followup/TEMPORAL_AGGREGATION_20261204.md)
8. [2026-12-04 源特征权衡诊断与停止理由](workspace/bearing_acoustic_followup/SOURCE_FEATURE_TRADEOFF_20261204.md)
9. [固定局部时间块与局部证据稳定性](workspace/bearing_acoustic_followup/LOCAL_TIME_BLOCKS_20261204.md)、[源内局部证据审计](workspace/bearing_acoustic_followup/LOCAL_EVIDENCE_20261204.md)
10. [公开声学数据分组基线与噪声压力测试](workspace/bearing_acoustic_followup/PUBLIC_AHU_PILOT_20261204.md)
11. [固定 PCEN 前端对照](workspace/bearing_acoustic_followup/PCEN_SCREEN_20261204.md)
12. [UORED 物理轴承留出基线](workspace/bearing_acoustic_followup/PUBLIC_UORED_BASELINE_20261204.md)
13. [ESC-50 风格噪声池重建与核验](workspace/bearing_acoustic_followup/ESC50_REPRODUCTION_20261204.md)
14. [包络特征跨轴承收益与跨录音负迁移](workspace/bearing_acoustic_followup/ENVELOPE_TRANSFER_SCREEN_20261205.md)

实验入口位于 `workspace/bearing_acoustic_followup/project/scripts/`。把**已获授权**的轴承数组与噪声输入按说明单独放到该目录的 `project/data/`，使用 `workspace/bearing_acoustic_followup/requirements.txt` 安装依赖。CPU 可以运行现有诊断脚本；PyTorch 请按目标机器的 CPU/CUDA 环境安装。已有方向筛选依赖先前实验生成的协议记录，完整重跑按上述文档顺序进行。

仓库只保存代码、协议、结果摘要及不含逐窗信息的少量汇总。原始音频、逐窗标签/预测、样本索引、噪声片段、模型权重、论文 PDF 和个人资料均留在授权的私有存储中。

## 归档

[`archive/README.md`](archive/README.md)说明历史轨道监测材料的目录与恢复方式。归档以 Git 树对象复用原文件，未压缩、删减或改写历史正文。当前轴承研究保留原路径，既有链接和脚本相对路径仍可使用。
