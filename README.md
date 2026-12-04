# 列车轮对轴承声学诊断研究

本仓库首页集中展示 **25.6 kHz 轴承声学八分类** 的复现、实验协议和后续研究。原 DR-Train 轨道监测项目完整保存在 [`archive/track-monitoring/`](archive/track-monitoring/)；整理前的分支状态另保存在 `archive/track-monitoring-main-20261204`。

## 当前结论

我们已经在私有轴承数据的**历史训练分区**完成八分类、时间分块、合成背景噪声及少量目标标注实验。分散在多个时间位置的标签明显改善干净条件下最困难时段的识别；在 −10/−15 dB 背景噪声下，健康与轻微故障仍是主要难点。简单调整训练噪声强度、置信度拒判和现有自动选样策略都没有稳定解决这一问题。

目前优先验证的研究方向是：**训练模型在削弱背景影响时，继续保留健康与轻微故障的判别特征。** 首轮同骨干小实验显示，普通配对一致性和类别对比目标没有稳定超过原始频谱特征。七组频段诊断显示，固定删除 2 kHz 以下信息在最困难的 −15 dB 时间块反而降低准确识别。中位数和高分位尾部等简单时间聚合也未超过均值＋标准差。只用源数据做的判别性／噪声稳定性特征筛选也没有跨标签方案的稳定收益。下一步聚焦**局部时频区域**，先核对能否同时保留类间分离与抗噪性，再决定是否投入模型训练。尚无通过大算力投入门槛的新方法，也没有独立轴承泛化或真实车载噪声鲁棒性的证据。五个时间块来自已经多次检查的开发记录，不是五个独立轴承。

| 内容 | 已完成 | 下一步 |
|---|---|---|
| 数据与标签 | 八类映射、原始划分及训练区时间块协议已核对 | 继续核实物理轴承和采集批次身份 |
| 学长方法复现 | 既有代码与实验材料保存在私有工作区；这里汇总后续八分类研究 | 依照独立协议区分复现结果与新方法结果 |
| 同条件对照 | 简单分类器、冻结 CNN、标注位置、配对噪声强度、自动选样与拒判诊断 | 检查强噪声下健康与轻微故障的频段信息 |
| 论文方向 | 已核对近年近邻方法、作者代码；同骨干训练目标、频段、时间聚合和源特征筛选诊断已完成 | 设计并检验局部时频机制 |

## 从这里阅读或运行

1. [八类标签、数据分区与证据边界](workspace/bearing_acoustic_followup/DATA_PROTOCOL.md)
2. [研究方向、最新数字和文献近邻](workspace/bearing_acoustic_followup/DIRECTION_SCREEN_20261203.md)
3. [此前实验汇总](workspace/bearing_acoustic_followup/RESULTS_20261203.md)
4. [代码与本地输入说明](workspace/bearing_acoustic_followup/README.md)
5. [2026-12-04 配对表征实验及停止理由](workspace/bearing_acoustic_followup/REPRESENTATION_PILOT_20261204.md)
6. [2026-12-04 七组频段诊断与逐类结果](workspace/bearing_acoustic_followup/FREQUENCY_GROUPS_20261204.md)
7. [2026-12-04 时间聚合诊断与停止理由](workspace/bearing_acoustic_followup/TEMPORAL_AGGREGATION_20261204.md)
8. [2026-12-04 源特征权衡诊断与停止理由](workspace/bearing_acoustic_followup/SOURCE_FEATURE_TRADEOFF_20261204.md)

实验入口位于 `workspace/bearing_acoustic_followup/project/scripts/`。把**已获授权**的轴承数组与噪声输入按说明单独放到该目录的 `project/data/`，使用 `workspace/bearing_acoustic_followup/requirements.txt` 安装依赖。CPU 可以运行现有诊断脚本；PyTorch 请按目标机器的 CPU/CUDA 环境安装。已有方向筛选依赖先前实验生成的协议记录，完整重跑按上述文档顺序进行。

仓库只保存代码、协议、结果摘要及不含逐窗信息的少量汇总。原始音频、逐窗标签/预测、样本索引、噪声片段、模型权重、论文 PDF 和个人资料均留在授权的私有存储中。

## 归档

[`archive/README.md`](archive/README.md)说明历史轨道监测材料的目录与恢复方式。归档以 Git 树对象复用原文件，未压缩、删减或改写历史正文。当前轴承研究保留原路径，既有链接和脚本相对路径仍可使用。
