# Region 5 证据快照（2026-09-12）

这是从本地冻结运行目录复制的小型、可随 Git 发布的证据快照。文件内容原则上保持原样；仅改变了归档目录位置和少数文件名以避免不同运行之间重名。来源相对路径、运行编号和每个快照文件的 SHA-256 见 [`SOURCE_FILES_SHA256.txt`](SOURCE_FILES_SHA256.txt)。

包含：

- 2014→2015 主结果和 AP 汇总口径审计；
- Pretransform-only、Pass-only、Raw + Pass-relative 消融；
- 最终 seed 复现检查的逐 seed、逐趟和逐日期小表；
- 位置历史基线的覆盖率和排序诊断；
- strict60 任务/标签一致性审计；
- 2013/2016 确认数据库存量审计；
- 固定 25 折 E8 的 summary 和逐折指标表。

不包含原始振动数据、维修日志、完整特征矩阵、模型权重、完整逐窗口预测、运行日志或压缩审查包。完整运行目录仍在本地 `workspace/region5/experiments/results/`，不随本仓库发布。
