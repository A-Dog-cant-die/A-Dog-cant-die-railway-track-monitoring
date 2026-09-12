# Region 5 证据索引

本索引区分“本地冻结来源”和“随仓库发布的快照”。`workspace/region5/experiments/results/` 按仓库规则默认忽略，因此不会通过链接假装这些完整运行目录已经在 GitHub 上。仓库随附的小型快照位于 [`evidence_snapshot_20260912/`](evidence_snapshot_20260912/)，其来源文件、运行编号和 SHA-256 见 [`SOURCE_FILES_SHA256.txt`](evidence_snapshot_20260912/SOURCE_FILES_SHA256.txt)。

## 主要结论与证据

| 结论/用途 | 本地冻结来源（未随仓库提供完整运行目录） | 运行编号 | 仓库快照 | 实际核验状态 |
|---|---|---|---|---|
| 2014→2015 Raw 与完整折内归一化主结果 | `workspace/region5/experiments/results/e8_region5_cross_year/run_20260912_110320/` | `run_20260912_110320` | [`summary.json`](evidence_snapshot_20260912/cross_year/summary.json)、[`cross_year_report_zh.md`](evidence_snapshot_20260912/cross_year/cross_year_report_zh.md) | 预测 CSV 已回读，指标、样本键和概率范围核验通过；输入哈希记录在 summary/manifest |
| A/B/C AP 汇总口径 | `.../e8_region5_cross_year/run_20260912_110320/audit_ap_aggregation_v002/` | `audit_ap_aggregation_v002` | [`AUDIT_REPORT_CN.md`](evidence_snapshot_20260912/cross_year/audit_ap_aggregation_v002/AUDIT_REPORT_CN.md)、[`aggregation_comparison.csv`](evidence_snapshot_20260912/cross_year/audit_ap_aggregation_v002/aggregation_comparison.csv)、[`pass_group_composition.csv`](evidence_snapshot_20260912/cross_year/audit_ap_aggregation_v002/pass_group_composition.csv) | A/C 在 `rtol=0, atol=1e-12` 下复现；B/C 使用同一 154 趟和窗口集合 |
| Pass-only 消融 | `workspace/region5/experiments/results/e8_region5_pass_only/run_20260912_114337/` | `run_20260912_114337` | [`summary.json`](evidence_snapshot_20260912/pass_only/summary.json)、[`PASS_ONLY_REPORT_CN.md`](evidence_snapshot_20260912/pass_only/PASS_ONLY_REPORT_CN.md) | 预测重新读取后指标和排序诊断核验通过 |
| Pretransform-only 对照 | `workspace/region5/experiments/results/e8_region5_pretransform_only/run_20260912_115146/` | `run_20260912_115146` | [`summary.json`](evidence_snapshot_20260912/pretransform_only/summary.json)、[`PRETRANSFORM_ONLY_REPORT_CN.md`](evidence_snapshot_20260912/pretransform_only/PRETRANSFORM_ONLY_REPORT_CN.md) | 先验处理与 Pass-only 的差异已在代码和报告中核对 |
| Raw + Pass-relative | `workspace/region5/experiments/results/e8_region5_raw_plus_pass_relative/run_20260912_122826/` | `run_20260912_122826` | [`summary.json`](evidence_snapshot_20260912/raw_plus_pass_relative/summary.json)、[`RAW_PLUS_PASS_RELATIVE_REPORT_CN.md`](evidence_snapshot_20260912/raw_plus_pass_relative/RAW_PLUS_PASS_RELATIVE_REPORT_CN.md) | 1,692 维、同一测试窗口、CSV 回读核验通过；AP 增益与 ROC-AUC/全负组取舍均保留 |
| seed 复现检查（最终有效运行） | `workspace/region5/experiments/results/e8_region5_raw_relative_seed_stability/run_20260912_132311/` | `run_20260912_132311` | [`summary.json`](evidence_snapshot_20260912/seed_stability/summary.json)、[`STABILITY_REPORT_CN.md`](evidence_snapshot_20260912/seed_stability/STABILITY_REPORT_CN.md)、[`per_seed_metrics.csv`](evidence_snapshot_20260912/seed_stability/per_seed_metrics.csv) | 42/123/456 预测逐值一致；记录为复现检查，不作为三份独立稳定性证据 |
| 位置历史基线 | `workspace/region5/experiments/results/e8_region5_position_history_baseline/run_20260912_134319/` | `run_20260912_134319` | [`summary.json`](evidence_snapshot_20260912/position_history_baseline/summary.json)、[`POSITION_HISTORY_BASELINE_REPORT_CN.md`](evidence_snapshot_20260912/position_history_baseline/POSITION_HISTORY_BASELINE_REPORT_CN.md)、[`position_coverage.csv`](evidence_snapshot_20260912/position_history_baseline/position_coverage.csv) | 评分只用 2014 标签；预测回读、覆盖率和三分支指标核验通过 |
| 标签任务语义 | `workspace/region5/experiments/results/label_task_audit/run_20260912_120845/` | `run_20260912_120845` | [`AUDIT_REPORT_CN.md`](evidence_snapshot_20260912/label_task_audit/AUDIT_REPORT_CN.md)、[`audit_summary.json`](evidence_snapshot_20260912/label_task_audit/audit_summary.json) | 日期/空间规则、多记录关联、事件与位置重叠已只读审计 |
| 标签逐窗口一致性 | `workspace/region5/experiments/results/label_consistency_audit/run_20260912_122338/` | `run_20260912_122338` | [`AUDIT_REPORT_CN.md`](evidence_snapshot_20260912/label_consistency_audit/AUDIT_REPORT_CN.md)、[`audit_summary.json`](evidence_snapshot_20260912/label_consistency_audit/audit_summary.json) | 90,687 行逐行差异为 0；连接键和圆整碰撞检查通过 |
| 独立确认数据库存量 | `workspace/region5/experiments/results/confirmation_data_inventory/run_20260912_135327/` | `run_20260912_135327` | [`CONFIRMATION_DATA_INVENTORY_CN.md`](evidence_snapshot_20260912/confirmation_data_inventory/CONFIRMATION_DATA_INVENTORY_CN.md)、[`audit_summary.json`](evidence_snapshot_20260912/confirmation_data_inventory/audit_summary.json) | 只读检查确认 2013/2016 不具备完整目标维修日志覆盖；未读取预测 |
| 固定 25 折 E8 补充记录 | `workspace/region5/experiments/results/e8_region5_lopo/run_20260912_/` | `run_20260912_`（原清单未提供标准 run_id） | [`summary.json`](evidence_snapshot_20260912/e8_lopo_25fold/summary.json)、[`per_fold_metrics.csv`](evidence_snapshot_20260912/e8_lopo_25fold/per_fold_metrics.csv) | 25 折完成；逐折指标和完整预测曾在本地回读核验，完整预测未发布 |

## 随仓库提供的代码

这些脚本是本归档直接支撑的评估或审计入口，依赖本地数据和仓库已有基础代码：

- [跨年份评估](../src/eval_noise_region5_cross_year.py)、[Pass-only](../src/eval_noise_region5_pass_only.py)、[Pretransform-only](../src/eval_noise_region5_pretransform_only.py)、[Raw + Pass-relative](../src/eval_noise_region5_raw_plus_pass_relative.py)；
- [seed 复现检查](../src/eval_noise_region5_raw_relative_seed_stability.py)、[固定 25 折 E8](../src/eval_noise_region5_lopo.py)、[单折公共逻辑](../src/eval_noise_single_fold.py)；
- [AP 汇总审计](../src/audit_cross_year_ap_aggregation.py)、[任务定义审计](../src/audit_region5_strict60_task_definition.py)、[标签一致性审计](../src/audit_region5_label_consistency.py)；
- [位置历史基线](../src/audit_region5_position_history_baseline.py)、[确认数据库存量审计](../src/audit_region5_confirmation_data_inventory.py)；
- [归一化隔离验收](../src/test_noise_normalizer_isolation.py)及其实现依赖 [noise_module.py](../src/noise_module.py)。

本轮没有修改上述算法脚本；`noise_module.py` 的既有折内接口变更作为这些脚本的直接依赖一并归档。脚本中的绝对路径是运行时本地路径约定，不代表数据已随仓库发布。

## 未随仓库发布的内容

原始振动数据、维修日志、`features_region5_cochlear_v3.parquet`、标签 CSV、完整逐窗口预测、模型权重、运行日志、压缩审查包和环境目录均保留在本地。快照中的 JSON/CSV/Markdown 是从对应运行目录复制的证据副本，不替代完整运行产物。数据来源、许可和文献引用仍待实际查证，不能从本索引推断公开发布许可。
