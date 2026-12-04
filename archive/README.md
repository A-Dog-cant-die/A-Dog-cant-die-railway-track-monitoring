# 历史项目归档

`track-monitoring/` 保存本仓库在 2026-12-04 整理前的 DR-Train 轨道监测材料。整理前 `main` 的分支状态保存在 `archive/track-monitoring-main-20261204`。该目录用于检索旧 Region 2/5/8、AutoDL、点状缺陷和研究报告，不作为当前轴承声学八分类的运行入口。

| 归档位置 | 内容 |
|---|---|
| `track-monitoring/workspace/region5/` | 捣固维修与耳蜗特征主线 |
| `track-monitoring/workspace/region8/` | 跨区域、归一化对照 |
| `track-monitoring/workspace/region2/` | 点状缺陷与原 GPU 实验 |
| `track-monitoring/workspace/_legacy/`、`route2_demo/` | 历史探索及演示 |
| `track-monitoring/docs/`、根目录报告 | 旧项目说明、论文材料和归档策略 |
| `track-monitoring/local_training_20261015/`、`point_study_gpu/`、`bidirectional_event_probe_20261015/` | 旧训练与移植包 |

整理前的完整 Git 根树：`63e56f09dd42b9fd5bf7dbbda1102074602bc3cf`，对应轴承分支提交 `4212b520b65226d864fbf4eed4ac019904c1004d`。归档仅从其 `workspace/` 中剔除了仍在当前路径使用的 `bearing_acoustic_followup/`；其他 Git 条目按原树对象保存。形成的归档子树 `56c0cc2440a3905d1a9ed2cce98bfb84a283cf40` 与原 `main` 分支根树完全相同，这是逐对象保存的校验。需要完全恢复整理前目录时，直接检出上述提交；需要单独恢复某个历史文件时，按 `archive/track-monitoring/` 下的同名相对路径复制。

此归档只涉及 Git 已跟踪的代码和文档。本地未提交文件、原始数据与模型产物没有被移动或上传；它们仍按各自原路径和访问权限保存。
