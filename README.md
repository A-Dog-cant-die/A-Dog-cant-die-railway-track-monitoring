# Railway Track Monitoring Workbench

本仓库对应 `D:\RAILWAY` 下的铁路轨道状态监测研究工作区，围绕 DR-Train 轻轨振动数据，开展耳蜗特征、噪音自校准、轨道维修/故障识别以及跨区域泛化研究。

## 研究主线

- **Region 5：主论文线**：用 GammaTone/耳蜗前端和噪音自校准方法识别捣固维修区域。
- **Region 8：对照与跨区域分析**：验证归一化方法和区域间噪音差异。
- **Region 2：点状缺陷研究**：点状故障、LOPO 评估、BYOL/MAE/GPU 实验。
- **历史归档**：早期 GPS/里程映射、特征探索和未采用方法保存在 `workspace/_legacy`。

## 目录导航

| 路径 | 作用 | 是否适合上传 GitHub |
|---|---|---|
| `docs/` | 项目归档、上传边界和网页对话清单 | 是 |
| `workspace/region5/src/` | 主论文线源代码 | 仅上传代码 |
| `workspace/region2/src/` | 点状缺陷与 GPU 实验源代码 | 仅上传代码 |
| `workspace/region8/src/` | Region 8 对照代码 | 仅上传代码 |
| `point_study_gpu/` | 可迁移的 GPU 实验脚本 | 上传脚本和 README，不上传数据 |
| `workspace/*/experiments/*.md` | 实验日志、结果解释和严格性审查 | 可上传 |
| `railwaydata/` | 原始数据、MAT 文件、论文和个人材料 | 不上传 |
| `workspace/*/data_processed/` | Parquet/NPZ/HDF5/CSV 等派生数据 | 不上传 |
| `workspace/*/experiments/results/` | JSON/CSV/模型结果 | 默认不上传，按需挑选 |

## 当前重要结论

Region 5 的现有记录显示：需要先固定统一的 LOPO + 全阴性样本评估协议，再判断耳蜗特征和噪音模块的真实收益；Region 2 的现有记录显示，点状缺陷与捣固类维修的有效特征并不相同，不能直接跨区域复用模型。

这些结论及其证据边界以 `workspace/region5/experiments/EXPERIMENT_LOG.md`、`RESULTS_CONSOLIDATED.md` 和 `RIGOR_REVIEW.md` 为准。

## 重要说明

本地工作区约 194 GB，其中绝大部分是原始振动数据和历史材料。本仓库的 GitHub 版本应保持为“代码 + 文档 + 小型配置”，不把原始数据、论文 PDF、个人材料或训练产物提交到远程仓库。完整归档策略见 [`docs/PROJECT_ARCHIVE.md`](docs/PROJECT_ARCHIVE.md)。

网页对话所需的最小文件集合见 [`docs/WEB_CHAT_UPLOAD_CHECKLIST.md`](docs/WEB_CHAT_UPLOAD_CHECKLIST.md)。
