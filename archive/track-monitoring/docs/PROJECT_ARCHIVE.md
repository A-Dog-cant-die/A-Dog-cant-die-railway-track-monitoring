# RAILWAY 项目梳理与归档说明

更新时间：2026-09-11

## 1. 总体判断

`D:\RAILWAY` 不是一个单一实验，而是一个长期研究工作区，混合了三条研究线、原始数据、处理后特征、实验输出、论文资料和历史脚本。建议采用“三层归档”：

1. **本地主档案**：保留完整数据和所有实验产物，供复现和继续计算。
2. **GitHub 代码仓库**：只保存代码、配置、实验说明和小型文本结果。
3. **网页对话材料包**：按当前问题选择少量 README、日志、报告和小型 JSON，不上传整盘数据。

本次没有大规模移动原始文件。原因是多个脚本仍使用 `D:\RAILWAY` 的绝对路径，且数据规模约 194 GB；直接移动会破坏现有实验路径。当前通过索引文档、Git 忽略规则和上传清单完成逻辑归档。

## 2. 顶层目录清单

| 路径 | 规模（约） | 内容 | 归档级别 |
|---|---:|---|---|
| `railwaydata/data_files/` | 174.34 GB | DR-Train 原始 MAT/GPS/加速度数据 | 本地主档案；禁止上传 |
| `railwaydata/杨政_硕士毕业论文资料/` | 1.83 GB | 论文、代码、图表和个人材料 | 私有材料；禁止上传 |
| `railwaydata/赵航宇材料归档/` | 4.19 GB | 论文、代码、MAT/Origin 数据和图表 | 私有/第三方材料；禁止上传 |
| `railwaydata/railway_papar/` | 81.8 MB | 文献 PDF、文本化论文和研究笔记 | 仅本地阅读；不上传 PDF |
| `workspace/region5/` | 约 9.15 GB | 当前主论文线和 AutoDL 产物 | 只上传源代码与文档 |
| `workspace/region8/` | 约 3.98 GB | Region 8 对照和归一化实验 | 只上传源代码与文档 |
| `workspace/region2/` | 约 247.5 MB | 点状缺陷和 BYOL/MAE/LOPO 实验 | 只上传源代码与文档 |
| `workspace/_legacy/` | 约 1.9 MB | 早期分析、旧报告和历史代码 | 本地历史归档 |
| `point_study_gpu/` | 约 3.4 MB | 可迁移 GPU 代码包 | 上传代码；不上传 `data/` 和 `pretrain/` |
| 根目录 `autodl_*.py` | 8 个脚本 | 旧版 AutoDL 上传/运行器 | 已脱敏；默认不上传 |

## 3. 三条研究线

### 3.1 Region 5：主论文线

目标是从在役列车振动中识别捣固维修区域，核心路线是：

```text
原始加速度 → GammaTone/耳蜗特征 → 噪音自校准 → LOPO 分类评估
```

关键目录：

- `workspace/region5/src/`：特征提取、噪音模块、基线、消融和鲁棒性评估。
- `workspace/region5/experiments/EXPERIMENT_LOG.md`：权威实验协议与实验状态。
- `workspace/region5/experiments/RESULTS_CONSOLIDATED.md`：结果汇总。
- `workspace/region5/experiments/RIGOR_REVIEW.md`：严格性审查与论文风险。
- `workspace/region5/data_processed/`：核心 Parquet/CSV 特征和标签，约 GB 级，不上传。

现阶段最重要的证据边界：早期不同评估协议产生的数字不可混用；主线应以统一的 LOPO、全阴性样本和固定分类器协议为准。噪音自校准模块是当前主线，不应被当作附加实验。

### 3.2 Region 8：对照和跨区域线

该目录用于分析归一化、速度/位置增益和跨区域迁移失败原因。它的价值是说明“区域噪音不同，模型不能无条件跨区域复用”，而不是单独追求一个最高分数。

### 3.3 Region 2：点状缺陷线

该目录包括点状故障、严格标签、LOPO 评估以及 BYOL/MAE/GPU 实验。`point_study_gpu/` 是从该线整理出的可迁移包，适合上传到 GPU 平台，但其特征数据仍应通过本地或受控存储传输。

## 4. 文件处置规则

### 保留并可进入 GitHub 的内容

- Python/MATLAB/Shell 源代码（去除凭据和不必要的本机运行器）。
- `README.md`、实验日志、方法说明、结果解释和配置模板。
- 小型、非敏感的示例配置或数据字段说明。

### 保留在本地、不进入 GitHub 的内容

- `railwaydata/data_files/` 下的原始 MAT/GPS/加速度文件。
- `workspace/*/data_processed/` 下的 Parquet、NPZ、HDF5、模型权重和大 CSV。
- 论文 PDF、DOC/DOCX、Origin 文件、个人毕业论文材料。
- 大量 PNG/PDF 图、AutoDL 分块和训练日志。

### 按需选择的内容

- `workspace/*/experiments/results/` 下的小型 JSON：只在需要审查某个结果时上传。
- 结果汇总 CSV：先检查是否含位置、个人信息、原始数据索引或版权受限字段。

## 5. 已执行的安全整理

根目录 8 个旧版 AutoDL 运行器原先把远程登录密码写在代码中，现已改为读取环境变量：

```powershell
$env:RAILWAY_AUTODL_PASSWORD = '<your-password>'
python .\autodl_run.py
```

这些运行器被 `.gitignore` 默认排除。由于凭据曾经以明文出现在本地脚本中，建议在远程 GPU 平台上立即更换该密码；不要把旧密码复制到聊天、README、Issue 或提交历史中。

## 6. 推荐的长期目录形态

不建议把 194 GB 数据直接和公开代码放在同一个 Git 历史中。建议最终形成：

```text
railway-track-monitoring/       # GitHub：代码 + 文档
├── README.md
├── docs/
├── point_study_gpu/             # GPU 脚本，不含特征数据
└── workspace/
    ├── region5/src/             # 主线源代码
    ├── region8/src/             # 对照源代码
    └── region2/src/             # 点状故障源代码

D:\RAILWAY\                    # 本地：完整数据与所有产物
├── railwaydata/
├── workspace/*/data_processed/
├── workspace/*/experiments/results/
└── workspace/_legacy/
```

## 7. 后续建议顺序

1. 在 GitHub 网页创建**私有**仓库 `railway-track-monitoring`。
2. 先推送本次准备的代码/文档提交，检查 GitHub 文件树，确认没有数据和凭据。
3. 将原始数据和派生特征单独备份到外置硬盘或受控对象存储，并保存校验和。
4. 继续实验时，优先完成 Region 5 的噪音模块对比、统计检验和时间/标签鲁棒性，而不是继续堆叠新的特征维度。
