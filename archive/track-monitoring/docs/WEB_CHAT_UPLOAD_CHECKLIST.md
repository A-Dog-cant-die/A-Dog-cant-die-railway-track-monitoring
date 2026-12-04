# 网页版对话上传清单

原则：按问题上传“最小充分材料”，不要把 `D:\RAILWAY` 整个文件夹或 `railwaydata/` 整包上传。当前工作区约 194 GB，整包上传既慢，也会混入原始数据、论文版权材料和个人文件。

## A. 只想让我快速理解整个项目

优先上传以下 5 个小文件：

1. `CLAUDE.md`
2. `workspace/region5/WORKSPACE_INVENTORY.md`
3. `workspace/region5/experiments/EXPERIMENT_LOG.md`
4. `workspace/region5/experiments/RESULTS_CONSOLIDATED.md`
5. `workspace/region2/experiments/SESSION_SUMMARY_2026-07-31.md`

这组文件足够建立项目地图、主线实验协议和 Region 2 GPU 后续任务的上下文。

## B. 讨论 Region 5 主论文线

在 A 组基础上按问题追加：

- `workspace/region5/experiments/RIGOR_REVIEW.md`
- `workspace/region5/experiments/archive/reports/KEY_FINDINGS.md`（如果需要补充核心发现）
- `workspace/region5/src/cochlear_features.py`
- `workspace/region5/src/noise_module.py`
- `workspace/region5/src/eval_noise_module.py`
- `workspace/region5/src/eval_cwt_compare.py`
- `workspace/region5/src/eval_full_negatives.py`
- `workspace/region5/src/eval_significance.py`

如果问题是“审查结果是否可信”，再上传对应的小型 JSON，例如：

- `workspace/region5/experiments/results/noise_module_diagnostic.json`
- `workspace/region5/experiments/results/noise_module_eval.json`
- `workspace/region5/experiments/results/significance_noise_module.json`
- `workspace/region5/experiments/results/complete_tf_cwt_comparison.json`
- `workspace/region5/experiments/results/phase1a_full_negatives.json`

不要为了讨论统计结论上传 856 MB 的 Parquet；优先上传汇总 JSON、字段说明和已生成的结果表。

## C. 讨论 Region 2 / BYOL / GPU 实验

上传：

- `point_study_gpu/README.md`
- `point_study_gpu/expB5_byol_fusion_lopo.py`
- `point_study_gpu/point_step2_byol_lopo.py`
- `point_study_gpu/method_evaluator.py`
- `point_study_gpu/run_point_study.sh`
- `workspace/region2/experiments/SESSION_SUMMARY_2026-07-31.md`
- 需要核对时再上传对应的单个小型 JSON 结果文件。

不要上传：`point_study_gpu/data/`、`point_study_gpu/pretrain/`、`.npz`、`.parquet`、`.pth` 和完整输出目录，除非当前问题确实需要逐样本计算。

## D. 需要我检查代码

只上传正在讨论的脚本及其直接依赖。例如：

```text
cochlear_features.py
noise_module.py
eval_noise_module.py
README.md
```

同时说明：运行环境、输入文件字段、期望行为、当前错误信息。不要上传包含远程密码的旧版 AutoDL 运行器。

## E. 需要我复核数据或重新计算

只有在确实需要逐样本计算时，才上传经过脱敏和裁剪的数据子集：

- 小型 CSV/Parquet 子集；
- 字段说明和单位；
- 标签定义；
- 随机抽样规则；
- 预期输出。

优先上传“最小复现样本”，不上传完整 MAT 原始数据、整套 GPS/加速度目录或个人材料。若数据来自 DR-Train 或其他第三方数据集，还要遵守数据集许可和引用要求。

## 明确不要上传

- `railwaydata/data_files/`；
- `railwaydata/杨政_硕士毕业论文资料/`；
- `railwaydata/赵航宇材料归档/`；
- `railwaydata/railway_papar/` 下的整套论文 PDF；
- 任意服务器密码、API Key、SSH 私钥、Cookie 或登录截图；
- 包含个人身份信息、未公开审稿材料或版权受限文档的压缩包。
