# v12 可复核与复现

所有路径使用本机实际位置。用独立Python环境运行；包内environment.json记录已用版本。无需读取大型原始波形即可复现本轮两个代表模型。先核验外部ZIP SHA和包内SHA256_MANIFEST.json；输入/模型/预测均已独立审计。

## 从缓存新训练两个代表模型

```text
PYTHON -B RUN/src/reproduce_final_v2.py --source-run RUN --output-root NEW_OUTPUT
```

NEW_OUTPUT必须位于原运行目录之外且不存在。脚本检查包内环境版本，复制已冻结输入和源码，复现两个候选并比较原251键、标签、逐位分数和指标；不调参、不追加成员。新目录原始协议保留于reference/V12_SOURCE_PROTOCOL_FREEZE.json；仅更新新运行时间/资源计数，模型参数和训练成员不变。

该入口已经实际执行，2个模型均逐位一致。最初v1入口将fit上限设4，但runner每次预留4，导致第一模型2fit后提前停止；v2将准入上限设6、实际计划仍4fit。现场和旧入口保留。`--resume`只用于同一中断目录，先核对所有输入/代码哈希并跳过已合格模型，不能跨版本混用。

## 只回读全部比较表

```text
PYTHON -B RUN/src/analyze_stability.py --run-root RUN --plan protocol/ROUND1_STABILITY_FREEZE.json --output tables/round1_new_readback
PYTHON -B RUN/src/analyze_stability.py --run-root RUN --plan protocol/ROUND2_STABILITY_FREEZE.json --output tables/round2_new_readback
```

输出目录必须不存在。原PROTOCOL_FREEZE.json保留初版设计与3工程pilot；实际第一轮是protocol/ROUND1_STABILITY_FREEZE.json，使用成员日期数/32调整正则，不借用完整训练集正负日期数。第二轮是ROUND2_STABILITY_FREEZE.json；FINAL_REPRODUCTION_FREEZE.json只复训2个代表，不替换v11最佳。

`trial_registry.csv`与trials/包含成功、复用和工程来源；`fit_ledger.jsonl`记录每次分类器/预处理调用。集成有16个构成分类器，不能按一份预测只计一次fit。每个子模型的标准化和评分尺度均只使用对应允许训练记录。P10/P11额外无标签训练112来源单列。

三种AP分别为251条原pooled AP、按日期逆记录数加权的记录AP、同日评分算术平均后56日期AP。它们不是同一种指标。日期组内单类不计算伪AUC。九成员共享开发评价，无独立检验/置信区间。日期/方向AP贡献分解不是物理因果效应。

当前2015已经多轮用于选模，复训一致仅支持工程复现。跨区域缓存扰动与公开源资格不等于同任务确认；原波形重读及资料补充要求见generalization/REPRODUCE.md。
