"""Human-readable navigation and reproduction notes; no training."""
import argparse,shutil
from common import *
def main():
 p=argparse.ArgumentParser();p.add_argument('--run-root',required=True,type=Path);p.add_argument('--source-run',required=True,type=Path);a=p.parse_args();o=a.run_root.resolve();s=a.source_run.resolve()
 provenance={}
 for source,target in [('features/FEATURE_DEFINITIONS.json','reference/FEATURE_DEFINITIONS_V11.json'),('features/MATRIX_REGISTRY.json','reference/MATRIX_REGISTRY_V11.json'),('protocol/EXTRACTION_FREEZE.json','reference/EXTRACTION_FREEZE_V11.json'),('reports/FACTS_AND_METHODS_CN.md','reference/FACTS_AND_METHODS_V11_CN.md')]:
  dest=o/target;assert not dest.exists();shutil.copyfile(s/source,dest);assert sha(dest)==sha(s/source);provenance[target]={'source_run':s.name,'source_relative':source,'sha256':sha(dest),'role':'historical unchanged provenance; embedded relative links may point into v11'}
 dump(o/'reference/FEATURE_PROVENANCE_COPY.json',provenance)
 docs={
 'README_CN.md':'''# v12 最终交付入口

本轮完成两轮低预算稳定性与受损日期实验。固定2014训练112条、2015开发评价251条/160正例、原9个有效日期成员、标签和记录级pooled AP全部不变。任务仍是完整通行记录与已观察捣固安排日期±60天弱关联，不是物理故障或健康真值。

**没有提高完整预算最高AP**：v11纯振动0.9588539637327398保留。新P05温和截断full AP0.9540723468338819，8个低预算成员中6升2降，低预算中位数约0.8578（v11约0.7171）；P07幅值压缩8个低预算成员的三种AP均上升，但full AP降到0.8855278806904425。不存在一个已验证在所有预算、日期和域上都更优的新模型。所有下降保留。

先读[完整中文报告](reports/FINAL_REPORT_CN.md)、[最终决策](NEXT_DECISION_CN.md)、[复现说明](REPRODUCE_CN.md)、[最终验收](FINAL_ACCEPTANCE.json)。逐轮见reflections/；原训练成员诊断见diagnosis/DIAGNOSIS_AND_METHODS_CN.md。

18项处理/学习规则×2种信号输入×9个训练成员＝324个正式比较单元，不是324种独立算法。另有3个工程pilot和2个正式复训，主账本329收据、1704次fit；新目录交付入口复现另4次，总1708。所有模型数值核验通过；审计/解析/入口预算预检等工程错误及修复保留。原初计划在正式执行前已被日期支持规则修正版本替代，未执行旧概念格明确superseded。

输入是RAW136与RAW136+PCA_COMPONENT136；F13/F16/F18来源及列定义在reference/FEATURE_DEFINITIONS_V11.json。缓存与v11 SHA闭合，本轮不重新提取Region5主队列波形。M和stored_acc_samp及显式重建代理禁用，日期仅用于训练损失/预算与诊断，不是预测字段。P10/P11使用全部112训练记录的无标签特征，单列信息条件；不能把额外无标签收益称纯同信息算法优势。

跨区域实际完成12条新年份记录、36通道、12扰动条件，v11及2个v12模型合计432评分；不使用目标标签，不计算AP。新处理未显示普遍更稳。Region5独立确认仍是confirmation_inputs_missing；Region2事件语义、Region8权威映射、2016日志覆盖仍不足。见generalization/GENERALIZATION_REPORT_CN.md和final_candidates/FINDINGS_CN.md。

最终ZIP不含原始波形、完整原库、隔离PDF解析依赖、重复复现缓存或私人绝对路径配置。包内清单与外部收据校验文件SHA、CRC，并从ZIP回读全部主任务预测。解压到新目录，保留v11原包。
''',
 'REPRODUCE_CN.md':'''# v12 可复核与复现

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
''',
 'NEXT_DECISION_CN.md':'''# 下一步决策

本轮停止扩展2015参数搜索。完整预算冠军仍是v11，新的稳健处理显示明确的预算与日期取舍；低预算最差成员只有1个负日期和2条负记录，算法不能凭空补齐负类事件覆盖。

优先事项是取得不同负日期/事件及未参加选择的新批次，而不是继续选一个让这9份训练成员全部好看的规则。建议冻结v11、clip8、asinh三项作为不同取舍的候选；训练与评价单位仍必须预先声明。P10/P11可作为额外训练期无标签信息的独立研究支线，不能混入同信息条件主比较。暂不把日期特殊修补、更多随机成员或更多前端作为确认替代。

下一轮可直接使用：

“接手v12 checked交付，先核验最终SHA、FINAL_ACCEPTANCE、全部预算/日期取舍。完整预算冠军仍v11 .9588539637327398，不声称v12抬高。优先接入新收到的同传感器记录和完整目标维修日志，补齐负日期/事件多样性、±60天边界、实际采集时间、执行/取消状态、传感器轴向单位及事件/波形/GPS/采集组隔离。合格时预先冻结v11、clip8、asinh和强基线进行一次确认；若资料不合格，保留缺件状态。不得针对2015受损日期改规则，不能把公开波磨或frog任务分数并入Region5曲线。”
'''}
 for name,text in docs.items():assert not (o/name).exists();(o/name).write_text(text,encoding='utf-8')
 print(json.dumps({'documents':list(docs),'copied_provenance':len(provenance)}))
if __name__=='__main__':main()
