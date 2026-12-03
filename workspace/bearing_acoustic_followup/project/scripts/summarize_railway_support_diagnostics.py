"""Render source-grounded Chinese reports for the 2026-12-03 probes."""
from pathlib import Path
import hashlib
import json
import platform
import numpy as np
import scipy
import sklearn
import torch

ROOT = Path(__file__).resolve().parents[1]
DIRS = {
    'matched': ROOT / 'results/railway_matched_nonlinear_probe_20261203',
    'coverage': ROOT / 'results/railway_support_coverage_probe_20261203',
    'frozen': ROOT / 'results/railway_frozen_coverage_probe_20261203',
}


def select(rows, **kwargs):
    return [r for r in rows if all(r[k] == v for k, v in kwargs.items())]


def one(rows, **kwargs):
    result = select(rows, **kwargs)
    assert len(result) == 1, (kwargs, len(result))
    return result[0]


def fingerprint(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def main():
    obj = {k: json.loads((d / 'summary.json').read_text(encoding='utf-8')) for k, d in DIRS.items()}
    metrics = {k: v['fold_metrics'] for k, v in obj.items()}
    assert [len(metrics[k]) for k in DIRS] == [150, 320, 270]
    names = {'append_lda': 'LDA', 'logistic_uniform': '普通逻辑回归', 'logistic_domain_balanced': '源/支持等权逻辑回归',
             'rbf_uniform': '普通RBF SVM', 'rbf_domain_balanced': '源/支持等权RBF SVM', 'clean_only_lda_anchor': '仅干净源训练LDA（另列）',
             'original_cnn_head': '既有CNN原分类头', 'global32_balanced_lr': '冻结CNN全局32维＋等权线性头',
             'frequency256_balanced_lr': '冻结CNN保留频率256维＋等权线性头'}
    c = metrics['coverage']; f = metrics['frozen']
    table = ['| 输入条件 | 开头标注 Macro-F1 | 分散标注 Macro-F1 | 开头健康召回 | 分散健康召回 |',
             '|---|---:|---:|---:|---:|']
    for condition in ['clean', '-10dB', '-15dB']:
        a = one(c, fold=0, support_per_class=8, strategy='prefix', condition=condition, method='rbf_domain_balanced')
        b = one(c, fold=0, support_per_class=8, strategy='spread', condition=condition, method='rbf_domain_balanced')
        table.append(f"| {condition} | {a['macro_f1']:.2%} | {b['macro_f1']:.2%} | {a['healthy_recall']:.1%} | {b['healthy_recall']:.1%} |")
    coverage_lines = ['# 同标注预算下的时间覆盖诊断', '', '日期：2026-12-03。这是离线支持位置诊断，不能视为在线启动校准或新模型性能确认。', '',
        '同一类录音内，4窗支持采用块内位置0/17/34/51，8窗采用0/1/17/18/34/35/51/52；前段对照为最初4/8窗。位置在评分前固定，不按标签结果或模型预测挑选。两策略、两预算统一移除全部候选位置及左右2窗，留下每折320个共同查询窗、每类40窗。', '',
        '最早块、每类8窗、同一个源/支持等权RBF SVM：', '', *table, '',
        '分散标注同时改变时间覆盖、支持到查询的距离和噪声实现覆盖；不能把改善全部归为单一机制。它使用后期标签，是离线任务。', '',
        '## 全部最早块结果', '', '| 每类窗数 | 标注位置 | 条件 | 方法 | Macro-F1 | 健康召回 | 内圈轻度 | 外圈轻度 | 内圈重度 | 外圈重度 |',
        '|---:|---|---|---|---:|---:|---:|---:|---:|---:|']
    for r in select(c, fold=0):
        coverage_lines.append(f"| {r['support_per_class']} | {r['strategy']} | {r['condition']} | {names[r['method']]} | {r['macro_f1']:.4f} | {r['healthy_recall']:.1%} | {r['inner_mild_recall']:.1%} | {r['outer_mild_recall']:.1%} | {r['inner_severe_recall']:.1%} | {r['outer_severe_recall']:.1%} |")
    coverage_lines += ['', '## 五块均值（仅描述，不能代表五个独立轴承）', '', '| 预算 | 位置 | 条件 | 方法 | Macro-F1均值 | 各块Macro-F1 |', '|---:|---|---|---|---:|---|']
    for k in [4, 8]:
        for strategy in ['prefix', 'spread']:
            for condition in ['clean', '-10dB', '-15dB']:
                for method in ['append_lda', 'logistic_uniform', 'logistic_domain_balanced', 'rbf_uniform', 'rbf_domain_balanced'] + (['clean_only_lda_anchor'] if condition == 'clean' else []):
                    rows = select(c, support_per_class=k, strategy=strategy, condition=condition, method=method)
                    assert len(rows) == 5
                    values = [r['macro_f1'] for r in sorted(rows, key=lambda x: x['fold'])]
                    coverage_lines.append(f"| {k} | {strategy} | {condition} | {names[method]} | {np.mean(values):.4f} | {', '.join(f'{v:.4f}' for v in values)} |")
    coverage_lines += ['', '全部固定组合、逐窗预测、划分与噪声配方均保存；参见 `summary.json`、`predictions.csv`、`foldXX_receipt.json` 和独立复核 `AUDIT.json`。', '',
                       '方法主表均使用相同源训练噪声增强；clean-only LDA是不同训练配方的单独对照。本报告320查询窗与前轮464窗不同，不可跨表直接减分。']
    (DIRS['coverage'] / '标注时间覆盖结果_CN.md').write_text('\n'.join(coverage_lines), encoding='utf-8')
    frozen_table = ['| 条件 | 表示与分类头 | 最早块Macro-F1（三种子均值） | 健康召回均值 | 三种子Macro-F1范围 |', '|---|---|---:|---:|---|']
    for condition in ['clean', '-10dB', '-15dB']:
        for method in ['original_cnn_head', 'global32_balanced_lr', 'frequency256_balanced_lr']:
            rows = select(f, fold=0, strategy='spread', condition=condition, method=method)
            vals = [r['macro_f1'] for r in rows]
            assert len(rows) == 3
            frozen_table.append(f"| {condition} | {names[method]} | {np.mean(vals):.2%} | {np.mean([r['healthy_recall'] for r in rows]):.1%} | {min(vals):.2%}–{max(vals):.2%} |")
    frozen_lines = ['# 既有CNN在分散支持条件下的冻结特征诊断', '',
        '**权重曾用这些开发块标签选择训练轮次；本结果不能作为无偏确认，也不能凭它通过大算力启动门槛。** 卷积层冻结，没有新增神经网络训练。', '',
        '与时间覆盖诊断使用相同320查询、64支持、源训练样本及噪声混合。两种线性头均以同一固定C=1和源/支持等总权重拟合；源侧标准化。三组既有随机种子全部报告，原CNN头不读支持，作为不变对照。', '', *frozen_table, '',
        '相比原头，支持标签让干净条件改善，但噪声下仍不足。CNN既有预训练经历更多动态噪声，不能把与频谱统计的差值解释为等训练预算的架构优劣。三种子只体现训练变化，不是三个独立轴承重复。', '',
        '完整270个组合保留在 `fold_metrics.csv`；逐窗预测在 `predictions.csv`，每折/种子的权重哈希和轮次在相应JSON。独立核验见 `AUDIT.json`。']
    (DIRS['frozen'] / '冻结特征与分散支持_CN.md').write_text('\n'.join(frozen_lines), encoding='utf-8')
    main_lines = ['# 私有轴承数据：继续实验结果与下一步', '', '日期：2026-12-03。', '',
        '**新结论：少量标注覆盖哪些时间位置，比仅增加分类器复杂度更关键。分散标注能修复干净条件下的大部分早段失效；强噪声问题尚未解决。目前仍不启动大算力训练。**', '',
        '## 1. 这轮实际完成了什么', '',
        '故障信号全部来自你们本地25.6 kHz八分类数据。本轮仍只使用原训练分区2720个窗，未追加读取旧验证/测试轴承波形。ESC-50只提供合成背景干扰，不是替代私有数据的公开轴承数据。', '',
        '完成三组CPU实验，共740个“时间块×条件×模型/预算/策略/种子”评分组合。它们是重复测量的组合，绝不是740次独立数据采集。', '',
        '- 同条件强基线：5个固定分类器×2个标注预算×3个噪声条件×5块，共150组；回答少量标注权重和线性分界是否是主要问题。',
        '- 标注时间覆盖：开头/分散两种位置，4/8窗每类，公共320查询，主模型与单列干净LDA，共320组。',
        '- 冻结CNN：3个既有种子、5块、两种位置、3种输入、3种分类头，共270组；只重拟合简单分类头，不重训卷积网络。', '',
        '所有参数固定后评分，没有围绕本轮查询分数搜索参数；全部组合保留。已有开发块多次被查看，本轮仍是探索实验。', '',
        '## 2. 最有用的新证据', '',
        '下表是最早块、每类8个标注窗、同一个源/支持等总权重RBF SVM。两种位置使用相同320查询窗，并排除了所有支持候选及左右2窗：', '', *table, '',
        '干净时，分散标注方案的健康/内圈轻度/外圈轻度召回分别97.5%/97.5%/100%，内外圈重度均100%。说明当前频谱特征并非在干净早段完全不可分，前几秒的参考不足以代表后续变化是一个可操作的线索。', '',
        '这不是新算法增益：支持位置变了，离线可用信息的时间覆盖也变了。分散方案看到了部分查询之后的标签，不能写成启动时仅用前4秒就能达到99.37%。', '',
        '仅干净源训练的LDA在同一公共查询上，也从开头标注的Macro-F1 87.11%、健康召回22.5%，提高到分散标注的95.27%、92.5%。较简单的模型同样受益，进一步削弱了“先换更大网络”的理由。', '',
        '## 3. 强噪声仍然失败，旧CNN特征也没有解决', '',
        '分散标注下，固定等权逻辑回归在最早块−10/−15 dB的Macro-F1分别73.03%/64.87%，健康召回32.5%/30.0%；同条件等权RBF SVM为67.92%/61.76%。不能只拿干净条件99.37%代表总体鲁棒性。', '',
        '既有CNN重拟合分类头的结果如下。原卷积权重此前看过这批开发标签选择轮次，因而只作探索定位：', '', *frozen_table, '',
        '加权与非线性并不是稳定解法；分散标注解决了部分自然时间变化，却没有消除未知背景干扰的影响。当前结果不足以支持模型融合、扩大Transformer或全量重训。', '',
        '## 4. 下一步动作与投入判据', '',
        '下一轮优先验证“有限标注如何覆盖变化、噪声下何时可以可信地适配”，把两件事拆开：', '',
        '1. **确认标注位置效应。** 在训练区内部预先规定不同时间偏移的参考安排与更多噪声抽样；同次比较共用查询、波形和标注数。先确认分散参考优势不是恰好选中某几个位置或噪声片段。保留开头参考作为更严格的信息条件。',
        '2. **建立噪声下的强简单基线。** 固定原始频谱＋等权逻辑回归和分散参考；用源训练内部的时间留出选择噪声增强与参数，外层查询只评分。报告健康误报、轻度召回、重度漏诊，不能只看平均准确率。',
        '3. **若开展新表示的小型训练，重新划内部选择区。** 不再用旧CNN的最佳轮次作为确认依据。先用小网络检验特征能否在未知噪声下保住健康及轻度类别；达标后才安排大算力和更多重复。',
        '4. **大算力门槛保持不变。** 在至少两个预先规定的困难条件，相对同信息预算的强简单基线提高Macro-F1至少5个百分点，健康及两种轻度召回均达到80%，重度召回下降不超过2个百分点，正常条件不明显退步。当前未达标；纯粹改变标注位置的提升不计作新算法通过门槛。', '',
        '这些动作不依赖新增轴承数据，但最终论文仍需说明现有记录的真实采集单位，并将已有反复查看的开发结果与确认实验分开。当前支持继续小算力研究，不支持宣称一区创新或录用概率。', '',
        '## 5. 复现与检查', '',
        '在已配置Python依赖的项目目录运行：', '', '```text',
        'python scripts/run_railway_matched_nonlinear_probe.py',
        'python scripts/run_railway_support_coverage_probe.py',
        'python scripts/run_railway_frozen_coverage_probe.py',
        'python scripts/summarize_railway_support_diagnostics.py', '```', '',
        '已有完成结果会保留；逐折文件支持中断后继续。若改变参数，请新建输出版本，脚本会拒绝复用不一致的协议。文件索引：', '',
        '- [第一组完整结果与审查](results/railway_matched_nonlinear_probe_20261203/同条件强基线结果_CN.md)',
        '- [标注时间覆盖全部结果](results/railway_support_coverage_probe_20261203/标注时间覆盖结果_CN.md)',
        '- [冻结CNN特征结果](results/railway_frozen_coverage_probe_20261203/冻结特征与分散支持_CN.md)',
        '- [上一轮纠错与负结果记录](本地研究推进结果与下一步_20261202.md)', '',
        '每个结果目录提供protocol、完整组合分数、逐窗预测、划分/噪声配方、脚本快照与独立AUDIT记录。没有上传原始数据。']
    (ROOT / '私有数据继续实验结果_20261203.md').write_text('\n'.join(main_lines), encoding='utf-8')
    runtime = {k: v['runtime_seconds_this_invocation'] for k, v in obj.items()}
    receipt = {'date': '2026-12-03', 'runtime_seconds': runtime, 'metric_combinations': {k: len(v) for k, v in metrics.items()},
               'signal_sha256': fingerprint(ROOT / 'data/bearing_signals.npy'),
               'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__, 'torch': torch.__version__,
               'summary_sha256': {k: fingerprint(d / 'summary.json') for k, d in DIRS.items()},
               'all_fit_warnings': {k: len(v['warnings']) for k, v in obj.items()}}
    (ROOT / 'results/railway_support_diagnostics_20261203_receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

