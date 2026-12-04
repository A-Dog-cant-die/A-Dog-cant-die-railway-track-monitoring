"""Fill the skill-scaffolded notebook and execute its code cells sequentially."""
import contextlib
import io
import json
from pathlib import Path
import platform

HERE = Path(__file__).resolve().parent


def cell(kind, source):
    result = {'cell_type': kind, 'metadata': {}, 'source': source.strip().splitlines(keepends=True)}
    if kind == 'code':
        result.update(execution_count=None, outputs=[])
    return result


def main():
    path = HERE / 'route2_demo.ipynb'
    notebook = json.loads(path.read_text(encoding='utf-8'))
    notebook['cells'] = [
        cell('markdown', '''# 路线二 Demo：事件级小样本分析与首轮迭代

问题：少数维修案例中，原始振动变化在同趟参照调整后是否仍然存在？

本 Notebook 使用真实数据输出，比较 v0 逐记录、v1 施工阶段与参照调整、v2 空间质量与同期作业筛选；另外展示少标注采集日期的开发基线。2015 已参与方法开发，结果均为探索性。
'''),
        cell('code', r'''from pathlib import Path
import json
import sys
import pandas as pd

candidates = [Path.cwd(), *Path.cwd().parents]
DEMO = next((p for p in candidates if (p / 'analysis.py').exists() and (p / 'latest_run.json').exists()), None)
if DEMO is None:
    root = next(p for p in candidates if (p / 'workspace/route2_demo/analysis.py').exists())
    DEMO = root / 'workspace/route2_demo'
sys.path.insert(0, str(DEMO))
from analysis import Config, run
print('Demo source found:', DEMO.name)
'''),
        cell('markdown', '''## 1. 配置与可复现运行

默认回读已完成运行。将 `RUN_ANALYSIS` 改为 `True` 会用新目录完整重跑，不覆盖已有实验。
前后各 60 天，排除紧邻施工的 7 天，每侧至少两个采集日期；按 250 m 共同空间块汇总。
'''),
        cell('code', r'''RUN_ANALYSIS = False
CONFIG = Config(lookback_days=60, washout_days=7, campaign_gap_days=30,
                spatial_bin_m=250, min_dates_per_side=2, seed=42)
if RUN_ANALYSIS:
    RUN = run(CONFIG)
else:
    latest = json.loads((DEMO / 'latest_run.json').read_text(encoding='utf-8'))
    RUN = DEMO / latest['run_path']
RESULT = json.loads((RUN / 'results.json').read_text(encoding='utf-8'))
print('Run:', RUN.name)
print('Windows:', RESULT['audit']['analysis_windows'], 'Trips:', RESULT['audit']['analysis_passes'])
'''),
        cell('markdown', '''## 2. 先确定可比较案例

合并规则依据日期和空间关系，筛选规则依据映射质量，不使用响应幅值或模型分数。施工阶段仍是待核验的分组，并非已经证实的独立干预。
'''),
        cell('code', r'''campaigns = pd.DataFrame(RESULT['campaigns']['v1'])
print(campaigns[['unit_id', 'start', 'end', 'record_count', 'lo', 'hi']].round(1).to_string(index=False))
print('\nGrouping sensitivity:')
print(pd.DataFrame(RESULT['grouping_sensitivity']).to_string(index=False))
'''),
        cell('code', r'''coverage = pd.DataFrame(RESULT['versions']['v2']['coverage'])
columns = ['unit_id', 'direction', 'available_pre_dates', 'available_post_dates',
           'pre_dates', 'post_dates', 'paired_passes', 'eligible', 'reason']
print(coverage[columns].to_string(index=False))
print('\n可分析施工阶段数:', coverage.loc[coverage.eligible, 'unit_id'].nunique())
'''),
        cell('markdown', '''## 3. 查看原始与参照调整后的变化

效应是日期汇总后的对数差。参照调整分支先在同一趟车内计算目标减参照，再比较前后。
区间仅是单阶段内的条件性日期重采样区间；两个方向不是两个独立维修事件。
'''),
        cell('code', r'''effects = pd.DataFrame(RESULT['versions']['v2']['effects'])
selected = effects[effects.feature == 'log_rms_z']
print(selected[['unit_id', 'direction', 'raw_log_difference', 'effect_log',
                'multiplicative_change', 'pre_dates', 'post_dates', 'ci_scope']].round(4).to_string(index=False))
print('\n数值降低不自动等于维修改善。原始幅值变化与参照调整后变化的差异需要运行条件与实际检查支持。')
'''),
        cell('markdown', '''## 4. 少标注日期开发基线

2014 训练、2015 全部窗口开发评价。三个模型使用完全相同的标注日期预算，正则化参数固定。
完整采集日期仍可能共享事件和位置，所以此处是少标签演示，不是 K 个独立事件学习。
'''),
        cell('code', r'''learning = pd.DataFrame(RESULT['label_budget'])
curve = learning.groupby(['date_budget', 'branch']).average_precision.agg(['mean', 'min', 'max'])
print(curve.round(4).to_string())
'''),
        cell('markdown', '''## 5. 独立回读验证

重算保存预测的 AP 与 ROC-AUC；核对日期抽样只来自 2014、不同预算采用嵌套日期，并保证所有分支使用同一评价样本。
'''),
        cell('code', r'''from sklearn.metrics import average_precision_score, roc_auc_score
import numpy as np

predictions = pd.read_csv(RUN / 'development_predictions.csv')
assert predictions.date_str.astype(str).str.startswith('2015').all()
assert predictions.groupby('branch').size().nunique() == 1
full_budget = learning.date_budget.max()
for branch, group in predictions.groupby('branch'):
    expected = learning[(learning.allocation == 0) & (learning.date_budget == full_budget) & (learning.branch == branch)].iloc[0]
    assert np.isclose(average_precision_score(group.label, group.score), expected.average_precision, atol=1e-12)
    assert np.isclose(roc_auc_score(group.label, group.score), expected.roc_auc, atol=1e-12)
selected_dates = pd.read_csv(RUN / 'labelled_dates.csv')
assert selected_dates.date.str.startswith('2014').all()
for allocation, group in selected_dates.groupby('allocation'):
    previous = set()
    for budget, subset in group.groupby('date_budget', sort=True):
        current = set(subset.date)
        assert len(current) == budget and previous.issubset(current)
        previous = current
print('Saved-prediction metrics, year isolation and nested date budgets: passed.')
'''),
        cell('markdown', '''## 6. 打开交互结果页与下一轮迭代

结果页允许切换版本、施工阶段、数字方向和特征，查看全部覆盖缺口，以及 AP/ROC-AUC/全负趟车评分的少标签曲线。

下一轮优先核验方向、加入速度和环境、补齐事件前后覆盖。独立事件不足时，继续增加大型模型不能补足证据。
'''),
        cell('code', r'''print('Interactive demo:', (RUN / 'demo.html').as_uri())
print('Chinese result report:', RUN / 'RESULTS_CN.md')
'''),
    ]
    notebook['metadata']['language_info']['version'] = platform.python_version()
    notebook['metadata']['route2_execution'] = 'Code cells executed sequentially in the existing Python environment; no separate Jupyter kernel.'
    namespace = {'__name__': '__notebook__'}
    count = 0
    for index, current in enumerate(notebook['cells']):
        current['id'] = f'route2-{index:03d}'
        if current['cell_type'] != 'code':
            continue
        count += 1
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            exec(compile(''.join(current['source']), f'notebook_cell_{index}', 'exec'), namespace)
        current['execution_count'] = count
        current['outputs'] = [{'output_type': 'stream', 'name': 'stdout', 'text': buffer.getvalue().splitlines(keepends=True)}]
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Prepared and sequentially executed {count} code cells: {path.name}')


if __name__ == '__main__':
    main()
