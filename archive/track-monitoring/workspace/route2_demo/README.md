# 路线二：小样本铁路振动 Demo

真实数据的事件变化分析与少标签开发基线，已完成首版和两轮方法迭代。

## 打开结果

查看 [`latest_run.json`](latest_run.json) 对应运行中的 `demo.html`。页面资源全部内嵌，双击即可打开；不需要启动服务器或联网。

稳定入口：[交互 Demo](index.html)、[中文结果](RESULTS_CN.md)、[已执行 Notebook](route2_demo.ipynb)。交互入口自动跳转到最近一次完成的运行。

## 重新运行

在项目根目录执行：

```powershell
& 'D:\anaconda\envs\myenv\python.exe' 'workspace\route2_demo\analysis.py'
& 'D:\anaconda\envs\myenv\python.exe' 'workspace\route2_demo\prepare_notebook.py'
```

每次分析创建新运行目录；`latest_run.json` 更新到最近一次完成运行。Notebook 默认回读结果，将 `RUN_ANALYSIS` 改为 `True` 可完整重跑。

当前 Notebook 的八个代码单元已在既有 Python 环境中顺序执行并保存输出，没有使用单独 Jupyter 内核。若要交互编辑，可在安装了 pandas、NumPy、PyArrow、scikit-learn、threadpoolctl、Plotly 的 Python 环境中打开。

## 三个分析版本

- **v0**：32 条候选作业记录，各自计算原始前后差。
- **v1**：按空间及时间关联归为施工阶段；同趟参照、共同空间块、日期汇总。
- **v2**：依据空间质量筛选；排除目标区域同期其他已知作业。所有覆盖不足案例仍保留。

少标签基线按完整标注日期抽样，比较九维绝对特征、绝对加趟内相对特征、位置历史。固定 2014 训练与 2015 开发评价，不调参。预算日期不是独立维修案例数。

## 已有首轮发现

32 条记录合为 3 个施工阶段。固定前后 60 天、排除施工邻近 7 天、每侧至少两个采集日期的规则下，仅一个阶段具备最低覆盖。加入相对特征提高了平均开发 AP，但位置历史仍强于本 demo 的低维分类模型。

原始幅值的明显下降在同趟参照调整后大幅减弱，支持优先核验运行条件、空间与时间混杂；不能直接将原始下降解释为维修改善。

## 验证与数据边界

```powershell
& 'D:\anaconda\envs\myenv\python.exe' -m pytest 'workspace\route2_demo\test_analysis.py' -q
```

测试包括传递式施工阶段归组、以施工完成日定义后期、共同空间块覆盖，以及同趟参照能去除共享变化并保留局部变化。Notebook 独立回读预测重算指标，并检查年份和嵌套日期预算。

所有来源文件及原有冻结结果均只读。2013/2016 因目标日志覆盖不足未纳入；本轮无可靠速度/环境协变量。数字方向与作业轨道尚未核实，参照不是健康真值，2015 不是独立确认数据。每个结果的具体范围见中文结果说明。

## 文件

| 文件 | 用途 |
|---|---|
| `analysis.py` | 数据读取、事件合并、变化分析、少标签模型与新目录运行 |
| `dashboard.py` | 离线交互页与中文结果说明 |
| `route2_demo.ipynb` | 阅读结果、复核预测与可配置重跑 |
| `test_analysis.py` | 关键分析规则的合成验收 |
| `output/run_*/` | 不同运行的 JSON、CSV、HTML、清单与结果报告 |

下一轮迭代：核实方向和事件范围，增加可靠运行协变量，补齐事件前后采样，再开展留事件分析。
