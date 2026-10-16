# Region 5 训练数据补充包

本包用于另一台电脑上的固定特征算法比较，补充此前仅含文档和脚本的交接包。解压后使用包内相对路径，无需原作者的盘符或目录结构。数据用于授权协作者之间的研究交接，未核实第三方数据再发布许可，不应直接上传公开仓库。

## 文件用途

| 相对路径 | 用途 |
|---|---|
| `data/features_region5_cochlear_v3.parquet` | 112,888 行窗口特征；904 列包含标识和其他特征 |
| `feature_columns.json` | 冻结模型实际使用的846列，已按历史规则排序 |
| `data/labels_strict60_region5.csv` | 维修关联记录，并非已连接好的全窗口0/1标签 |
| `data/windows_region5.parquet` | 日期、方向、位置及窗口边界 |
| `tables/maintenance_event_spatial_candidates_all.csv` | 180条维修事件候选映射 |
| `tables/location_spatial_mapping_candidates.csv` | 74条地点映射 |
| `tables/three_type_location_campaigns.csv` | 52条活动汇总 |
| `DATA_INFO.json` | 实测形状、年度计数及冻结清单核对状态 |
| `MANIFEST_SHA256.txt` | 全部载荷哈希，清单不包含自身 |
| `verify_package.py` | 只读、跨平台的哈希核验工具 |

这三张对应表包含原维修记录的派生字段和文字摘录；本包没有单独打包原始维修日志。也不包含原始振动、GPS记录、轨道几何、模型权重或历史归一化矩阵。

## 接手顺序

1. 完整解压，在包目录执行 `python verify_package.py`。此步骤只依赖 Python 标准库。
2. 数据读取需 NumPy、pandas 和 PyArrow。原执行环境曾使用 Python 3.9.21、NumPy 1.26.0、pandas 2.2.3、PyArrow 21.0.0；跨环境重现需另行验收。
3. 读取 `feature_columns.json`，按清单顺序选择模型输入，保留原始行索引和窗口标识。不要把日期、位置、事件ID或全部904列直接作为振动模型输入。
4. 特征表以 `(pass_id, round(center_pos, 1))` 连接标签。先从标签记录筛选 `maintenance_type` 包含 `tamping` 的记录，将匹配键置1，其余特征窗口置0；应保留全部负样本。不能把标签表行数当作总样本数，也不能直接运行带隐含负采样的旧接口。
5. 原冻结比较使用2014训练、2015开发评价。预期2014有43,074窗口、16,110正例；2015有47,613窗口、14,339正例。两年合计90,687窗口。2013/2016保留在源表里用于溯源，其零目标正例不能当作健康确认。
6. 新算法搜索必须先冻结分组/时间划分和预算；Scaler、PCA、填补和特征选择只能在训练折拟合。记录训练组和标注预算，窗口数量不等于独立样本数量。

## 读取示例（不训练）

在解压目录启动 Python 后：

```python
import json
from pathlib import Path
import pandas as pd

root = Path.cwd()
cols = json.loads((root / 'feature_columns.json').read_text(encoding='utf-8'))
features = pd.read_parquet(root / 'data/features_region5_cochlear_v3.parquet',
                           columns=['pass_id', 'center_pos'] + cols)
labels = pd.read_csv(root / 'data/labels_strict60_region5.csv')
assert len(cols) == 846
assert len(features) == 112888
```

Parquet文件大小不等于运行内存需求。读取、副本、并行搜索和模型可能额外占用内存，应先小规模试跑再确定并行度。

## 研究边界

strict60是维修日期前后60天的关联标签；空间外扩规则为75米。当前任务是维修记录关联窗口识别。2015年已经参与方法开发，不得重新命名为未触碰确认集。涉及全趟统计的表示用于离线整趟分析。

本次仅打包原有文件、核对哈希和窗口计数，未训练模型或重新审核全部信号处理过程。文件与冻结运行一致不代表全部物理假设已经验证。后续若改变切窗或信号前端，需要单独访问原始数据。
