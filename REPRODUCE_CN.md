# 复核与复现

## 最小便携复核

本包自带固定F13/F16、含M的源索引、251条评价元信息、保存预测、模型和参数。不需要重新读取原始大型波形库即可复核指标、重新训练旧MF16和最佳成对排序。`DELIVERY_MANIFEST_SHA256.json`绑定本包每个入选文件；压缩包旁另有整体SHA与校验收据。解压到新目录，不能覆盖旧运行目录。

使用本机Python环境运行，路径自行填写；所有输出另放新目录：

```text
python -B src/verify_delivery.py --run-root <解压根目录> --output-json <新的核验收据.json>
python -B src/reproduce_best.py --input-root <解压根目录> --output-root <新的复训目录>
```

第一条不训练，检查清单及490份预测，从磁盘重新计算三种AP、AUC、固定前26名负记录权重，并与本包收据比对。第二条实际新增2次Scaler和2次分类器拟合，均为训练112条固定成员。已在本轮执行过一次；交付中的 `reproduction/REPRODUCTION_RECEIPT.json`显示旧基线和最佳候选251分数最大差均为0。不要为了验证包完整性反复训练；不同软件版本必须另记为复现环境变体。

关键环境：Python3.13.7、numpy2.5.3、pandas2.2.3、scipy1.18.1、scikit-learn1.9.1；完整环境在 `environment.json`，神经与Mantis各有独立记录。若需要另建环境，在隔离环境安装这些版本；不覆盖全局Python。

## 本机完整研究重放

原始库、v3来源闭合特征、旧日期成员与v7信号缓存仍在本机运行目录。所有主要脚本以命令行根目录参数定位，具体参数见各文件 `--help`。`INPUT_FREEZE.json`保存原机取证路径；跨机须显式映射项目根目录，不能原样套用盘符。便携两模型复现完全使用包内相对路径，不依赖该原机取证路径。

R0/R1/R4—R11的参数在 `protocol/`，每项 `trials/`绑定计划、预测和模型SHA。整套阶段开发是逐轮自适应研究记录，重放不等于重新搜索，不得根据重放2015结果加配置。R2原NMF20项保留为批次传导式历史变体，严格逐记录版本为R2B。可靠性规范成员为 `reliability_all_54.csv`，不要误用16份已替代的float32结果。

神经执行/恢复见 `neural/REPRODUCE_NEURAL_CN.md`；Mantis固定官方源码commit和权重revision见 `mantis/SOURCE_AND_WEIGHT_RECEIPT.json`。包中不含预训练权重；重新取得时核对原SHA，不自动替换版本。原始块 `.npz` 和外部HDF5不在包内，重新提取需要合法原始数据；`features/records/*.json`保存逐源输入和提取收据。

模型文件仅用于本任务本地复现。查看指标不需要反序列化pickle；便携复训另提供数值参数NPZ，以便检查标准化及线性评分。

## 证据定位

- 当前关键结果：`tables/FOCAL_FULL_BUDGET.csv`，每行指向预测。
- 全部根配置与旧变体：`tables/ALL_ROOT_PREDICTION_RESULTS.csv`；神经/Mantis见各自登记。
- 所有成员结果和差值：`reliability_all_54.csv`、`tables/PAIRED_ALL_NINE_DRAWS.csv`。
- 不利日期与方向：`tables/DATE_FAILURE_CASES.csv`、`tables/DIRECTION_DEPENDENCY_DIAGNOSTICS.csv`。
- 训练、失败和修复：根目录/分支 `trial_registry.csv`、`fit_ledger.jsonl`、审计收据。原账本漏1事件的补证单列，未覆盖旧账本。
- 基线、当前预测和最终复训独立审查：`audit/v7_review_FINAL_CN.md`及其两个JSON收据。
- 跨区实测资格：`cross_region/CROSS_REGION_REPORT_CN.md`、`MINIMUM_MISSING_MATERIALS.csv`。
- 新公开资料读取：`cross_region/onboardeu_metadata/HDF5_READBACK_CN.md`。

所有490份预测包括修复前数值变体，不能相加宣称490次独立验证。确认预测0，跨区域AP预测0；v7是开发研究归档，非故障检测性能认证。
