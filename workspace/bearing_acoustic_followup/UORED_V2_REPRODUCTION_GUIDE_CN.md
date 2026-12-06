# UORED v2 分组基线复现与恢复说明

本说明对应 `REVISED_ROUTE_20261206.md` 中的公开数据开发基线，不是私有铁路八分类结果，也不是最终外部确认。当前代码按 CPU 执行；即使安装了 CUDA 版 PyTorch，也不会自动使用 GPU。不要把原始数据、训练权重、预测、样本索引或噪声文件推送到仓库。

## 输入与环境

需要单独提供两份已获授权的数据，路径作为参数传入：

- `UORED_CSV`：UORED-VAFCLS v5 的 60 个原始 CSV 录音目录，文件名形如 `H_1_0.csv`，并含 `Acoustic` 列；其父目录需要 `download_manifest.json`，包含每个 `filename` 与 `sha256`。
- `NOISE_DIR`：本项目生成的 `noise_manifest.csv`、`noise_train.npy`、`noise_val.npy`、`noise_test.npy`。清单必须提供 source ID、类别、音频哈希、所属池和数组索引；将自动核对每折的类别、source ID、音频哈希隔离。

当前本机环境记录为 Python 3.9.21、NumPy 1.26.0、SciPy 1.13.1、pandas 2.2.3、scikit-learn 1.6.1、threadpoolctl 3.6.0、PyTorch 2.7.0、torchvision 0.22.0、psutil 7.0.0。PyTorch 和 torchvision 版本需互相兼容；这些版本是已观察到的环境，不保证其他平台数值完全一致。

## 分步运行

以下是在本目录下的示例，尖括号表示需要替换的参数值，按所用终端规则引用路径。每次正式实验使用独立输出目录。

1. 源训练侧工程预检，仅用于检查，不作为泛化结果：

```text
python project/scripts/run_uored_v2_preflight.py --uored-data <UORED_CSV> --noise-data <NOISE_DIR> --output <PREFLIGHT_OUTPUT>
```

2. 独立输出目录做一个折、一个种子、一轮的链路烟雾测试：

```text
python project/scripts/run_uored_v2_grouped_baselines.py --uored-data <UORED_CSV> --noise-data <NOISE_DIR> --output <SMOKE_OUTPUT> --smoke
```

3. 正式训练与验证：

```text
python project/scripts/run_uored_v2_grouped_baselines.py --uored-data <UORED_CSV> --noise-data <NOISE_DIR> --output <RUN_OUTPUT>
```

该程序输出 `TRAINING_COMPLETE.json` 以前不读取留出轴承录音内容或产生留出评分。五折均完成后，核对已保存的训练记录、选择规则和模型哈希：

```text
python project/scripts/audit_uored_v2_training_artifacts.py --run <RUN_OUTPUT>
```

4. 仅在所有训练完成且方法选择不再修改时，运行留出开发评估与结果审计：

```text
python project/scripts/evaluate_uored_v2_grouped_baselines.py --uored-data <UORED_CSV> --noise-data <NOISE_DIR> --run <RUN_OUTPUT>
python project/scripts/audit_uored_v2_grouped_results.py --uored-data <UORED_CSV> --run <RUN_OUTPUT>
```

第二个审计程序会核对预测与留出录音清单、逐行混淆矩阵、训练产物及物理轴承分组统计。它没有重新读取、混合和重跑所有原始波形，不能称为端到端独立复现。输出 `outer_development_predictions.json` 含逐录音标签与预测，必须留在授权存储中。

5. 环境与噪声输入可在训练前创建一次回执，训练结束后比对；首次记录不得覆盖：

```text
python project/scripts/attest_uored_v2_environment.py --noise-data <NOISE_DIR> --receipt <RECEIPT_JSON>
python project/scripts/attest_uored_v2_environment.py --noise-data <NOISE_DIR> --receipt <RECEIPT_JSON> --verify
```

正在运行的本机任务，其首份回执是在训练开始后记录的，只能约束记录时及之后的状态。输入哈希一致不等于实验结论独立有效。

## 中断恢复与资源

正式训练采用五折，每折 4 次深度拟合，每次 50 轮，加上 LR 选择。每次完整拟合结束才同时保存该次训练历史及最佳检查点哈希；重跑相同命令时，会跳过已完整保存且哈希通过的拟合。**中断在某次 50 轮拟合中间时，该次拟合会从第 1 轮重跑**，不能从最新一轮恢复优化器状态。已标记完成的折会被跳过。

恢复之前先确认旧训练进程已退出，避免两个进程同时写入同一输出目录。协议记录含主脚本和部分输入哈希，若协议不一致程序会拒绝复用该目录；辅助依赖和噪声数组还应通过环境回执检查。当前评估监视器只关联启动时的进程，训练被中断后手动恢复不会自动接管；恢复完成后按上述第 3、4 步手动审计和评分，或重新建立监视。

输出路径不要放在仓库的上传范围。保留电脑供电及运行环境，使用休眠或关机时后台训练不会继续。对已检查过的公共数据重复运行仍属于开发实验；不因重跑而变为盲测。
