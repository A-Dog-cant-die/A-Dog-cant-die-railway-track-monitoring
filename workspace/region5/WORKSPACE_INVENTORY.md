# Region 5 Workspace Inventory — Cleanup Report

> **清理日期**: 2026-08-06 | **清理范围**: 4 个子目录，74 个文件 → 44 个活跃文件

---

## 一、目录总览

```
region5/                            ← 工作区根目录
├── WORKSPACE_INVENTORY.md           ← 【本文件】详细清单与注意事项
│
├── src/                             ← 15 活跃脚本 + 14 归档
│   ├── [数据生成] 3 个
│   ├── [评估/Ablation] 5 个
│   ├── [深度学习/AutoDL] 3 个
│   ├── [备用/实验性] 2 个
│   └── archive/                     ← 旧版本 (按类别: data_gen/ eval/ multivariant/)
│
├── experiments/                     ← 实验输出
│   ├── RESULTS_INDEX.md             ← 实验结果总目录
│   ├── KEY_FINDINGS.md              ← 论文核心发现
│   ├── *.md                         ← 5 篇研究报告
│   ├── results/                     ← 活跃结果: 5 JSON + 1 CSV
│   ├── logs/                        ← 活跃日志: 6 个 (编号 01-06)
│   ├── figures/                     ← 图表: 1 PDF
│   └── archive/                     ← 旧结果与日志 (10 JSON + 11 log)
│
├── data_processed/                  ← 5 个数据文件 (1.7GB)
│   ├── features_region5_cochlear_v3.parquet  ← 主特征 (856MB) ★
│   ├── features_iceemdan.parquet             ← ICEEMDAN (440MB)
│   ├── features_tf_fast.parquet              ← 时频基线 (379MB)
│   ├── labels_strict60_region5.csv           ← 标签 (2.6MB)
│   └── windows_region5.parquet              ← 窗口元数据 (178KB)
│
└── autodl/                          ← AutoDL GPU 部署
    ├── autodl_master.py             ← GPU 实验主程序 (31KB)
    ├── setup_and_check.sh           ← 环境安装
    ├── verify_env.py                ← 环境验证
    ├── merge_chunks.sh              ← 远端分块合并
    ├── chunks/                      ← 11 × 80MB 分块 (856MB)
    └── archive/                     ← 旧 shell 脚本
```

---

## 二、`src/` 文件详细清单

### 2.1 数据生成 (Data Generation)

| 文件 | 行数 | 用途 | 输入 | 输出 | 状态 |
|------|------|------|------|------|:--:|
| `cochlear_features.py` | ~400 | GammaTone filterbank 核心库：6 个提取器定义、ERB 尺度、cochleogram 生成 | 原始加速度信号 | 特征向量 | ✅ 核心 |
| `extract_cochlear_v3.py` | ~650 | 批量特征提取流水线 (v3)：读 raw → 生成 Cochleogram → 6 种 extractor → 合并保存 | raw 信号 (not in repo), labels, windows metadata | `features_region5_cochlear_v3.parquet` | ✅ 已完成 |
| `iceemdan_features.py` | ~1000 | ICEEMDAN 振动分解：SG 去趋势 → bandpass filterbank 分解 → IMF1-6 → 每 IMF stats + 跨 IMF 特征 | `features_region5_cochlear_v3.parquet` (只读 pass_id, center_pos, 原始需重载 raw) | `features_iceemdan.parquet` (440MB, 443d) | ✅ 已完成 |

**⚠️ 注意事项**:
- `cochlear_features.py` 是其他所有脚本的依赖，修改 extractor 定义会影响全局
- `extract_cochlear_v3.py` 需要访问原始 `.npy` 信号文件，路径硬编码在脚本内
- `iceemdan_features.py` 使用 bandpass filterbank 替代真实 EMD（PyEMD 未安装），IMF4+ 会产生极大值 (>1e100) 需在 PCA 前 clip → **已在 ablation 脚本中修复**

### 2.2 评估与 Ablation (Evaluation)

| 文件 | 行数 | 用途 | 依赖数据 | 输出 | 状态 |
|------|------|------|------|------|:--:|
| `ablation_and_robustness.py` | ~700 | 主消融实验 (Exp A-F)：特征消融、配置对比、单轴、故障类型、维度扫描、ICEEMDAN 融合 | `features_region5_cochlear_v3.parquet` | 控制台 + log 输出 (无 JSON 保存) | ✅ 已跑完 |
| `eval_full_negatives.py` | ~400 | 全负样本 (82,439) LOPO 基线：XGBoost, RF, kNN, LR, SVM | same parquet | `phase1a_full_negatives.json` | ✅ 已完成 |
| `ablation_channels_freq.py` | ~360 | 通道数消融 (4-24ch) + 频率范围对比 (post-hoc，无需重提取) | same parquet | — | ⏳ 排队中 |
| `analysis_importance.py` | ~400 | SHAP TreeExplainer + permutation importance + 按 extractor/config/axis 排名 | same parquet | — | ⏳ 排队中 |
| `baseline_timefreq_fast.py` | ~650 | 快速时频基线 (STFT, Wavelet, MFCC)，简化版 | raw 信号 | `features_tf_fast.parquet` (379MB) | ✅ 已完成 |

**⚠️ 注意事项**:
- `ablation_and_robustness.py` 有已知 bug (Exp D 解包错误，已修复；Exp F ICEEMDAN inf 溢出浮点 32，已修复)
- `ablation_channels_freq.py` 和 `analysis_importance.py` 尚未运行——数据已就绪，随时可启动
- 所有 ablation 脚本依赖 25-fold LOPO → 单次 XGBoost 跑约 2-5 分钟/实验

### 2.3 深度学习 / AutoDL

| 文件 | 行数 | 用途 | 目标平台 | 状态 |
|------|------|------|------|:--:|
| `baseline_deep_learning.py` | ~600 | 1D-CNN, CNN2x, Transformer, MLP 编码器 + BinaryClassifier, LOPO 训练 | AutoDL GPU | 🟡 等待上传 |
| `cross_modal_fusion.py` | ~600 | MultiHeadCrossAttention, ConcatFusion, GatedFusion, CrossModalFusion | AutoDL GPU | 🟡 等待上传 |
| `autodl/autodl_master.py` | ~770 | **AutoDL 一站式脚本**：包含上述所有 DL 模型 + 融合 + 训练循环，自给自足 | AutoDL GPU | 🟡 等待上传 |

**⚠️ 注意事项**:
- `autodl_master.py` 自包含所有模型代码 (内联，不 import 本地模块)，可以直接在 AutoDL 上独立运行
- DL 训练使用 30k 负样本子集 + 15 folds；Fusion 使用全 82k 负样本 + 30 folds
- 训练配置: 100 epochs, patience=15, batch_size=256, lr=1e-3
- 需要 GPU (RTX 3080 Ti, 12GB VRAM 足够)

### 2.4 备用 / 实验性

| 文件 | 行数 | 用途 | 状态 |
|------|------|------|:--:|
| `extract_ghiasi_features.py` | ~280 | 复现 Ghiasi 2024/2025 三域特征 (时域+频域+时频域) | 🟢 备用，可用于检测基线对比 |
| `meddis_synapse_model.py` | ~550 | Meddis 1986 内毛细胞突触模型 (比当前 Hilbert envelope 更复杂) | 🟢 备用，高级 IHC 模型替代方案 |
| `baseline_timefreq.py` | ~750 | 完整时频基线 (更慢但更全面) | 🟢 已被 `baseline_timefreq_fast.py` 替代 |

### 2.5 归档 (`src/archive/`)

| 子目录 | 文件 | 归档原因 |
|------|------|------|
| `data_gen/` | `cochlear_pipeline_region5.py`, `cochlear_tamping_frontend.py`, `extract_cochlear_features.py`, `auto_runner.py`, `repro_pipeline_region5.py` | 旧版提取流水线，已被 v3 替代 |
| `eval/` | `eval_lopo.py`, `eval_lopo_v2.py`, `eval_cochlear_all.py`, `eval_feature_comparison.py` | 早期评估，被 `eval_full_negatives.py` 替代 |
| `multivariant/` | `cochlear_multivariant.py`, `cochlear_multivariant_v2.py` | 多变量扫描，结果已归档到 `experiments/archive/` |
| (root) | `ablation_continue.py`, `ablation_f_only.py` | 续跑临时脚本，已完成使命 |

---

## 三、`experiments/` 文件详细清单

### 3.1 报告文档 (5 篇)

| 文件 | 大小 | 内容 | 重要性 |
|------|------|------|:--:|
| `RESULTS_INDEX.md` | 7KB | 所有实验结果的目录索引，含数据流图 | ★★★ |
| `KEY_FINDINGS.md` | 6KB | 论文 3 大核心发现 (ch_envelope 唯一性, z 轴主导, 捣固特异性) | ★★★ |
| `PUBLICATION_STRATEGY_REPORT.md` | 17KB | 论文定位：MSSP/IEEE TIM，叙事弧线，对比策略 | ★★ |
| `METHODOLOGY_INTEGRATION_REPORT.md` | 14KB | 与 Ghiasi 方法的对比：三域融合、ANOVA、CFNN | ★★ |
| `INTEGRATION_REPORT_ZHAO_YANG.md` | 12KB | 赵航宇 2023 变压器 HSNN 方法整合 | ★ |
| `EXPERIMENT_LOG.md` | 4KB | 早期实验运行日志 | ★ |

### 3.2 活跃结果 (`results/`)

| 文件 | 大小 | 实验 | 关键数据 |
|------|------|------|------|
| `cochlear_multivariant_results.json` | 256KB | 28 种 cochlear 变体全扫描 | kNN/LR/SVM 完整结果 |
| `cochlear_multivariant_summary.csv` | 3KB | 同上，CSV 汇总 | — |
| `phase1a_full_negatives.json` | 14KB | 全负样本 LOPO 基线 | XGBoost/RF 在各特征集上的 PR-AUC |
| `phase1d_tf_fast.json` | 3KB | 时频基线对比 | STFT/Wavelet/MFCC vs Cochlear |
| `phase2_iceemdan.json` | 4KB | ICEEMDAN 特征评估 (单独+融合) | ICEEMDAN solo 0.5844, fusion 拖累耳蜗 |

### 3.3 活跃日志 (`logs/`)

| 编号 | 文件 | 对应实验 | 关键结论 |
|:--:|------|------|------|
| 01 | `01_ablation_main.log` | Exp A (特征消融) + B (配置对比) + C (单轴) | ch_envelope 移除 -0.0122, z_ch_envelope 0.8926 最佳 |
| 02 | `02_ablation_continue.log` | Exp D (故障类型) + E (维度扫描) | 捣固 0.8893 vs 冲浪 0.3726 (2.4×), 25d 达全特征 98% |
| 03 | `03_ablation_fusion.log` | Exp F (ICEEMDAN 融合) | 融合后 0.8263 < 单独 0.8841, ICEEMDAN 拖后腿 |
| 04 | `04_iceemdan_extraction.log` | ICEEMDAN 提取全程 | 541/541 passes, 112,888 windows, 300min |
| 05 | `05_phase1a_full_negatives.log` | 全负样本基线 | 各特征集 XGBoost/RF 基线 |
| 06 | `06_phase1d_tf_baselines.log` | 时频基线 | STFT/Wavelet/MFCC PR-AUC |

### 3.4 图表 (`figures/`)

| 文件 | 内容 |
|------|------|
| `meddis_vs_hilbert_test.pdf` | Meddis synapse vs Hilbert envelope 对比测试图 (35KB) |

### 3.5 归档 (`archive/`)

- `archive/results/`: 10 个早期 JSON (v1 特征对比、能量/统计/组合特征、旧 LOPO 结果)
- `archive/logs/`: 11 个早期日志 (v2/v3 提取、各版本 eval、空运行的 DL/TF 日志)

---

## 四、`data_processed/` 文件详细清单

### 4.1 核心数据 (保留)

| 文件 | 大小 | 列数 | 行数 | 内容 | ⚠️ 注意事项 |
|------|------|:--:|------|------|------|
| `features_region5_cochlear_v3.parquet` | **856MB** | 904 | 112,888 | 846d cochlear + 30d energy + 24d stat + pass_id/center_pos/label | **主文件，一切实验的基础** |
| `features_iceemdan.parquet` | **440MB** | 443 | 112,888 | 441d IMF stats + pass_id/center_pos | IMF4+ 有极大值 >1e100 |
| `features_tf_fast.parquet` | **379MB** | ~200 | 112,888 | STFT/Wavelet/MFCC 特征 | 时频基线对比用 |
| `labels_strict60_region5.csv` | 2.6MB | — | — | strict60 维护标签 | 30,449 tamping + 5,583 surfacing + 0 turnout + 82,439 normal |
| `windows_region5.parquet` | 178KB | — | — | 窗口位置/pass 元数据 | 用于 join 特征与标签 |

### 4.2 已清理 (删除)

| 文件 | 大小 | 删除原因 |
|------|------|------|
| `cochlear_v3_checkpoint.parquet` | 272MB | 特征提取 checkpoint，最终文件已生成完毕 |
| `features_region5_combined.parquet` | 57MB | v1 组合特征，已被 v3 替代 |
| `features_region5_energy.parquet` | 33MB | v1 能量特征，v3 已内嵌 30d energy |

### 4.3 数据依赖关系

```
labels_strict60_region5.csv ──────────┐
windows_region5.parquet ──────────────┤
                                      ├──→ features_region5_cochlear_v3.parquet (856MB) ★
raw *.npy signals (not in repo) ──────┘         │
                                                ├──→ All ablation experiments
                                                ├──→ AutoDL experiments
                                                └──→ iceemdan_features.py
                                                          │
                                                          └──→ features_iceemdan.parquet (440MB)
```

**⚠️ 关键警告**:
- `features_region5_cochlear_v3.parquet` 是工作区的**唯一真实来源 (single source of truth)** — 所有实验都依赖它
- 855MB, 请勿删除或修改
- AutoDL 上传时已分块为 11 × 80MB (见 `autodl/chunks/`)
- ICEEMDAN 特征列有极端值 → 任何 PCA/StandardScaler 前必须 clip 到 [-1e38, 1e38]

---

## 五、`autodl/` 文件详细清单

| 文件 | 大小 | 用途 | ⚠️ 注意事项 |
|------|------|------|------|
| `autodl_master.py` | 31KB | GPU 一站式实验：DL 基线 + 跨模态融合 | 自包含，可独立运行 |
| `setup_and_check.sh` | 1KB | 安装 xgboost, sklearn, einops, pyarrow (阿里云镜像) | 需先确认 `/root/miniconda3/bin/pip` 存在 |
| `verify_env.py` | 0.4KB | 验证 torch, xgboost, pandas, sklearn 导入正常 | 上传后先运行此脚本 |
| `merge_chunks.sh` | 0.3KB | 合并 11 个分块 → 完整 parquet | 必须在 AutoDL 上运行 |
| `chunks/chunk_a*` | 11×80MB (856MB) | 分块后的 parquet | 合计必须等于 897,015,223 bytes |
| `archive/` | — | 旧版 shell 脚本 | 不再使用 |

**AutoDL 启动 SOP** (Standard Operating Procedure):
1. 用户开机 → 获取 IP:PORT:PASSWORD
2. 上传 4 个小文件: `verify_env.py`, `setup_and_check.sh`, `merge_chunks.sh`, `autodl_master.py`
3. 上传 11 个 chunk → 远端运行 `merge_chunks.sh` → 验证文件大小
4. 运行 `setup_and_check.sh` → 验证环境
5. `nohup python -u /root/autodl-tmp/autodl_master.py > /root/autodl-tmp/output/experiment.log 2>&1 &`
6. `ps aux | grep autodl_master` 确认进程存活

**⚠️ 禁止事项** (来自 [[autodl-file-transfer-rules]]):
- ❌ 禁止 paramiko SFTP 传 >100MB 文件 → 必须分块或 ssh pipe
- ❌ 禁止在用户开机后等待 >2 分钟 → 文件提前备好，一键上传

---

## 六、清理操作记录

| 操作 | 详情 |
|------|------|
| 归档旧脚本 | 14 个旧版 → `src/archive/` (按 data_gen/eval/multivariant 分类) |
| 归档旧结果 | 10 个早期 JSON → `experiments/archive/results/` |
| 归档旧日志 | 11 个早期 log → `experiments/archive/logs/` |
| 删除冗余数据 | `cochlear_v3_checkpoint.parquet` (272MB) + `features_region5_combined.parquet` (57MB) + `features_region5_energy.parquet` (33MB) = **释放 362MB** |
| 日志重命名 | 6 个活跃日志 → 01-06 编号 (按实验顺序) |
| 创建索引 | `RESULTS_INDEX.md`, `KEY_FINDINGS.md`, 本文件 |
| 大文件分块 | 855MB parquet → 11 × 80MB 块 |

---

## 七、⚠️ 全局注意事项

1. **Python 环境**: 使用 `D:\anaconda\python`，缺少 PyEMD 包（已用 bandpass filterbank 替代）
2. **SKLearn PCA 警告**: ICEEMDAN 特征有极大值 (IMF4 > 1e100)，必须在 PCA 前 clip 到 float32 范围
3. **LOPO 折叠**: 所有实验使用 25-fold LOPO，依赖 `labels_strict60_region5.csv` 中的 pass_id
4. **文件路径**: 所有脚本使用绝对路径 `d:/RAILWAY/workspace/region5/...`，迁移到其他机器需修改
5. **GPU vs CPU**: DL 实验必须在 GPU (AutoDL RTX 3080 Ti) 上运行，本地只有 CPU
6. **不要删除**: `features_region5_cochlear_v3.parquet` (856MB) — 一切实验的基础
7. **增量运行**: `ablation_channels_freq.py` 和 `analysis_importance.py` 尚未运行，数据已就绪
8. **AutoDL 启动**: 见 [[autodl-file-transfer-rules]] 铁律 — 分块上传，1 分钟内启动

---

*清单生成: 2026-08-06 | 活跃文件: 44 | 归档文件: 35 | 已删除: 3 (362MB)*
