# 工作记录（Chronological Log）

> 记录本项目所有已完成的工作与关键决策，按时间倒序。每条含"做了什么 / 结论 / 影响"。
> 详细实验数据见 `EXPERIMENT_LOG.md`，严格性评审见 `RIGOR_REVIEW.md`，踩坑复盘见 `PITFALLS.md`，顶层指令见 `../../CLAUDE.md`。

---

## 2026-08-16（今天）

1. **写顶层 CLAUDE.md** — 把目标/路线/数据/协议/创新/死胡同/下一步浓缩成 master prompt，解决"每次新会话重新摸索"。
2. **写 EXPERIMENT_LOG.md** — 权威实验日志，每个实验的脚本/协议/结果/状态，防止重复劳动。
3. **启动除噪 vs 原特征 PR 对比**（`eval_noise_module.py`，后台）— 决定性实验，判定噪音模块是否真提升 PR-AUC。
4. **严格性评审**（`RIGOR_REVIEW.md`）— 六维评审，Grade=Weak Reject，找出 3 critical + 4 major 硬伤。
5. **文献调研** — 确认"速度/载荷归一化"是 SHM 老问题（EOV），但"log+双向中位数抛光盲估计速度传递函数"的铁路应用未搜到；中位数抛光=Tukey 1977，CMN=语音同构做法。
6. **固化创新为具体模型** — 生成模型 `E_b(l,p)=S_b(l)·G_b(p)·H_b(l)` + 自校准算法。

## 2026-08-13

7. **整理数据** — 写入 `RESULTS_CONSOLIDATED.md` + `noise_module_diagnostic.json`（补存被杀前丢失的诊断数据）。
8. **噪音诊断完成** — 原始特征 97.5% 方差=pass 增益、83.6%=位置增益，证实"噪音淹没信号"。
9. **DL 同协议基线**（`baseline_dl_same_protocol.py`）— 修正协议（25-fold+全负），修复 Energy+Stat 列污染 bug，但 MLP/CNN 未跑完被杀。

## 2026-08-11~12

10. **CWT vs 耳蜗 vs 时频 12 特征集对比完成**（`complete_tf_cwt_comparison.json`）— 耳蜗 0.9290 领先。
11. **跨区域泛化根因分析** — 结论：R5→R8 直接迁移失败，噪音不同。
12. **用户定调** — "每个区域噪音必然不同，特征工程必然重做；噪音工程是核心模块不是附加品"。

## 2026-08-06~10

13. **全负样本基线**（`phase1a_full_negatives.json`）— 真实基线 PR=0.2697，暴露早期 0.953 虚高。
14. **特征组件消融** — ch_envelope 主导，modulation 可删。
15. **ICEEMDAN 分解** — solo 0.58，融合退化 → 死胡同。
16. **跨模态融合**（`fusion_local.json`）— 10-fold+PCA，整体偏低，非主表。
17. **AutoDL GPU 脚本** — 调参/上传/SOTA 对比，但 DL 主基线未跑完。

## 2026-08-05 之前

18. **Region 2 全套实验**（点状缺陷）— 耳蜗退化，编码器容量/MAE<BYOL 等结论（见 memory）。
19. **早期探索**（workspace/_legacy/）— GPS 里程映射、campaign 匹配、时域分析，已归档。

---

## 关键决策记录

| 日期 | 决策 | 理由 |
|---|---|---|
| 08-13 | 冻结 LOPO 25-fold + 全负 + XGBoost 为唯一协议 | 消灭 4 套不可比协议 |
| 08-13 | 噪音模块提为前端一等公民 | 97.5% 方差是噪音，不除噪结论不可信 |
| 08-12 | 放弃跨区域直接迁移 | 噪音不同，需逐区域重估 |
| 08-10 | 放弃 ICEEMDAN / 融合 / 堆维度 | 证伪或边际收益极低 |
| 08-06 | 弃用 20k 子采样结果 | 患病率 27% 被拉到 50%，PR 虚高 |
