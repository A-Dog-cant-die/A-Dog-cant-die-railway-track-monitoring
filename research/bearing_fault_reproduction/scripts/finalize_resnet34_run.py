#!/usr/bin/env python
"""Watch the long CPU run, resume from epoch checkpoints if needed, and finalize reports."""
import csv
import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "runs" / "paper_51k_sixclass_onecrop_20261122"
OUT = DATA / "resnet34_auditory_t569_s2026"
TRAIN = PROJECT / "scripts" / "train_auditory_resnet34.py"
PROGRESS = OUT / "progress.json"
METRICS = OUT / "test_metrics.json"


def save_json(path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_progress():
    try:
        return json.loads(PROGRESS.read_text(encoding="utf-8"))
    except Exception:
        return {}


def alive(pid):
    try:
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(h)
        return bool(ok and code.value == 259)
    except Exception:
        return False


def finalize():
    state = read_progress()
    if not METRICS.exists():
        save_json(OUT / "postrun_audit.json", {"status": "failed", "reason": "test_metrics.json missing; test was not rerun"})
        return
    m = json.loads(METRICS.read_text(encoding="utf-8"))
    cfg = json.loads((OUT / "run_config.json").read_text(encoding="utf-8"))
    with (OUT / "history.csv").open(encoding="utf-8", newline="") as f:
        history = list(csv.DictReader(f))
    prediction_path = OUT / "test_predictions.csv"
    if prediction_path.exists():
        with prediction_path.open(encoding="utf-8", newline="") as f:
            predictions = list(csv.DictReader(f))
    else:
        predictions = []
    pred_cm = [[0] * 6 for _ in range(6)]
    correct = 0
    for row in predictions:
        true, pred = int(row["true_label"]), int(row["predicted_label"])
        pred_cm[true][pred] += 1
        correct += int(true == pred)
    history_best = max(history, key=lambda r: float(r["validation_macro_f1"])) if history else None
    required = ["best.pt", "last.pt", "history.csv", "test_metrics.json", "test_predictions.csv",
                "training_curves.png", "test_confusion_matrix.png", "experiment_manifest.json",
                "run_config.json", "environment.json"]
    missing = [n for n in required if not (OUT / n).is_file() or not (OUT / n).stat().st_size]
    checks = {
        "all_epochs_recorded": len(history) == int(cfg["paper_recipe"]["epochs"]),
        "test_count_matches_split": int(m.get("n", -1)) == sum(cfg["split_counts"]["test"].values()),
        "confusion_matrix_count_matches": sum(map(sum, m.get("confusion_matrix", []))) == int(m.get("n", -2)),
        "prediction_rows_match_test_count": len(predictions) == int(m.get("n", -1)),
        "predictions_reproduce_confusion_matrix": pred_cm == m.get("confusion_matrix"),
        "prediction_accuracy_matches_metric": abs(correct / max(len(predictions), 1) - float(m.get("accuracy", -1))) < 1e-12,
        "selected_epoch_is_validation_macro_f1_maximum": bool(history_best) and int(m.get("selected_epoch", -1)) == int(history_best["epoch"]),
        "selected_validation_score_matches_history": bool(history_best) and abs(float(m.get("best_validation_macro_f1", -1)) - float(history_best["validation_macro_f1"])) < 1e-12,
        "expected_artifacts_present": not missing,
    }
    audit = {"status": "passed" if all(checks.values()) else "needs_review", "checks": checks,
             "missing_or_empty_files": missing, "completed_epochs": state.get("completed_epochs"),
             "selected_epoch": m.get("selected_epoch"), "test_n": m.get("n"),
             "test_accuracy": m.get("accuracy"), "test_balanced_accuracy": m.get("balanced_accuracy"),
             "test_macro_f1": m.get("macro_f1"), "confidence_intervals": m.get("confidence_intervals"),
             "test_evaluation_repeated": False, "environment_file": "environment.json"}
    save_json(OUT / "postrun_audit.json", audit)
    if audit["status"] == "passed":
        state.update({"status": "complete", "completed_epochs": len(history),
                      "target_epochs": int(cfg["paper_recipe"]["epochs"]),
                      "best_epoch": int(m["selected_epoch"]),
                      "best_validation_macro_f1": float(m["best_validation_macro_f1"]),
                      "test_accuracy": float(m["accuracy"]),
                      "test_macro_f1": float(m["macro_f1"])})
        save_json(PROGRESS, state)
    ci = m["confidence_intervals"]
    classes = ["健康", "内圈中度", "内圈重度", "外圈中度", "外圈重度", "滚动体故障"]
    manifest = OUT / "experiment_manifest.json"
    if manifest.exists():
        try:
            classes = json.loads(manifest.read_text(encoding="utf-8")).get("class_names", classes)
        except Exception:
            pass
    report = [
        "# 学长听觉前端 + ResNet34：本地复现实验", "",
        f"- 状态：训练 {state.get('completed_epochs', len(history))}/{state.get('target_epochs', 50)} 轮；验证集 Macro-F1 选中 epoch {m.get('selected_epoch')}。",
        f"- 数据：3,616 条独立源记录；训练/验证/测试=2,528/539/549。",
        f"- 模型：{cfg['paper_recipe']['architecture']}；参数量 {cfg['num_parameters']:,}。",
        f"- 训练：AdamW，lr=0.001，weight decay=0.0001，batch={cfg['paper_recipe']['batch_size']}，seed={cfg['seed']}。",
        f"- CPU 适配：逐样本 z-score 后将时间轴从 4550 点自适应平均池化至 {cfg['local_adaptations']['input_time_frames']} 点；192 个 CF 通道及完整 0.1 s 范围保留。",
        f"- 锁定测试集：n={m['n']}，Accuracy={m['accuracy']:.4f}，Balanced Accuracy={m['balanced_accuracy']:.4f}，Macro-F1={m['macro_f1']:.4f}，Macro-Precision={m['macro_precision']:.4f}，Macro-Recall={m['macro_recall']:.4f}。",
        f"- 记录级 bootstrap 95% CI：Accuracy {ci['accuracy_95ci'][0]:.4f}–{ci['accuracy_95ci'][1]:.4f}；Macro-F1 {ci['macro_f1_95ci'][0]:.4f}–{ci['macro_f1_95ci'][1]:.4f}。",
        "- 六类顺序：" + "、".join(classes) + "。",
        "- 测试集仅在 checkpoint 选定后评估一次；本报告整理没有重复测试。环境信息见 `environment.json`，产物核对见 `postrun_audit.json`。", "",
        "## 复现边界", "",
        "这是基于现有数据的适配复现，不等同于论文原始数据及逐样本预处理上的逐位复现。现有信号采样率为 25.6 kHz，适配到六分类并重采样至 51.2 kHz；每条独立源记录固定选取一个 0.1 s 窗口。为适配本地 CPU，听觉时间轴由 4550 点池化至指定帧数。完整听觉特征缓存、192 个 CF 通道、源记录分组划分和锁定测试集均保留。", "",
        "## 输出文件", "",
        "- `best.pt`：验证集 Macro-F1 最优模型；`last.pt`：断点续训状态。",
        "- `history.csv`、`training_curves.png`：训练逐轮记录与曲线。",
        "- `test_metrics.json`、`test_predictions.csv`、`test_confusion_matrix.png`：最终测试结果。",
        "- `run_config.json`、`environment.json`、`experiment_manifest.json`、`postrun_audit.json`：配置、环境、输入哈希与产物核对。",
    ]
    (OUT / "EXPERIMENT_REPORT_CN.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    note = "通过" if audit["status"] == "passed" else "需要检查：" + "、".join(missing)
    (DATA / "PROGRESS_CN.md").write_text(
        f"# 学长听觉前端 + ResNet34 实验进度\n\n更新时间：2026-11-23\n\n"
        f"- 数据：3,616 条独立源记录，六类标签 0–5；源记录分组训练/验证/测试 2,528/539/549。\n"
        f"- 模型：Conv2d(1→3, 1×1) + 随机初始化 ResNet34；AdamW，lr=0.001，weight decay=0.0001，batch=8，seed=2026。\n"
        f"- 计算：CPU；逐样本 z-score 后将时间维 4550 点池化至 569 点，保留 192 个 CF 通道和 0.1 秒完整窗口。\n"
        f"- 结果：训练 {state.get('completed_epochs', len(history))}/50 轮；最佳 epoch={m.get('selected_epoch')}。Accuracy={m['accuracy']:.4f}，Balanced Accuracy={m['balanced_accuracy']:.4f}，Macro-F1={m['macro_f1']:.4f}。\n"
        f"- 95% CI：Accuracy {ci['accuracy_95ci'][0]:.4f}–{ci['accuracy_95ci'][1]:.4f}；Macro-F1 {ci['macro_f1_95ci'][0]:.4f}–{ci['macro_f1_95ci'][1]:.4f}。\n"
        f"- 产物审计：{note}。测试集没有重复评估；STFT、Mel、CWT 不属于本次运行。\n\n"
        f"复现边界：这是现有 25.6 kHz 数据适配到六分类后的复现，不是原论文原始数据上的逐位复现；为适配本机 CPU，将听觉时间轴池化至 569 点。\n\n"
        f"结果目录：`runs/paper_51k_sixclass_onecrop_20261122/resnet34_auditory_t569_s2026/`\n",
        encoding="utf-8")


def main():
    pid = int(sys.argv[1])
    retries = 0
    command = [sys.executable, "-u", str(TRAIN), "--epochs", "50", "--batch-size", "8",
               "--time-frames", "569", "--threads", "12", "--seed", "2026"]
    log_path = OUT / "supervisor.log"
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"Supervisor active; initial pid={pid}\n")
        while True:
            state = read_progress()
            if state.get("status") == "complete":
                finalize()
                log.write("Training complete; report and artifact audit finalized.\n")
                return
            if alive(pid):
                time.sleep(30)
                continue
            if METRICS.exists():
                finalize()
                log.write("Process exited after test metrics existed; evaluation was not repeated.\n")
                return
            if retries >= 3:
                save_json(OUT / "postrun_audit.json", {"status": "failed", "reason": "process exited repeatedly before locked-test evaluation", "restart_attempts": retries})
                log.write("Restart limit reached.\n")
                return
            with (OUT / "training.log").open("ab") as stdout, (OUT / "training.err").open("ab") as stderr:
                child = subprocess.Popen(command, cwd=str(PROJECT), stdout=stdout, stderr=stderr,
                                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            pid = child.pid
            retries += 1
            log.write(f"Resumed from last epoch checkpoint, pid={pid}, attempt={retries}\n")
            time.sleep(30)


if __name__ == "__main__":
    main()
