"""Fixed-parameter clean linear probes on the private train-only time folds.

Diagnostic comparison of feature/classifier adequacy, not a new method or a
fair final ranking against the noise-augmented CNN. No historical validation
or test waveform is loaded. All hyperparameters are fixed before scoring.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.fft import rfft
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import sklearn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from run_internal_blocked_representation_screen import indices_for_fold

OUT = ROOT / "results" / "railway_temporal_linear_probe_20261202"
SEED = 20261202
CLASS_NAMES = ["healthy", "inner_mild", "inner_moderate", "inner_severe", "outer_mild", "outer_moderate", "outer_severe", "rolling_element"]


def raw_log_stft(x):
    window = np.hamming(512).astype(np.float32)
    raw = []
    for start in range(0, len(x), 64):
        b = np.asarray(x[start:start + 64], dtype=np.float32)
        b = b - b.mean(axis=1, keepdims=True)
        frames = np.lib.stride_tricks.sliding_window_view(b, 512, axis=1)[:, ::256, :]
        power = np.abs(rfft(frames * window, axis=-1, workers=1)) ** 2
        power = power[..., 1:].reshape(len(b), frames.shape[1], 64, 4).mean(axis=-1)
        raw.append(np.log(power + 1e-8).transpose(0, 2, 1))
    return np.concatenate(raw, axis=0)


def summaries(raw):
    normalized = (raw - raw.mean(axis=(1, 2), keepdims=True)) / (raw.std(axis=(1, 2), keepdims=True) + 1e-6)
    return {
        "raw_log_mean_std": np.concatenate([raw.mean(axis=-1), raw.std(axis=-1)], axis=1).astype(np.float64),
        "window_z_log_mean_std": np.concatenate([normalized.mean(axis=-1), normalized.std(axis=-1)], axis=1).astype(np.float64),
    }


def cnn_metrics(fold):
    rows = []
    for seed in [20261127, 20261128, 20261129]:
        name = "tfi_cd_stage1_blocked_screen_20261127" if seed == 20261127 else f"tfi_cd_confirm_seed{seed}"
        p = ROOT / "results" / name / f"timefold{fold:02d}" / f"noise_fold{fold:02d}" / f"seed{seed}" / "dynamic_log" / "complete.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        rows.append(float(obj["validation_scores"]["clean"]["macro_f1"]))
    return {"fold": fold, "macro_f1_mean_3seeds": float(np.mean(rows)), "macro_f1_sd_3seeds": float(np.std(rows, ddof=1)),
            "macro_f1_by_seed": rows, "training": "clean plus dynamically noise-augmented windows"}


def main():
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = {
        "purpose": "fixed linear diagnostic: can simple features/classifiers reduce the earliest-block clean failure?",
        "data": "private 25.6 kHz railway eight-class data; historical split==0 only",
        "folds": "same five contiguous time blocks and two-segment guards as existing CNN screening",
        "data_used": "2720 train-partition windows only; no old validation/test waveform access",
        "feature_frontend": {"window": "Hamming", "fft": 512, "hop": 256, "bands": 64, "band_definition": "rFFT non-DC bins 1..256 grouped by four; arithmetic mean power", "epsilon_log_power": 1e-8},
        "features": {
            "raw_log_mean_std": "mean and std over 49 frames separately in each of 64 unnormalized log-power bands; 128 dimensions",
            "window_z_log_mean_std": "same 128 stats after per-window z-score across all 64 bands and 49 frames, epsilon 1e-6; same normalization as CNN",
        },
        "classifiers": {
            "logistic": {"preprocess": "StandardScaler fitted on training fold only", "C": 1.0, "max_iter": 2000, "random_state": SEED, "solver": "lbfgs", "class_weight": None},
            "lda": {"preprocess": "StandardScaler fitted on training fold only", "solver": "lsqr", "shrinkage": "auto"},
        },
        "selection": "No parameter search; all four preset variants reported; no feature choice based on validation performance",
        "training_inputs": "clean only; no noise augmentation",
        "cnn_comparator": "existing 3-seed dynamic-log SmallCNN; trained with clean plus noisy windows; clean scores only; diagnostic, not an information-budget-matched final ranking",
        "limitations": ["Windows are not independent physical bearings; seeds are not independent acquisitions.", "These time blocks have already been examined and used for checkpoint selection; no blind-test claim.", "Class-specific time index does not verify shared physical acquisition context across classes."],
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "sklearn_version": sklearn.__version__,
    }
    # Written before feature computation and any fit or validation score.
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    y_all = np.load(ROOT / "data" / "bearing_labels.npy")
    split = np.load(ROOT / "data" / "bearing_split.npy")
    seg_all = np.load(ROOT / "data" / "bearing_segment.npy")
    allowed = np.flatnonzero(split == 0)
    mapped = np.load(ROOT / "data" / "bearing_signals.npy", mmap_mode="r")
    x = np.asarray(mapped[allowed], dtype=np.float32)
    del mapped
    assert len(x) == 2720 and x.shape[1] == 12800
    assert np.array_equal(np.unique(y_all[allowed]), np.arange(8))
    lookup = {int(row): i for i, row in enumerate(allowed)}
    features = summaries(raw_log_stft(x))
    y = y_all[allowed]
    metrics, predictions, confusions, receipts, warning_records = [], [], [], [], []
    comparisons = [cnn_metrics(f) for f in range(5)]
    for fold in range(5):
        train, val, segments, guards = indices_for_fold(y_all, split, seg_all, fold)
        tri = np.asarray([lookup[int(i)] for i in train])
        vi = np.asarray([lookup[int(i)] for i in val])
        assert set(train).isdisjoint(val)
        receipts.append({"fold": fold, "n_train": len(train), "n_val": len(val), "val_segments": segments, "guard_segments": guards,
                         "train_array_indices": train.tolist(), "val_array_indices": val.tolist(),
                         "train_class_counts": np.bincount(y[tri], minlength=8).tolist(), "val_class_counts": np.bincount(y[vi], minlength=8).tolist()})
        for representation, feat in features.items():
            for classifier in ["logistic", "lda"]:
                estimator = (LogisticRegression(C=1.0, max_iter=2000, random_state=SEED, solver="lbfgs")
                             if classifier == "logistic" else LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
                model = make_pipeline(StandardScaler(), estimator)
                t0 = time.time()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    model.fit(feat[tri], y[tri])
                    pred = model.predict(feat[vi])
                for w in caught:
                    warning_records.append({"fold": fold, "representation": representation, "classifier": classifier,
                                            "warning_type": w.category.__name__, "message": str(w.message)})
                cm = confusion_matrix(y[vi], pred, labels=np.arange(8))
                recall = np.diag(cm) / cm.sum(axis=1)
                row = {"fold": fold, "representation": representation, "classifier": classifier,
                       "macro_f1": float(f1_score(y[vi], pred, labels=np.arange(8), average="macro", zero_division=0)),
                       "accuracy": float(accuracy_score(y[vi], pred)), "healthy_recall": float(recall[0]), "outer_mild_recall": float(recall[4]),
                       "seconds": time.time() - t0, "n_train": len(train), "n_val": len(val),
                       "cnn_clean_macro_f1_mean_3seeds": comparisons[fold]["macro_f1_mean_3seeds"],
                       **{f"recall_class_{c}": float(recall[c]) for c in range(8)}}
                metrics.append(row)
                confusions.append({"fold": fold, "representation": representation, "classifier": classifier, "class_names": CLASS_NAMES, "matrix": cm.tolist()})
                predictions.extend({"fold": fold, "representation": representation, "classifier": classifier,
                                    "array_index": int(allowed[i]), "segment_index": int(seg_all[allowed[i]]), "class_id": int(y[i]), "prediction": int(p)}
                                   for i, p in zip(vi, pred))
                print(f"fold={fold} {representation} {classifier} macro_f1={row['macro_f1']:.4f} healthy={recall[0]:.4f} outer_mild={recall[4]:.4f}", flush=True)
    pd.DataFrame(metrics).to_csv(OUT / "fold_metrics.csv", index=False)
    pd.DataFrame(predictions).to_csv(OUT / "window_predictions.csv", index=False)
    (OUT / "confusion_matrices.json").write_text(json.dumps(confusions, indent=2), encoding="utf-8")
    (OUT / "split_receipts.json").write_text(json.dumps(receipts, indent=2), encoding="utf-8")
    (OUT / "fit_warnings.json").write_text(json.dumps(warning_records, indent=2), encoding="utf-8")
    pd.DataFrame(comparisons).to_csv(OUT / "existing_cnn_clean_comparator.csv", index=False)
    df = pd.DataFrame(metrics)
    grouped = df.groupby(["representation", "classifier"])[["macro_f1", "healthy_recall", "outer_mild_recall"]].agg(["mean", "std"])
    grouped.columns = [f"{a}_{b}" for a, b in grouped.columns]
    grouped = grouped.reset_index()
    grouped.to_csv(OUT / "five_fold_summary.csv", index=False)
    result = {"protocol": protocol, "fold_metrics": metrics, "five_fold_summary": grouped.to_dict(orient="records"),
              "existing_cnn": comparisons, "fit_warnings": warning_records, "elapsed_seconds": time.time() - started}
    (OUT / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    cn = {"raw_log_mean_std": "原始log谱均值+标准差", "window_z_log_mean_std": "逐窗标准化log谱均值+标准差"}
    lines = ["# 私有铁路数据：固定参数线性诊断", "",
             "只用历史训练分区（2,720窗），沿用已有五时间块及2窗保护间隔。每频带时间均值与标准差构成128维特征；所有超参数在评分前固定，没有调参。", "",
             "线性模型仅用干净信号训练；已有CNN同时使用动态噪声增强。下面用于判断早段信息是否可被简单表示/分类器识别，不是最终公平算法排名，也不代表噪声鲁棒性提升。", "",
             "| 输入 | 分类器 | 五折Macro-F1均值±SD | 最早块Macro-F1 | 最早块健康召回 | 最早块外圈轻度召回 |", "|---|---|---:|---:|---:|---:|"]
    for row in grouped.to_dict(orient="records"):
        early = df[(df.fold == 0) & (df.representation == row["representation"]) & (df.classifier == row["classifier"])].iloc[0]
        lines.append(f"| {cn[row['representation']]} | {row['classifier']} | {row['macro_f1_mean']:.3f} ± {row['macro_f1_std']:.3f} | {early.macro_f1:.3f} | {100*early.healthy_recall:.1f}% | {100*early.outer_mild_recall:.1f}% |")
    lines += ["", "| 时间块 | 已有CNN clean Macro-F1（三种子均值±SD） |", "|---|---:|"]
    for r in comparisons:
        lines.append(f"| {r['fold']} | {r['macro_f1_mean_3seeds']:.3f} ± {r['macro_f1_sd_3seeds']:.3f} |")
    lines += ["", "逐折线性模型评分、全部混淆矩阵、逐窗预测和分割凭据已保存。五折SD描述时间块差异，不是独立轴承间的置信区间。三个CNN种子也不增加独立采集数量。", "",
              "同一时间块已用于历史筛选和本轮诊断，不能称为新的盲测。四个固定版本全部报告，不按验证结果挑选后宣称确认性收益。", "",
              f"拟合警告数量：{len(warning_records)}。总耗时：{result['elapsed_seconds']:.1f}秒。", "",
              "复现：`python scripts/run_railway_temporal_linear_probe.py`。前端、分类器超参数与脚本SHA256记录于 `protocol.json`。"]
    (OUT / "固定参数诊断_CN.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"saved railway_temporal_linear_probe_20261202; elapsed={result['elapsed_seconds']:.1f}s warnings={len(warning_records)}", flush=True)


if __name__ == "__main__":
    main()

