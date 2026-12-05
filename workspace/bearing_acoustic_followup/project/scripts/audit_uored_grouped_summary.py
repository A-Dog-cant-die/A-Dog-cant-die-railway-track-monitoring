"""Recompute UORED grouped-baseline metrics from saved fold confusion matrices."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    data = json.loads(args.summary.read_text(encoding="utf-8"))
    folds = data["folds"]
    assert len(folds) == 5 and {r["fold"] for r in folds} == set(range(5))
    matrices = []
    for row in folds:
        cm = np.asarray(row["confusion_matrix"], dtype=int)
        assert cm.shape == (5, 5) and np.all(cm >= 0) and cm.sum() == 12
        assert cm.sum(axis=1).tolist() == [4, 2, 2, 2, 2]
        true = np.repeat(np.arange(5), cm.sum(axis=1))
        pred = np.concatenate([np.repeat(np.arange(5), cm[i]) for i in range(5)])
        f1 = f1_score(true, pred, labels=range(5), average="macro", zero_division=0)
        recall = np.diag(cm) / cm.sum(axis=1)
        assert abs(f1 - row["macro_f1"]) < 1e-12
        assert abs(recall.mean() - row["balanced_accuracy"]) < 1e-12
        np.testing.assert_allclose(recall, row["class_recall"], atol=1e-12)
        assert abs(1 - recall[0] - row["healthy_false_alarm"]) < 1e-12
        assert abs(cm[1:, 0].sum() / cm[1:].sum() - row["fault_to_healthy"]) < 1e-12
        matrices.append(cm)
    pooled = np.sum(matrices, axis=0)
    np.testing.assert_array_equal(pooled, data["pooled_confusion_matrix"])
    np.testing.assert_allclose(np.diag(pooled) / pooled.sum(axis=1), data["pooled_class_recall"])
    assert abs(np.mean([r["macro_f1"] for r in folds]) - data["mean_fold_macro_f1"]) < 1e-12
    assert abs(np.std([r["macro_f1"] for r in folds], ddof=1) - data["sd_fold_macro_f1"]) < 1e-12
    assert abs(np.mean([r["balanced_accuracy"] for r in folds]) - data["mean_fold_balanced_accuracy"]) < 1e-12
    assert abs(np.mean([r["healthy_false_alarm"] for r in folds]) - data["mean_fold_healthy_false_alarm"]) < 1e-12
    print(f"AUDIT PASS: 5 folds, {pooled.sum()} records, mean Macro-F1={data['mean_fold_macro_f1']:.4f}")


if __name__ == "__main__":
    main()
