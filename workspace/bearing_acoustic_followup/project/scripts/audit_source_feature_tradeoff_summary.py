"""Audit the aggregate source-feature tradeoff summary without extra packages.

Usage: python scripts/audit_source_feature_tradeoff_summary.py results/.../summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main(path: Path) -> None:
    summary = json.loads(path.read_text(encoding="utf-8"))
    rows = summary["metrics"]
    assert len(rows) == 90
    assert summary["raw_anchor_previous_groups"] == 15
    keys = set()
    for row in rows:
        key = (row["fold"], row["method"], row["condition"], row["support"])
        assert key not in keys
        keys.add(key)
        matrix = row["confusion_matrix"]
        assert len(matrix) == 8 and all(len(r) == 8 and sum(r) == 22 for r in matrix)
        recall = [matrix[i][i] / 22 for i in range(8)]
        precision = []
        for i in range(8):
            column = sum(matrix[k][i] for k in range(8))
            precision.append(matrix[i][i] / column if column else 0.0)
        f1 = [
            2 * p * r / (p + r) if p + r else 0.0
            for p, r in zip(precision, recall)
        ]
        assert abs(sum(f1) / 8 - row["macro_f1"]) < 1e-12
        assert abs(sum(recall) / 8 - row["balanced_accuracy"]) < 1e-12
        assert all(abs(a - b) < 1e-12 for a, b in zip(recall, row["class_recall"]))
        assert abs(recall[0] - row["healthy_recall"]) < 1e-12
        assert abs(recall[1] - row["inner_mild_recall"]) < 1e-12
        assert abs(recall[4] - row["outer_mild_recall"]) < 1e-12
    assert len(keys) == 5 * 3 * 3 * 2
    print(f"AUDIT PASS: {len(rows)} confusion matrices; 15 prior-prediction anchors")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
