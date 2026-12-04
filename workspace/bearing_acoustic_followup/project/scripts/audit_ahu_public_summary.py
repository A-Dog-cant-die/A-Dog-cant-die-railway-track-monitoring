"""Recompute four-class metrics from AHU aggregate confusion matrices.

Usage: python scripts/audit_ahu_public_summary.py summary.json [summary.json ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def audit(path: Path) -> None:
    summary = json.loads(path.read_text(encoding="utf-8"))
    rows = summary["metrics"]
    assert len(rows) in (18, 27, 36, 54, 108)
    keys = set()
    for row in rows:
        key = (row["heldout_fault_type"], row["heldout_speed"],
               row.get("condition", "clean"), row["mode"])
        assert key not in keys
        keys.add(key)
        matrix = row["confusion_matrix"]
        assert len(matrix) == 4 and all(len(r) == 4 and sum(r) == 40 for r in matrix)
        correct = [matrix[i][i] for i in range(4)]
        recall = [v / 40 for v in correct]
        precision = []
        for i in range(4):
            column = sum(matrix[j][i] for j in range(4))
            precision.append(correct[i] / column if column else 0.0)
        f1 = [2 * p * r / (p + r) if p + r else 0.0
              for p, r in zip(precision, recall)]
        assert abs(sum(f1) / 4 - row["macro_f1"]) < 1e-12
        assert abs(sum(recall) / 4 - row["balanced_accuracy"]) < 1e-12
        assert all(abs(a - b) < 1e-12 for a, b in zip(recall, row["class_recall"]))
        assert abs(1 - recall[0] - row["healthy_false_alarm"]) < 1e-12
        assert abs(sum(matrix[i][0] for i in (1, 2, 3)) / 120
                   - row["fault_to_healthy"]) < 1e-12
    print(f"AUDIT PASS: {path.name}: {len(rows)} confusion matrices")


if __name__ == "__main__":
    for item in sys.argv[1:]:
        audit(Path(item))
