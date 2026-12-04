"""Check local-evidence aggregate records and the prespecified pilot gate."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path


def main(path: Path) -> None:
    summary = json.loads(path.read_text(encoding="utf-8"))
    rows = summary["rows"]
    assert len(rows) == 20
    by_key = {}
    for row in rows:
        key = (row["fold"], tuple(row["pair"]), row["support"])
        assert key not in by_key
        by_key[key] = row
        assert row["fold"] in range(5) and tuple(row["pair"]) in ((0, 1), (0, 4))
        assert 0 <= row["source_early_late_overlap"] <= 32
        assert 0 <= row["clean_vs_robust_overlap"] <= 32
        assert sum(row["selected_timebin_counts"]) == 32
        assert 0 <= row["selected_band_median"] <= 63
        for condition in ("clean_transfer", "noisy_transfer"):
            result = row[condition]
            assert min(result["count"]) >= 2
            assert 0 <= result["sign_agreement"] <= 1
            assert math.isfinite(result["cosine"]) and abs(result["cosine"]) <= 1 + 1e-12
    passed = []
    for fold in range(5):
        okay = True
        for pair in ((0, 1), (0, 4)):
            a = by_key[(fold, pair, "oracle_class8_offset6")]
            b = by_key[(fold, pair, "random_global64")]
            for field in ("source_early_late_overlap", "clean_vs_robust_overlap",
                          "robust_score_median", "robust_score_top32_median",
                          "selected_band_median", "selected_timebin_counts"):
                assert a[field] == b[field]
            okay &= a["source_early_late_overlap"] >= 16
            okay &= a["noisy_transfer"]["sign_agreement"] >= 0.75
            okay &= b["noisy_transfer"]["sign_agreement"] >= 0.75
        if okay:
            passed.append(fold)
    print(f"AUDIT PASS: 20 records; pilot gate passed folds={passed} ({len(passed)}/5)")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
