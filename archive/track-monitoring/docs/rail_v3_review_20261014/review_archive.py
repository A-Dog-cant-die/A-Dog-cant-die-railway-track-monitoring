"""Read the delivered ZIP only; independently check hashes and saved metrics.

Uses NumPy and the standard library. Does not import delivery code or fit models.
"""
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys
import zipfile

import numpy as np

ROOT = "rail_frontend_screening_20261013_v3/"
ARCHIVE = Path(__file__).resolve().parents[2] / "rail_frontend_screening_20261013_v3_delivery_checked.zip"
OUT = Path(__file__).resolve().parent


def rows(z, name):
    return list(csv.DictReader(io.StringIO(z.read(ROOT + name).decode("utf-8-sig"), newline="")))


def ap(y, score, weights=None):
    y = np.asarray(y, dtype=np.float64)
    score = np.asarray(score, dtype=np.float64)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=np.float64)
    order = np.argsort(-score, kind="stable")
    ss, yy, ww = score[order], y[order], w[order]
    ends = np.r_[np.flatnonzero(ss[:-1] != ss[1:]), len(ss) - 1]
    positives = np.cumsum(yy * ww)[ends]
    total = np.cumsum(ww)[ends]
    increments = np.diff(np.r_[0.0, positives])
    return float(np.sum(increments * positives / total) / positives[-1])


def metric_values(pred):
    y = np.array([int(r["label"]) for r in pred])
    score = np.array([float(r["score"]) for r in pred], dtype=np.float64)
    assert np.isfinite(score).all()
    groups = defaultdict(list)
    for i, r in enumerate(pred):
        groups[r["calendar_date"]].append(i)
    assert all(len(set(y[g])) == 1 for g in groups.values())
    weights = np.array([1.0 / len(groups[r["calendar_date"]]) for r in pred])
    dates = sorted(groups)
    date_y = [y[groups[d][0]] for d in dates]
    # The frozen definition preserves exact ties for a date whose record scores
    # are all identical, rather than creating rounding differences by summing.
    date_score = []
    for d in dates:
        values = score[groups[d]]
        date_score.append(float(values[0] if np.all(values == values[0]) else np.mean(values, dtype=np.float64)))
    positive = score[y == 1][:, None]
    negative = score[y == 0][None, :]
    auc = float(np.mean((positive > negative) + 0.5 * (positive == negative)))
    cutoff = np.sort(score)[-26]
    above, boundary = score > cutoff, score == cutoff
    capacity = (26 - int(above.sum())) / int(boundary.sum())
    top26 = float(np.sum((y == 0) & above) + capacity * np.sum((y == 0) & boundary))
    return {"pooled_AP": ap(y, score), "ROC_AUC": auc,
            "date_equal_weight_AP": ap(y, score, weights),
            "date_decision_AP": ap(date_y, date_score), "top26_negative_weight": top26}


def main():
    errors = []
    recomputed = []
    verified_metrics = {}
    max_error = defaultdict(float)
    archive_sha_before = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    with zipfile.ZipFile(ARCHIVE) as z:
        names = z.namelist()
        assert len(names) == len(set(names)), "Duplicate archive entry names"
        manifest = json.loads(z.read(ROOT + "DELIVERY_MANIFEST_SHA256.json"))["files"]
        actual = {n[len(ROOT):] for n in names if n.startswith(ROOT) and not n.endswith("/")}
        assert actual == set(manifest) | {"DELIVERY_MANIFEST_SHA256.json"}
        for name, expected in manifest.items():
            data = z.read(ROOT + name)
            if hashlib.sha256(data).hexdigest() != expected["sha256"] or len(data) != expected["bytes"]:
                errors.append({"file": name, "error": "manifest mismatch"})
        registry = json.loads(z.read(ROOT + "features/MATRIX_REGISTRY.json"))
        for r in registry:
            matrix = np.load(io.BytesIO(z.read(ROOT + r["matrix_file"])), allow_pickle=False)
            assert matrix.shape == (455, int(r["dimensions"])) and np.isfinite(matrix).all()
        index = rows(z, "features/index.csv")
        assert len({r["variant_id"] for r in index}) == 455
        assert {int(r["matrix_row_index"]) for r in index} == set(range(455))
        formal = rows(z, "formal_results_all.csv")
        successful = [r for r in formal if r["status"] in ("success", "reused")]
        assert len(successful) == 901
        split = rows(z, "inputs/split_manifest.csv")
        # The reference cohort is defined by the frozen split, not a first model.
        sides = Counter(r["side"] for r in split)
        eval_rows = [r for r in split if r["side"] == "evaluation"]
        assert len(eval_rows) == 251, sides
        reference = {r["variant_id"]: r for r in eval_rows}
        metadata_fields = ("label", "calendar_date", "direction", "pass_id",
                           "gps_numeric_group_sha256", "joint_c1_c2_c3_numeric_sha256",
                           "acquisition_split_group", "candidate_event_ids_set_json",
                           "target_event_ids_set_json")
        for r in successful:
            data = z.read(ROOT + r["prediction_file"])
            assert hashlib.sha256(data).hexdigest() == r["prediction_sha256"]
            pred = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))
            keys = [p["variant_id"] for p in pred]
            assert len(keys) == len(set(keys)) == 251 and set(keys) == set(reference)
            assert sum(int(p["label"]) for p in pred) == 160
            for p in pred:
                ref = reference[p["variant_id"]]
                for field in metadata_fields:
                    assert p[field] == ref[field], (r["trial_id"], field, p["variant_id"])
                for field in ("trial_id", "model", "frontend_id", "representation"):
                    assert p[field] == r[field], (r["trial_id"], field)
            values = metric_values(pred)
            verified_metrics[r["trial_id"]] = values
            item = {"trial_id": r["trial_id"], **values}
            for key, value in values.items():
                delta = abs(value - float(r[key]))
                item[key + "_absolute_error"] = delta
                max_error[key] = max(max_error[key], delta)
                if delta > 1e-12:
                    errors.append({"trial_id": r["trial_id"], "metric": key,
                                   "recomputed": value, "saved": float(r[key]), "absolute_error": delta})
            recomputed.append(item)
        screen = rows(z, "all_frontend_model_screening_results.csv")
        qualified = rows(z, "QUALIFIED_ALL_AP_GT_070.csv")
        computed_q = {(r["frontend_id"], r["model"]) for r in screen
                      if verified_metrics[r["trial_id"]]["pooled_AP"] > 0.70}
        assert len(screen) == 162 and len(computed_q) == 35
        assert computed_q == {(r["frontend_id"], r["model"]) for r in qualified}
        assert len({(r["frontend_id"], r["model"]) for r in screen}) == 162
        paired = rows(z, "quality_metadata_paired_analysis.csv")
        by_branch = {(r["frontend_id"], r["model"], r["representation"], r["draw_id"]): r for r in successful}
        draw_ids = {"b010_r2", "b010_r3", "b025_r1", "b025_r2", "b025_r3",
                    "b050_r1", "b050_r2", "b050_r3", "b100_r1"}
        assert len(paired) == 315
        assert {(r["frontend_id"], r["model"], r["draw_id"]) for r in paired} == {
            (f, m, d) for f, m in computed_q for d in draw_ids}
        sign_counts = {}
        # Check differences against the independent values; count stored differences
        # after this check to preserve the package's exact floating-point tie convention.
        for p in paired:
            branches = {}
            for rep in ("S", "MF"):
                rr = by_branch[(p["frontend_id"], p["model"], rep, p["draw_id"])]
                branches[rep] = verified_metrics[rr["trial_id"]]
            for alias, f, rep in (("M", "M", "M"), ("F1", "01", "S")):
                rr = by_branch[(f, p["model"], rep, p["draw_id"])]
                branches[alias] = verified_metrics[rr["trial_id"]]
            for metric in max_error:
                for a, b in (("MF", "S"), ("S", "M"), ("MF", "M"), ("S", "F1"), ("MF", "F1")):
                    col = "delta_" + metric + "_" + a + "_minus_" + b
                    difference_error = abs(float(p[col]) - (branches[a][metric] - branches[b][metric]))
                    if difference_error > 2e-12:
                        errors.append({"paired_frontend": p["frontend_id"], "model": p["model"],
                                       "draw": p["draw_id"], "column": col,
                                       "absolute_error": difference_error})
        for comp in ("MF_minus_S", "S_minus_M", "MF_minus_M"):
            for metric in ("pooled_AP", "date_equal_weight_AP", "date_decision_AP"):
                vals = [float(p["delta_" + metric + "_" + comp]) for p in paired]
                sign_counts[metric + ":" + comp] = {"positive": sum(v > 0 for v in vals),
                    "negative": sum(v < 0 for v in vals), "tied": sum(v == 0 for v in vals)}
        examples = []
        for f, model, rep in (("M", "LR", "M"), ("01", "TabICL", "S"),
                              ("16", "LR", "MF"), ("16", "TabICL", "S"),
                              ("13", "TabICL", "MF")):
            rr = by_branch[(f, model, rep, "b100_r1")]
            examples.append({"frontend_id": f, "model": model, "representation": rep,
                             **verified_metrics[rr["trial_id"]]})
        candidate_reliability = []
        for f, model, rep in (("16", "LR", "MF"), ("16", "TabICL", "S"), ("13", "TabICL", "MF")):
            selected = [by_branch[(f, model, rep, d)] for d in sorted(draw_ids)]
            vals = [verified_metrics[r["trial_id"]] for r in selected]
            item = {"frontend_id": f, "model": model, "representation": rep,
                    "record_AP_min": min(v["pooled_AP"] for v in vals),
                    "record_AP_max": max(v["pooled_AP"] for v in vals)}
            for metric in ("pooled_AP", "date_equal_weight_AP", "date_decision_AP"):
                own_m = [verified_metrics[by_branch[("M", model, "M", r["draw_id"])]["trial_id"]][metric] for r in selected]
                strong_m = [verified_metrics[by_branch[("M", "LR", "M", r["draw_id"])]["trial_id"]][metric] for r in selected]
                delta = [v[metric] - b for v, b in zip(vals, strong_m)]
                item[metric + "_better_than_same_model_M"] = sum(v[metric] > b for v, b in zip(vals, own_m))
                item[metric + "_better_than_LR_M"] = sum(d > 0 for d in delta)
                item[metric + "_delta_LR_M_min"] = min(delta)
            candidate_reliability.append(item)
        summary = {"archive": str(ARCHIVE), "archive_sha256": archive_sha_before,
                   "manifest_files_checked": len(manifest), "matrices_checked": len(registry),
                   "matrix_records": 455, "formal_predictions_checked": len(successful),
                   "records_per_prediction": 251, "positive_records": 160,
                   "evaluation_dates": len({r["calendar_date"] for r in eval_rows}),
                   "screening_pairs": len(screen), "qualifiers": len(computed_q),
                   "paired_draws": len(paired), "maximum_metric_absolute_error": dict(max_error),
                   "difference_counts": sign_counts, "examples": examples,
                   "candidate_reliability": candidate_reliability,
                   "qualified_by_model": dict(Counter(m for f, m in computed_q)),
                   "screening_record_AP_range": [min(float(r["pooled_AP"]) for r in screen), max(float(r["pooled_AP"]) for r in screen)],
                   "errors": errors, "fits": 0,
                   "scope": "Delivery hashes, matrices and saved predictions; no original waveform or new data validation"}
    assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() == archive_sha_before
    summary["archive_unchanged"] = True
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "INDEPENDENT_READBACK.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUT / "INDEPENDENT_PREDICTION_METRICS.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(recomputed[0]))
        writer.writeheader()
        writer.writerows(recomputed)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("errors", "difference_counts", "examples")}, ensure_ascii=False, indent=2))
    print("errors", len(errors), json.dumps(errors[:5], ensure_ascii=False))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
