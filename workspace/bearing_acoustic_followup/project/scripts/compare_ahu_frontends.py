"""Audit paired AHU noise-stress confusion matrices and compare two frontends."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from audit_ahu_public_summary import audit


def key(row):
    return (row["heldout_fault_type"], row["heldout_speed"], row["condition"], row["mode"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    audit(args.reference)
    audit(args.candidate)
    base = json.loads(args.reference.read_text(encoding="utf-8"))
    new = json.loads(args.candidate.read_text(encoding="utf-8"))
    ref = {key(row): row for row in base["metrics"]}
    cand = {key(row): row for row in new["metrics"]}
    assert len(ref) == len(cand) == 108 and set(ref) == set(cand)
    assert base["protocol"]["manifest_sha256"] == new["protocol"]["manifest_sha256"]
    assert base["protocol"]["noise_manifest_sha256"] == new["protocol"]["noise_manifest_sha256"]
    for k in ref:
        assert ref[k]["noise_fold"] == cand[k]["noise_fold"]
    modes = ("source_clean", "source_aug", "cross_recording_8_aug", "same_recording_8_aug")
    for mode in modes:
        for condition in ("clean", "-10dB", "-15dB"):
            pairs = [(ref[k], cand[k]) for k in sorted(ref) if k[2:] == (condition, mode)]
            assert len(pairs) == 9
            a = np.array([p[0]["macro_f1"] for p in pairs])
            b = np.array([p[1]["macro_f1"] for p in pairs])
            hfa_a = np.mean([p[0]["healthy_false_alarm"] for p in pairs])
            hfa_b = np.mean([p[1]["healthy_false_alarm"] for p in pairs])
            print(f"{mode:24s} {condition:5s} F1 {a.mean():.4f} -> {b.mean():.4f} "
                  f"delta={np.mean(b-a):+.4f} wins={np.sum(b>a)}/9 "
                  f"healthy_FA {hfa_a:.4f} -> {hfa_b:.4f}")
    print("MATCHED AUDIT PASS: 108 pairs, same AHU and noise manifests, nine folds")


if __name__ == "__main__":
    main()
