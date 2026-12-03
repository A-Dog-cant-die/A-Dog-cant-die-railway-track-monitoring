"""Development-only blocked representation screen.

Uses only the historical training split (split == 0). The old validation and
test partitions are never loaded for model selection or scoring. Each of five
contiguous segment blocks is paired with one disjoint ESC-50 noise fold.
This is a screening study, not a final confirmation experiment.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

import deep_stft_unseen_noise_repeats as pipe
import explore_existing_data as explore


OUT = ROOT / "results" / "tfi_cd_stage3_catp_consistency_20261127"
SEED = 20261127
DATA_SEED = 20261126
EPOCHS = 25
BATCH = 64
THREADS = 4
NOISE_FOLDS = 5
GUARD_SEGMENTS = 2
VARIANTS = ["dynamic_log_catp_jsd"]
LAMBDA_JSD = 0.1
SNRS = [0, -5, -10, -15]


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def indices_for_fold(y, split, segment, fold):
    # Work only within the original training partition.
    eligible = np.flatnonzero(split == 0)
    ordered = np.sort(np.unique(segment[eligible]))
    blocks = np.array_split(ordered, NOISE_FOLDS)
    val_segments = set(map(int, blocks[fold]))
    val_positions = np.flatnonzero(np.isin(ordered, blocks[fold]))
    guard_positions = []
    for pos in val_positions:
        guard_positions.extend(range(max(0, pos - GUARD_SEGMENTS), pos))
        guard_positions.extend(range(pos + 1, min(len(ordered), pos + GUARD_SEGMENTS + 1)))
    guard_segments = set(map(int, ordered[np.unique(guard_positions)])) if guard_positions else set()
    is_val = np.isin(segment, list(val_segments)) & (split == 0)
    is_train = (split == 0) & ~np.isin(segment, list(val_segments | guard_segments))
    train_ix = np.flatnonzero(is_train)
    val_ix = np.flatnonzero(is_val)
    if np.any(split[train_ix] != 0) or np.any(split[val_ix] != 0):
        raise RuntimeError("Blocked screen attempted to use historical validation/test data")
    for c in range(8):
        if np.sum(y[train_ix] == c) < 100 or np.sum(y[val_ix] == c) < 20:
            raise RuntimeError(f"Insufficient class-{c} data in fold {fold}")
    return train_ix, val_ix, sorted(val_segments), sorted(guard_segments)


def score_metrics(model, features, labels):
    return explore.scores(model, features, labels)[0]


def smooth_response(waves, seed, std_db=2.0, max_db=6.0, knots=13):
    """Synthetic smooth, zero-phase response; not a measured transfer function."""
    waves = np.asarray(waves, dtype=np.float32)
    n, length = waves.shape
    rng = np.random.default_rng(seed)
    # One shared response per augmented acquisition, broadcast to its windows.
    control = np.clip(rng.normal(0.0, std_db, size=knots), -max_db, max_db).astype(np.float32)
    control[0] = 0.0
    control[-1] = 0.0
    positions = np.linspace(0.0, 1.0, knots, dtype=np.float32)
    grid = np.linspace(0.0, 1.0, length // 2 + 1, dtype=np.float32)
    db = np.interp(grid, positions, control)[None, :]
    gain = np.power(10.0, db / 20.0).astype(np.float32)
    gain /= np.sqrt(np.mean(gain * gain, axis=1, keepdims=True) + 1e-12)
    changed = np.fft.irfft(np.fft.rfft(waves, axis=1) * gain, n=length, axis=1)
    return np.ascontiguousarray(changed, dtype=np.float32)


def run_one(fold, variant, x, y, split, segment, outdir):
    job_dir = outdir / f"timefold{fold:02d}" / f"noise_fold{fold:02d}" / f"seed{SEED}" / variant
    complete = job_dir / "complete.json"
    if complete.exists():
        return json.loads(complete.read_text(encoding="utf-8"))
    job_dir.mkdir(parents=True, exist_ok=True)
    train_ix, val_ix, val_segments, guard_segments = indices_for_fold(y, split, segment, fold)
    split_receipt = {
        "fold": fold, "noise_fold": fold, "seed": SEED,
        "train_split_codes": sorted(map(int, np.unique(split[train_ix]))),
        "validation_split_codes": sorted(map(int, np.unique(split[val_ix]))),
        "train_rows": int(len(train_ix)), "validation_rows": int(len(val_ix)),
        "train_class_counts": {str(c): int(np.sum(y[train_ix] == c)) for c in range(8)},
        "validation_class_counts": {str(c): int(np.sum(y[val_ix] == c)) for c in range(8)},
        "validation_segments": val_segments, "guard_segments": guard_segments,
        "uses_old_validation": False, "uses_old_test": False,
    }
    write_json(job_dir / "blocked_split_receipt.json", split_receipt)

    pools, categories, noise_manifest = pipe.load_noise_category_pools(fold, DATA_SEED)
    pipe.dump_json(job_dir / "noise_fold_manifest.json", noise_manifest)
    representation, dynamic = "log", True
    start_all = time.time()
    clean_train = explore.features(x[train_ix], representation)
    val_features = {"clean": explore.features(x[val_ix], representation)}
    val_assignment = explore.paired_assignment(segment[val_ix], len(pools["val"]), DATA_SEED + 100 + fold)
    val_mixtures = {}
    for snr in SNRS:
        mixed, _ = explore.mix(x[val_ix], pools["val"][val_assignment], snr)
        val_mixtures[f"{snr}dB"] = mixed
        val_features[f"{snr}dB"] = explore.features(mixed, representation)
    catp_val_features = {
        "clean": explore.features(smooth_response(x[val_ix], DATA_SEED + 70000 + fold), representation)
    }
    for snr, mixed in val_mixtures.items():
        snr_index = SNRS.index(int(snr[:-2]))
        catp_val_features[snr] = explore.features(
            smooth_response(mixed, DATA_SEED + 71000 + fold * 10 + snr_index), representation
        )

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = pipe.SmallCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.CrossEntropyLoss()
    train_labels = np.tile(y[train_ix].astype(np.int64), 2)
    noisy_features = None
    best_score = -1.0
    history = []
    started = time.time()

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()
        if dynamic or noisy_features is None:
            draw_seed = DATA_SEED + fold * 100003 + 7919 * (epoch - 1)
            mixed_train = explore.augmentation(x[train_ix], segment[train_ix], pools["train"], draw_seed)
            base_views = np.concatenate([clean_train, explore.features(mixed_train, representation)])
            changed_clean = smooth_response(x[train_ix], draw_seed + 300001)
            changed_noisy = smooth_response(mixed_train, draw_seed + 600007)
            catp_views = np.concatenate([
                explore.features(changed_clean, representation),
                explore.features(changed_noisy, representation),
            ])
        dataset = TensorDataset(torch.from_numpy(base_views), torch.from_numpy(catp_views),
                                torch.from_numpy(train_labels))
        loader = DataLoader(dataset, batch_size=BATCH, shuffle=True, num_workers=0,
                            generator=torch.Generator().manual_seed(SEED + 17 * fold + epoch))
        model.train()
        loss_total = 0.0
        for xb, xt, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            logits_a = model(xb)
            logits_b = model(xt)
            ce = 0.5 * (criterion(logits_a, yb) + criterion(logits_b, yb))
            pa = torch.softmax(logits_a, dim=1)
            pb = torch.softmax(logits_b, dim=1)
            pm = ((pa + pb) * 0.5).clamp_min(1e-8)
            jsd = 0.5 * (
                torch.nn.functional.kl_div(pm.log(), pa, reduction="batchmean") +
                torch.nn.functional.kl_div(pm.log(), pb, reduction="batchmean")
            )
            loss = ce + LAMBDA_JSD * jsd
            loss.backward()
            optimizer.step()
            loss_total += float(loss.detach()) * len(yb)
        val_metrics = {condition: score_metrics(model, feat, y[val_ix])
                       for condition, feat in val_features.items()}
        mean_f1 = float(np.mean([val_metrics[k]["macro_f1"] for k in val_metrics]))
        row = {"epoch": epoch, "loss": loss_total / len(dataset),
               "validation_mean_macro_f1": mean_f1,
               **{f"val_{k}_macro_f1": v["macro_f1"] for k, v in val_metrics.items()},
               "seconds": time.time() - epoch_start}
        history.append(row)
        pd.DataFrame(history).to_csv(job_dir / "history.csv", index=False)
        if mean_f1 > best_score + 1e-6:
            best_score = mean_f1
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "validation_mean_macro_f1": mean_f1}, job_dir / "best.pt")
        print(f"fold={fold} variant={variant} epoch={epoch}/{EPOCHS} "
              f"mean={mean_f1:.4f} -15dB={val_metrics['-15dB']['macro_f1']:.4f} "
              f"elapsed={time.time()-started:.1f}s", flush=True)

    checkpoint = torch.load(job_dir / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    final_metrics = {condition: score_metrics(model, feat, y[val_ix])
                     for condition, feat in val_features.items()}
    catp_metrics = {condition: score_metrics(model, feat, y[val_ix])
                    for condition, feat in catp_val_features.items()}
    result = {
        "variant": variant, "time_fold": fold, "noise_fold": fold, "seed": SEED,
        "selected_epoch": int(checkpoint["epoch"]),
        "validation_mean_macro_f1": float(checkpoint["validation_mean_macro_f1"]),
        "validation_scores": final_metrics,
        "catp_validation_scores": catp_metrics,
        "catp_validation_protocol": "Fixed independent smooth spectral response per held block and SNR; report-only and excluded from epoch selection.",
        "catp_parameters": {"control_knots": 13, "control_db_std": 2.0, "control_db_clip": 6.0,
                            "endpoint_db": 0.0, "mean_power_gain_normalized": True,
                            "phase": "zero-phase FFT magnitude shaping", "measured_transfer_function": False},
        "consistency_loss": {"type": "Jensen-Shannon divergence between original and filtered-view class probabilities",
                             "weight": LAMBDA_JSD},
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "train_rows": int(len(train_ix)), "validation_rows": int(len(val_ix)),
        "train_class_counts": split_receipt["train_class_counts"],
        "validation_class_counts": split_receipt["validation_class_counts"],
        "validation_segments": val_segments, "guard_segments": guard_segments,
        "old_validation_used": False, "old_test_used": False,
        "test_evaluated": False, "epochs": EPOCHS,
        "training_seconds": float(time.time() - start_all),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "noise_manifest": noise_manifest,
        "protocol": "One seed screening; validation blocks come only from split==train; two segment guard; paired time/noise folds; synthetic smooth response augmentation plus fixed-weight prediction consistency; exploratory only.",
    }
    pipe.dump_json(complete, result)
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    data = pipe.DATA
    x = np.load(data / "bearing_signals.npy", mmap_mode="r")
    y = np.load(data / "bearing_labels.npy")
    split = np.load(data / "bearing_split.npy")
    segment = np.load(data / "bearing_segment.npy")
    if x.shape != (4480, 12800) or len(y) != len(split) or len(y) != len(segment):
        raise RuntimeError(f"Unexpected data shapes: x={x.shape}, y={y.shape}, split={split.shape}, segment={segment.shape}")
    if sorted(np.unique(y).tolist()) != list(range(8)):
        raise RuntimeError("Expected labels 0..7")
    if int(np.sum(split == 0)) != 2720 or int(np.sum(split == 1)) != 880 or int(np.sum(split == 2)) != 880:
        raise RuntimeError("Historical split counts changed")
    config = {
        "seed": SEED, "data_seed": DATA_SEED, "epochs": EPOCHS,
        "batch_size": BATCH, "threads": THREADS,
        "variants": VARIANTS, "snrs_db": SNRS,
        "time_block_folds": NOISE_FOLDS, "guard_segments": GUARD_SEGMENTS,
        "train_rows_total": int(np.sum(split == 0)),
        "old_validation_rows_not_used": int(np.sum(split == 1)),
        "old_test_rows_not_used": int(np.sum(split == 2)),
        "screening_only": True, "evaluate_test": False,
        "data_shape": list(x.shape), "data_dtype": str(x.dtype),
    }
    write_json(OUT / "protocol.json", config)
    all_results = []
    for fold in range(NOISE_FOLDS):
        for variant in VARIANTS:
            result = run_one(fold, variant, x, y, split, segment, OUT)
            all_results.append(result)
            pipe.dump_json(OUT / "screen_results.json", all_results)
            rows = []
            for r in all_results:
                row = {k: r[k] for k in ("variant", "time_fold", "noise_fold", "seed", "selected_epoch",
                                          "validation_mean_macro_f1", "parameters", "training_seconds")}
                row.update({f"val_{cond}_macro_f1": met["macro_f1"]
                            for cond, met in r["validation_scores"].items()})
                rows.append(row)
            pd.DataFrame(rows).to_csv(OUT / "screen_summary.csv", index=False)
    print(pd.DataFrame([{ "variant": r["variant"], "fold": r["time_fold"],
                          "mean_macro_f1": r["validation_mean_macro_f1"],
                          "minus15_macro_f1": r["validation_scores"]["-15dB"]["macro_f1"]}
                         for r in all_results]).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

