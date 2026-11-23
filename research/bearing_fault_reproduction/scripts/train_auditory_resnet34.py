#!/usr/bin/env python
"""Train the six-class auditory-front-end + ResNet34 reproduction.

The input feature cache is (N, CF=192, T=4550).  On CPU-only machines the
default path sample-z normalizes each map and adaptively averages its time axis
to 569 bins before the unchanged 1->3 conv + scratch ResNet34.  The time extent
and all 192 CFs are retained.  This explicit compute adaptation makes the
experiment practical on the local CPU; set --time-frames 4550 for the paper
resolution when suitable accelerator resources are available.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet34


HERE = Path(__file__).resolve()
PROJECT = HERE.parents[1]
DEFAULT_DATA = PROJECT / "runs" / "paper_51k_sixclass_onecrop_20261122"
CLASS_NAMES_FALLBACK = [
    "healthy", "inner_moderate", "inner_severe",
    "outer_moderate", "outer_severe", "rolling_element",
]
SPLIT_TO_ID = {"train": 0, "validation": 1, "test": 2}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_torch_save(path: Path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_and_validate(data_dir: Path):
    feature_path = data_dir / "auditory_features.npy"
    done_path = data_dir / "auditory_features.done.npy"
    labels_path = data_dir / "labels.npy"
    split_path = data_dir / "split.npy"
    manifest_path = data_dir / "signal_manifest.csv"
    required = [feature_path, done_path, labels_path, split_path, manifest_path]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Required six-class run assets are missing: " + ", ".join(missing))

    x = np.load(feature_path, mmap_mode="r")
    done = np.load(done_path)
    y = np.load(labels_path).astype(np.int64, copy=False)
    split = np.load(split_path).astype(np.int8, copy=False)
    if x.ndim != 3 or x.shape[1:] != (192, 4550):
        raise ValueError(f"Expected auditory feature shape (N,192,4550), got {x.shape}")
    if len(x) != len(y) or len(y) != len(split) or len(done) != len(y):
        raise ValueError("Feature, label, split, and completion arrays have different row counts")
    if not bool(done.all()):
        raise ValueError(f"Auditory feature cache incomplete: {int(done.sum())}/{len(done)} rows")
    if sorted(np.unique(y).tolist()) != list(range(6)):
        raise ValueError(f"Expected labels 0..5, got {np.unique(y).tolist()}")
    if sorted(np.unique(split).tolist()) != [0, 1, 2]:
        raise ValueError(f"Expected split IDs 0/1/2, got {np.unique(split).tolist()}")

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(y):
        raise ValueError("signal_manifest.csv row count does not match arrays")
    class_names = CLASS_NAMES_FALLBACK.copy()
    seen = {}
    for i, row in enumerate(rows):
        if int(row["row"]) != i or int(row["label"]) != int(y[i]):
            raise ValueError(f"Manifest/label row mismatch at row {i}")
        if row["split"] not in SPLIT_TO_ID or SPLIT_TO_ID[row["split"]] != int(split[i]):
            raise ValueError(f"Manifest/split row mismatch at row {i}")
        class_names[int(y[i])] = row.get("class_name") or class_names[int(y[i])]
        group = row.get("source_group", "")
        if group:
            previous = seen.setdefault(group, int(split[i]))
            if previous != int(split[i]):
                raise ValueError(f"Source group {group!r} crosses train/validation/test")

    counts = {}
    for split_name, sid in SPLIT_TO_ID.items():
        counts[split_name] = {
            str(c): int(np.sum((split == sid) & (y == c))) for c in range(6)
        }
    return x, y, split, rows, class_names, counts


def prepare_pooled_features(data_dir: Path, out_dir: Path, raw_features: np.ndarray,
                            time_frames: int, chunk_size: int, threads: int):
    pooled_path = out_dir / f"auditory_features_samplez_time{time_frames}.npy"
    meta_path = out_dir / f"auditory_features_samplez_time{time_frames}.json"
    source_path = data_dir / "auditory_features.npy"
    source_stat = source_path.stat()
    signature = {
        "source_file": source_path.name,
        "source_size_bytes": source_stat.st_size,
        "source_mtime_ns": source_stat.st_mtime_ns,
        "source_shape": list(raw_features.shape),
        "source_dtype": str(raw_features.dtype),
        "normalization": "per-sample z-score over all CF and time values before temporal pooling",
        "pooling": "torch adaptive average pooling on time axis; all CFs and full time extent retained",
        "time_frames": int(time_frames),
        "layout": "cache CFxT; model input TxCF",
    }
    if pooled_path.exists() and meta_path.exists():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        pooled = np.load(pooled_path, mmap_mode="r")
        if old.get("signature") == signature and pooled.shape == (len(raw_features), 192, time_frames):
            print(f"Reusing pooled auditory features: {pooled_path.name}", flush=True)
            return pooled, pooled_path, signature

    tmp_path = out_dir / f"auditory_features_samplez_time{time_frames}.partial.npy"
    if tmp_path.exists():
        tmp_path.unlink()
    out = np.lib.format.open_memmap(
        tmp_path, mode="w+", dtype=np.float32,
        shape=(len(raw_features), 192, time_frames),
    )
    torch.set_num_threads(threads)
    started = time.time()
    for start in range(0, len(raw_features), chunk_size):
        stop = min(start + chunk_size, len(raw_features))
        block = np.asarray(raw_features[start:stop], dtype=np.float32).copy()
        if not np.isfinite(block).all():
            raise ValueError(f"Non-finite auditory values in rows {start}:{stop}")
        for j in range(len(block)):
            mu = np.float64(block[j].mean(dtype=np.float64))
            sd = np.float64(block[j].std(dtype=np.float64))
            block[j] -= np.float32(mu)
            block[j] /= np.float32(max(float(sd), 1e-8))
        pooled = F.adaptive_avg_pool1d(torch.from_numpy(block), time_frames).numpy()
        out[start:stop] = pooled
        if stop == len(raw_features) or stop % max(chunk_size * 50, chunk_size) == 0:
            out.flush()
            print(f"Pooling auditory maps: {stop}/{len(raw_features)} rows; "
                  f"elapsed={time.time()-started:.1f}s", flush=True)
    out.flush()
    del out
    os.replace(tmp_path, pooled_path)
    atomic_json(meta_path, {
        "signature": signature,
        "pooled_shape": [len(raw_features), 192, time_frames],
        "pooled_dtype": "float32",
        "pooling_elapsed_seconds": round(time.time() - started, 2),
    })
    return np.load(pooled_path, mmap_mode="r"), pooled_path, signature


class FeatureDataset(Dataset):
    def __init__(self, features_path: Path, labels: np.ndarray, rows: np.ndarray):
        self.features_path = features_path
        self.labels = labels
        self.rows = np.asarray(rows, dtype=np.int64)
        self._features = None

    def _open(self):
        if self._features is None:
            self._features = np.load(self.features_path, mmap_mode="r")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        self._open()
        row = int(self.rows[index])
        # Stored as CF x time; author code feeds time x CF to ResNet34.
        image = np.asarray(self._features[row].T, dtype=np.float32).copy()
        return torch.from_numpy(image).unsqueeze(0), torch.tensor(int(self.labels[row]), dtype=torch.long)


class ResNetWithConv(nn.Module):
    """Author architecture: one input channel -> 3 channels -> scratch ResNet34."""
    def __init__(self, num_classes: int):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 3, kernel_size=1)
        self.resnet = resnet34(weights=None, num_classes=num_classes)

    def forward(self, x):
        return self.resnet(self.conv1(x))


def score(y_true, y_pred):
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class_precision": precision_score(y_true, y_pred, labels=list(range(6)), average=None, zero_division=0).tolist(),
        "per_class_recall": recall_score(y_true, y_pred, labels=list(range(6)), average=None, zero_division=0).tolist(),
        "per_class_f1": f1_score(y_true, y_pred, labels=list(range(6)), average=None, zero_division=0).tolist(),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(6))).tolist(),
    }


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    loss_sum = 0.0
    n = 0
    criterion = nn.CrossEntropyLoss(reduction="sum")
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss_sum += float(criterion(logits, yb).item())
        n += len(yb)
        ys.append(yb.cpu().numpy())
        ps.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps), loss_sum / max(1, n)


def save_history(path: Path, history):
    fields = ["epoch", "train_loss", "train_accuracy", "train_macro_f1",
              "validation_loss", "validation_accuracy", "validation_macro_f1", "epoch_seconds"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)


def bootstrap_ci(y_true, y_pred, seed: int, n_boot: int = 2000):
    """Class-stratified source-record bootstrap; each row is one independent record."""
    rng = np.random.default_rng(seed)
    by_class = [np.flatnonzero(y_true == c) for c in range(6)]
    values = np.empty((n_boot, 2), dtype=np.float64)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in by_class])
        values[b, 0] = accuracy_score(y_true[idx], y_pred[idx])
        values[b, 1] = f1_score(y_true[idx], y_pred[idx], labels=list(range(6)), average="macro", zero_division=0)
    return {
        "method": "2000 class-stratified bootstrap resamples of independent source records",
        "seed": int(seed),
        "accuracy_95ci": np.percentile(values[:, 0], [2.5, 97.5]).tolist(),
        "macro_f1_95ci": np.percentile(values[:, 1], [2.5, 97.5]).tolist(),
    }


def make_figures(out_dir: Path, class_names, history, cm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ep = [int(x["epoch"]) for x in history]
    ax[0].plot(ep, [float(x["train_loss"]) for x in history], label="train")
    ax[0].plot(ep, [float(x["validation_loss"]) for x in history], label="validation")
    ax[0].set(xlabel="Epoch", ylabel="Cross-entropy", title="Loss")
    ax[0].legend(frameon=False)
    ax[1].plot(ep, [float(x["train_macro_f1"]) for x in history], label="train")
    ax[1].plot(ep, [float(x["validation_macro_f1"]) for x in history], label="validation")
    ax[1].set(xlabel="Epoch", ylabel="Macro-F1", ylim=(0, 1), title="Macro-F1")
    ax[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(xticks=np.arange(6), yticks=np.arange(6), xticklabels=class_names,
           yticklabels=class_names, xlabel="Predicted class", ylabel="True class",
           title="Locked test set confusion matrix")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    for i in range(6):
        for j in range(6):
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() * 0.55 else "black", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "test_confusion_matrix.png", dpi=240)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--time-frames", type=int, default=569,
                        help="temporal bins after sample-z; 4550 preserves original resolution")
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--pool-chunk-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    out_dir = (args.out_dir.resolve() if args.out_dir else
               data_dir / f"resnet34_auditory_t{args.time_frames}_s{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.epochs < 1 or args.batch_size < 1 or args.time_frames < 1:
        raise ValueError("epochs, batch-size, and time-frames must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device={device}; torch={torch.__version__}; threads={args.threads}; "
          f"batch={args.batch_size}; epochs={args.epochs}; seed={args.seed}", flush=True)

    raw_x, labels, split, rows, class_names, split_counts = load_and_validate(data_dir)
    print(f"Verified {len(labels)} records; raw auditory maps={tuple(raw_x.shape)}; "
          f"split counts={json.dumps(split_counts, ensure_ascii=True)}", flush=True)
    pooled, pooled_path, pool_signature = prepare_pooled_features(
        data_dir, out_dir, raw_x, args.time_frames, args.pool_chunk_size, args.threads)
    # The raw 12-GB feature map is needed only while creating the compact cache.
    # Close both maps before training so Windows can reclaim the preprocessing
    # pages instead of paging them alongside the ResNet activations.
    del pooled
    del raw_x
    gc.collect()
    print("Released raw auditory feature mapping; training reads the compact pooled cache only.", flush=True)

    train_rows = np.flatnonzero(split == SPLIT_TO_ID["train"])
    val_rows = np.flatnonzero(split == SPLIT_TO_ID["validation"])
    test_rows = np.flatnonzero(split == SPLIT_TO_ID["test"])
    train_loader = DataLoader(
        FeatureDataset(pooled_path, labels, train_rows), batch_size=args.batch_size,
        shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(args.seed),
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        FeatureDataset(pooled_path, labels, val_rows), batch_size=args.batch_size,
        shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        FeatureDataset(pooled_path, labels, test_rows), batch_size=args.batch_size,
        shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"),
    )

    model = ResNetWithConv(num_classes=6).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    n_params = int(sum(p.numel() for p in model.parameters()))
    config = {
        "paper_recipe": {"architecture": "Conv2d(1,3,1) + torchvision ResNet34, scratch",
                         "optimizer": "AdamW", "learning_rate": 1e-3,
                         "weight_decay": 1e-4, "loss": "CrossEntropyLoss",
                         "batch_size": args.batch_size, "epochs": args.epochs,
                         "pretrained": False},
        "local_adaptations": {"input_time_frames": args.time_frames,
                              "original_time_frames": 4550,
                              "time_pooling": "adaptive average pooling after per-sample z-score",
                              "sample_selection": "one deterministic 0.1-s crop per independent source record",
                              "checkpoint_selection": "highest validation macro-F1; test split untouched until final evaluation"},
        "seed": args.seed,
        "device": str(device),
        "torch_version": torch.__version__,
        "threads": args.threads,
        "num_parameters": n_params,
        "data_dir_name": data_dir.name,
        "split_counts": split_counts,
        "pool_signature": pool_signature,
    }
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()
    atomic_json(out_dir / "run_config.json", config)

    last_path = out_dir / "last.pt"
    best_path = out_dir / "best.pt"
    history_path = out_dir / "history.csv"
    history = []
    best_score = -1.0
    best_epoch = 0
    start_epoch = 0
    loader_gen = train_loader.generator
    if last_path.exists() and not args.no_resume:
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        if ckpt.get("config_hash") != config_hash:
            raise ValueError("Existing checkpoint was created with a different experiment config; choose a new --out-dir or --no-resume")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        history = ckpt["history"]
        best_score = float(ckpt["best_score"])
        best_epoch = int(ckpt["best_epoch"])
        start_epoch = int(ckpt["epoch"])
        loader_gen.set_state(ckpt["loader_generator_state"])
        torch.set_rng_state(ckpt["torch_rng_state"])
        np.random.set_state(ckpt["numpy_rng_state"])
        random.setstate(ckpt["python_rng_state"])
        print(f"Resuming from completed epoch {start_epoch}; best validation macro-F1={best_score:.5f} at epoch {best_epoch}", flush=True)

    if start_epoch == 0:
        xb, yb = next(iter(val_loader))
        with torch.no_grad():
            logits = model(xb.to(device))
        if logits.shape != (len(yb), 6) or not torch.isfinite(logits).all():
            raise RuntimeError("Model preflight failed: invalid logits")
        print(f"Model preflight passed: input={tuple(xb.shape)} output={tuple(logits.shape)} params={n_params}", flush=True)
        del xb, yb, logits

    started = time.time()
    for epoch in range(start_epoch + 1, args.epochs + 1):
        ep_started = time.time()
        model.train()
        losses, train_y, train_p = [], [], []
        for step, (xb, yb) in enumerate(train_loader, 1):
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().item()))
            train_y.append(yb.detach().cpu().numpy())
            train_p.append(logits.detach().argmax(1).cpu().numpy())
            if step % 100 == 0:
                print(f"epoch={epoch}/{args.epochs} step={step}/{len(train_loader)} "
                      f"elapsed={time.time()-ep_started:.0f}s", flush=True)

        train_y = np.concatenate(train_y)
        train_p = np.concatenate(train_p)
        val_y, val_p, val_loss = predict(model, val_loader, device)
        rec = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "train_accuracy": float(accuracy_score(train_y, train_p)),
            "train_macro_f1": float(f1_score(train_y, train_p, average="macro", zero_division=0)),
            "validation_loss": float(val_loss),
            "validation_accuracy": float(accuracy_score(val_y, val_p)),
            "validation_macro_f1": float(f1_score(val_y, val_p, average="macro", zero_division=0)),
            "epoch_seconds": round(time.time() - ep_started, 2),
        }
        history.append(rec)
        if rec["validation_macro_f1"] > best_score:
            best_score = rec["validation_macro_f1"]
            best_epoch = epoch
            atomic_torch_save(best_path, {"model": model.state_dict(), "epoch": epoch,
                                          "validation_macro_f1": best_score, "config_hash": config_hash})
        save_history(history_path, history)
        atomic_json(out_dir / "progress.json", {
            "status": "training", "completed_epochs": epoch, "target_epochs": args.epochs,
            "best_epoch": best_epoch, "best_validation_macro_f1": best_score,
            "last_validation_macro_f1": rec["validation_macro_f1"],
            "elapsed_seconds": round(sum(float(x["epoch_seconds"]) for x in history), 2),
        })
        atomic_torch_save(last_path, {
            "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "history": history, "best_score": best_score, "best_epoch": best_epoch,
            "config_hash": config_hash, "loader_generator_state": loader_gen.get_state(),
            "torch_rng_state": torch.get_rng_state(), "numpy_rng_state": np.random.get_state(),
            "python_rng_state": random.getstate(),
        })
        print(f"EPOCH {epoch:02d}/{args.epochs} train_loss={rec['train_loss']:.5f} "
              f"train_f1={rec['train_macro_f1']:.4f} val_loss={rec['validation_loss']:.5f} "
              f"val_f1={rec['validation_macro_f1']:.4f} best={best_score:.4f}@{best_epoch} "
              f"epoch_s={rec['epoch_seconds']:.1f}", flush=True)

    best = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model"])
    test_y, test_p, test_loss = predict(model, test_loader, device)
    result = score(test_y, test_p)
    result["test_loss"] = float(test_loss)
    result["confidence_intervals"] = bootstrap_ci(test_y, test_p, args.seed)
    result["selected_epoch"] = int(best_epoch)
    result["best_validation_macro_f1"] = float(best_score)
    result["training_elapsed_seconds"] = round(sum(float(x["epoch_seconds"]) for x in history), 2)
    result["test_source_groups"] = int(len({rows[int(i)].get("source_group", str(i)) for i in test_rows}))
    atomic_json(out_dir / "test_metrics.json", result)

    with (out_dir / "test_predictions.csv").open("w", encoding="utf-8", newline="") as f:
        fields = ["row", "source_group", "class_name", "true_label", "predicted_label", "correct"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row_idx, true, pred in zip(test_rows, test_y, test_p):
            writer.writerow({"row": int(row_idx), "source_group": rows[int(row_idx)].get("source_group", ""),
                             "class_name": class_names[int(true)], "true_label": int(true),
                             "predicted_label": int(pred), "correct": bool(true == pred)})
    make_figures(out_dir, class_names, history, np.asarray(result["confusion_matrix"]))

    files = {
        "features_sha256": sha256_file(data_dir / "auditory_features.npy"),
        "labels_sha256": sha256_file(data_dir / "labels.npy"),
        "split_sha256": sha256_file(data_dir / "split.npy"),
        "signal_manifest_sha256": sha256_file(data_dir / "signal_manifest.csv"),
        "script_sha256": sha256_file(HERE),
    }
    manifest = {
        "status": "complete", "experiment": "six-class auditory front-end + ResNet34",
        "config_hash": config_hash, "class_names": class_names,
        "split_counts": split_counts, "input_files": files,
        "pooled_feature_file": pooled_path.name,
        "paper_reproduction_boundary": [
            "The supplied 25.6-kHz records were resampled and adapted to the six-class task; this is not the original paper's raw 51.2-kHz dataset.",
            "One deterministic 0.1-s crop per independent 0.5-s source record was used; the 70/15/15 source-group split is preserved.",
            f"For local CPU runtime, the 4550-sample auditory time axis was adaptively averaged to {args.time_frames} bins; the ResNet34 architecture and all 192 CF channels are retained.",
            "Auditory features follow the pinned CoNNear v1.1 weights plus the repository's audited CN/IC implementation; no author MAT feature reference exists for numerical parity.",
            "The test split was evaluated once after choosing the checkpoint by validation macro-F1.",
        ],
    }
    atomic_json(out_dir / "experiment_manifest.json", manifest)
    atomic_json(out_dir / "progress.json", {
        "status": "complete", "completed_epochs": len(history), "target_epochs": args.epochs,
        "best_epoch": best_epoch, "best_validation_macro_f1": best_score,
        "test_accuracy": result["accuracy"], "test_macro_f1": result["macro_f1"],
        "elapsed_seconds": round(sum(float(x["epoch_seconds"]) for x in history), 2),
    })
    report = [
        "# \u5b66\u957f\u542c\u89c9\u524d\u7aef + ResNet34\uff1a\u672c\u5730\u590d\u73b0\u5b9e\u9a8c",
        "",
        f"- \u72b6\u6001\uff1a\u5b8c\u6210 {len(history)}/{args.epochs} \u8f6e\uff1b\u6309\u9a8c\u8bc1\u96c6 Macro-F1 \u9009\u4e2d epoch {best_epoch}\u3002",
        f"- \u6570\u636e\uff1a{len(labels)} \u6761\u72ec\u7acb\u6e90\u8bb0\u5f55\uff1b\u8bad\u7ec3/\u9a8c\u8bc1/\u6d4b\u8bd5={len(train_rows)}/{len(val_rows)}/{len(test_rows)}\u3002",
        f"- \u6a21\u578b\uff1aConv2d(1\u21923, 1\u00d71) + torchvision ResNet34\uff08\u968f\u673a\u521d\u59cb\u5316\uff09\uff1b\u53c2\u6570\u91cf {n_params:,}\u3002",
        f"- \u8bad\u7ec3\uff1aAdamW\uff0clr=0.001\uff0cweight decay=0.0001\uff0cbatch={args.batch_size}\uff0c\u6700\u5927 {args.epochs} epochs\uff0cseed={args.seed}\u3002",
        f"- \u8ba1\u7b97\u9002\u914d\uff1a\u6bcf\u6761\u6837\u672c z-score \u540e\uff0c\u65f6\u95f4\u7ef4 4550 \u70b9\u81ea\u9002\u5e94\u5e73\u5747\u6c60\u5316\u5230 {args.time_frames} \u70b9\uff1b192 \u4e2a CF \u901a\u9053\u548c\u5b8c\u6574 0.1 s \u65f6\u95f4\u8303\u56f4\u4fdd\u7559\u3002",
        f"- \u9501\u5b9a\u6d4b\u8bd5\u96c6\uff1aAccuracy={result['accuracy']:.4f}\uff0cBalanced Accuracy={result['balanced_accuracy']:.4f}\uff0cMacro-F1={result['macro_f1']:.4f}\uff0cMacro-Precision={result['macro_precision']:.4f}\uff0cMacro-Recall={result['macro_recall']:.4f}\u3002",
        f"- \u8bb0\u5f55\u7ea7 bootstrap 95% CI\uff1aAccuracy {result['confidence_intervals']['accuracy_95ci'][0]:.4f}\u2013{result['confidence_intervals']['accuracy_95ci'][1]:.4f}\uff1bMacro-F1 {result['confidence_intervals']['macro_f1_95ci'][0]:.4f}\u2013{result['confidence_intervals']['macro_f1_95ci'][1]:.4f}\u3002",
        "",
        "## \u590d\u73b0\u8303\u56f4\u4e0e\u8fb9\u754c",
        "",
        "\u672c\u6b21\u662f\u5728\u73b0\u6709\u6570\u636e\u4e0a\u7684\u52a0\u901f\u9002\u914d\u590d\u73b0\uff0c\u4e0d\u80fd\u8868\u8ff0\u4e3a\u5bf9\u5b66\u957f\u539f\u59cb\u6570\u636e\u4e0e\u9010\u6837\u672c\u9884\u5904\u7406\u7684\u9010\u4f4d\u7cbe\u786e\u590d\u73b0\u3002\u73b0\u6709\u4fe1\u53f7\u91c7\u6837\u7387\u4e3a 25.6 kHz\uff0c\u6570\u636e\u9002\u914d\u81f3\u516d\u5206\u7c7b\u4efb\u52a1\u5e76\u91cd\u91c7\u6837\u5230 51.2 kHz\uff1b\u6bcf\u6761\u72ec\u7acb\u8bb0\u5f55\u4f7f\u7528\u4e00\u4e2a\u56fa\u5b9a 0.1 s \u7a97\u53e3\u3002CoNNear v1.1 \u6743\u91cd\u3001\u5df2\u5ba1\u6838 CN/IC \u524d\u7aef\u3001ResNet34 \u4e3b\u5e72\u3001\u516d\u7c7b\u6807\u7b7e\u3001\u6e90\u8bb0\u5f55\u9694\u79bb\u5212\u5206\u53ca\u9501\u5b9a\u6d4b\u8bd5\u96c6\u5747\u4fdd\u7559\u3002\u4e3a\u9002\u914d\u672c\u5730 CPU \u8d44\u6e90\uff0c\u5c06 4550 \u4e2a\u542c\u89c9\u65f6\u95f4\u70b9\u5e73\u5747\u6c60\u5316\u5230\u6307\u5b9a\u5e27\u6570\u3002",
        "",
        "## \u8f93\u51fa\u6587\u4ef6",
        "",
        "- `best.pt`\uff1a\u9a8c\u8bc1\u96c6 Macro-F1 \u6700\u4f18\u6743\u91cd\u3002",
        "- `last.pt`\uff1a\u53ef\u65ad\u70b9\u7eed\u8bad\u7684\u5b8c\u6574\u8bad\u7ec3\u72b6\u6001\u3002",
        "- `history.csv`\u3001`training_curves.png`\uff1a\u8bad\u7ec3\u8f68\u8ff9\u4e0e\u66f2\u7ebf\u3002",
        "- `test_metrics.json`\u3001`test_predictions.csv`\u3001`test_confusion_matrix.png`\uff1a\u6700\u7ec8\u6d4b\u8bd5\u8bc4\u4f30\u3002",
        "- `experiment_manifest.json`\u3001`run_config.json`\uff1a\u8f93\u5165\u54c8\u5e0c\u3001\u53c2\u6570\u548c\u590d\u73b0\u8fb9\u754c\u3002",
    ]
    (out_dir / "EXPERIMENT_REPORT_CN.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("RESULT " + json.dumps({"out_dir": out_dir.name, "best_epoch": best_epoch,
                                 "accuracy": result["accuracy"], "macro_f1": result["macro_f1"],
                                 "elapsed_s": result["training_elapsed_seconds"]}, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
