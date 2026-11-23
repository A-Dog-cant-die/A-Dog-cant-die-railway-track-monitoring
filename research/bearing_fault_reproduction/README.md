# Railway bearing acoustic fault diagnosis reproduction

This directory documents and implements an adaptation of the auditory-front-end + ResNet34 method for a six-class railway-bearing fault task. The preparation, auditory-feature, and classifier-training scripts are included. Private data and large generated artifacts remain outside Git.

## Status and headline result

The local run completed 50 epochs. The checkpoint selected by validation macro-F1 was epoch 46 (0.988872). On the one-time locked test evaluation with 549 source records, it achieved 98.72% accuracy, 98.70% balanced accuracy, and 98.70% macro-F1. Seven records were misclassified. See [`docs/FINAL_RESULTS_2026-11-23_CN.md`](docs/FINAL_RESULTS_2026-11-23_CN.md) and the aggregate artifacts under `results/`.

The source paper reports 99.80% accuracy for the auditory method under its clean condition. This run is 1.08 percentage points lower. The paper describes 51.2 kHz recordings and 0.1-second windows; the local run starts from different 25.6 kHz recordings, upsamples them to 51.2 kHz, and pools the auditory time axis from 4550 to 569 frames. Treat the published value as a reference rather than a controlled head-to-head result. This run did not evaluate noisy conditions. [Source paper DOI](https://doi.org/10.1088/2631-8695/ae35d7).

## Six-class label map

The supplied archive uses eight source folders. The target task retains the six categories selected by the project label definition:

| Source folder prefix | Target ID | Category |
|---:|---:|---|
| 01 | 0 | Healthy |
| 03 | 1 | Inner-race moderate fault |
| 04 | 2 | Inner-race severe fault |
| 06 | 3 | Outer-race moderate fault |
| 07 | 4 | Outer-race severe fault |
| 08 | 5 | Rolling-element fault |

The two mild-fault folders are excluded from this six-class task. Confirm this mapping against the source data owner's label sheet before using a different archive.

## Local data format and split

Keep the source archive outside Git. `prepare_sixclass_51k.py` expects a ZIP with folders such as `25600Hz/03_.../segment_0001.txt`; each text file must contain two numeric columns (time, signal), tab or whitespace separated. The first column is ignored; the second is treated as the signal. Every retained recording must contain 12,800 samples (0.5 s at 25.6 kHz).

The preparation script resamples each recording by 2:1 and creates five non-overlapping 0.1-second windows. All windows from one recording stay in one 70/15/15 source-group split. `prepare_one_window_per_record.py` selects one deterministic 0.1-second crop per source recording for the accelerated run. The completed run used 3,616 source records: 2,528 train, 539 validation, and 549 test.

## Setup

Use Python 3.9.21 for the recorded environment. Install the preprocessing dependencies and then the CPU PyTorch stack:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-training-cpu.txt
```

The auditory stage additionally requires locally obtained, licensed source code and model files for CoNNear IHC-ANF, the Verhulst auditory model, and the paper authors' auditory preprocessing implementation. They are intentionally not redistributed here. Follow their upstream licenses and keep those dependencies outside this repository.

## Prepare data locally

```powershell
python scripts/prepare_sixclass_51k.py `
  --source-zip <PATH_TO_PRIVATE_ARCHIVE> `
  --out-dir <LOCAL_RUN_DIR>\five-window

python scripts/prepare_one_window_per_record.py `
  --source-run <LOCAL_RUN_DIR>\five-window `
  --out-dir <LOCAL_RUN_DIR>\one-window `
  --seed 20261122
```

## Extract auditory features

Pass the local run and dependency directories explicitly. Begin with a small range to check the environment, then increase `--limit`. Use `--resume` to continue an interrupted shard.

```powershell
python scripts/auditory_batch.py `
  --run-dir <LOCAL_RUN_DIR>\one-window `
  --connear-dir <LOCAL_CONNEAR_MODEL_DIR> `
  --verhulst-dir <LOCAL_VERHULST_CODE_DIR> `
  --auditory-code-dir <LOCAL_AUTHOR_AUDITORY_CODE_DIR> `
  --start-row 0 --limit 3616 --batch-size 1 `
  --output <LOCAL_RUN_DIR>\one-window\auditory_features.npy
```

The classifier expects complete local files `auditory_features.npy`, `auditory_features.done.npy`, `labels.npy`, `split.npy`, and `signal_manifest.csv` in `--data-dir`. These files contain data or sample-level metadata and are never committed.

## Train and evaluate

```powershell
python scripts/train_auditory_resnet34.py `
  --data-dir <LOCAL_RUN_DIR>\one-window `
  --out-dir <LOCAL_RUN_DIR>\resnet34_auditory_t569_s2026 `
  --epochs 50 --batch-size 8 --time-frames 569 --threads 12 --seed 2026
```

The script chooses the checkpoint by validation macro-F1, then evaluates the test split once and writes metrics, predictions, plots, and a report locally. Keep all generated files in the local output directory.

## Metrics and comparison scope

Macro-F1 is the primary metric; accuracy is retained for comparison with the source paper. Macro precision/recall, per-class recall, confusion matrices, and confidence intervals are also reported. The current run is a clean-condition auditory experiment. STFT, Mel, and CWT comparisons and noisy-condition evaluation are outside this run.

## Data handling

- Private source recordings, derived feature arrays, per-record predictions/manifests, data hashes, and model weights are excluded from this repository.
- Committed result files are aggregate metrics, per-epoch aggregate history, and plots only.
- No local absolute paths, machine identifiers, process IDs, or credentials belong in commits. Review `git status` and the staged file list before every commit.
- `.gitignore` blocks common data, model, cache, and run-output files. Stage only the reviewed aggregate result artifacts.

## Restore a compact partial-feature archive

For a local interrupted run archived in the compact ZIP format, use `scripts/restore_partial_feature_archive.py` to rebuild the original dense feature shards and completion bitmaps. The archive contains derived data and must remain local.

```powershell
python scripts/restore_partial_feature_archive.py `
  --archive <LOCAL_ARCHIVE_ZIP> `
  --out-dir <LOCAL_RUN_DIR>
```
