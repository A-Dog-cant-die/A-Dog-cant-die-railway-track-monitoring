# Railway Bearing Acoustic Fault Diagnosis Reproduction

This directory contains the code and protocol for adapting a published auditory-front-end bearing diagnosis method to a six-class railway bearing dataset. It does **not** contain the private recordings, processed arrays, trained weights, source paper files, or experiment logs.

## Status

This is a reproducibility scaffold for data preparation and auditory feature extraction. Auditory features have been generated for all 3,616 selected source recordings in the accelerated one-crop setting. Classifier training and final evaluation have not been run, so no performance results are claimed here. The experiment uses the 25.6 kHz recordings available to the project, resamples them to 51.2 kHz, and is therefore a **method adaptation**, not an exact reproduction on the paper's original dataset. See `docs/PROGRESS_2026-11-22_CN.md` for the current status.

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

## Local data format

Keep the source archive outside Git. `prepare_sixclass_51k.py` expects a ZIP with folders such as `25600Hz/03_.../segment_0001.txt`; each text file must contain two numeric columns (time, signal), tab or whitespace separated. The first column is ignored; the second is treated as the signal. Every retained recording must contain 12,800 samples (0.5 s at 25.6 kHz).

The preparation script resamples each full recording by 2:1, creates five non-overlapping 0.1 s windows, and assigns all windows from one source recording to the same 70/15/15 train/validation/test split. `prepare_one_window_per_record.py` can reduce the run to one deterministic 0.1 s window per source recording while retaining all source recording groups. This faster setting is the current local route; it uses 20% of each recording's duration.

## Setup

Use Python 3.9 or 3.10. A CPU run is supported; CUDA is optional and handled by TensorFlow/PyTorch separately.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The auditory stage additionally requires locally obtained, licensed source code and model files for the author's auditory preprocessing implementation, CoNNear IHC-ANF, and the Verhulst auditory model. They are intentionally not redistributed here. Follow their respective upstream licenses and place each dependency outside this repository.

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

Pass the local run and dependency directories explicitly. Begin with a small range to check the environment, then increase `--limit`. Use separate output files for disjoint row ranges when running multiple workers. `--resume` uses the output's `.done.npy` bitmap to skip completed rows.

```powershell
python scripts/auditory_batch.py `
  --run-dir <LOCAL_RUN_DIR>\one-window `
  --connear-dir <LOCAL_CONNEAR_MODEL_DIR> `
  --verhulst-dir <LOCAL_VERHULST_CODE_DIR> `
  --auditory-code-dir <LOCAL_AUTHOR_AUDITORY_CODE_DIR> `
  --start-row 0 --limit 2 --batch-size 1 `
  --output <LOCAL_RUN_DIR>\one-window\auditory_features_part0.npy
```

Outputs are large and must remain local. Do not add `data/`, `runs/`, `cache/`, model files, arrays, raw manifests, or logs to a commit.

## Model comparison and metrics

The planned comparison uses the same ResNet34 classifier, data groups, and training budget with auditory, STFT, Mel, and CWT input representations. The current run tracks the auditory main method; STFT, Mel, and CWT comparison runs are outside this run. Macro-F1 is the primary metric; accuracy is retained for comparison with the source paper. Macro precision/recall, per-class recall, confusion matrices, and clean/noisy-condition results are reported separately. Model selection uses validation data; the test split is reserved for final evaluation.

## Data handling

- Private source recordings and derived features are excluded from this repository.
- No local absolute paths, machine identifiers, process IDs, credentials, or intermediate experiment outputs belong in commits.
- `.gitignore` blocks common data, model, cache, and run-output files. Review `git status` and the staged file list before every commit.

## Restore a compact partial-feature archive

For a local interrupted run archived in the compact ZIP format, use `scripts/restore_partial_feature_archive.py` to rebuild the original dense feature shards and completion bitmaps. The archive contains completed rows and their indices; unfinished rows are recreated as zeros so the extraction script can resume. Restoring recreates the full shard files and therefore needs enough free disk space. The archive itself contains derived data and must remain local.

```powershell
python scripts/restore_partial_feature_archive.py `
  --archive <LOCAL_ARCHIVE_ZIP> `
  --out-dir <LOCAL_RUN_DIR>
```
