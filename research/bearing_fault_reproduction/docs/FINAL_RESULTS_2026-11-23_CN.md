# Six-class auditory ResNet34 reproduction: final results

## Result

The 50-epoch run completed. The checkpoint selected by validation macro-F1 is epoch 46 (validation macro-F1 0.988872). On the untouched, source-record-grouped test split (549 records), the model achieved:

| Metric | Test result |
|---|---:|
| Accuracy | 0.987250 |
| Balanced accuracy | 0.987037 |
| Macro precision | 0.987455 |
| Macro recall | 0.987037 |
| Macro-F1 | 0.986992 |

The 95% class-stratified bootstrap intervals over independent source records are 0.976321–0.996357 for accuracy and 0.975865–0.996275 for macro-F1. There were seven test errors: four inner-race moderate cases and three outer-race moderate cases. The remaining four classes were classified correctly in this split.

The source paper reports 99.80% clean-condition accuracy for its auditory method. The local result is 1.08 percentage points lower in accuracy. This is a useful reference rather than a strict head-to-head comparison: this run uses different supplied recordings, upsamples 25.6 kHz signals to 51.2 kHz, and pools the auditory time axis from 4550 to 569 frames. The paper describes 51.2 kHz recordings and 0.1-second windows. Noise robustness was not evaluated in this run, so no noisy-condition comparison is claimed. [Source paper DOI](https://doi.org/10.1088/2631-8695/ae35d7).

## Reproduction boundary

This is an adaptation of the auditory-front-end plus ResNet34 method to the available six-class recordings, not an exact reproduction on the paper's original recordings. A single fixed 0.1-second crop was used per independent source record. The test split was evaluated once after selecting the checkpoint on validation macro-F1. The static artifact audit passed.

## Included artifacts

- `results/metrics.json`: aggregate metrics and confusion matrix.
- `results/training_history.csv`: per-epoch aggregate training and validation metrics.
- `results/training_curves.png` and `results/confusion_matrix.png`: aggregate plots.
- `results/experiment_config.json`, `results/environment.json`, and `results/audit.json`: sanitized configuration and verification summary.

Raw recordings, derived feature arrays, per-record predictions/manifests, local data hashes, model weights, and machine-specific paths are excluded. Re-running requires the original data and licensed auditory-model dependencies to be obtained locally.
