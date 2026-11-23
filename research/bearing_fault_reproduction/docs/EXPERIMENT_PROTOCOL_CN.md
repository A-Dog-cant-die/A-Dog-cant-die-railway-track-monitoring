# Experiment protocol

## Data and labels

The source archive contains eight condition folders. For the project six-class task, retain healthy, inner-race moderate, inner-race severe, outer-race moderate, outer-race severe, and rolling-element fault. The folder-to-label mapping is documented in the project README. Exclude the two mild-fault folders for this task.

The available source recordings are sampled at 25.6 kHz and are 0.5 seconds long. Resample each complete recording to 51.2 kHz, then select one deterministic 0.1-second crop per source recording for the accelerated run. Split by source recording before window selection so no recording contributes to more than one split. Use a fixed 70/15/15 train/validation/test split and record the seed in local run metadata.

This adapts the method to the available recordings; it is not an exact reproduction on the source paper's original dataset. Upsampling does not restore frequency content absent from the 25.6 kHz signal. The one-crop setting preserves all independent source recordings but uses one fifth of each recording's duration.

## Models and training

The completed main run uses the CoNNear auditory front end with CN/IC auditory processing and a randomly initialized ResNet34 classifier. The feature map has 192 CF channels; for local CPU runtime, the 4550-frame auditory time axis was pooled to 569 frames. Training used AdamW, learning rate 0.001, weight decay 0.0001, batch size 8, 50 epochs, and seed 2026.

Checkpoint selection uses validation macro-F1. The test split is evaluated once after selection. STFT, Mel, CWT, noisy-condition tests, and multi-seed replications are not part of the completed run.

## Metrics

- Primary: macro-F1, averaging class-wise F1 equally.
- Paper-comparable: accuracy.
- Diagnostic: balanced accuracy, macro precision/recall, per-class recall, and confusion matrix.
- Confidence intervals use class-stratified bootstrap resampling of independent source records.

## Current result

The selected checkpoint is epoch 46 (validation macro-F1 0.988872). On the locked test split (n=549), accuracy is 0.987250 and macro-F1 is 0.986992. See `FINAL_RESULTS_2026-11-23_CN.md` and the aggregate artifacts under `results/`.

## Data handling

Raw data, per-record manifests or predictions, derived feature arrays, and trained weights are not stored in this repository. Only aggregate summaries and plots are committed.
