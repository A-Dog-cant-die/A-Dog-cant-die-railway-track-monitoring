# Experiment protocol

## Data and labels

The source archive contains eight condition folders. For the project six-class task, retain: healthy, inner-race moderate, inner-race severe, outer-race moderate, outer-race severe, and rolling-element fault. The folder-to-label mapping is documented in the project README. Exclude the two mild-fault folders for this task.

The available source recordings are sampled at 25.6 kHz and are 0.5 seconds long. Resample each complete recording to 51.2 kHz, then select one deterministic 0.1-second crop per source recording for the accelerated run. Split by source recording before window selection so no recording contributes to more than one split. Use a fixed 70/15/15 train/validation/test split and record the random seed in local run metadata.

This is an adaptation to the available recordings, not an exact reproduction on the source paper's original dataset. Upsampling does not restore frequency content absent from the 25.6 kHz signal. The one-crop setting preserves all independent source recordings but uses only one fifth of each recording's duration.

## Models and training

Compare the auditory front end plus ResNet34 with STFT, Mel, and CWT representations using the same data split, classifier, and training budget. The auditory pipeline uses CoNNear IHC/ANF and the CN/IC auditory model. External code and weights are obtained and kept locally under their upstream terms.

Use the validation split for checkpoint selection. Keep the test split untouched until the final evaluation. Where compute allows, repeat with multiple random seeds and report variability across runs.

## Metrics

- Primary: macro-F1, averaging class-wise F1 equally.
- Paper-comparable: accuracy.
- Diagnostic: macro precision, macro recall, per-class recall, and confusion matrices.
- Report clean and each predefined noise condition separately; only then provide an across-condition summary.

Because multiple crops from one recording are correlated, any confidence interval or bootstrap must resample at the source-recording level rather than treating crops as independent observations.

## Current evidence boundary

The repository currently contains the preparation and auditory-feature scripts only. Final classifier training and test results have not been added; no performance claim is made.
