# Railway bearing acoustic follow-up

This folder records a private-data, eight-class bearing-acoustics study. The repository contains source code and aggregate results only. It does not contain bearing signals, per-window labels or predictions, model weights, noise clips, papers, or machine-specific paths.

## Study status

The 2026-12-03 CPU screens found that time-spread labeled references can improve the earliest clean recording block, while strong synthetic background noise remains difficult. Three prespecified support-time offsets, three target-noise draws, and three source augmentation SNR recipes have been screened on the same query partitions. These are exploratory results from repeatedly inspected development recordings. Physical bearing and acquisition identities have not been verified, so time folds are not independent bearing replications. See `RESULTS_20261203.md` and `DATA_PROTOCOL.md`.

The later direction screen corrects a source-SNR assignment confound, audits confidence-based rejection, tests feature-only global-budget label selection, and compares 64 versus 256 target labels. It prioritizes testing class-discriminative noise robustness before active selection. The first matched-backbone representation pilot found no stable advantage from plain paired consistency or class contrastive training on the difficult early block. A seven-group frequency diagnostic found that fixed low-frequency removal does not improve both support protocols or the hardest noisy block. Two simple temporal-summary replacements also decreased noisy performance. Source-only top-64 feature selection produced one small favorable mean but harmed difficult classes and the random-support protocol. No new method has passed the large-compute gate. See [research direction and evidence](DIRECTION_SCREEN_20261203.md), the [representation pilot](REPRESENTATION_PILOT_20261204.md), the [frequency diagnostic](FREQUENCY_GROUPS_20261204.md), the [temporal diagnostic](TEMPORAL_AGGREGATION_20261204.md), and the [feature tradeoff diagnostic](SOURCE_FEATURE_TRADEOFF_20261204.md).

## Data required to reproduce locally

Obtain authorized private data separately and place the prepared arrays under a local `data/` directory:

- `bearing_signals.npy`: `(4480, 12800)`, float32, 25.6 kHz, half-second windows.
- `bearing_labels.npy`, `bearing_split.npy`, `bearing_segment.npy`: one entry per window.
- `noise_train.npy`, `noise_val.npy`, `noise_manifest.csv`: authorized background-noise inputs used only for synthetic interference.

The frozen-CNN diagnostic additionally requires the exact local checkpoints described by its protocol. None of these private inputs or weights is part of this repository.

The scripts use paths relative to `project/`. Install the packages in `requirements.txt`, then install a matching CPU or CUDA PyTorch wheel for the target machine. Place authorized private arrays under `project/data/`. Results are diagnostic and must not be presented as independent external validation.

## Files

- `DATA_PROTOCOL.md`: class IDs, data partition counts, temporal-fold rules, and privacy boundaries.
- `RESULTS_20261203.md`: aggregate outcomes and the next small-compute experiment.
- `NOISE_REPEAT_20261203.md`: repeated-noise, shifted-support diagnostic.
- `SOURCE_NOISE_20261203.md`: source augmentation SNR ablation.
- `DIRECTION_SCREEN_20261203.md`: paired correction, completed direction probes, recent papers/code, and the next falsifiable experiment.
- `REPRESENTATION_PILOT_20261204.md`: matched-backbone, three-seed CPU pilot and the resulting stop decision.
- `FREQUENCY_GROUPS_20261204.md`: all seven fixed frequency groups across five time folds, three conditions, and two support protocols.
- `TEMPORAL_AGGREGATION_20261204.md`: three time summaries on the same 90 matched comparisons.
- `SOURCE_FEATURE_TRADEOFF_20261204.md`: three source-only feature-ranking variants on another 90 matched comparisons.
- `project/scripts/`: source for the fixed comparisons; output arrays and per-window predictions are intentionally excluded.
