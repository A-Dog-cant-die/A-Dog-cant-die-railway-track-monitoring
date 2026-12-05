# Railway bearing acoustic follow-up

This folder records a private-data, eight-class bearing-acoustics study and a grouped public acoustic benchmark. The repository contains source code and aggregate results only. It does not contain bearing signals, per-window labels or predictions, model weights, noise clips, papers, or machine-specific paths.

## Study status

The 2026-12-03 CPU screens found that time-spread labeled references can improve the earliest clean recording block, while strong synthetic background noise remains difficult. Three prespecified support-time offsets, three target-noise draws, and three source augmentation SNR recipes have been screened on the same query partitions. These are exploratory results from repeatedly inspected development recordings. Physical bearing and acquisition identities have not been verified, so time folds are not independent bearing replications. See `RESULTS_20261203.md` and `DATA_PROTOCOL.md`.

The later direction screen corrects a source-SNR assignment confound, audits confidence-based rejection, tests feature-only global-budget label selection, and compares 64 versus 256 target labels. It prioritizes testing class-discriminative noise robustness before active selection. The first matched-backbone representation pilot found no stable advantage from plain paired consistency or class contrastive training on the difficult early block. Fixed frequency removal, simple temporal summaries, source-only top-64 feature selection, and fixed local time blocks also failed to improve both the hard noisy block and realistic random-support protocol. A local-patch stability audit rejected fixed patch selection. See [research direction and evidence](DIRECTION_SCREEN_20261203.md) and the dated diagnostic reports below.

The [public AHU grouped protocol](PUBLIC_AHU_PILOT_20261204.md) uses 30 direct-microphone recordings, nine held-out fault-type/speed combinations, and a stricter cross-recording support condition. In synthetic -15 dB noise, the source-augmented logistic baseline reached 0.559 mean Macro-F1 with no target labels and 0.625 with 8/class support from another recording; healthy false alarms remained high. Same-recording support is much easier and cannot establish independent-bearing generalization. A [fixed PCEN frontend](PCEN_SCREEN_20261204.md) performed markedly worse under the same protocol. A separate [UORED physical-bearing grouped baseline](PUBLIC_UORED_BASELINE_20261204.md) reaches five-fold record-level Macro-F1 0.570 ± 0.202 with only 10% outer-race recall. A fixed [log-STFT/envelope combination](ENVELOPE_TRANSFER_SCREEN_20261205.md) raises UORED F1 to 0.698 and outer-race recall to 60%, but loses 0.102 F1 on AHU cross-recording -15 dB noise; speed-order normalization does not recover the log-STFT anchor. No new method has passed the large-compute gate.

## Data required to reproduce locally

Obtain authorized private data separately and place the prepared arrays under a local `data/` directory:

- `bearing_signals.npy`: `(4480, 12800)`, float32, 25.6 kHz, half-second windows.
- `bearing_labels.npy`, `bearing_split.npy`, `bearing_segment.npy`: one entry per window.
- `noise_train.npy`, `noise_val.npy`, `noise_manifest.csv`: authorized background-noise inputs used only for synthetic interference.

The frozen-CNN diagnostic additionally requires the exact local checkpoints described by its protocol. None of these private inputs or weights is part of this repository.

The scripts use paths relative to `project/`. Install the packages in `requirements.txt`, then install a matching CPU or CUDA PyTorch wheel for the target machine. Place authorized private arrays under `project/data/`. Results are diagnostic and must not be presented as independent external validation.

For the public AHU benchmark, run `python scripts/download_ahu_pam_dm.py` from `project/` and keep the downloaded files under `project/data/public/ahu_pam_dm/`, or pass `--data` to the benchmark scripts. The noise-stress script additionally uses ESC-50-style noise arrays and a manifest under `project/data/`. Build them from the separately supplied 2-second, 44.1 kHz `.mat` sound files with `python scripts/prepare_esc50_noise.py --source-dir SOURCE --out-dir data`, or use `--verify-existing` to audit an existing pool. All 2,000 supplied files and 1,997 included clips were independently verified against the existing arrays within a 1e-6 absolute tolerance; see `ESC50_REPRODUCTION_20261204.md`. The public bearing recordings and noise inputs are separate datasets. Never commit either raw dataset.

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
- `LOCAL_TIME_BLOCKS_20261204.md`: fixed two/four-block time-frequency summaries against the raw-statistics anchor.
- `LOCAL_EVIDENCE_20261204.md`: source-only local patch stability and transfer of class contrasts to labeled target supports.
- `PUBLIC_AHU_PILOT_20261204.md`: public acoustic download, grouped protocol, recording-identity check, and synthetic-noise stress test.
- `PCEN_SCREEN_20261204.md`: established PCEN frontend against matched log-STFT baselines, with stop decision.
- `ESC50_REPRODUCTION_20261204.md`: deterministic noise-pool rebuild, full-source verification, and asset requirements.
- `PUBLIC_UORED_BASELINE_20261204.md`: five-fold, physical-bearing held-out public microphone baseline and class-level failure analysis.
- `ENVELOPE_TRANSFER_SCREEN_20261205.md`: fixed envelope and speed-order pilots showing UORED complementarity and AHU negative transfer.
- `project/scripts/`: source for the fixed comparisons; output arrays and per-window predictions are intentionally excluded.
