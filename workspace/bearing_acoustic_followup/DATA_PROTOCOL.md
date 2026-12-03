# Data partitions and class annotations

## Eight-class label map

| Integer label | Class |
|---:|---|
| 0 | Healthy bearing |
| 1 | Inner-race mild fault |
| 2 | Inner-race moderate fault |
| 3 | Inner-race severe fault |
| 4 | Outer-race mild fault |
| 5 | Outer-race moderate fault |
| 6 | Outer-race severe fault |
| 7 | Rolling-element fault |

Each class has 560 half-second windows in the curated array. The eight-class mapping is explicit in the scripts and summaries; sample-level label arrays are not distributed.

## Original fixed partition

| Split code | Use | Total windows | Per class |
|---:|---|---:|---:|
| 0 | Training/development pool | 2,720 | 340 |
| 1 | Historical validation pool | 880 | 110 |
| 2 | Historical test pool | 880 | 110 |

All experiments reported here used split code 0 only. The historical validation and test signal arrays were not loaded for these experiments.

Within split 0, evaluation uses five contiguous temporal blocks. For each outer block, two adjacent segment positions on either side are excluded from source training. A segment index identifies position within its class recording; it does **not** establish that the eight class recordings share one physical bearing, operating condition, or acquisition session.

Support-label screens further divide each outer block into labeled support positions and a common query set, with a two-position temporal guard. The 2026-12-03 coverage screen is explicitly retrospective/offline: some spread-support labels occur later than query windows. It is not a simulation of an online startup procedure.

## Interpretation boundary

The windows are temporally related. The five folds, multiple noise draws, and model seeds are not independent bearing-level replicates. Physical bearing IDs, acquisition IDs, and speed/load histories remain unverified. Results therefore describe the recorded development windows and synthetic-noise conditions only.

The repository excludes source waveforms, processed arrays, per-window true/predicted labels, sample indices, confusion matrices, noise audio, model checkpoints, and file hashes that could fingerprint private source data.

