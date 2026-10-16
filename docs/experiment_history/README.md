# Experiment history and delivery assets

This repository now tracks the experiment code, logs, predictions, model results, and review notes that were previously kept only in the local workbench. The 2026-10-16 batch includes `workspace/region2/experiments`, `workspace/region5/experiments` (excluding the 790 MB training-data duplicate), `workspace/region8/experiments`, `workspace/route2_demo` (excluding browser profiles), `workspace/_legacy`, `local_training_20261015` (excluding the virtual environment and caches), and `bidirectional_event_probe_20261015`.

Existing delivery ZIPs are published unchanged as assets of [rail-experiment-history-20261016](https://github.com/A-Dog-cant-die/A-Dog-cant-die-railway-track-monitoring/releases/tag/rail-experiment-history-20261016). Their original paths, byte sizes, and SHA256 hashes are in `release_assets_20261016.csv`. The ZIPs are not committed into Git because two are close to 1 GB; release assets preserve them without enlarging clone history.

The raw DR-Train corpus under `railwaydata` remains local. Derived matrices under `workspace/*/data_processed` also remain local, because they are not part of the uploaded experiment batch. Rebuild or obtain those inputs before re-running the experiments.

Read [the latest delivery review](20261016_latest_review_cn.md) for the status of cross-region AP, and [the bidirectional probe](20261015_bidirectional_cn.md) for the near-time inbound/outbound location test.
