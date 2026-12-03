# Source-side noise-strength screen

Correction: this page retains the original v1 numbers. A code audit found that v1 also changed which source windows received the higher/lower SNR within each recipe. It is therefore not a strictly paired noise-strength ablation. A separate paired rerun fixes that assignment and checks that its matched recipe reproduces the preceding noise-repeat experiment.

V1 compares mild (−5/−10 dB), matched (−10/−15 dB), and strong (−15/−20 dB) recipes. The query, eight labels per class, three spread-support offsets, a source/support-balanced logistic-regression classifier, five temporal folds, and three target-noise draws stay fixed.

For the hardest first time block with spread support at offset 6, no source recipe repairs the noisy healthy-class failures. Across five folds and three target draws, the strong recipe has the largest v1 Macro-F1 at −15 dB; the matched recipe, not the mild recipe, is highest at −10 dB (0.890 versus 0.876). Mild is higher only on the first fold at −10 dB. On that fold, Macro-F1 remains around 0.62–0.73 and healthy recall around 30–46%. Differences cannot be attributed solely to noise strength because the assignment also changed.

V1 did not repair the early-block failures, but its differences cannot isolate the effect of training noise strength. It used 315 fixed combinations and 55,440 query predictions; saved F1 scores and confusion matrices were recomputed exactly. The dataset partition is train-only, the class map is in `DATA_PROTOCOL.md`, and no per-window label or signal is included here.

The strictly paired rerun is now complete: 315 combinations were recomputed, and all 105 matched-recipe groups exactly reproduce the earlier repeat probe. Its results and interpretation supersede causal comparisons from v1; see [the paired table and direction screen](DIRECTION_SCREEN_20261203.md).

