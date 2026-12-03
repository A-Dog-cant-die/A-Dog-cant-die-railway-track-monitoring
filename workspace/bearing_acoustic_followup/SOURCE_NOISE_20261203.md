# Source-side noise-strength screen

This fixed CPU ablation changes only the SNR of the single synthetic noise augmentation applied to source-training windows. It compares mild (−5/−10 dB), matched (−10/−15 dB), and strong (−15/−20 dB) recipes. The query, eight labels per class, three spread-support offsets, a source/support-balanced logistic-regression classifier, five temporal folds, and three target-noise draws stay fixed.

For the hardest first time block with the later spread support (offset 6), no source recipe repairs the noisy healthy-class failures. Across five folds and three target draws, the strong recipe gives a small Macro-F1 improvement at −15 dB, while the mild recipe is slightly better at −10 dB. On the hardest fold, these differences are not consistent: Macro-F1 remains around 0.62–0.73 and healthy recall around 30–46%.

The conclusion is that training noise level matters, but changing this level alone is not a robust solution. The experiment used 315 fixed combinations and 55,440 query predictions; all saved F1 scores and confusion matrices were independently recomputed exactly. The dataset partition is train-only, the class map is in `DATA_PROTOCOL.md`, and no per-window label or signal is included here.

