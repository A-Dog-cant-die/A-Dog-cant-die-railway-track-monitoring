# Repeated-noise and support-time-offset diagnostic

This follow-up uses only the historical training partition of the private eight-class bearing set. It compares three fixed offsets of the same spread-support schedule (0, 3, and 6 windows), with four or eight labels per class, on a common query set of 176 windows per fold (22 per class). Each offset is evaluated on the same clean query and on three independently assigned target-noise mixtures at −10 and −15 dB.

For the hardest first temporal block with eight labels per class, clean Macro-F1 remains high across all three offsets: 0.960–0.972 for source/support-balanced logistic regression and 0.977–0.989 for the balanced RBF-SVM. Under noise, results are lower and vary across noise draws. For example, the RBF-SVM averages 0.644–0.680 at −10 dB and 0.559–0.621 at −15 dB across the three offsets. Healthy recall under −15 dB remains only 22.7–37.9%.

The screen therefore supports the earlier clean-condition result across nearby support placements, while it does not resolve early-block noise errors. No offset is a stable large winner. This remains an offline, retrospective, repeatedly explored development analysis; the five time blocks and noise draws are not independent bearing replications. It does not justify larger-model training yet.

All 420 metric combinations and 73,920 per-window predictions were recomputed; Macro-F1 and confusion matrices matched exactly, with no fit warnings. Individual labels, predictions, row indices, signals, and checkpoints are excluded from the repository.

Next: evaluate fixed simple baselines across more preregistered noise sources and SNRs, tune only within source-training blocks, and reserve a previously untouched confirmation partition before any compute-scale decision.

