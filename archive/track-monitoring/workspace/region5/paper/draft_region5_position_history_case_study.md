# Position history and cross-year evaluation in maintenance-record-associated railway track-window identification: a Region 5 case study

## Working manuscript draft

**Paper type:** research / case evaluation
**Scope:** Region 5; frozen strict60 maintenance-record-associated labels; 2014-to-2015 developmental comparison
**Status:** evidence-bounded draft; not yet submission-ready
**Citation status:** literature and data-source citations remain to be added

## Abstract

Track-condition monitoring models are often evaluated against maintenance records, although such labels do not necessarily represent defects or pre-maintenance deterioration. This distinction becomes important when maintenance activity is spatially persistent: a model may identify maintenance-associated windows while primarily exploiting where maintenance has historically occurred. Here we examine this issue in a Region 5 case study using a frozen strict60 labeling protocol and a directional 2014-to-2015 evaluation. Labels were constructed from maintenance-record associations defined by spatial overlap and a plus-or-minus 60-day time window, then connected to feature windows through trip identity and rounded position keys; they were not treated as direct defect ground truth. We compared a training-period position-history baseline with a Raw vibration-feature model and a Raw + Pass-relative representation that retained the original 846 features and added 846 within-trip relative features. Across all 47,613 test windows from 221 trips, the position-history baseline achieved an average precision of 0.6833 and a ROC-AUC of 0.8986, compared with 0.4943 and 0.6809 for Raw and 0.5132 and 0.6758 for Raw + Pass-relative. These results do not show that vibration features contain no information. They show that, under this label definition and evaluation range, spatial maintenance history is a stronger reference than the tested vibration representations. The study therefore reframes the contribution from proposing a superior vibration model to documenting the consequences of label semantics, spatial history and evaluation design in maintenance-record-associated track monitoring. Independent confirmation remains unavailable because the existing Region 5 maintenance-event source contains no target-maintenance coverage for 2016, while 2015 has already participated in method development.

## Introduction

Railway track-condition monitoring aims to identify locations and operating conditions that may require inspection or maintenance. Vibration-based sensing is attractive because it can cover long track segments during routine train operation and can provide information that is not available from sparse manual inspections. However, model evaluation depends on what the labels represent. A maintenance record is an operational event, not a direct observation of a defect, and a window associated with that record may correspond to deterioration before maintenance, a post-maintenance residual, or another spatially and temporally related condition. [Citation needed: track monitoring and maintenance-record labeling]

This distinction creates a specific evaluation risk. If maintenance activity is spatially persistent, a position-based predictor can perform well without using the vibration signal. Conversely, a vibration representation that removes trip-level or location-level information may discard signal that is predictive under the operational task, even if the transformation improves within-trip comparability. The relevant question is therefore not only whether a vibration model obtains a high score, but whether it contributes information beyond a transparent position-history reference under a fixed, reproducible label protocol.

The present study addresses this question in a Region 5 case study. We first audit the effective label task, including its spatial and temporal construction, trip identity, position rounding and multiple-event associations. We then evaluate three fixed representations under the same 2014-to-2015 split: a position-history baseline constructed only from 2014 labels, the Raw 846-dimensional vibration representation, and a Raw + Pass-relative 1,692-dimensional representation. The latter retains the original features and appends within-trip deviations after the audited feature-type transform; it does not apply location correction and uses one identical processing rule for all trips. We treat 2015 as a development dataset rather than an untouched confirmation set because it was used in earlier diagnostic and representation decisions.

The paper asks three questions. First, what task is actually defined by the frozen labels? Second, how do evaluation scope and aggregation alter the apparent comparison between representations? Third, do the tested vibration representations outperform a position-history baseline on the same windows? The answers determine the appropriate claim: a bounded evaluation of maintenance-record-associated track windows, rather than a claim of defect identification or early-warning performance.

## Results

### The frozen labels define maintenance-record association rather than defect truth

The Region 5 feature table contains 112,888 windows from 541 trips spanning 2013-2016. The strict60 label file contains maintenance associations generated from spatially overlapping event ranges and a plus-or-minus 60-day window. The evaluation target is obtained by selecting records whose maintenance type contains `tamping` and matching the rounded key `(pass_id, round(center_pos, 1))`. This preserves trip identity in the final connection but does not turn the maintenance record into a direct measurement of track damage.

The temporal interpretation of the positive class is heterogeneous. Among the 30,449 target-positive windows in 2014-2015, 14,919 corresponded to maintenance after the pass and 15,530 to maintenance before the pass; no positive window was assigned to a same-day maintenance event in the audited reconstruction. A further 8,421 positive windows had candidate associations in both temporal directions. Thus, the same binary label can denote a pre-maintenance monitoring context or a post-maintenance association. We therefore refer to the task throughout as **maintenance-record-associated window identification** and do not use the labels as a synonym for defects, degradation severity or pre-maintenance demand.

### The 2014-to-2015 comparison is developmental and has substantial position overlap

The directional split used 43,074 windows from 215 trips in 2014 for training and 47,613 windows from 221 trips in 2015 for testing. The training set contained 16,110 positive and 26,964 negative windows; the test set contained 14,339 positive and 33,274 negative windows. The 2015 test trips did not share frozen event IDs with 2014, but position overlap remained high: 2,819 of 3,251 test position keys had appeared in 2014, and 1,210 of 1,303 positive 2015 position keys had appeared among 2014 positive windows. This split therefore tests a new set of trips and maintenance events under substantial spatial reuse, not new-position or independent-event generalization in the strongest sense.

### A position-history baseline outperformed both vibration representations

The position-history baseline assigned each test window the positive-label proportion observed at the same rounded position among 2014 training windows. For positions not observed in 2014, it assigned the global 2014 training positive proportion of 0.3740. The baseline used no 2015 labels and no smoothing, interpolation, neighbourhood search or model fitting. It covered 46,101 of 47,613 test windows, or 96.8 percent, at positions seen in 2014; the remaining 1,512 windows used the global fallback.

Across all 221 test trips and all test windows, the position-history baseline achieved an average precision of 0.6833 and a ROC-AUC of 0.8986. Raw vibration features achieved 0.4943 and 0.6809, respectively. The Raw + Pass-relative representation achieved 0.5132 AP and 0.6758 ROC-AUC. Relative to the position baseline, Raw was lower by 0.1891 AP and 0.2177 ROC-AUC, while Raw + Pass-relative was lower by 0.1701 AP and 0.2228 ROC-AUC. The result is therefore not a small difference between competing vibration models: the strongest transparent operational reference substantially exceeded both vibration representations under the same protocol.

### Ranking diagnostics reproduce the position-history advantage across sample groups

We additionally compared the rate at which a negative window received a higher score than a positive window, counting ties as one half. In the 154 trips containing both classes, the error-ranking rate was 0.0156 for the position-history baseline, 0.3979 for Raw and 0.3604 for Raw + Pass-relative. In the 67 all-negative trips, the corresponding rates were 0.2136, 0.2159 and 0.2767. These diagnostics are descriptive ranking measures, not fixed-threshold false-positive rates and not an additive decomposition of AP. They nevertheless show that the position-history reference was competitive in both groups, whereas retaining raw information in the relative representation did not remove its disadvantage in all-negative trips.

### Preprocessing changes altered subgroup behaviour but did not establish a superior vibration method

The earlier fixed 25-trip normalization experiment and the cross-year ablations showed that feature preprocessing changed the apparent comparison. Pass-only centering and full normalization improved ranking within mixed-class trips while worsening the all-negative group; adding position correction partially restored aggregate performance but did not exceed Raw in the cross-year pooled evaluation. Raw + Pass-relative improved AP relative to Raw by 0.0189 on the same 2015 development set, but its ROC-AUC decreased by 0.0051 and its all-negative ranking error remained higher than Raw. Across seeds 42, 123 and 456, predictions were identical because the frozen XGBoost configuration did not introduce stochastic subsampling; this was a reproducibility check, not three independent stability replications.

## Discussion

The central finding is that a simple position-history reference was stronger than the tested vibration representations under the frozen Region 5 task. The evidence supports the claim that maintenance-associated labels in this setting are strongly predictable from spatial history. It does not establish that vibration features are uninformative, nor does it prove that the position baseline is a leakage artefact. Spatial persistence may be an appropriate component of the operational task if the intended use is repeated monitoring of known track segments. It becomes a confounder only if the intended claim is transfer to new positions or independent maintenance events.

The label construction limits the physical meaning of the comparison. The plus-or-minus 60-day association combines pre-maintenance and post-maintenance windows, and multiple candidate maintenance records can be associated with the same window. A high position-history score therefore indicates recurrence of the labelled maintenance association at a rounded position; it is not a calibrated probability of a defect. Similarly, vibration model scores should not be described as defect probabilities or advance-warning probabilities without a label design that isolates those tasks.

The apparent benefit of Raw + Pass-relative should be retained as a developmental observation but not promoted to a principal method contribution. Its AP improvement over Raw was reproducible under the fixed deterministic training configuration, and mixed-class per-trip AP improved on 115 of 154 trips. However, the same representation had lower ROC-AUC than Raw and higher all-negative ranking error. The position-history comparison further shows that the AP gain does not demonstrate incremental information from vibration features over the strongest available operational reference.

The study has three important boundaries. First, it is a single-region case study with a 2014-to-2015 developmental split. Second, the evaluation contains substantial position reuse and cannot establish new-position generalization. Third, the available event source has no Region 5 target-maintenance coverage in 2016. Although the feature table contains 96 trips and 20,533 windows from 2016, the strict60 target-positive count is zero; the 2016 rows present in the label file are surfacing associations tied to 2015 maintenance dates, not target tamping events. Treating 2016 as an all-negative confirmation set would therefore conflate missing event coverage with negative evidence.

These boundaries suggest a change in research positioning. The strongest supported contribution is an evidence-bounded evaluation of maintenance-record-associated track-window identification, showing why label semantics, spatial baselines and evaluation choices must be reported together. A claim that a vibration representation is generally superior requires a new data source with complete maintenance-event coverage in an independently frozen evaluation period. Such a dataset should be selected before model or feature decisions and should support the same position-history reference without using evaluation labels to construct scores.

## Methods

### Data and feature representation

We used the Region 5 `features_region5_cochlear_v3.parquet` feature table. The Raw representation contains 846 vibration-derived features. The Raw + Pass-relative representation concatenates the Raw features with 846 relative features. For each feature window x_ij in trip i, the relative component is

    z_ij = T(x_ij) - median_k_in_i T(x_ik)

where T applies the audited feature-type processing: energy-related feature groups receive `log1p` after non-negative clipping, while scale-invariant groups retain their original values. The median is computed using all unlabeled windows from the trip. This is an offline whole-trip calibration protocol and does not represent online real-time detection.

### Label construction and task definition

The strict60 label source was generated from Region 5 maintenance-event candidates using spatial overlap with a plus-or-minus 75 m tolerance and an absolute date difference of at most 60 days. The evaluation target selected maintenance records containing `tamping` and matched them to feature windows through `(pass_id, round(center_pos, 1))`. Full-negative evaluation was used; no negative sampling was triggered. The labels were audited against an independent reconstruction of the date, spatial and maintenance-type rules for the 2014-2015 evaluation windows.

### Temporal evaluation

The developmental temporal split used all 2014 windows for training and all 2015 windows for testing. The split was fixed before comparing Raw and Raw + Pass-relative. Each vibration branch used an independent StandardScaler fitted on training windows only and an XGBoost classifier with 300 estimators, maximum depth 6, learning rate 0.1, training-fold `scale_pos_weight`, and random state 42. The subsequent seed check used random states 123 and 456 without changing any other parameter; the resulting predictions were identical.

### Position-history baseline

The position-history baseline was computed without model fitting. For each rounded position key in the 2014 training data, the score was the proportion of training windows labelled positive at that key. A 2015 key absent from 2014 received the global 2014 positive proportion. No smoothing, interpolation, neighbourhood search or test-label adjustment was used. The baseline, Raw and Raw + Pass-relative predictions were saved for the identical 47,613 test windows and independently reloaded before metric recomputation.

### Evaluation metrics

The primary metric was pooled average precision over all test windows. ROC-AUC was reported as a secondary global ranking metric. We also reported the negative-higher-than-positive pairwise ranking rate separately for mixed-class trips and all-negative trips, with ties counted as one half. Per-trip AP distributions were used descriptively and were not substituted for the pooled primary metric. No significance tests, threshold optimization or post hoc branch selection were performed.

## Conclusion

This Region 5 case study shows that, under a frozen maintenance-record-associated label protocol and a 2014-to-2015 developmental split, a position-history baseline substantially outperformed Raw and Raw + Pass-relative vibration representations. The result supports a paper centred on label semantics, spatial history and evaluation boundaries rather than on a superior vibration model. The evidence does not establish that vibration features lack information or that position history is universally preferable. Because the existing Region 5 event source lacks target-maintenance coverage for 2016, independent confirmation cannot be completed within the current data. Further algorithm development should therefore wait for an independently frozen dataset with complete event coverage.

## Proposed main-text evidence allocation

| Evidence | Function | Destination |
|---|---|---|
| Strict60 date/spatial rule and temporal-direction audit | Define the actual task and its physical boundary | Main text, with full reconstruction in Supplementary Information |
| 2014-to-2015 sample counts and position overlap | Establish evaluation scope | Main text |
| Position-history vs Raw vs Raw + Pass-relative | Central comparison | Main text, primary table |
| Mixed-class/all-negative ranking diagnostics | Qualify the aggregate comparison | Main text, compact panel or table |
| Pass-only/full-normalization ablations | Explain preprocessing heterogeneity | Supplementary Information, brief main-text pointer |
| Seed identity check | Reproducibility/provenance | Methods or Supplementary Information |
| No eligible 2016 confirmation year | Boundary that changes interpretation | Main text Discussion |

## Terminology ledger

| Canonical term | Definition | Avoid |
|---|---|---|
| maintenance-record-associated window identification | Identification of windows connected to frozen maintenance records | defect detection, unless a separate defect label is introduced |
| strict60 labels | Frozen labels based on the archived spatial and plus-or-minus 60-day association rule | ground-truth defects |
| position-history baseline | 2014 training positive proportion by rounded position key | calibrated maintenance probability |
| Raw | Original 846-dimensional vibration representation | raw signal, unless raw waveform is meant |
| Pass-relative | 846-dimensional within-trip deviation appended to Raw | normalized features, because it is not the full NoiseNormalizer branch |
| Raw + Pass-relative | 1,692-dimensional concatenated representation | improved model |
| mixed-class trip | A trip containing both positive and negative labelled windows | positive trip |
| all-negative trip | A trip whose current frozen labels are all zero | healthy trip |

## Assumptions and missing inputs

- [Evidence needed] Verified citations for railway track monitoring, maintenance-record labels and position-history baselines.
- [Evidence needed] Complete data provenance for the original maintenance-event source and permission for public release.
- [Evidence needed] An independently selected evaluation period with complete target-maintenance coverage if the paper is to make a confirmation claim.
- [Evidence needed] Author decision on target journal, manuscript language and whether the current work is submitted as a case evaluation, benchmark or data-quality study.
- The position-history baseline is treated as an operational comparator, not as proof of leakage or proof that vibration features lack information.

## Drafting notes for the Chinese author

This draft reframes the manuscript from proposing a superior vibration model to evaluating a maintenance-record-associated task with an explicit position-history baseline. Keep the position-baseline advantage visible in the main text. Move the normalization ablations, 25-fold results and per-trip distributions to supplementary material unless they are needed to explain a conclusion-changing boundary. Avoid describing the labels as defects, the scores as calibrated probabilities, or the 2015 split as independent confirmation.
