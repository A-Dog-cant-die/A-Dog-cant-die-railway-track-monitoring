# Evaluating vibration representations under maintenance-schedule proxy labels: a railway case study

**Manuscript status:** Developmental case-study draft, revised 14 October 2026. This manuscript synthesizes the completed experiments and audited predictions; it adds no fitted models, confirmation predictions, independent data, or inferential tests. Source identifiers [E01–E21] refer to the retained evidence catalogue; E22 records this revision's bounded literature-scope review and E23 its static representation-formula review. The companion `CLAIMS_TO_EVIDENCE.csv` locates numerical claims in source tables and records their SHA-256 hashes. The original Chinese manuscript and all earlier results are preserved.

## Abstract

Maintenance schedules can supply inexpensive labels for vibration research, but their interpretation depends on what was scheduled, how records were acquired, and which unit is evaluated. We examine complete stored vibration records from LRV4306 on Region 5, Denise–Glenbury, in DR-Train. A record is labelled associated when its audited acquisition date is within 60 days of an observed tamping schedule start date. We compare 27 separately constructed representations and six fixed learners, using 112 records from 2014 for training and 251 records from 2015 for development. All 35 representation–learner combinations with record-level average precision (AP) strictly above 0.70 undergo paired analyses over nine prespecified, distinct date-labelled training subsets. The six-variable acquisition-metadata Logistic baseline has full-budget AP 0.778240. Adding a 69-dimensional digital-band representation raises AP to 0.879839, a difference of 0.101599. Record AP increases in all nine subsets, but date-decision AP decreases in one. Metadata combined with a 49-dimensional channel-energy representation and TabICL exceeds the same-subset Logistic metadata reference under all three AP summaries in all nine subsets, while full-budget ROC-AUC and several date and direction rankings deteriorate. These findings describe learner- and sample-dependent predictive gains, not irreducible information about physical damage. The labels are computable from the observed calendar and dates; predicting them does not establish an operational maintenance use case. The 2015 population has participated in development, and only one conservative dependency component contains positive evaluation records. The study therefore contributes an auditable weak-label benchmark case and its failure modes, rather than an independently confirmed fault detector. [E01–E17]

**Keywords:** railway vibration; maintenance schedules; weak labels; acquisition metadata; restricted annotation budget; evaluation unit.

## 1. Introduction

Vibration archives and maintenance schedules offer an attractive but difficult interface for data-driven railway research. A schedule states that work was arranged at a place and time. It does not by itself establish that work occurred, that a physical defect was present, or that unmatched records describe healthy track. Associating signals with schedules creates an observable label, but the label's predictability and its engineering meaning are separate questions. [E01,E18]

This distinction is particularly important here because the target is determined by the acquisition date and an already observed calendar. Given those inputs, the target can be calculated directly; a vibration model is not required to recover it. Accordingly, this study does not propose a system for deciding maintenance need or providing early warning. It uses the schedule-association task as a case study of weak-label benchmark validity: what can models rank, how much do acquisition-related inputs compete with vibration summaries, and which apparent gains survive a change in training membership or evaluation unit? No additional calendar-oracle experiment was run for this revision; direct computability follows from the label definition. [E01]

Earlier development showed that six acquisition and positioning-quality variables could support a strong simple baseline. Comparing a complex vibration learner with a linear metadata learner would change both the input and the learner. We therefore distinguish three questions. First, under the same learning algorithm and training members, does concatenating a vibration representation improve performance over the specified metadata alone? Second, how does that difference change with the available labelled dates? Third, do favourable aggregate metrics coexist with adverse date, direction, or negative-record rankings? [E02,E06–E14]

The contribution is a traceable developmental comparison and an account of its evaluation limits. It is not a new learning algorithm. The frontends are predominantly fixed statistical and signal-processing constructions, and the two focal examples were identified after the complete screen. Their subsequent emphasis is not retrospectively presented as a preregistered scientific hypothesis. “Increment” below means an empirical performance difference for a specified learning pipeline and finite sample. It is neither conditional mutual information nor a causal effect. Even with the learning algorithm held fixed, adding inputs changes the available predictor class: a vibration feature can act as a nonlinear proxy for recorded metadata or for unrecorded acquisition conditions. [E02,E04,E10,E18]

## 2. Methods

### 2.1. Data, label, and population

The source is the DR-Train archive and its accompanying data description [R1]. We retain the audited LRV4306, Region 5 source records. Target schedule entries have a `Location` containing both Denise and Glenbury, case-insensitively, and a trimmed work-type text of `Tamping`. A record is positive if the absolute difference between its audited acquisition date and any observed target schedule start date is at most 60 days, inclusive. Negative means only that no observed target schedule meets this rule. The rule uses dates on both sides of a schedule and does not encode a prospective warning horizon. Neither work completion nor defect truth is asserted. Relative to the observed schedule-association task, these are deterministic rule labels. “Weak” refers to their status as unvalidated proxies for an unobserved physical condition; we have not measured their error rate against condition ground truth. The general weak-supervision terminology [R9] does not establish that error rate or make this a new weak-supervision algorithm. [E01,E22]

The unit is a complete stored vibration record from the corridor source. “Complete” means the complete file record used by the pipeline, not proof that every record spans the entire Denise–Glenbury corridor. Station names have not been projected into verified local maintenance-asset endpoints. The present task must not be confused with an earlier local-window, spatial-proximity task. [E01]

Features are available for 455 source records: 204 from 2014 and 251 from 2015. The inherited exclusion list removes 92 of the 2014 records under the full candidate-event and source-dependency isolation rules. This leaves 112 training records, comprising 91 positives and 21 negatives on 32 dates. Development uses all 251 records from 2015: 160 positives and 91 negatives on 56 dates, with 36 positive and 20 negative dates. Each date has a single label. All compared pipelines use these same retained records; records were not removed because their predictions were unfavourable. [E01,E05]

The split is forward in time, 2014 to 2015. A conservative dependency graph incorporates dates, all candidate events rather than only the target or first matched event, pass identities, GPS numerical identities, three-channel waveform identities, and acquisition-group relationships. The retained training side has four components and the development side has two, with no shared cross-side component. Each side has only one component containing positives. The two development components contain 22 all-negative records and 229 mixed records, respectively; the latter includes 160 positives and 69 negatives. These components are isolation constraints, not a demonstration of statistical independence. The 2015 population has already informed v1, v2, and v3 development and is called development data throughout. [E01,E14]

### 2.2. Representations and acquisition metadata

The 27 representations are separate model inputs, not a concatenation of all frontends. They include robust segment summaries, first and second differences, autocorrelation and Hjorth-type quantities, multiscale energy, envelopes, digital spectra, short-time Fourier and wavelet summaries, channel relationships, and filtering ablations. F01 is the inherited 294-dimensional statistical representation, and F02 is the inherited RQ189 interval-quantile representation. Those two matrices were reused after validation. The other 25 were extracted record by record for the same 455-source-record index, with source, code, and parameter hashes. The individual dimensions range from 15 to 294. F17–F21 use eight predefined, evenly located blocks of 8192 samples; other representations follow their registered whole-record definitions. Blocks were not chosen using development labels. Full definitions, column order, and provenance are retained in the frozen frontend register. [E02]

F16 has 69 dimensions: for each of three channels it contains eight `log1p` absolute Welch-band energies, eight energy shares, and seven adjacent-band log ratios. Welch estimation uses a Hann window of 1024 samples, 50% overlap, constant detrending, and spectral-density scaling. Band edges are 0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, and 0.5 cycles/sample. F13 has 49 dimensions: for the partitions into one, two, and four equal-sample-count segments, each segment contributes three channel mean-square shares, three channel-pair log ratios, and a maximum-minus-minimum share difference. These are digital-frequency and sample-index constructions, not physically calibrated frequency or distance representations. [E02]

The ordered metadata vector M contains `c1_sample_count`, `stored_acc_samp`, `GPS_raw_point_count`, `same_direction_raw_reference_p95_m`, `same_direction_raw_fraction_points_within50m`, and `same_direction_raw_reference_span_fraction`. The first three retain the inherited natural-log transform; the remaining three retain their raw values. M+S denotes a fixed concatenation of M followed by signal representation S, without label-based column selection or fitted mixture weights. The reviewed calculation paths did not show direct use of evaluation labels. Nevertheless, the upstream physical meaning of `stored_acc_samp` is incompletely established, and the GPS variables are positioning-quality proxies. M is a diagnostic reference, not a complete adjustment set for speed, operating conditions, gains, or collection batches. [E02]

Hilbert envelopes, full-record summaries, and bidirectional filters are offline inputs. No real-time detection claim follows. Filtering branches preserve before/after RMS, peaks, removed-energy fractions, and distortion diagnostics; removed energy is not presumed to be noise. F01 is not a cochlear model, F21 is not a complete scattering network, and RQ189 is a project representation inspired by interval quantiles rather than an exact QUANT reproduction [R2]. [E02,E15,E18]

### 2.3. Learners and fixed computation rules

Six learners and their parameters were fixed before the v3 screen. The 2015 development population was not used for within-screen hyperparameter fitting or early stopping, although it was used to screen and subsequently interpret methods.

| Learner | Fixed configuration and training boundary |
|---|---|
| L2 Logistic regression | C=1; lbfgs; maximum 1000 iterations; no class weighting; StandardScaler fitted to the current training subset only |
| RBF support-vector machine | C=1; gamma=scale; probability=False; training-subset StandardScaler; decision scores for ranking metrics |
| Extra Trees | 300 trees; minimum leaf size 2; unrestricted depth; max_features=1.0, meaning all input features; no bootstrap |
| XGBoost | 200 trees; depth 3; learning rate 0.05; L2 penalty 10; L1 penalty 0; full row/column sampling; histogram method; no development early stopping |
| TabICL v1 | Frozen 20250208 checkpoint and inherited wrapper; one estimator and retained context preprocessing; no update to pretrained weights |
| k-nearest neighbours | k=5; distance weighting; Minkowski p=2; training-subset StandardScaler |

The inherited seed is 20261013 where applicable, with the registered two-thread CPU settings. TabICL [R3] supplies a synthetic-pretraining prior unavailable to the from-scratch supervised references. Equal target-label budgets therefore do not mean equal total information or pretraining cost. The v1 paper uses at most 100 features in synthetic pretraining but also discusses inference and experiments with more features, including 500. Thus the 294/300-feature inputs exceed the synthetic-pretraining feature count; they are not outside all original-paper evaluation settings or a hard execution limit. Neither those original evaluations nor local execution establishes transfer to this task. M+F16 has 75 features and M+F13 has 55. The frozen wrapper, CPU setting, and one-estimator configuration apply an official learner here rather than reproducing all original TabICL benchmarks. [E02,E18,E22]

After label-blind frontend engineering pilots and training-side interface pilots, stage one evaluated all 27×6=162 signal-only combinations at the full retained training budget. Stage two included every combination whose record-level AP was strictly above 0.70, yielding 35, without a top-k truncation. The threshold defines a developmental work queue, not statistical evidence or an acceptable accuracy target. Constant, six-learner metadata, original F01, and inherited M+F01 comparisons are retained. [E04,E16]

### 2.4. Restricted labelled-date budgets

Training members were generated in advance by date, and all methods within a member use identical labels and development records. The budgets are 10%, 25%, 50%, and 100% of the 32 retained training dates, with actual group counts and class composition as follows. Single-class draws remain recorded as invalid and are not replaced; repeated full-budget aliases are not new fits. [E05]

| Member | Dates | Records | Positive records | Disposition |
| --- | --- | --- | --- | --- |
| b010_r1 | 4 | 9 | 9 | invalid: one class |
| b010_r2 | 4 | 13 | 11 | valid |
| b010_r3 | 4 | 8 | 2 | valid |
| b025_r1 | 8 | 33 | 31 | valid |
| b025_r2 | 8 | 50 | 42 | valid |
| b025_r3 | 8 | 25 | 15 | valid |
| b050_r1 | 16 | 58 | 43 | valid |
| b050_r2 | 16 | 53 | 42 | valid |
| b050_r3 | 16 | 71 | 59 | valid |
| b100_r1 | 32 | 112 | 91 | valid |
| b100_r2 | 32 | 112 | 91 | alias of b100_r1 |
| b100_r3 | 32 | 112 | 91 | alias of b100_r1 |

There are nine distinct valid members: two, three, three, and one at the respective budgets. “Small sample” here means a restricted number of labelled dates, not independent adjacent windows and not a standard meta-learning few-shot benchmark. The training subsets overlap and share the same development population. They are not nine independent validations. Because the available positive dependency groups do not support an adequate event-isolated, two-class nested design, the analysis uses fixed configurations and descriptive sensitivity rather than a fabricated nested evaluation. [E05,E14]

### 2.5. Metrics, paired comparisons, and audit

The primary metric remains pooled AP over all 251 development records, using the non-interpolated average-precision definition in the retained scikit-learn implementation [R8]. ROC-AUC and the negative-record weight among the highest-scored 26 records are also reported. When scores tie at the cutoff, the remaining selection weight is shared evenly. This quantity is a fixed-capacity ranking burden, not a false-positive rate at a fixed deployed threshold. AP summarizes precision–recall ranking and is not classification accuracy. No scores are claimed to be calibrated maintenance probabilities. [E03,E22]

Two prespecified sensitivity summaries reuse exactly the same scores and labels. Date-equal-weight record AP assigns each record weight 1/n_d, where n_d is the number of evaluation records on its date. Date-decision AP first averages all scores within a date and then evaluates the 56 dates equally. The latter describes a decision after all records of the day are available. Weighting records and aggregating scores answer different questions and do not replace the original primary endpoint. Single-label dates are not assigned within-date AP or ROC-AUC. For date examples, daily mean scores are ranked in ascending order with average ties, divided by 56; a higher percentile rank means a more positive position. [E03,E13]

The same-learner increment is AP(M+S,L,T)−AP(M,L,T), where L is the specified learner and T the training member. Differences against Logistic-M are separately marked as a strong diagnostic-reference comparison; for TabICL they also change the learner. Differences between M+S and S answer yet another question. All ranges and sign counts are descriptive, conditional on this screen and these finite members, and are not confidence intervals. The shared population and small number of positive dependency components preclude treating records, passes, or draws as independent inferential replicates. [E03,E07,E08,E10]

Saved predictions were read back to check record keys, labels, branch identity, and finite scores. Metrics were recomputed from those disk files with relative tolerance zero and absolute tolerance 10⁻¹². The v4 audit independently recalculated all 901 formal prediction files. The v5 manuscript audit then checked 35 combinations across all members, derived date ranks, and their evidence locations. This revision reuses those passed receipts, verifies the small source-table hashes, and rebuilds manuscript tables; it does not relabel this documentation work as new validation. [E16,E19]

## 3. Results

### 3.1. Complete screen and fixed references

All 27 frontends and all 162 full-budget signal-only combinations completed. Record AP ranged from 0.529761 to 0.878916. The 35 qualifying combinations comprised eight Logistic, four SVM, six Extra Trees, four XGBoost, twelve TabICL, and one KNN combination. Each has nine valid S/M+S pairs, giving 315 paired rows. Appendix A contains every qualifying combination; the supplement also preserves all 162 stage-one results and all 630 qualifying prediction-summary rows. [E04,E10]

| Pipeline | Record AP | ROC-AUC | Date-equal AP | Date-decision AP | Top-26 negative weight |
| --- | --- | --- | --- | --- | --- |
| Training-frequency constant | 0.637450 | 0.500000 | 0.642857 | 0.642857 | 9.426295 |
| Logistic M | 0.778240 | 0.621635 | 0.758634 | 0.749482 | 0.000000 |
| Logistic F01 | 0.652067 | 0.516552 | 0.677608 | 0.678575 | 10.000000 |
| Logistic M+F01 | 0.598889 | 0.421841 | 0.634971 | 0.630730 | 13.000000 |
| TabICL F01 | 0.754371 | 0.630082 | 0.770953 | 0.810880 | 5.000000 |
| TabICL M+F01 | 0.777553 | 0.644162 | 0.802144 | 0.837375 | 3.000000 |
| Logistic M+F16 | 0.879839 | 0.770467 | 0.877059 | 0.885988 | 0.000000 |
| TabICL F16 | 0.878916 | 0.759272 | 0.887279 | 0.897590 | 0.000000 |
| TabICL M+F13 | 0.796764 | 0.609203 | 0.784086 | 0.777531 | 0.000000 |

At full budget, Logistic M+F16 improved record AP over the same-learner M by 0.101599, date-equal-weight AP by 0.118425, and date-decision AP by 0.136506. The constant AP is the positive prevalence, 160/251=0.637450. Logistic has the highest full-budget metadata-only AP among the six learners, whereas TabICL-M has AP 0.573681; beating only the latter would not establish a gain over a strong metadata reference. Logistic-M and the three focal full-budget pipelines all have zero negative-record weight in the top 26. Higher AP therefore does not lower that particular burden further. [E06]

### 3.2. F16: a fixed-learner performance gain with member-dependent limits

| Member | Record AP | Δ record AP vs Logistic-M | Δ date-equal AP | Δ date-decision AP |
| --- | --- | --- | --- | --- |
| b010_r2 | 0.662748 | +0.060190 | +0.027488 | +0.037158 |
| b010_r3 | 0.716528 | +0.091722 | +0.102658 | +0.107371 |
| b025_r1 | 0.756350 | +0.042227 | +0.020567 | +0.016173 |
| b025_r2 | 0.644653 | +0.014969 | +0.010181 | -0.002742 |
| b025_r3 | 0.911189 | +0.129756 | +0.125434 | +0.120784 |
| b050_r1 | 0.699779 | +0.089401 | +0.078853 | +0.082762 |
| b050_r2 | 0.822178 | +0.048550 | +0.062987 | +0.086183 |
| b050_r3 | 0.826396 | +0.051593 | +0.049048 | +0.041388 |
| b100_r1 | 0.879839 | +0.101599 | +0.118425 | +0.136506 |

Logistic M+F16 increases record AP and date-equal-weight AP over the same-member Logistic-M reference in all nine members. Record differences range from +0.014969 to +0.129756. Date-decision AP and ROC-AUC each improve in eight and decline in one; their smallest differences are -0.002742 and -0.039973, respectively. Absolute record AP ranges from 0.644653 to 0.911189, which makes a report of only the full budget or best subset incomplete. Compared with F16 alone, adding M improves record AP in only five members. A gain from adding S to M does not imply a universal gain from adding M to S. [E07]

Signal-only F16 with TabICL attains the largest stage-one full-budget AP, 0.878916. Its two 10% members yield 0.741909 and 0.595134, the latter below the constant 0.637450. Adding M improves record AP in only three of the nine members. At full budget, M addition lowers record AP to 0.868734 and date-equal-weight AP from 0.887279 to 0.877287, yet raises date-decision AP from 0.897590 to 0.905408. The full-budget winner is therefore not a uniformly superior low-budget or aggregation-independent method. [E09]

### 3.3. F13: stability against a strong reference, with a different interpretation

| Member | Record AP | Δ record AP vs Logistic-M | Δ date-equal AP | Δ date-decision AP |
| --- | --- | --- | --- | --- |
| b010_r2 | 0.829876 | +0.227318 | +0.226609 | +0.261367 |
| b010_r3 | 0.781191 | +0.156385 | +0.154248 | +0.134019 |
| b025_r1 | 0.835218 | +0.121095 | +0.154829 | +0.168626 |
| b025_r2 | 0.796636 | +0.166952 | +0.149452 | +0.128637 |
| b025_r3 | 0.825219 | +0.043786 | +0.071941 | +0.081069 |
| b050_r1 | 0.798376 | +0.187997 | +0.193241 | +0.160575 |
| b050_r2 | 0.819175 | +0.045547 | +0.093200 | +0.110728 |
| b050_r3 | 0.810247 | +0.035444 | +0.058244 | +0.064136 |
| b100_r1 | 0.796764 | +0.018524 | +0.025452 | +0.028049 |

TabICL M+F13 has record AP between 0.781191 and 0.835218. Its three AP summaries exceed same-member Logistic-M in all nine members. The record differences range from +0.018524 to +0.227318, and the smallest date-equal-weight and date-decision differences are +0.025452 and +0.028049. Among the 35 M+S combinations, it is the only one meeting this joint post-screen description. This is a selected developmental observation, not a prospectively specified selection rule. [E08,E10]

Against the same-learner TabICL-M, the three AP differences are also positive for every member, with minima +0.124930, +0.136817, and +0.106223. That comparator is weaker than Logistic-M at full budget. Against F13 alone, adding M improves record and date-equal-weight AP in seven members and date-decision AP in six. At full budget, its ROC-AUC is 0.609203, below Logistic-M's 0.621635, despite its positive AP difference. The three-AP sign pattern identifies a candidate worth independent checking; it does not establish universal ranking improvement. [E08]

### 3.4. All qualifiers and retained counterexamples

| Comparison | Record AP increase/decrease/tie | Date-equal AP increase/decrease/tie | Date-decision AP increase/decrease/tie |
| --- | --- | --- | --- |
| M+S minus S | 168/125/22 | 167/126/22 | 159/133/23 |
| S minus same-learner M | 244/59/12 | 249/54/12 | 257/46/12 |
| M+S minus same-learner M | 253/50/12 | 263/40/12 | 261/42/12 |

These 315 rows share development data and overlapping training members; the sign fractions are not independent success probabilities. Only 12 of 35 combinations have positive M+S versus same-learner M record-AP differences in all nine members. M+S versus S has 125 record-AP declines, and 44 paired rows have inconsistent difference signs across the three AP summaries. At full budget, nine signal-only and eighteen M+S qualifying combinations exceed strong Logistic-M. Peak performance, fixed-learner increment, strong-reference increment, and member stability are distinct properties. [E10]

The original F01 counterexample remains: Logistic M+F01 reaches AP 0.598889, below both F01 alone (0.652067) and M alone (0.778240). TabICL M+F01 improves record AP over F01 in only four of nine members and date-decision AP in only three. F16-SVM improves record AP after concatenation but increases its full-budget top-26 negative weight from 2 to 4. F03-XGBoost has date-decision AP 0.863693 but record AP 0.683104 and therefore remains outside the frozen work queue. F25 wavelet-threshold denoising removes a median of approximately 80.97% of channel-two energy and yields no qualifying learner. Removal does not establish that the removed part was noise. These are failure modes of concatenation, capacity ranking, evaluation-unit choice, and filtering, respectively. [E11,E15]

### 3.5. Dates and subgroups with worsened rankings

| Pipeline | Inbound AP / ROC-AUC (130 records, 84 positive) | Outbound AP / ROC-AUC (121 records, 76 positive) |
| --- | --- | --- |
| Logistic M | 0.779797 / 0.611284 | 0.779628 / 0.635965 |
| Logistic M+F16 | 0.894213 / 0.790890 | 0.863616 / 0.748538 |
| TabICL F16 | 0.897066 / 0.780538 | 0.858726 / 0.738596 |
| TabICL M+F13 | 0.788105 / 0.569876 | 0.814946 / 0.658772 |

The two focal F16 pipelines improve AP and ROC-AUC in both directions relative to Logistic-M. TabICL M+F13 improves inbound AP but lowers inbound ROC-AUC from 0.611284 to 0.569876. Direction is a descriptive subgroup of the same development material; these values are not direction-specific physical treatment effects. [E12]

Under daily decision ranks, Logistic M+F16 moves eleven of twenty negative dates downward and nine upward. Of the thirty-six positive dates, fifteen improve, twelve deteriorate, and nine tie. The positive date 2015-12-04 falls from percentile rank 0.732143 to 0.214286; the negative date 2015-12-15 rises from 0.089286 to 0.267857. Signal-only F16-TabICL lowers the positive date 2015-10-10 from 0.946429 to 0.053571. High pooled AP can coexist with severe deterioration on particular dates. [E13]

For TabICL M+F13, the negative-date mean rank rises from 0.472321 to 0.489286, and the positive-date mean rank falls from 0.529266 to 0.519841. Twenty-two positive dates deteriorate, thirteen improve, and one ties. The negative date 2015-12-15 rises from 0.089286 to 0.678571. AP and average rank weight different aspects of ordering, so this is not an arithmetic contradiction; it rules out a claim that all dates improve. [E13]

The 22-record all-negative dependency component has mean record-rank percentile 0.432995 under Logistic-M, compared with 0.379029 for Logistic M+F16, 0.398950 for signal-only F16-TabICL, and 0.370156 for TabICL M+F13. Those improvements do not cover the other 69 negative records in the mixed component. In that mixed component, TabICL M+F13 has ROC-AUC 0.593116, below the reference 0.623370. A favourable all-negative subgroup cannot substitute for reporting all negative dates. [E14]

### 3.6. Execution, reuse, and cost

The completed v3 run retained 901 formal predictions and 162 training-side interface-pilot predictions. It reused 99 old predictions and made 964 new classifier/context-fit calls, including the 162 pilots, plus 431 scaler fits: 1395 explicit fit API calls. Library-internal call frames are logged separately and are not independent model trainings. No trials remained unfinished in the final registry. [E16]

The 25 new frontends consumed approximately 10,134 accumulated worker-seconds; the four filtered-F01 branches accounted for approximately 63.6%. These are accumulated worker times, not parallel wall-clock time. Differences in dimensions, task counts, and reused inputs prevent a fair learner-speed ranking from total model seconds. The results do not establish that more costly filtering or pretraining uniformly improves low-budget performance. [E15]

## 4. Discussion

### 4.1. What the observed increment does—and does not—show

The fixed-learner F16 comparison supports a narrow claim: under the specified Logistic pipeline and finite training members, adding F16 improves exploitable predictive performance over six specified metadata variables. It does not demonstrate that M lacks all information needed to reproduce the same ordering in a richer metadata-only model, nor that vibration has positive irreducible conditional information about damage. For example, if S were a deterministic nonlinear function of M, adding S could improve a linear learner while adding no information in the information-theoretic sense. This logical possibility is not asserted to be the observed physical mechanism. We do not introduce a new nonlinear-baseline search to resolve it on already selected 2015 data. [E02,E07]

The F13 result is a complementary observation about stability against a strong diagnostic reference over the retained members. Its cross-learner comparison with Logistic-M cannot isolate input contribution. The same-learner TabICL-M comparison is separately available, but no comparison establishes removal of unobserved acquisition variation. Digital bands and channel-energy ratios can respond to operating conditions, gains, record length, and collection batches as well as to track-related sources. Neither a high metadata AP nor a positive vibration increment determines the physical cause. No residualization experiment was performed. Prior work shows that linear confound removal combined with nonlinear learners can introduce confound leakage even when removal parameters are learned on training data [R7]; it motivates care in a separately designed study, not a diagnosis of that mechanism in these unresidualized results. [E02,E08,E22]

Static inspection of the frozen formulas provides a narrower interpretation than naming either frontend simply “energy.” F16 combines absolute levels, spectral shares, and contrasts. Uniform amplitude scaling changes its absolute-energy terms; shares are invariant only when the epsilon-clipped denominator is inactive, and epsilon-regularized log ratios are generally only approximately invariant when energies are well above epsilon (10⁻¹²). F13's channel shares and ratios are generally altered by channel-specific scaling, even where common scaling approximately cancels. Sensor location, axis, record coverage, and sample segmentation are not normalized by these algebraic properties. These are properties of the recorded formulas, not measured hardware changes or a newly executed perturbation experiment. They do not identify which subcomponent caused the observed AP. [E02,E23]

### 4.2. Benchmark utility is not an operational prediction use case

The current label is an encoding of an observed date calendar. It is useful for investigating how proxy labels interact with acquisition features and evaluation rules, but successful reconstruction of that encoding is not evidence that the model improves an actual decision. A future deployment task would have to specify an unknown quantity at prediction time, an action enabled by the score, a valid label and acquisition cutoff, and a comparison with information already available to the operator. An independently confirmed calendar-association score would still not, by itself, establish fault detection or maintenance need. This distinction should guide study selection rather than be left as a final disclaimer. [E01,E17]

### 4.3. Label units and prediction units produce different questions

Labels are constant within dates, while the original main metric weights individual records equally. Dates with more records consequently exert more influence. Date-equal weighting corrects this frequency difference but keeps within-date scores; date-decision AP removes within-date ordering by averaging. Their disagreements expose distinct estimands rather than a choice of whichever metric looks best. Moving the primary unit to dates in future work would require a new, prospectively defined training, prediction, and evaluation protocol on new material. This manuscript preserves the record-level primary endpoint and reports both sensitivities. [E03,E12,E13]

### 4.4. Restricted labels and post-selection reporting

The budgets restrict observed labelled dates; they do not create more independent events. Training class compositions differ substantially, and the pre-generated all-positive draw is left invalid. The nine finite members describe sensitivity to these particular subsets. They do not quantify the uncertainty of searching 162 combinations, selecting 35, and then emphasizing F16 and F13 on the same population. Selection itself can overfit a finite-sample evaluation criterion [R5], and structured dependence makes the split's intended generalization question consequential [R6]. These literature findings do not supply a numerical correction for this case. The complete retained result range, including drops below the constant and direction-specific AUC losses, is therefore central to the contribution. [E04,E05,E09,E10,E22]

### 4.5. Relationship to prior methods

DR-Train and its source description establish data provenance and channel context [R1], not verified fault labels for this target. QUANT [R2] motivates interval-quantile thinking, while the project RQ189 omits parts of the original method. TabICL [R3] is used with a frozen v1 checkpoint rather than a moving current default. Classical spectral, wavelet, and filtering operations are engineering frontends, not claimed 2024–2026 inventions. MOMENT [R4] was reviewed as background but was not evaluated. The paper's potential contribution is a reproducible account of the conditions under which weak-label input comparisons are interpretable, not algorithmic novelty or a universal railway ranking. [E18]

## 5. Independent-confirmation status and limitations

The prior qualification audit examined 48 vehicle×region×actual-year combinations and 7476 source-index entries, including a necessary reread of 287 GPS files. No eligible confirmation population was established. Other Region 5 vehicle records have candidate-event sharing and channel-semantic differences. For 2016, absent target schedules and unproven log completeness cannot be translated into confirmed negatives. Different filenames, regions, publication dates, or vehicles do not establish isolation. [E17]

The subsequent bounded local-delta audit found no change in the names and sizes of 49,234 raw-library files or in 31 core input hashes; it did not rehash every waveform or prove that no file exists anywhere on the computer. Seven public-source families were reviewed, with none qualified for the same frozen task. That finding is an eligibility assessment, not a new performance test. [E20,E21]

The retained confirmation register has 87 deduplicated configurations and 783 pending member-level tasks, not executed confirmation results. The population and labels still await qualifying new inputs. At minimum, confirmation requires new actual-acquisition indices; complete schedule records and coverage declarations through 60 days before and after the evaluation interval; equivalent three-channel sensors and six metadata definitions; full candidate-event, pass, numerical-waveform-copy, GPS, and collection-group relationships; and a documented prior-use history. Payload isolation not inspected because earlier gates failed remains unverified. All registered configurations and controls must be fixed before new scores are examined. [E17]

The principal limitations are the unvalidated link from schedules to physical condition, repeated use of development data, a single positive conservative dependency component on the development side, uncalibrated physical frequency/distance axes, incomplete metadata semantics and deployment availability, and unequal pretraining information across learners. More subsets, seeds, or records from the same dependency structure cannot remove these limitations. Statistical significance, causal attribution, independent confirmation, and deployable warning utility are not claimed. The retained state is `confirmation_inputs_missing`; v3 remains `completed`. This manuscript revision adds zero fits and zero confirmation predictions. [E16–E21]

## 6. Conclusion

Under fixed populations and schedule-association labels, particular vibration representations improve the predictive performance available to specified learners beyond six acquisition metadata variables. F16 with Logistic provides a consistent record-AP increment across the retained members; F13 with TabICL and metadata provides a three-AP stability pattern against a strong diagnostic reference. Neither observation is uniform across all metrics, dates, directions, or inputs, and both arise from a development screen. The defensible research direction is a case study of weak-label benchmark validity, input comparisons, and evaluation boundaries. A physical monitoring claim requires a separately defined operational target and suitable independent evidence. Additional searching on 2015 is not the next step.

## References and implementation attribution

The references below retain previously reviewed primary method sources and official implementations, with a bounded v6 check of source, selection, dependence, metric, and confounding scope. The companion literature register distinguishes full-text sections, abstracts, official documentation, and earlier retained full text; it does not claim every reference was newly reread in full. No new method reproduction is claimed in this manuscript revision. [E18,E22]

1. **[R1] Liu et al.** Dynamic responses, GPS positions and environmental conditions of two light rail vehicles in Pittsburgh. *Scientific Data* (2019). [Source description](https://doi.org/10.1038/s41597-019-0148-9); [official DR-Train archive](https://zenodo.org/records/1432702).
2. **[R2] Dempster, Schmidt, and Webb. QUANT, 2024.** [Primary paper](https://link.springer.com/article/10.1007/s10618-024-01036-9); [author implementation](https://github.com/angus924/quant). RQ189 is a project adaptation, not an exact reproduction.
3. **[R3] Qu et al. TabICL, ICML 2025.** [Primary paper](https://proceedings.mlr.press/v267/qu25d.html); [official implementation](https://github.com/soda-inria/tabicl). The experiment uses its frozen v1 checkpoint.
4. **[R4] Goswami et al. MOMENT, ICML 2024.** [Primary paper](https://proceedings.mlr.press/v235/goswami24a.html); [official implementation](https://github.com/moment-timeseries-foundation-model/moment). Background only; no experiment here.
5. **[R5] Cawley, G. C., and Talbot, N. L. C.** On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation. *Journal of Machine Learning Research* 11 (2010). [Primary publication](https://www.jmlr.org/papers/v11/cawley10a.html).
6. **[R6] Roberts, D. R., et al.** Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography* (2017; online 2016). [Primary publication](https://doi.org/10.1111/ecog.02881).
7. **[R7] Hamdan, S., et al.** Confound-leakage: confound removal in machine learning leads to leakage. *GigaScience* 12, giad071 (2023). [Primary publication](https://doi.org/10.1093/gigascience/giad071). The 2022 arXiv record is a preprint, not the final publication year.
8. **[R8] scikit-learn developers.** `average_precision_score`, official API documentation, checked against the retained 1.9.1 implementation. [Definition and sample weights](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html).
9. **[R9] Zhou, Z.-H.** A brief introduction to weakly supervised learning. *National Science Review* 5(1) (2018; online 2017). [Conceptual source](https://doi.org/10.1093/nsr/nwx106). Terminology only, not evidence of a measured error process in this dataset.

## Appendix A. All 35 qualifying combinations

S is the signal representation alone and MF is its fixed concatenation with M. Ranges cover the same nine finite training members, not confidence intervals. Fixed frontend/model order is used rather than a selectively truncated ranking. Every combination appears in the machine-readable [complete summary](tables/ALL_35_REVISED_SUMMARY.csv), [all member rows](tables/ALL_35_ALL_DRAWS.csv), and [complete 162-combination screen](tables/ALL_162_SIGNAL_SCREENING.csv). [E10]

| Frontend / learner | Full S AP | Full M+S AP | Nine-member S AP range | Nine-member M+S AP range | M+S > same-learner M: AP / date-equal / date-decision counts |
| --- | --- | --- | --- | --- | --- |
| F01 / ET | 0.764791 | 0.760660 | 0.633812–0.764791 | 0.640145–0.760660 | 7/9/8 |
| F01 / TabICL | 0.754371 | 0.777553 | 0.654937–0.787113 | 0.663161–0.777553 | 9/9/9 |
| F02 / ET | 0.727002 | 0.697283 | 0.607867–0.749786 | 0.604951–0.701627 | 6/7/8 |
| F04 / TabICL | 0.735179 | 0.744850 | 0.547084–0.798692 | 0.545923–0.798652 | 7/7/7 |
| F04 / XGB | 0.750410 | 0.776735 | 0.635851–0.750410 | 0.631560–0.776735 | 5/5/6 |
| F05 / LR | 0.728339 | 0.829166 | 0.507378–0.819315 | 0.480030–0.860568 | 5/5/5 |
| F05 / TabICL | 0.718713 | 0.726693 | 0.617403–0.791983 | 0.550492–0.765352 | 7/7/7 |
| F08 / SVM | 0.733120 | 0.800360 | 0.566299–0.829382 | 0.533019–0.892554 | 7/8/8 |
| F09 / LR | 0.708059 | 0.791446 | 0.642768–0.798424 | 0.607102–0.799572 | 7/7/6 |
| F09 / TabICL | 0.713174 | 0.794163 | 0.667841–0.787349 | 0.670929–0.824332 | 9/9/9 |
| F11 / SVM | 0.764726 | 0.849226 | 0.549256–0.764726 | 0.541429–0.849226 | 7/7/7 |
| F11 / TabICL | 0.701667 | 0.797230 | 0.615714–0.789656 | 0.662552–0.828268 | 9/9/8 |
| F13 / SVM | 0.733748 | 0.817079 | 0.587015–0.752162 | 0.666165–0.817079 | 8/8/8 |
| F13 / TabICL | 0.736243 | 0.796764 | 0.736243–0.866535 | 0.781191–0.835218 | 9/9/9 |
| F15 / ET | 0.810785 | 0.837885 | 0.714288–0.811539 | 0.708535–0.837885 | 9/9/9 |
| F15 / LR | 0.743410 | 0.818870 | 0.703161–0.827211 | 0.626041–0.856355 | 8/8/9 |
| F16 / ET | 0.804878 | 0.821792 | 0.659246–0.907406 | 0.643126–0.913886 | 9/8/8 |
| F16 / LR | 0.818179 | 0.879839 | 0.638125–0.870548 | 0.644653–0.911189 | 9/9/8 |
| F16 / SVM | 0.805288 | 0.842038 | 0.635731–0.805288 | 0.634304–0.854743 | 8/8/8 |
| F16 / TabICL | 0.878916 | 0.868734 | 0.595134–0.898188 | 0.602063–0.892296 | 8/8/8 |
| F16 / XGB | 0.858353 | 0.858353 | 0.637450–0.879977 | 0.637450–0.879977 | 5/5/6 |
| F17 / XGB | 0.701792 | 0.676439 | 0.634565–0.701792 | 0.634565–0.676439 | 4/6/5 |
| F18 / ET | 0.726762 | 0.728765 | 0.549638–0.726762 | 0.583835–0.728765 | 6/7/6 |
| F18 / LR | 0.749285 | 0.814201 | 0.594944–0.749285 | 0.570179–0.814201 | 3/2/3 |
| F18 / XGB | 0.709466 | 0.754436 | 0.637450–0.709466 | 0.637450–0.754436 | 6/6/6 |
| F19 / LR | 0.702946 | 0.656257 | 0.649156–0.728300 | 0.615571–0.811928 | 5/6/6 |
| F19 / TabICL | 0.706164 | 0.732493 | 0.598235–0.712821 | 0.584731–0.765542 | 9/9/9 |
| F20 / TabICL | 0.743318 | 0.666878 | 0.609242–0.856508 | 0.592998–0.878747 | 8/8/9 |
| F24 / ET | 0.740533 | 0.718916 | 0.647704–0.763794 | 0.646650–0.771567 | 8/9/8 |
| F24 / TabICL | 0.849346 | 0.777633 | 0.672247–0.849346 | 0.651390–0.777633 | 9/9/9 |
| F26 / LR | 0.722057 | 0.810206 | 0.591921–0.833841 | 0.545140–0.873140 | 6/6/6 |
| F26 / TabICL | 0.824141 | 0.726485 | 0.637695–0.824141 | 0.655056–0.829693 | 9/9/9 |
| F27 / KNN | 0.722397 | 0.812693 | 0.662152–0.785208 | 0.636223–0.831573 | 9/9/8 |
| F27 / LR | 0.821310 | 0.738383 | 0.665194–0.825919 | 0.622922–0.850962 | 4/7/8 |
| F27 / TabICL | 0.710329 | 0.729563 | 0.635519–0.790698 | 0.583214–0.804815 | 9/9/8 |

## Appendix B. Reproducibility and evidence files

The numeric tables are generated directly from hash-checked v5 evidence tables, without loading raw waveforms, importing the experimental pipeline, or fitting models. `build_and_verify_manuscript.py` writes the manuscript, the compact source-to-claim map, and `MANUSCRIPT_VALIDATION_RECEIPT.json`. The map records a source-relative file, SHA-256, row selector or derivation, and prediction path/hash when available. An evidence entry can be traced through the v5 table to its original v3 row and saved prediction. The v4 901-prediction readback receipt is reused; no full rerun is implied. [E16,E19]

| ID | Scope | Machine-readable location |
| --- | --- | --- |
| E01 | Population, label and source/dependency isolation | `CLAIMS_TO_EVIDENCE.csv`: E01 |
| E02 | Input definitions, metadata and frozen learners | `CLAIMS_TO_EVIDENCE.csv`: E02 |
| E03 | Metric definitions and estimands | `CLAIMS_TO_EVIDENCE.csv`: E03 |
| E04 | All 162 screening combinations and 35 qualifiers | `CLAIMS_TO_EVIDENCE.csv`: E04 |
| E05 | Original training-member register | `CLAIMS_TO_EVIDENCE.csv`: E05 |
| E06 | Full-budget controls and examples | `CLAIMS_TO_EVIDENCE.csv`: E06 |
| E07 | F16 Logistic member comparisons | `CLAIMS_TO_EVIDENCE.csv`: E07 |
| E08 | F13 TabICL member comparisons | `CLAIMS_TO_EVIDENCE.csv`: E08 |
| E09 | F16 TabICL low-budget and concatenation trade-offs | `CLAIMS_TO_EVIDENCE.csv`: E09 |
| E10 | All 35 combinations and 315 pairs | `CLAIMS_TO_EVIDENCE.csv`: E10 |
| E11 | F01 and retained failure examples | `CLAIMS_TO_EVIDENCE.csv`: E11 |
| E12 | Direction results | `CLAIMS_TO_EVIDENCE.csv`: E12 |
| E13 | Daily-decision ranks | `CLAIMS_TO_EVIDENCE.csv`: E13 |
| E14 | Conservative dependency groups | `CLAIMS_TO_EVIDENCE.csv`: E14 |
| E15 | Filtering and extraction costs | `CLAIMS_TO_EVIDENCE.csv`: E15 |
| E16 | Execution counts and prediction readback receipts | `CLAIMS_TO_EVIDENCE.csv`: E16 |
| E17 | Confirmation eligibility and pending state | `CLAIMS_TO_EVIDENCE.csv`: E17 |
| E18 | Primary literature and implementation attribution | `CLAIMS_TO_EVIDENCE.csv`: E18 |
| E19 | v5 archive/manuscript integrity and boundaries | `CLAIMS_TO_EVIDENCE.csv`: E19 |
| E20 | Bounded local delta qualification | `CLAIMS_TO_EVIDENCE.csv`: E20 |
| E21 | Public-source qualification | `CLAIMS_TO_EVIDENCE.csv`: E21 |
| E22 | v6 bounded primary-source and method-scope review | `CLAIMS_TO_EVIDENCE.csv`: E22 |
| E23 | Static representation formulas and epsilon-sensitive properties | `CLAIMS_TO_EVIDENCE.csv`: E23 |

Authors, affiliations, funding, conflict-of-interest declarations, permissions for releasing any source-derived material, target-journal formatting, and an independent subject-matter review remain author decisions. The present draft is an evidence-linked working manuscript, not a submission or a claim of publication readiness.
