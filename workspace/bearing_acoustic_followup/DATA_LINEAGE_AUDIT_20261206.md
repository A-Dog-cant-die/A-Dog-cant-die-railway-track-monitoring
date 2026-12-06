# Private bearing and noise lineage audit

Date: 2026-12-06. Scope: local manifests, QC receipts, chronology audit, and experiment protocols/results. This is a provenance audit, not a new model evaluation.

**Cross-branch correction:** the original audit below did not cover the completed six-class adaptation. The supplementary check at the end finds historical parent-segment exposure in 60/80 guard queries and 102/136 early/late queries. Neither is a wholly unused project-level confirmation set. See the [retrospective](EXPERIMENT_RETROSPECTIVE_CN_20261206.md) for the resulting claim corrections.

## Confirmed class map

| Label | Class |
|---:|---|
| 0 | Healthy bearing |
| 1 | Inner-race mild fault |
| 2 | Inner-race moderate fault |
| 3 | Inner-race severe fault |
| 4 | Outer-race mild fault |
| 5 | Outer-race moderate fault |
| 6 | Outer-race severe fault |
| 7 | Rolling-element fault |

The map is recorded in `DATA_PROTOCOL.md`, `bearing_full_qc.json`, and `bearing_manifest.csv`; each retained class has 560 windows.

## Window order and split

The curated manifest contains 4,480 selected half-second windows, 560/class. For every class, the historical partition uses the same segment-index intervals:

- split 0 / training pool: indices 11–350 (340/class)
- guard: indices 351–355 and 466–470
- split 1 / historical validation: indices 356–465 (110/class)
- split 2 / historical test: indices 471–580 (110/class)

`chronology_audit.json` confirms monotonic timestamps on the 0.5-s segment grid. It explicitly does not establish recording identity, physical-bearing identity, operating state, or independent acquisition sessions. The current five-block experiments subdivide split 0; their folds are temporal blocks in these same class-specific streams, not independent bearing replicates.

The historical validation/test arrays are not pristine holdouts: the 2026-11-20 `12.统一协议模型对比` protocol used split 1 for checkpoint selection and split 2 for scoring, and older saved results include their test predictions. The five-temporal-block follow-up screens restricted themselves to split 0; subsequent early/late and guard diagnostics used additional archive regions. Split 1/2 cannot now be described as an untouched confirmation set.

No verified physical-bearing IDs, acquisition-session IDs, or operating-condition histories appear in the curated manifest. Therefore the private data support class- and time-window analysis only; they do not support leakage-audited leave-one-bearing-out validation without recovering external provenance.

## Synthetic noise source partition

The current manifest has 918 source IDs in the train pool, 304 in validation, and 301 in test. Source-ID intersections between these three pools are empty. The noise QC records four source IDs whose files span multiple official ESC-50 folds, but each such source ID remains within one of the local pools. Target noise receipts used in the latest screens are source-ID/hash-disjoint from source augmentation. This establishes separation for the saved synthetic-noise inputs, not equivalence to field railway noise.

## Consequence for current claims

1. Keep split-0 temporal screens labeled exploratory and development-only.
2. Do not reuse split 1 or 2 as a fresh final test.
3. Any private result remains conditional on the curated class-specific recordings and synthetic ESC-50 noise.
4. A future grouped public-bearing run can establish evidence on that public task only; it cannot create missing private bearing/session IDs.

## Sources inspected

- `railwaydata/.../7.25600八分类实验/data/DATA_READY.json`
- `railwaydata/.../7.25600八分类实验/data/bearing_manifest.csv`
- `railwaydata/.../7.25600八分类实验/data/bearing_full_qc.json`
- `railwaydata/.../7.25600八分类实验/data/chronology_audit.json`
- `railwaydata/.../7.25600八分类实验/data/noise_manifest.csv`
- `railwaydata/.../7.25600八分类实验/data/noise_qc.json`
- `workspace/bearing_acoustic_followup/DATA_PROTOCOL.md`
- `railwaydata/.../12.统一协议模型对比/PROTOCOL_CN.md`


## Original archive and separate THDData files checked (2026-12-06)

The original `25600Hz.zip` is present and its SHA-256 matches the value recorded during preprocessing. Its 6,094 ZIP entries are the 6,084 window files, eight class folders, and one `manifest.csv`. That archive manifest records class folder, segment index, the operation `copied_segment`, source/organized file paths, and 12,800 samples per segment. The source paths point to per-class `THDData_Segments-0.5s/segment_XXXX.txt` files; they do not record physical bearing serial numbers, independent acquisition sessions, or raw-run identifiers. This confirms integrity and temporal segmentation but does not recover a group-aware split.

Separate `THDData1.txt` copies exist elsewhere in the data directory. Their time-column increments are approximately 1.953125e-5 s (51.2 kHz), unlike the private benchmark's 25.6 kHz windows. The current archive manifest does not link those files to the eight class labels or identify their bearing/session provenance. They must not be treated as an independent validation set without that provenance.

Result: the available original archive does not currently provide verified physical-bearing or session groups, and the separate 51.2-kHz files cannot repair that gap from their filenames/time column alone.

## Supplement: cross-project parent-segment exposure (2026-12-06)

The deterministic [audit script](project/scripts/audit_retrospective_parent_exposure.py) matches normalized archive-member names to the completed `paper_51k_sixclass_onecrop_20261122/signal_manifest.csv`. That historical manifest contains 3,616 unique original 0.5-s parent segments, each represented by one 0.1-s crop after upsampling.

| Query collection | Query windows | Matching historical parents | Prior train | Prior validation | Prior test |
|---|---:|---:|---:|---:|---:|
| Two guard regions | 80 | 60 | 42 | 5 | 13 |
| Early/late queries | 136 | 102 | 64 | 20 | 18 |

Matches occur in original eight-class labels 0, 2, 3, 5, 6 and 7. No matches for labels 1 and 4 were found in this particular historical manifest. This is a confirmed lower bound against one historical branch, not proof that all unmatched windows were never used anywhere.

The audit JSON???????????????? records counts and input/script hashes. Matching means the same original archive parent, not identical transformed arrays. It does not automatically establish direct train/query leakage within a current model fit. It does invalidate whole-project unseen/fresh-confirmation claims. Current scores remain development results subject to their documented within-run checks.

### Expanded scan of historical signal manifests

An additional [script](project/scripts/audit_all_sixclass_parent_manifests.py) examined the `signal_manifest.csv` files under the historical paper-reproduction runs directory; the machine-readable results???????????????? contain per-manifest hashes and matching counts. The earlier six-class adapted version has five crops per parent and the same 3,616 parents as the one-crop version; both reproduce the 60/80 and 102/136 overlaps already reported.

The earlier six-class balanced 300-record noise evaluation included **6 of the 80 guard parents** and **11 of the 136 early/late parents**, all with historical test role. Four SNR manifests list the same 300-parent evaluation cohort; their 6 and 11 counts must not be added across SNRs. These are subsets of the previously reported 60 and 102, not additional overlaps.

Three native-51.2-kHz experiment manifests and three small probe manifests lack a directly comparable canonical archive-parent key. Their exposure status remains unknown; no equivalence or non-overlap is inferred from the absence of a match. This scan covers only the specified manifest filename and runs directory, not the entire project history.

## Cross-tabulation of six- and eight-class historical partitions

The local-only parent registry generated from five specified manifests records the following parent counts. Columns describe the historical six-class one-crop split; rows describe the curated eight-class split. “Not in checked manifest” does not mean never used anywhere.

| Eight-class role | Six-class train | Six-class validation | Six-class test | Not in checked six-class manifest | Total |
|---|---:|---:|---:|---:|---:|
| train | 1,427 | 300 | 313 | 680 | 2,720 |
| validation | 464 | 101 | 95 | 220 | 880 |
| test | **468** | 94 | 98 | 220 | 880 |
| not in curated eight-class manifest | 169 | 44 | 43 | 1,348 | 1,604 |

Consequently, scoring a checkpoint trained using the historical six-class train partition on the entire historical eight-class test partition would include **468 test-window parents that were seen during six-class training**. The six-class input was a 0.1-s crop of the original 0.5-s parent after upsampling; the arrays are not identical and this cross-tabulation alone does not assert that such a cross-protocol comparison was actually performed. The separately reported six-class historical test result uses its own split. Future comparisons must group by original parent before assigning train/validation/test, or clearly label any overlap as development-only.

The registry is `project/results/private_parent_registry_20261206/PRIVATE_parent_registry.csv` and must remain local: it contains sample-level identity. Its [generation code](project/scripts/build_private_parent_registry.py) is shareable; the resulting registry is not.
