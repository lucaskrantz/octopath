# T-014 — Measure whether reviewed underwater stills improve video detection

**Status:** done
**Completed:** 2026-12-09
**Evidence:** The [ablation report](../docs/field-stills.md), [versioned cohort](../tools/annotate/field-v1/verification/stills-ablation-cohort.json) and [paired metrics](../tools/annotate/field-v1/verification/stills-ablation-report.json) record 37 video samples in both arms plus 34 train-only stills in the supplemented arm. Both seeded fits completed 30 epochs. T-012 checkpoint replay reproduced its development predictions and scores exactly. At confidence 0.50 the stills raised recall from 52.88% to 59.13%, lowered precision from 93.22% to 83.11%, and increased empty-frame false positives from one to nine. Both runs missed all small and camouflaged boxes at that threshold. Kept the video-only recipe for the next default training run. Cohort rebuilds matched byte for byte, the duplicate and rights checks passed, and `make check` passed 28 tests.
**Follow-up:** [T-017](T-017-test-hard-video-detector-coverage.md) measures whether adding reviewed hard video examples improves detector recall and runtime track continuity.
**Claimed:** 2026-12-09
**Milestone:** M2
**Priority:** normal
**Safe to build:** yes
**Derived from:** docs/dataset.md
**Done when:** A detector ablation compares video-only training with the same video training data plus individually reviewed underwater stills, using the same model family and development videos. The report records changes in video precision and recall, including small and camouflaged positives and false positives on empty background, and recommends whether to include stills in a later training dataset.
**Verify:** Validate the versioned training manifest, per-asset usage rights, train-only assignment of added stills, unchanged video development and test membership, and duplicate isolation. Record the still count, training schedules, dataset and checkpoint fingerprints, and paired metrics for both runs.
**Depends on:** T-007, T-008, T-010
**Reviewed:** 2026-12-09 — confirm the ablation still applies. Use RF-DETR Nano in both arms of the paired comparison and reproduce the video-only T-012 baseline.

## Context

T-007 measured 48 photographs and found 34 underwater training candidates. Use the reviewed sample as the starting cohort and record the selection rule for any expansion. Keep the deployment footage as the evaluation domain. Report annotation yield and limitations caused by large or photographer-centred examples. Apply the per-asset license and attribution requirements from the source manifest.

[T-007 decision](T-007-inaturalist-stills-route.md) · [FathomNetCLEF protocol](https://www.kaggle.com/competitions/fathomnet-2026/overview/description)
