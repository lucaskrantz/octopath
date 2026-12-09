# T-014 — Measure whether reviewed underwater stills improve video detection

**Status:** doing — claimed in a ticket worktree.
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
