# T-027 — Measure final-test detection and tracking metrics on the reserved test groups

**Status:** doing — claimed in a ticket worktree.
**Claimed:** 2026-12-11
**Milestone:** M6
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/evaluation.md
**Done when:** The documented video-only RF-DETR Nano recipe is fitted once and evaluated on the two reserved field-v1 test recording groups, reporting detection AP50 and AP50-95, precision and recall at the configured operating points with the small and camouflage strata, and TrackEval HOTA, IDF1, MOTA, DetA and AssA per test recording together with matched instances and matched forecast-ready histories, with the mAP@0.50 ≥ 0.75 and IDF1 ≥ 0.80 targets scored explicitly rather than implied.
**Verify:** Record the checkpoint weight digest and resolved recipe options, the benchmark and split fingerprints, and proof that the two test groups contributed no training, selection or threshold-tuning images. Report per-recording and aggregate detection and tracking values, the reviewed frame and reference-instance counts with the explicit negatives, the audited per-clip camera policy used for the replay, and the duplicate and rights checks.
**Depends on:** T-010, T-012
**Reviewed:** 2026-12-11 — new ticket. Every field-v1 number reported so far comes from the four development recordings, so the reserved test groups have never been scored and the M6 row still reads unverified.

## Context

Every field-v1 number reported so far comes from the four development recordings. The two
reserved test groups have never been scored for detection or tracking, so the roadmap's M6 row
still reads "field gates unverified" and no release decision can be evidence-based. This is the
first ticket that spends the reserved split, so it must spend it once, under the frozen recipe,
and record enough for an independent reader to check the targets were met or missed.
[Evaluation protocol](../docs/evaluation.md) ·
[Detector comparison](../docs/field-detectors.md) ·
[Field tracking audit](../docs/field-tracking.md)
