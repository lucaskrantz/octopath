# T-025 — Compare the detector arms at matched precision across seeds

**Status:** doing — claimed in a ticket worktree.
**Claimed:** 2026-12-10
**Milestone:** M2
**Priority:** normal
**Safe to build:** yes
**Derived from:** docs/field-hard-clip-seed-variance.md
**Done when:** Both hard-clip arms report precision-matched operating points, or a development-selected threshold, under at least three process seeds alongside the fixed 0.50 and 0.10 thresholds, and the report states whether the supplemented arm's shortfall persists once precision is held equal.
**Verify:** Record each seed's precision-recall curve, the selected threshold and how it was selected, and at that threshold the true-positive and false-positive counts, empty-frame false positives on the 44 development negatives, small and camouflage matches, per-clip deltas and matched forecast-ready histories, for both arms. Confirm the threshold is selected on development recordings only and that the field-v1 test groups stay reserved.
**Depends on:** T-019
**Reviewed:** 2026-12-10 — new ticket from T-019. The fixed confidence levels quote different operating points, and the supplemented arm is worse at 0.10 in every seed.

## Context

The fixed confidence levels compare the two arms at different operating points. Across the three
seed pairs the supplemented arm's confidence-0.10 precision is lower in every seed by 10.22,
1.89 and 11.18 points while its confidence-0.50 precision is higher, so a single fixed threshold
can make the same supplement look better or worse depending on which point is quoted. Holding
precision equal is the comparison deployment would actually make.
[Seed variance](../docs/field-hard-clip-seed-variance.md) ·
[Per-seed metrics](../tools/annotate/field-v1/verification/hard-clips-seed-variance-report.json)
