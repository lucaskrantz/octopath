# T-025 — Compare the detector arms at matched precision across seeds

**Status:** done
**Claimed:** 2026-12-10
**Completed:** 2026-12-10
**Evidence:** The [matched-precision report](../docs/field-matched-precision.md), [per-fit record](../tools/annotate/field-v1/verification/hard-clips-matched-precision-report.json) and [grids and curves](../tools/annotate/field-v1/verification/hard-clips-matched-precision-curves.json) re-score T-019's six selected checkpoints, each one verified by `model` weight-group digest and by the committed `observations.json` sha256 before its dense 100-point confidence grid is trusted, and reproduce the committed confidence-0.50 and 0.10 operating points field by field. Both arms are matched to the control's own confidence-0.50 development precision, 93.22%, 97.52% and 93.28%, by one stated rule — at least that precision, then the highest recall on the 0.01-step grid — which selects 0.50, 0.50 and 0.49 for the control and 0.32, 0.43 and 0.31 for the supplemented arm. At those points the recall gaps are −2.40, −11.06 and +2.89 points against −48.07, −24.04 and −29.33 at the fixed confidence 0.50, and −6.25, −17.31 and +3.36 under a closest-precision rule, so the box-level shortfall does not survive precision matching. The forecast-ready history shortfall does survive: ByteTrack replayed at each fit's selected floor with the audited settings, after the harness reproduced T-017's committed replay exactly (128 matched instances, 71 matched histories), keeps 0, 0 and 3 histories for the supplemented arm against 56, 57 and 57, and 0, 4 and 66 against 71, 71 and 71 at the fixed 0.10 floor, because the supplemented fits emit 11, 69 and 50 detections at or above the tracker's 0.50 high-confidence gate against 118, 121 and 119. Selection and every operating-point row read only the four development groups, no reserved test asset is scored or replayed, `make check` passes 42 tests with one deselected and pyright reports no errors, and `.venv-tickets/bin/tickets check --topic` passes.
**Follow-up:** Proposed, not filed: rescale the tracker's high and low confidence gates with each arm's selected threshold and replay the matched-precision streams, since the audited 0.50/0.10 gates were set for a 0.10 detector floor and starve track confirmation at a matched floor; and calibrate the supplemented arm's confidences, since it reaches equal precision only at 0.32, 0.43 and 0.31 with an order of magnitude less high-confidence detection supply. Both are recorded with Done-when and Verify conditions in [the report](../docs/field-matched-precision.md#follow-ups) and depend on this ticket.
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
