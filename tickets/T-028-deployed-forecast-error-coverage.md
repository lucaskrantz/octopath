# T-028 — Measure deployed forecast error and empirical coverage on the reserved test groups

**Status:** doing — claimed in a ticket worktree.
**Claimed:** 2026-12-11
**Milestone:** M6
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/evaluation.md
**Done when:** Using the final-test detector, tracker and calibration produced for T-027, the report states deployed two-second forecast error by horizon on the reserved field-v1 test groups, the count of eligible origins that actually produced a deployed forecast, missing targets by horizon, the split of camera exclusions from insufficient-history suppressions, and marginal radial coverage with mean radius at the configured nominal level.
**Verify:** Record the calibration pool's independent-group and sample counts per horizon, the null radii where a threshold is not met, the origin ledger, and per-step coverage. Prove that no test-group data entered training, checkpoint selection, threshold tuning or calibration, and reproduce the checkpoint and calibration digests.
**Depends on:** T-015, T-027
**Reviewed:** 2026-12-11 — new ticket. T-015 found zero deployed forecasts across 83 reserved requests, so deployed error and coverage have never been computed on test data; T-027 supplies the detector and tracker they need.

## Context

T-015 measured forecast availability on the reserved split and found zero deployed forecasts
across 83 requests with eight reviewed two-second targets, so deployed forecast error and
empirical coverage have never been computed on test data. T-027 supplies the detector and
tracker those measurements need. If the count of origins that survive the history gate is still
near zero, the honest result is that the forecast gate is unmeasurable at this detector quality
— say so with the suppression breakdown rather than reporting error over a handful of origins.
[Field forecast benchmark](../docs/field-forecasts.md) ·
[Evaluation protocol](../docs/evaluation.md#forecast-training)
