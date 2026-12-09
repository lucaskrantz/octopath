# T-015 — Benchmark causal two-second forecasts on field footage

**Status:** done
**Claimed:** 2026-12-09
**Completed:** 2026-12-09
**Evidence:** The [field forecast report](../docs/field-forecasts.md), [metrics](../tools/annotate/field-v1/verification/forecast-benchmark.json) and [origin ledger](../tools/annotate/field-v1/verification/forecast-origins.json) compare four models on 14 paired RF-DETR development origins. Constant velocity with 0.8 seconds of history won the configured selection rule. The paired moving GRU improvement was 1.28%. The frozen test split yielded zero deployed forecasts across 83 requests and eight reviewed two-second targets. Calibration yielded zero residuals and ten null radii. Two runs reproduced the checkpoint, training logs, selection, calibration and evaluation byte for byte. Verified disjoint forecaster groups, 86 causal histories and frozen manifests with zero dataset validation errors. `make check` passed 28 tests with one opt-in case deselected.
**Milestone:** M4
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/evaluation.md
**Done when:** Stationary, constant-velocity, Kalman and residual-GRU forecasts are compared on matched origins using reviewed histories and causal detector/tracker histories. Selection uses development groups and the configured promotion rule. The selected forecaster is evaluated on the reserved test groups with forecast availability, errors by horizon, and empirical calibration coverage and radius where the existing calibration thresholds are met.
**Verify:** Reproduce training, selection, calibration and evaluation from frozen manifests and pinned configurations. Record average and final displacement error, origin counts and reasons for forecast unavailability, per-group results, stationary and moving strata, and calibration group and sample counts. Check that model selection, calibration and final-test groups are disjoint and that runtime histories use only observations available by each forecast origin.
**Depends on:** T-010, T-013
**Reviewed:** 2026-12-09 — amended to use the audited camera policy and retain the independent calibration-group requirement. Score the pilot detector as the baseline for availability and use the T-012 detector comparison to obtain a stronger candidate for paired deployed forecasts.

## Context

Score up to two seconds in Octopath's stable image reference. Use the [field tracking audit](../docs/field-tracking.md) selection of ByteTrack and the audited camera modes for development. For other clips, use the fixed reference only for verified fixed views, and use stabilization for moving views. The T-008 detector produced zero matched forecast-ready records on development. Keep the set of requested forecast origins visible in the report so exclusions from unreliable camera references, missing detections and identity resets are measurable. Report the difference between oracle and deployed scores on paired origins. If insufficient independent groups or samples leave a horizon uncalibrated, record the shortfall and leave that radius null. Interpret the coverage at each horizon separately from full-path coverage.

[Octopath evaluation protocol](../docs/evaluation.md) · [Constant-velocity reference](https://arxiv.org/abs/1903.07933) · [Multi-step calibration reference](https://arxiv.org/abs/2212.03281)
