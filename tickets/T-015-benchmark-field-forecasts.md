# T-015 — Benchmark causal two-second forecasts on field footage

**Status:** open
**Milestone:** M4
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/evaluation.md
**Done when:** Stationary, constant-velocity, Kalman and residual-GRU forecasts are compared on matched origins using reviewed histories and causal detector/tracker histories. Selection uses development groups and the configured promotion rule. The selected forecaster is evaluated on the reserved test groups with forecast availability, errors by horizon, and empirical calibration coverage and radius where the existing calibration thresholds are met.
**Verify:** Reproduce training, selection, calibration and evaluation from frozen manifests and pinned configurations. Record average and final displacement error, origin counts and reasons for forecast unavailability, per-group results, stationary and moving strata, and calibration group and sample counts. Check that model selection, calibration and final-test groups are disjoint and that runtime histories use only observations available by each forecast origin.
**Depends on:** T-010, T-013
**Reviewed:** 2026-12-08 — confirm field-v1 has complete moving forecast windows for development and final test. Retain the independent calibration-group requirement.

## Context

Score up to two seconds in Octopath's stable image reference. Keep the set of requested forecast origins visible in the report so exclusions from unreliable camera references, missing detections and identity resets are measurable. Report the difference between oracle and deployed scores on paired origins. If insufficient independent groups or samples leave a horizon uncalibrated, record the shortfall and leave that radius null. Interpret the coverage at each horizon separately from full-path coverage.

[Octopath evaluation protocol](../docs/evaluation.md) · [Constant-velocity reference](https://arxiv.org/abs/1903.07933) · [Multi-step calibration reference](https://arxiv.org/abs/2212.03281)
