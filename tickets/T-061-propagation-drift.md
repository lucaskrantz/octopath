# T-061 — Audit propagation stops and measure shorter reset intervals

**Status:** open
**Milestone:** M1
**Priority:** normal
**Safe to build:** yes
**Derived from:** docs/propagation.md
**Done when:** Classify the 13 suspected cuts against the original clips, distinguish false stops from drift and compare the frozen route with shorter verified anchor spacing. Report whether any tested spacing meets both pilot agreement gates at lower review cost than direct review.
**Verify:** Reproduce the [T-050 baseline](../docs/propagation.md), publish frame-level stop judgments and compare paired IoU, coverage, resets, corrections and timed review effort with scoring targets withheld. Test that known edits still veto propagation and preserve the original evidence.
**Depends on:** T-050
**Reviewed:** 2026-12-21 — amended. Replay the frozen v1 measurement at 0496c2c. Count v2 fade stops separately from the 13 suspected cuts and test that shorter spacing cannot cross the Social Life break.

## Context

Previous review on 2026-12-20 — new after T-050 measured 13 suspected cuts and 17 positive boundary corrections.

Forward tracking passed only 3/20 positive boundaries. A single corrected shot cannot establish a safe reset interval.
