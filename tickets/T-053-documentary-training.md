# T-053 — Evaluate the curated pool across training budgets

**Status:** open
**Milestone:** M2
**Priority:** normal
**Safe to build:** yes
**Derived from:** operator ruling 2026-12-14
**Done when:** Compare the 37-image baseline with curated documentary training on field-v1 development recordings at matched updates and separately at increased exposure. Pre-register sampling, seeds, control gate, checkpoints, compute and operating points.
**Verify:** Verify dataset hashes, control gate, actual updates, weight digests and scoring ledgers. Report per-clip and pooled AP50, precision, recall, empty-frame errors, seed variation and runtime. Confirm reserved splits remained untouched.
**Depends on:** T-052, T-044, T-045
**Reviewed:** 2026-12-17 — confirmed after T-045. Longer training on the original pool widened the AP50 gap. Keep both budgets and measure seed variation on the curated pool.

## Context

Use the [T-044 comparison](../docs/documentary-comparison.md) and [T-045 exposure diagnostic](../docs/documentary-exposure.md) to separate schedule effects from changes to the pool. State whether the baseline should change.

[Source coverage and review limits](../docs/video-cohort-v1.md#review-coverage) ·
[Development results](../docs/documentary-comparison.md)
