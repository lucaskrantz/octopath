# T-044 — Measure documentary training on field development footage

**Status:** doing — claimed in a ticket worktree.
**Claimed:** 2026-12-14
**Milestone:** M2
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/video-cohort-v1.md
**Done when:** A matched-update comparison reports the effect of adding cohort-video-v1 to the 37-frame control on all four field-v1 development recordings. Pre-register sampling, control tolerance, checkpoint and operating point before fitting. Leave reserved tests untouched.
**Verify:** Rebuild the [frozen pool](../docs/video-cohort-v1.md), check the duplicate audit, record both weight digests and update counts, verify the control gate, and report per-clip and aggregate AP50, precision, recall and empty-frame false positives. Check the export and scoring ledgers for reserved-group leakage.
**Depends on:** T-041, T-021
**Reviewed:** 2026-12-14 — new ticket after T-021 and T-041. The matched-update rule applies to this untested pool.

## Context

The [BRUV comparison](../docs/bruv-cohort-match.md) found lower development AP50 after
supplementation. The documentary pool meets the acquisition target but its effect is unmeasured.
