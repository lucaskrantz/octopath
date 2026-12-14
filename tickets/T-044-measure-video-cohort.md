# T-044 — Measure documentary training on field development footage

**Status:** done
**Completed:** 2026-12-14
**Evidence:** The [comparison](../docs/documentary-comparison.md) and [paired scores, export ledger and weight hashes](../tools/annotate/video-v1/verification/report.json) show that adding 83 documentary frames from 24 scenes lowered development AP50 from 71.86% to 51.24%. At confidence 0.30 the control matched 131/208 boxes and the treatment 27/208. The archived T-042 control passed the [registered gate](../tools/annotate/video-v1/verification/plan.md). The rebuilt pool matched all 300 audit hashes. Both final checkpoints recorded 270 updates and both ledgers covered the same 252 reviewed rows on four development recordings with no reserved groups. The report reproduced byte for byte and make check passed 99 tests with one deselected. [T-045](T-045-documentary-exposure.md) tests longer training.
**Claimed:** 2026-12-14
**Milestone:** M2
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/video-cohort-v1.md
**Done when:** A matched-update comparison reports the effect of adding cohort-video-v1 to the 37-frame control on all four field-v1 development recordings. Pre-register sampling, control tolerance, checkpoint and operating point before fitting. Leave reserved tests untouched.
**Verify:** Rebuild the [frozen pool](../docs/video-cohort-v1.md), check the duplicate audit, record both weight digests and update counts, verify the control gate, and report per-clip and aggregate AP50, precision, recall and empty-frame false positives. Check the export and scoring ledgers for reserved-group leakage.
**Depends on:** T-041, T-021
**Reviewed:** 2026-12-14 — closed. T-043 remains necessary for the census. T-045 separates the longer schedule from this matched-update result. The M2 baseline stays in place.

## Context

The [BRUV comparison](../docs/bruv-cohort-match.md) found lower development AP50 after
supplementation. The documentary pool meets the acquisition target but its effect is unmeasured.
