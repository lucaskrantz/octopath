# T-048 — Distribute visual discovery and escalate uncertain scenes

**Status:** done
**Completed:** 2026-12-14
**Evidence:** The [worker and verification](../docs/discovery.md) covered all 28 synthetic tiles exactly once after interrupting one of two concurrent workers. Fixture rules missed 0/5 and 1/5 target tiles and disagreed on 1/28. The [dev pilot](../tools/annotate/video-v1/verification/discovery-pilot.json) records two original sheets and four dense reviews, six candidate intervals and four native reviews. No negative labels were generated. make check passed 121 tests with one deselected. [T-056](T-056-fade-boundaries.md) covers the missed transition.
**Claimed:** 2026-12-14
**Milestone:** M1
**Priority:** high
**Safe to build:** yes
**Derived from:** operator ruling 2026-12-14
**Done when:** Independent workers consume sheets and record interval, reviewer, evidence and reason. Distinguish confirmed, probable, camouflaged or uncertain animals, other cephalopods, empty candidates, non-field, presenter, animation and overlays. Route uncertain cases to denser or native review.
**Verify:** Replay a labeled fixture with brief appearances, occlusion, graphics and lookalikes. Measure misses and reviewer disagreement. Run two workers, interrupt one, and reconcile every interval with no lost or duplicated decisions.
**Depends on:** T-047
**Reviewed:** 2026-12-14 — closed. T-049, T-050 and T-052 reflect the pilot findings. T-051 still requires independent verification. T-026 needs reviewed empty intervals. T-055 remains applicable to late rechecks.

## Context

Never turn a triage rejection into a negative training label. Use T-043 findings to guide the pilot without changing the frozen T-041 pool.

[Source coverage and review limits](../docs/video-cohort-v1.md#review-coverage) ·
[Development results](../docs/documentary-comparison.md)
