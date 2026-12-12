# T-026 — Acquire the remaining empty-interval negatives for the 20-scene pool

**Status:** open
**Milestone:** M1
**Priority:** normal
**Safe to build:** yes
**Derived from:** docs/field-empty-intervals.md
**Done when:** At least twenty independent empty underwater scenes across at least three recording groups with verified training rights and no broadcast overlay are acquired, registered and reviewed under the T-020 abstention rules, and the cohort is frozen with its fingerprint and duplicate audit.
**Verify:** Record the acquisition manifest entries with source, licence and version; prove recording-group isolation from every field-v1 train, development and test group and from `commons-kora27-red-sea`; record the overlay audit, per-frame hashes and timestamps, the admitted and abstained counts with reasons, and a perceptual-hash duplicate check against every decoded field-v1 frame.
**Depends on:** T-020
**Reviewed:** 2026-12-11 — reopened. The operator has authorized use of any content regardless of licence, so the licensing question that parked this ticket is answered: no source needs a licence review to proceed, only a published citation and the recorded authorization.

## Context

T-023 froze the admissible pool that reachable licensed material supports: 6 independent scenes
across `figshare-1558261` (2), `figshare-825718` (1) and `commons-auv-flinders` (3), cohort
fingerprint `ee45fba72eb182c80c17559cc5ae670c5b4b4218a3c1d2f6956faa73fa140390`, with the two
new source declarations registered and a duplicate audit against 21,098 decoded field-v1 frames.
That pool is usable but too small to support any claim about negative-training generality, and
T-021 has since shown the empty-negative supplement costs recall that a doubled budget does not
recover, so the question this pool was built to answer is still open.
[Empty-interval negatives](../docs/field-empty-intervals.md) ·
[Frozen pool](../tools/annotate/field-v1/verification/empty-interval-pool-cohort.json) ·
[Audit](../tools/annotate/evidence/empty-interval-pool-report.json)
