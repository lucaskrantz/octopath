# T-038 — Fix or caveat field-v2's static test coverage

**Status:** doing — claimed in a ticket worktree.
**Claimed:** 2026-12-12
**Milestone:** M1
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/field-v2-benchmark.md
**Done when:** field-v2's reserved static test group is either replaced by a field recording whose presence and visible extent survive independent review, or the benchmark record and its doc state explicitly that the split's static coverage rests on a wholly occluded and truncated track and cannot support a static-camera conclusion, so T-036 cannot read it as one.
**Verify:** Record whichever route is taken with its evidence: for a replacement, the new group's rights and overlay audit, reviewed frame and box counts, group-isolation proof and the recomputed benchmark and split fingerprints; for a caveat, the exact sentences added and a re-read confirming no committed claim still treats that group as static-camera evidence. Re-run `octopus data validate --require-splits` and `make check` either way.
**Depends on:** T-034
**Reviewed:** 2026-12-11 — new ticket from T-034. Three separate tickets converge on the clip used as the static test group, and no detector has been scored on it yet, so it is still cheap to fix.

## Context

field-v2's reserved test split was chosen with `commons-eggs-of-giant-pacific-octopus` as its only
static-camera group, described as a fixed observer on a brooding den. Three independent reviews since
then disagree about its usability:

- T-034's own review records the animal as only separable by "arm web and sucker crowns behind a
  curtain of pale egg capsules", and marks **every frame of the track both occluded and truncated**
  (frames 1500–1511). The evaluation protocol ignores predictions that overlap only ambiguous ground
  truth at IoU 0.50, so this group may contribute almost nothing while still being counted as static
  coverage.
- T-033 rejected the same clip as deployment coverage: "macro close-up of an egg cluster ... no
  separable octopus outline".
- T-035 rejected it again, for labelability, among its 33 excluded groups.

No detector has been scored against field-v2 yet, so correcting this now costs a review rather than a
retired split. Leaving it produces exactly the failure mode T-027 already exposed: a metric that
looks like static-camera evidence and is not.
[Field-v2 benchmark](../tools/annotate/field-v2/verification/benchmark.json) ·
[Static coverage](../docs/field-static-coverage.md) ·
[Final-test gates](../docs/field-test-gates.md)
