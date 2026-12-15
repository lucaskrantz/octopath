# T-057 — Build reviewed reference windows for propagation

**Status:** done
**Completed:** 2026-12-15
**Evidence:** The [replay report](../docs/propagation-references.md) records two byte-identical dev builds, 24 verified source frames, two independent endpoint reviews per endpoint, three held-out interiors and four exclusion cases. make check passed 130 tests with one deselected. T-050 covers propagation and T-058 covers annotation benchmarking. No further ticket is needed for this single-track fixture.
**Claimed:** 2026-12-15
**Milestone:** M1
**Priority:** normal
**Safe to build:** yes
**Derived from:** docs/keyframe-annotation.md
**Done when:** Select multiple frames from an existing extraction without changing the original reviews. Freeze same-shot windows with independently checked endpoints, manually reviewed interiors, stable local identities and separate boundary or exclusion examples for the T-050 benchmark.
**Verify:** Replay packets against source hashes and timestamps. Demonstrate two accepted endpoints and at least one held-out interior for a continuous track. Reject cross-cut, fade, overlay and uncertain windows. Report coverage and exclusions and rebuild the reference manifest twice with identical hashes.
**Depends on:** T-049
**Reviewed:** 2026-12-15 — closed. T-050 can use the shot. T-058 covers model comparison. T-051 and T-052 retain their independent review and coverage requirements. T-026, T-055 and T-056 remain applicable.

## Context

The [pilot ledger](../tools/annotate/video-v1/verification/annotation-pilot.json)
has no pair of usable keyframes. Start with the 24-frame shot around frame 431.
Do not propagate from predictions into the reference labels.
