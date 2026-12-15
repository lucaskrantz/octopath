# T-057 — Build reviewed reference windows for propagation

**Status:** doing — claimed in a ticket worktree.
**Claimed:** 2026-12-15
**Milestone:** M1
**Priority:** normal
**Safe to build:** yes
**Derived from:** docs/keyframe-annotation.md
**Done when:** Select multiple frames from an existing extraction without changing the original reviews. Freeze same-shot windows with independently checked endpoints, manually reviewed interiors, stable local identities and separate boundary or exclusion examples for the T-050 benchmark.
**Verify:** Replay packets against source hashes and timestamps. Demonstrate two accepted endpoints and at least one held-out interior for a continuous track. Reject cross-cut, fade, overlay and uncertain windows. Report coverage and exclusions and rebuild the reference manifest twice with identical hashes.
**Depends on:** T-049
**Reviewed:** 2026-12-15 — new after the four-clip pilot yielded only one usable draft.

## Context

The [pilot ledger](../tools/annotate/video-v1/verification/annotation-pilot.json)
has no pair of usable keyframes. Start with the 24-frame shot around frame 431.
Do not propagate from predictions into the reference labels.
