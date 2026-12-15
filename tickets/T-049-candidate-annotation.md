# T-049 — Extract native clips and annotate verified keyframes

**Status:** doing — claimed in a ticket worktree.
**Claimed:** 2026-12-15
**Milestone:** M1
**Priority:** normal
**Safe to build:** yes
**Derived from:** operator ruling 2026-12-14
**Done when:** Candidate spans become timestamp-preserving clips with source hashes, frame maps, scene boundaries, domain, overlay geometry and native-resolution boxes or masks for each confident identity. Record abstentions and explicit negative evidence separately.
**Verify:** Re-decode a fixture including cuts, overlapping animals, graphics and uncertain extent. Verify source pixel hashes, coordinates, timestamp round trips and exclusion of frames whose overlays intersect labels.
**Depends on:** T-048
**Reviewed:** 2026-12-14 — confirmed after T-048. Consume candidate and native_review jobs using the [discovery ledger](../docs/discovery.md#follow-up-work). Reconcile adjacent spans and keep the two views around the fade in Social Life scene 3 separate.

## Context

Use the existing label and review evidence formats. Preserve contiguous observations for downstream tracking and forecasting.

[Source coverage and review limits](../docs/video-cohort-v1.md#review-coverage) ·
[Development results](../docs/documentary-comparison.md)
